#include "dsg_reasoner_bridge/llm_http_client.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <memory>
#include <set>
#include <sstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace dsg_reasoner_bridge {
namespace {

struct CurlEasyDeleter {
  void operator()(CURL* handle) const noexcept {
    if (handle != nullptr) {
      curl_easy_cleanup(handle);
    }
  }
};

struct CurlSlistDeleter {
  void operator()(curl_slist* list) const noexcept {
    if (list != nullptr) {
      curl_slist_free_all(list);
    }
  }
};

size_t curl_write_string_cb(void* contents, size_t size, size_t nmemb, void* userp) {
  const size_t total_bytes = size * nmemb;
  auto* out_str = static_cast<std::string*>(userp);
  out_str->append(static_cast<const char*>(contents), total_bytes);
  return total_bytes;
}

nlohmann::json build_gbnf_json_schema() {
  return {
      {"type", "json_schema"},
      {"json_schema",
       {{"name", "relnav_decision"},
        {"strict", true},
        {"schema",
         {{"type", "object"},
          {"additionalProperties", false},
          {"required",
           {"action_type",
            "rel_frame",
            "anchor_ids",
            "depth_offset_m",
            "lat_offset_m",
            "target_gateway_id",
            "reason"}},
          {"properties",
           {{"action_type",
             {{"type", "string"},
              {"enum", {"GOTO_PLACE", "EXPLORE_FRONTIER", "STOP", "CLARIFY"}}}},
            {"rel_frame",
             {{"type", "string"},
              {"enum", {"ROBOT_EGO", "BETWEEN_OBJECTS", "DIRECT_GATEWAY"}}}},
            {"anchor_ids",
             {{"type", "array"}, {"items", {{"type", "string"}}}, {"maxItems", 2}}},
            {"depth_offset_m", {{"type", "number"}}},
            {"lat_offset_m", {{"type", "number"}}},
            {"target_gateway_id", {{"type", "string"}}},
            {"reason", {{"type", "string"}, {"maxLength", 64}}}}}}}}}};
}

// A syntactically valid model response can still invent an object, or select
// an object outside the reachable snapshot provided to the model.
LlmParsedDecision ground_decision(LlmParsedDecision decision,
                                  const std::string& instruction,
                                  const nlohmann::json& scene) {
  if (decision.action_type != SemanticActionType::kGotoPlace) {
    return decision;
  }
  const auto clarify = [](const std::string& reason) {
    LlmParsedDecision result;
    result.action_type = SemanticActionType::kClarify;
    result.reason = reason;
    return result;
  };
  const auto& objects = scene.at("objects");
  if (objects.empty()) {
    return clarify("当前可达场景图中没有物体，请先让相机观察目标后重试。");
  }
  const auto& ids = decision.anchor_symbols;
  const bool single = decision.rel_frame == "ROBOT_EGO" && ids.size() == 1;
  const bool between = decision.rel_frame == "BETWEEN_OBJECTS" &&
                       ids.size() == 2 && ids[0] != ids[1];
  if (!single && !between) {
    return clarify("无法确定目标物体，请明确指定一个物体或两个不同物体之间的位置。");
  }
  std::set<std::string> selected_classes;
  for (const auto& id : ids) {
    const auto it = std::find_if(objects.begin(), objects.end(),
                                 [&](const auto& obj) { return obj.at("id") == id; });
    if (it == objects.end()) {
      return clarify("模型选择的物体不在当前可达场景图中，请观察目标后重试。");
    }
    selected_classes.insert(it->at("class").get<std::string>());
  }

  // Enforce the explicit category translations from schema_and_prompt.yaml.
  static const std::pair<const char*, const char*> categories[] = {
      {"椅子", "chair"}, {"桌子", "dining_table"}, {"冰箱", "refrigerator"}};
  // Scope simple negations to their own clause, e.g. 不要去桌子，走到椅子旁边.
  // A negative instruction alone must not authorize a different object.
  bool excluded = false;
  bool requested = false;
  std::string clauses = instruction;
  for (const std::string separator : {"，", "。", "；", ";", "\n"}) {
    for (auto pos = clauses.find(separator); pos != std::string::npos;
         pos = clauses.find(separator, pos + 1)) {
      clauses.replace(pos, separator.size(), ",");
    }
  }
  std::istringstream input(clauses);
  std::string clause;
  while (std::getline(input, clause, ',')) {
    const bool negative = clause.find("不要") != std::string::npos ||
                          clause.find("别去") != std::string::npos ||
                          clause.find("不去") != std::string::npos ||
                          clause.find("避开") != std::string::npos;
    for (const auto& [name, label] : categories) {
      if (clause.find(name) == std::string::npos) {
        continue;
      }
      if (negative) {
        excluded = true;
        if (selected_classes.count(label)) {
          return clarify(std::string("所选目标包含指令排除的") + name + "，请明确目标。");
        }
      } else {
        requested = true;
        if (!selected_classes.count(label)) {
          return clarify(std::string("所选目标与指令中的") + name + "不匹配，请重新观察或明确目标。");
        }
      }
    }
  }
  if (excluded && !requested) {
    return clarify("请明确要前往的目标物体。");
  }
  return decision;
}

}  // namespace

LlmHttpClient::LlmHttpClient(LlmClientConfig config) : config_(std::move(config)) {
  if (config_.max_tokens <= 0) {
    throw std::invalid_argument("max_tokens must be positive");
  }
  static const int kCurlInitRc = []() {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    return 0;
  }();
  (void)kCurlInitRc;
}

LlmParsedDecision LlmHttpClient::parse_and_validate_decision_json(
    const std::string& raw_json_str) {
  const nlohmann::json j = nlohmann::json::parse(raw_json_str);

  const std::string action_str = j.at("action_type").get<std::string>();
  LlmParsedDecision decision;
  if (action_str == "GOTO_PLACE") {
    decision.action_type = SemanticActionType::kGotoPlace;
  } else if (action_str == "EXPLORE_FRONTIER") {
    decision.action_type = SemanticActionType::kExploreFrontier;
  } else if (action_str == "STOP") {
    decision.action_type = SemanticActionType::kStop;
  } else if (action_str == "CLARIFY") {
    decision.action_type = SemanticActionType::kClarify;
  } else {
    throw std::runtime_error("Invalid action_type from LLM: " + action_str);
  }

  decision.rel_frame = j.at("rel_frame").get<std::string>();
  decision.anchor_symbols = j.at("anchor_ids").get<std::vector<std::string>>();
  decision.depth_offset_m = j.at("depth_offset_m").get<double>();
  decision.lat_offset_m = j.at("lat_offset_m").get<double>();
  decision.target_gateway_symbol = j.at("target_gateway_id").get<std::string>();
  decision.reason = j.at("reason").get<std::string>();
  return decision;
}

LlmParsedDecision LlmHttpClient::query_decision(const std::string& instruction_text,
                                                const std::string& subgraph_json) const {
  std::unique_ptr<CURL, CurlEasyDeleter> curl(curl_easy_init());
  if (!curl) {
    throw std::runtime_error("curl_easy_init failed.");
  }

  const std::string user_content =
      "Subgraph JSON:\n" + subgraph_json + "\nInstruction: " + instruction_text;

  nlohmann::json payload = {
      {"messages",
       nlohmann::json::array({{{"role", "system"}, {"content", config_.system_prompt}},
                              {{"role", "user"}, {"content", user_content}}})},
      {"temperature", config_.temperature},
      {"max_tokens", config_.max_tokens},
      {"response_format", build_gbnf_json_schema()}};

  const std::string request_body = payload.dump();
  std::string response_body;

  std::unique_ptr<curl_slist, CurlSlistDeleter> headers(
      curl_slist_append(nullptr, "Content-Type: application/json"));

  curl_easy_setopt(curl.get(), CURLOPT_URL, config_.endpoint_url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, request_body.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE, static_cast<long>(request_body.size()));
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, curl_write_string_cb);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &response_body);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS, config_.timeout_ms);
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);

  const CURLcode rc = curl_easy_perform(curl.get());
  if (rc != CURLE_OK) {
    throw std::runtime_error(std::string("llama-server HTTP request failed: ") +
                             curl_easy_strerror(rc));
  }

  long http_code = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
  if (http_code != 200L) {
    throw std::runtime_error("llama-server returned HTTP " + std::to_string(http_code) +
                             ": " + response_body);
  }

  const nlohmann::json resp_json = nlohmann::json::parse(response_body);
  if (resp_json.at("choices").at(0).at("finish_reason") == "length") {
    throw std::runtime_error("LLM completion reached max_tokens before finishing the decision");
  }
  const std::string content_str =
      resp_json.at("choices").at(0).at("message").at("content").get<std::string>();

  return ground_decision(parse_and_validate_decision_json(content_str), instruction_text,
                         nlohmann::json::parse(subgraph_json));
}

}  // namespace dsg_reasoner_bridge
