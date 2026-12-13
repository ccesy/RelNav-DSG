#pragma once

#include <string>

#include "dsg_reasoner_bridge/free_space_goal_projector.hpp"

namespace dsg_reasoner_bridge {

struct LlmClientConfig {
  std::string endpoint_url{"http://127.0.0.1:8080/v1/chat/completions"};
  std::string system_prompt;
  int max_tokens{256};
  double temperature{0.1};
  long timeout_ms{8000};
};

// Pure C++17 RAII libcurl HTTP client enforcing GBNF JSON Schema grammar decoding
// on local llama-server with a configurable completion budget.
class LlmHttpClient {
 public:
  explicit LlmHttpClient(LlmClientConfig config);

  LlmParsedDecision query_decision(const std::string& instruction_text,
                                   const std::string& subgraph_json) const;

  static LlmParsedDecision parse_and_validate_decision_json(const std::string& raw_json_str);

 private:
  LlmClientConfig config_;
};

}  // namespace dsg_reasoner_bridge
