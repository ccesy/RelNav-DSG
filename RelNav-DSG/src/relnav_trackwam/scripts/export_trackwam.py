#!/usr/bin/env python3
"""Export the official TrackWAM-v1 policy head, keeping DINOv2 outside the graph."""
import argparse
from pathlib import Path
import sys

import torch
from torch import nn


class Policy(nn.Module):
    """Use v1's deterministic zero-noise mode and unroll four rectified-flow steps."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, visual, tmpl_feat, times, uwb):
        # A session always starts with a confirmed crop. Only the UWB slot is optional.
        return self.model.predict_from_features(
            visual=visual, tmpl_feat=tmpl_feat, times=times,
            template_valid=torch.ones(1, dtype=torch.bool, device=visual.device),
            polar=uwb[:, :2], uwb_valid=uwb[:, 3] > 0, uwb_age_s=uwb[:, 2],
            noise=visual.new_zeros(1, 7, 4), steps=4)


def load_policy(repo, checkpoint):
    # Use upstream's architecture directly. The shared DINO encoder is loaded by C++.
    sys.path.insert(0, str(repo.resolve()))
    from trackwam_v1.model import TrackWAMv1Model, _normalize_state_dict
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = TrackWAMv1Model(encoder=nn.Identity())
    state = _normalize_state_dict(raw.get("model", raw))
    model.load_state_dict(state, assign=True, strict=True)
    return Policy(model.float()).eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Path to upstream TrackWAM")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)  # Export portable attention operators.
    policy = load_policy(args.repo, args.checkpoint)
    torch.manual_seed(7)
    visual = torch.randn(1, 4, 256, 384)
    template = torch.randn(1, 256, 384)
    times = torch.tensor([[-1.5, -1., -.5, 0.]])
    # Fixed numerical fixtures exercise both branches of the same engine.
    for mode, uwb in (("rgb", torch.zeros(1, 4)), ("uwb", torch.tensor([[2., .2, .1, 1.]]))):
        inputs = visual, template, times, uwb
        outputs = policy(*inputs)
        with args.output.with_suffix("." + mode + ".bin").open("wb") as file:
            for tensor in (*inputs, *outputs):
                if not torch.isfinite(tensor).all():
                    raise RuntimeError("Nonfinite reference tensor")
                tensor.contiguous().numpy().astype("<f4").tofile(file)
    torch.onnx.export(policy, inputs, str(args.output), opset_version=17, dynamo=False,
                      input_names=["visual", "tmpl_feat", "times", "uwb"],
                      output_names=["poses", "target"],
                      # Preserve shared matrices across the four Euler iterations.
                      do_constant_folding=False)


if __name__ == "__main__":
    main()
