#!/usr/bin/env python3
"""Export v1's DINOv2 ViT-S/14 backbone for shared RGB encoding."""
import argparse
from pathlib import Path
import sys

import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # Fold bicubic position interpolation once, at the single deployed image size.
        features = torch.zeros(1, 257, 384)
        fixed = model.interpolate_pos_encoding(features, 224, 224)
        model.pos_embed = nn.Parameter(fixed, requires_grad=False)

    def forward(self, rgb):
        features = self.model.forward_features(rgb)
        return features["x_norm_clstoken"], features["x_norm_patchtokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo.resolve()))
    from trackwam_v1.model import load_dinov2_vits14
    torch.set_num_threads(3)
    encoder = Encoder(load_dinov2_vits14(dinov2_weights=args.checkpoint)).eval()
    torch.onnx.export(encoder, torch.zeros(1, 3, 224, 224), str(args.output),
                      input_names=["rgb"], output_names=["cls_token", "patch_tokens"],
                      opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
