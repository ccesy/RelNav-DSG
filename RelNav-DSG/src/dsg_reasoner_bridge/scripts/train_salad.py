#!/usr/bin/env python3
"""Fit a compact SALAD head on locally recorded RGB routes and export static ONNX."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SaladHead(nn.Module):
    """ViT-S tokens, 32 clusters x 64 features and a 64-channel scene token."""
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 64))
        self.local = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 64))
        self.score = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 32))
        self.dustbin = nn.Parameter(torch.ones(1))
        self.register_buffer('mass', torch.tensor([0.] * 32 + [math.log(256 - 32)]))

    def forward(self, cls_token, patch_tokens):
        scores = self.score(patch_tokens)
        # Entropic transport in log space. The dustbin absorbs unmatched patches.
        z = torch.cat([scores, torch.zeros_like(scores[:, :, :1]) + self.dustbin], -1)
        for _ in range(3):
            z = z - torch.logsumexp(z, 1, keepdim=True) + self.mass
            z = z - torch.logsumexp(z, 2, keepdim=True)
        pooled = self.local(patch_tokens).transpose(1, 2) @ z[:, :, :32].exp()
        scene = F.normalize(self.scene(cls_token), dim=1)
        local = F.normalize(pooled, dim=1).flatten(1)
        return F.normalize(torch.cat((scene, local), 1), dim=1)


def encode(encoder, paths, width, height, stride):
    mean = torch.tensor([.485, .456, .406], device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device='cuda').reshape(1, 3, 1, 1)
    features = []
    for path in paths:
        frames = np.memmap(path, mode='r', dtype=np.uint8).reshape(-1, height, width, 3)[::stride]
        for start in range(0, len(frames), 16):
            rgb = torch.tensor(frames[start:start + 16].copy(), device='cuda').permute(0, 3, 1, 2) / 255.
            rgb = F.interpolate(rgb, size=(224, 224), mode='bilinear', align_corners=False)
            # Positive pairs share a pose and use independently perturbed exposure and gamma.
            shape = (len(rgb), 1, 1, 1)
            darker = rgb.pow(1.0 + 1.4 * torch.rand(shape, device='cuda'))
            lighter = (rgb * 1.2 + .15 * torch.rand(shape, device='cuda')).clamp_max(1)
            x = torch.cat((rgb, darker, lighter))
            with torch.no_grad():
                f = encoder.forward_features((x - mean) / std)
                tokens = torch.cat([f['x_norm_clstoken'][:, None], f['x_norm_patchtokens']], 1)
                features.append(tokens.reshape(3, -1, 257, 384).cpu())
    return torch.cat(features, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path, help='TrackWAM-v1 checkout')
    parser.add_argument('--dino', required=True, type=Path)
    parser.add_argument('--rgb', required=True, type=Path, nargs='+', help='RGB8 row-major capture files')
    parser.add_argument('--width', default=848, type=int)
    parser.add_argument('--height', default=480, type=int)
    parser.add_argument('--stride', default=30, type=int)
    parser.add_argument('--epochs', default=30, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(20261223)
    torch.set_num_threads(3)
    sys.path.insert(0, str(args.repo.resolve()))
    from trackwam_v1.model import load_dinov2_vits14
    encoder = load_dinov2_vits14(dinov2_weights=args.dino).cuda()
    features = encode(encoder, args.rgb, args.width, args.height, args.stride)
    if features.size(1) < 16 or args.epochs < 1:
        raise ValueError('Need at least 16 training frames and a positive epoch count')
    print('training frames', features.size(1))
    head = SaladHead().cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)
    for epoch in range(args.epochs):
        losses = []
        for indices in torch.randperm(features.size(1)).split(32):
            if len(indices) < 2:
                continue
            batch = torch.cat((features[0, indices], features[1 + epoch % 2, indices])).cuda()
            clean, augmented = head(batch[:, 0], batch[:, 1:]).chunk(2)
            logits = clean @ augmented.T / .07
            labels = torch.arange(len(clean), device='cuda')
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * .5
            if not torch.isfinite(loss):
                raise ValueError('Non-finite contrastive loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print('epoch', epoch + 1, 'loss', np.mean(losses))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    head.cpu().eval()
    torch.save(head.state_dict(), args.output.with_suffix('.pt'))
    example = (features[0, :1, 0], features[0, :1, 1:])
    torch.onnx.export(head, example, str(args.output), opset_version=17, dynamo=False,
                      input_names=['cls_token', 'patch_tokens'], output_names=['descriptor'])


if __name__ == '__main__':
    main()
