"""Augmented views for the contrastive terms: PL-BCL's ConsistentTransform, batched on the device.

Per sample and view: a RandomResizedCrop box (torchvision's rule) resized back to the input size, a horizontal
and a vertical flip. The geometry is shared by every season and sensor of the sample and by its target (nearest
neighbour). Then gaussian noise with std `noise_ratio` times the range of each frame and band, clamped to that
range (empty seasons are zero frames and stay zero).
"""

import math

import torch
import torch.nn.functional as F


class SegViews:
    def __init__(self, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3), hflip: float = 0.5, vflip: float = 0.5,
                 noise_ratio: float = 0.02):
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        if not 0 < self.scale[0] <= self.scale[1] <= 1 or not 0 < self.ratio[0] <= self.ratio[1]:
            raise ValueError(f"invalid scale {scale} or ratio {ratio}")
        self.hflip, self.vflip = float(hflip), float(vflip)
        self.noise_ratio = float(noise_ratio)

    def __repr__(self) -> str:
        return (f"SegViews(scale={self.scale}, ratio={self.ratio}, hflip={self.hflip}, vflip={self.vflip}, "
                f"noise_ratio={self.noise_ratio})")

    def sample_boxes(self, B: int, H: int, W: int) -> torch.Tensor:
        """Normalised xyxy boxes [B, 4]: 10 trials per sample, else the central crop of the clamped ratio."""
        n_try = 10
        area = (self.scale[0] + (self.scale[1] - self.scale[0]) * torch.rand(B, n_try)) * (H * W)
        lo, hi = math.log(self.ratio[0]), math.log(self.ratio[1])
        ar = torch.exp(lo + (hi - lo) * torch.rand(B, n_try))
        w, h = torch.sqrt(area * ar), torch.sqrt(area / ar)
        ok = (w <= W) & (h <= H)
        first = ok.float().argmax(1)
        rows = torch.arange(B)
        w, h = w[rows, first], h[rows, first]
        in_ratio = W / H
        if in_ratio < self.ratio[0]:
            fw, fh = float(W), W / self.ratio[0]
        elif in_ratio > self.ratio[1]:
            fw, fh = H * self.ratio[1], float(H)
        else:
            fw, fh = float(W), float(H)
        found = ok.any(1)
        w = torch.where(found, w, torch.full_like(w, fw))
        h = torch.where(found, h, torch.full_like(h, fh))
        u = torch.rand(B, 2)
        x0 = torch.where(found, u[:, 0] * (W - w), (W - w) / 2)
        y0 = torch.where(found, u[:, 1] * (H - h), (H - h) / 2)
        return torch.stack([x0 / W, y0 / H, (x0 + w) / W, (y0 + h) / H], dim=1)

    def sample_grid(self, B: int, H: int, W: int, device) -> torch.Tensor:
        boxes = self.sample_boxes(B, H, W)
        sx, sy = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        cx, cy = boxes[:, 0] + boxes[:, 2] - 1, boxes[:, 1] + boxes[:, 3] - 1
        sx = torch.where(torch.rand(B) < self.hflip, -sx, sx)
        sy = torch.where(torch.rand(B) < self.vflip, -sy, sy)
        zero = torch.zeros(B)
        theta = torch.stack([torch.stack([sx, zero, cx], 1), torch.stack([zero, sy, cy], 1)], 1)
        return F.affine_grid(theta.to(device), [B, 1, H, W], align_corners=False)

    def noise(self, x: torch.Tensor) -> torch.Tensor:
        if self.noise_ratio <= 0:
            return x
        lo = x.amin(dim=(-2, -1), keepdim=True)
        hi = x.amax(dim=(-2, -1), keepdim=True)
        x = x + torch.randn_like(x) * (self.noise_ratio * (hi - lo + 1e-8))
        return torch.minimum(torch.maximum(x, lo), hi)

    @torch.no_grad()
    def __call__(self, x: dict, target: torch.Tensor):
        """x: model input (frames[sensor] [B, C, T, H, W]); target [B, H, W] -> (view of x, view of target)."""
        frames = x["frames"]
        B, H, W = target.shape
        with torch.autocast(target.device.type, enabled=False):
            grid = self.sample_grid(B, H, W, target.device)
            out = {}
            for s, f in frames.items():
                if f.shape[-2:] != (H, W):
                    raise ValueError(f"{s} frames are {tuple(f.shape[-2:])}, the target is {(H, W)}")
                b, c, t = f.shape[:3]
                v = F.grid_sample(f.float().reshape(b, c * t, H, W), grid, mode="bilinear",
                                  padding_mode="border", align_corners=False)
                out[s] = self.noise(v.view(b, c, t, H, W)).to(f.dtype)
            tv = F.grid_sample(target[:, None].float(), grid, mode="nearest", padding_mode="border",
                               align_corners=False)[:, 0].round().to(target.dtype)
        return dict(x, frames=out), tv
