"""Per-date decoder (PANGAEA multi-temporal protocol): every valid date is encoded alone, the per-date maps
[B, T, C, h, w] are aggregated over T per pyramid level, and the result feeds UperNet. Season masks restrict the
aggregation to the dates of the kept seasons (the GFM runs once for all masks).

Aggregators (all ignore invalid frames): 'ltae' (one LTAE2d per level; date code 'normal' = days since the
dataset's `reference_date`, 'doy' or None), 'linear' (nn.Linear(n_frames, 1), PANGAEA) and 'mean'."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sesy.constants import DAYS_PER_YEAR, N_SLOTS, SENSORS
from sesy.decoders.neck import Feature2Pyramid
from sesy.decoders.upernet import EncoderDecoder, UperNetHead, mask_groups, spatial_size
from sesy.models.ltae import LTAE2d


POSITIONAL_ENCODINGS = (None, "normal", "doy")


def reference_epoch_days(reference_date: str) -> int:
    return int((np.datetime64(str(reference_date), "D") - np.datetime64("1970-01-01", "D")).astype(int))


class TemporalAggregator(nn.Module):
    """Aggregates a list of per-level tensors [B, T, C, h, w] over T -> [B, C, h, w]."""

    def __init__(self, kind: str, channels: list[int], n_frames: int | None = None, n_head: int = 16,
                 d_k: int = 4, d_model: int | None = None, dropout: float = 0.2,
                 positional_encoding: str | None = None):
        super().__init__()
        self.kind = kind
        self.n_frames = n_frames
        self.positional_encoding = positional_encoding
        if kind == "ltae":
            if positional_encoding not in POSITIONAL_ENCODINGS:
                raise ValueError(f"positional_encoding must be one of {POSITIONAL_ENCODINGS}")
            mods = []
            for c in channels:
                dm = int(d_model) if d_model else int(c)
                if c % n_head or dm % n_head:
                    raise ValueError(f"LTAE needs channels ({c}) and d_model ({dm}) divisible by n_head ({n_head})")
                mods.append(LTAE2d(in_channels=int(c), n_head=n_head, d_k=d_k, mlp=[dm, int(c)], dropout=dropout,
                                   d_model=dm, T=1000, return_att=False,
                                   positional_encoding="normal" if positional_encoding else None))
            self.ltae = nn.ModuleList(mods)
        elif kind == "linear":
            if not n_frames:
                raise ValueError("aggregator='linear' needs n_frames")
            self.linear = nn.Linear(int(n_frames), 1)
        elif kind != "mean":
            raise ValueError(f"aggregator must be 'ltae', 'linear' or 'mean', got {kind}")

    def forward(self, feats: list, valid: torch.Tensor, days: torch.Tensor | None = None) -> list:
        """days [B, T]: time position of each frame (ignored without a positional encoding)."""
        out = []
        for i, f in enumerate(feats):
            B, T = f.shape[:2]
            vm = valid.to(f.dtype).view(B, T, 1, 1, 1)
            if self.kind == "mean":
                out.append((f * vm).sum(1) / vm.sum(1).clamp_min(1))
            elif self.kind == "linear":
                if T > self.n_frames:
                    raise ValueError(f"{T} frames for a linear aggregator built for {self.n_frames}")
                f = F.pad(f * vm, (0, 0, 0, 0, 0, 0, 0, self.n_frames - T))
                out.append(self.linear(f.permute(0, 2, 3, 4, 1)).squeeze(-1))
            else:
                bp = {"time_linear": days} if self.positional_encoding else None
                out.append(self.ltae[i](f.permute(0, 2, 1, 3, 4), batch_positions=bp, pad_mask=~valid))
        return out


def _ordered_sensors(frames: dict) -> list[str]:
    return [s for s in SENSORS if s in frames] + sorted(s for s in frames if s not in SENSORS)


def _select(x: dict, sensors: list[str], b: torch.Tensor, t: dict) -> dict:
    """Single-frame inputs: rows (b[n], t[s][n]) of each sensor; frames [N, C, 1, H, W]."""
    sub = {
        "frames": {s: x["frames"][s][b, :, t[s]].unsqueeze(2) for s in sensors},
        "slot": {s: x["slot"][s][b, t[s]].unsqueeze(1) for s in sensors},
        "doy": {s: x["doy"][s][b, t[s]].unsqueeze(1) for s in sensors},
        "lat": x["lat"][b],
        "lon": x["lon"][b],
    }
    if x.get("band_mask"):
        sub["band_mask"] = {s: x["band_mask"][s][b] for s in sensors if s in x["band_mask"]}
    return sub


def split_dates(x: dict, sensor_mode: str = "paired", time_key: str = "doy"):
    """Returns (calls, T, valid [B, T], time [B, T]); each call is (sub_x, b_idx, t_idx): the
    single-frame input of the valid dates and their positions in the [B, T] grid. `time` is
    x[time_key] ("doy", or "days" since 1970-01-01) on that grid, 0 where invalid.

    paired: date t holds frame t of every sensor (all sensors must have the same T); a date is
            valid when any sensor has a slot there.
    separate: every (sensor, frame) is its own date; dates are ordered sensor-major.
    """
    sensors = _ordered_sensors(x["frames"])
    B = x["lat"].shape[0]
    if sensor_mode == "paired":
        Ts = {s: x["frames"][s].shape[2] for s in sensors}
        if len(set(Ts.values())) != 1:
            raise ValueError(f"sensor_mode='paired' needs the same number of frames per sensor, got {Ts}")
        T = Ts[sensors[0]]
        per_sensor = [x["slot"][s] >= 0 for s in sensors]
        valid = torch.stack(per_sensor).any(0)
        doy = torch.zeros(B, T, device=valid.device)
        for s, v in zip(reversed(sensors), reversed(per_sensor)):  # first sensor wins
            doy = torch.where(v, x[time_key][s].float(), doy)
        b, t = valid.nonzero(as_tuple=True)
        calls = [(_select(x, sensors, b, {s: t for s in sensors}), b, t)] if b.numel() else []
        return calls, T, valid, doy
    if sensor_mode == "separate":
        calls, valids, doys, offset = [], [], [], 0
        for s in sensors:
            v = x["slot"][s] >= 0
            b, t = v.nonzero(as_tuple=True)
            if b.numel():
                calls.append((_select(x, [s], b, {s: t}), b, t + offset))
            valids.append(v)
            doys.append(torch.where(v, x[time_key][s].float(), torch.zeros_like(x[time_key][s].float())))
            offset += v.shape[1]
        return calls, offset, torch.cat(valids, 1), torch.cat(doys, 1)
    raise ValueError(f"sensor_mode must be 'paired' or 'separate', got {sensor_mode}")


def _chunks(sub_x: dict, size: int):
    n = sub_x["lat"].shape[0]
    for i in range(0, n, size):
        sl = slice(i, i + size)
        chunk = {
            "frames": {s: v[sl] for s, v in sub_x["frames"].items()},
            "slot": {s: v[sl] for s, v in sub_x["slot"].items()},
            "doy": {s: v[sl] for s, v in sub_x["doy"].items()},
            "lat": sub_x["lat"][sl],
            "lon": sub_x["lon"][sl],
        }
        if sub_x.get("band_mask"):
            chunk["band_mask"] = {s: v[sl] for s, v in sub_x["band_mask"].items()}
        yield chunk


class PerDateDecoder(EncoderDecoder):
    """GFM per date, temporal aggregation per level, UperNet: logits [B, K, H, W]."""

    def __init__(self, encoder: nn.Module, num_classes: int, aggregator: str = "ltae", n_frames: int | None = None,
                 finetune: bool = False, sensor_mode: str = "paired", channels: int = 512, pool_scales=(1, 2, 3, 6),
                 dropout: float = 0.0, ltae_n_head: int = 16, ltae_d_k: int = 4, ltae_d_model: int | None = None,
                 ltae_dropout: float = 0.2, positional_encoding: str | None = None, encode_chunk: int | None = None,
                 reference_date: str | None = None):
        super().__init__(encoder, finetune)
        if aggregator == "ltae" and positional_encoding == "normal" and not reference_date:
            raise ValueError("positional_encoding='normal' encodes days since the dataset's reference_date: "
                             "set dataset.reference_date (or use positional_encoding=doy / null)")
        self.positional_encoding = positional_encoding if aggregator == "ltae" else None
        self.reference_days = reference_epoch_days(reference_date) if reference_date else 0
        self.sensor_mode = sensor_mode
        self.encode_chunk = encode_chunk
        self.num_classes = num_classes
        dims = list(encoder.output_dims)
        self.aggregator = TemporalAggregator(aggregator, dims, n_frames, ltae_n_head, ltae_d_k, ltae_d_model,
                                             ltae_dropout, positional_encoding)
        self.neck = Feature2Pyramid(dims, getattr(encoder, "neck_scales", None))
        self.head = UperNetHead(dims, channels, num_classes, pool_scales, dropout)

    def _encode(self, sub_x: dict) -> list:
        """Encode the single-date inputs in chunks of `encode_chunk`; when the encoder is trained, each
        chunk is recomputed in backward instead of keeping its activations (B x T dates per step)."""
        parts = [sub_x] if not self.encode_chunk else list(_chunks(sub_x, self.encode_chunk))
        recompute = self.finetune and torch.is_grad_enabled() and len(parts) > 1
        res = [list(checkpoint(self.encode, p, "features", use_reentrant=False) if recompute
                    else self.encode(p, out="features")) for p in parts]
        return [torch.cat(level, 0) for level in zip(*res)] if len(res) > 1 else res[0]

    def per_date_features(self, x: dict):
        """Per-level maps [B, T, C_l, h_l, w_l], valid [B, T], date code [B, T] and season slot [B, T] (-1: none)."""
        normal = self.positional_encoding == "normal"
        calls, T, valid, time = split_dates(x, self.sensor_mode, "days" if normal else "doy")
        if not calls:
            raise ValueError("no valid frame in the batch")
        B = valid.shape[0]
        grids = None
        for sub_x, b, t in calls:
            feats = self._encode(sub_x)
            if grids is None:
                grids = [f.new_zeros((B, T) + tuple(f.shape[1:])) for f in feats]
            for g, f in zip(grids, feats):
                g[b, t] = f.to(g.dtype)
        if normal:
            time = torch.where(valid, time - self.reference_days, torch.zeros_like(time))
        else:
            time = time * DAYS_PER_YEAR
        season = torch.stack([x["slot"][s] for s in _ordered_sensors(x["frames"])]).amax(0)
        return grids, valid, time, season

    def temporal_features(self, x: dict) -> list:
        """Aggregated per-level features [B, C_l, h_l, w_l]."""
        grids, valid, time, _ = self.per_date_features(x)
        return self.aggregator(grids, valid, time)

    def decode_grids(self, grids: list, valid: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """UperNet features [B, channels, h, w] from per-date maps (per_date_features, or a subset of its dates):
        decode_features(x) without running the GFM again."""
        return self.head.features(self.neck(self.aggregator(grids, valid, time)))

    def decode_features(self, x: dict, masks=None, bn_groups=None) -> torch.Tensor:
        """UperNet features before the classifier: [B, channels, h, w], or [K * B, ...] mask-major for season masks
        [K, 4] (S, A, W, P). A mask keeps the dates of its seasons; the others are zeroed and padded, like missing
        dates, so the L-TAE input normalisation sees nothing of them. A sample with none of the kept seasons keeps all
        its dates: its maps stay finite but mean nothing (the caller ignores them). bn_groups: numbers of consecutive
        masks aggregated and decoded in separate calls (separate BatchNorm batch statistics)."""
        if masks is None:
            if bn_groups:
                raise ValueError("bn_groups needs masks")
            return self.head.features(self.neck(self.temporal_features(x)))
        return self.decode_masked(*self.per_date_features(x), masks, bn_groups)

    def decode_masked(self, grids: list, valid: torch.Tensor, time: torch.Tensor, season: torch.Tensor, masks,
                      bn_groups=None) -> torch.Tensor:
        """decode_features(x, masks, bn_groups) from the outputs of per_date_features(x), without running the GFM
        again: [K * B, channels, h, w], mask-major."""
        masks = torch.as_tensor(masks).to(valid.device, torch.bool)
        if masks.dim() != 2 or masks.shape[1] != N_SLOTS:
            raise ValueError(f"masks must be [K, {N_SLOTS}], got {tuple(masks.shape)}")
        keep = masks[:, season.clamp(min=0)] & valid  # [K, B, T]
        keep = torch.where(keep.any(-1, keepdim=True), keep, valid.expand_as(keep))
        B, T = valid.shape
        out, start = [], 0
        for g in mask_groups(masks.shape[0], bn_groups):
            k = keep[start:start + g].reshape(g * B, T)
            maps = [f.repeat(g, *[1] * (f.dim() - 1)) * k.view(g * B, T, *[1] * (f.dim() - 2)).to(f.dtype)
                    for f in grids]
            agg = self.aggregator(maps, k, time.repeat(g, 1))
            out.append(self.head.features(self.neck(agg)))
            start += g
        return torch.cat(out)

    def forward(self, x: dict, output_size=None) -> torch.Tensor:
        logits = self.head.classify(self.decode_features(x))
        size = tuple(output_size) if output_size is not None else spatial_size(x)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
