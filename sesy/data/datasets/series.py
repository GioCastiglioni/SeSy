"""A series dataset whose samples also carry their season composites (sample["composites"]), for the contrastive
views of loss=plbcl_series / sesy_series. Both datasets list the split in the same order (the composite cache is
built from the series reader); the targets of each pair are checked to be equal."""

import torch
from torch.utils.data import Dataset


class WithComposites(Dataset):
    def __init__(self, series, composites):
        if len(series) != len(composites):
            raise ValueError(f"{len(series)} series samples but {len(composites)} composite samples")
        self.series, self.composites = series, composites

    def __len__(self) -> int:
        return len(self.series)

    def __getitem__(self, i: int) -> dict:
        sample, comp = self.series[i], self.composites[i]
        target = comp.pop("target", None)
        if target is not None and not torch.equal(torch.as_tensor(target), torch.as_tensor(sample["target"])):
            raise ValueError(f"sample {i}: the composite and the series targets differ (cache order?)")
        sample["composites"] = comp
        return sample

    def __getattr__(self, name):
        if name in ("series", "composites"):
            raise AttributeError(name)
        return getattr(self.series, name)
