"""GEO-Bench-2 PASTIS and BioMassters read from their `.tortilla` files, with the official train/validation/test
splits. Values are returned raw, in the stored units:

    PASTIS       s2 int16 [T, 10, 128, 128]; s1a / s1d float16 [T, 3, 128, 128] in dB (VV, VH, VV-VH); the class
                 map is channel 0 of `semantic` (0..19, 19 = void). Both orbits form one `sar` sensor [VV, VH],
                 frames merged by date.
    BioMassters  one GeoTIFF per month: S2 uint16 [11, 256, 256] (B2..B12, CLP), S1 float32 [4, 256, 256] in dB
                 (VV, VH ascending, VV, VH descending, -9999 = missing); AGBM float32 [1, 256, 256] in Mg/ha."""

from __future__ import annotations

import os
from io import BytesIO

import numpy as np
import torch

from sesy.constants import OPTICAL, SAR
from sesy.data.datasets.base import SITSDataset, epoch_days, epoch_days_array
from sesy.data.tortilla import SPLIT, Tortilla, read_hdf5

S2_FILL = -10000

SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}
SECONDS_PER_DAY = 86400


class GeoBench2Dataset(SITSDataset):
    """Shared part: opens the tortilla parts (`files`, relative to root_path), keeps the split's rows."""

    available_sensors = (OPTICAL, SAR)
    default_sensors = (OPTICAL, SAR)
    files: tuple[str, ...] = ()
    hf_name: str = ""

    def __init__(self, files: list[str] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.files = tuple(files) if files is not None else tuple(self.files)
        self.check_root(*self.files)
        self.tortilla = Tortilla([os.path.join(self.root_path, f) for f in self.files])
        meta = self.tortilla.metadata
        self.rows = np.flatnonzero((meta[SPLIT] == SPLIT_NAMES[self.split]).to_numpy())
        self.table = meta.iloc[self.rows].reset_index(drop=True)
        self._class_index = {c: k for k, c in enumerate(self.classes)}

    @property
    def download_hint(self) -> str:
        return (f"Download it with: python tools/download_geobench2.py {self.hf_name} --dest <dir> "
                f"(Hugging Face aialliance/{self.hf_name}) and point root_path to <dir>/{self.hf_name}")

    def class_index(self, name: str) -> int:
        try:
            return self._class_index[str(name)]
        except KeyError:
            raise ValueError(f"{self.dataset_name}: label {name!r} is not in the configured classes") from None

    def items(self, i: int) -> dict[str, int]:
        """tortilla:id -> inner position of the items of sample i."""
        inner = self.tortilla.inner(self.rows[i])
        return {str(k): n for n, k in enumerate(inner["tortilla:id"])}

    def read(self, i: int, item: str):
        pos = self.items(i)
        if item not in pos:
            raise KeyError(f"{self.dataset_name}: sample {i} has no item {item!r} (items: {list(pos)})")
        return self.tortilla.read_bytes(self.rows[i], pos[item])

    def __len__(self) -> int:
        return len(self.rows)


class GB2Pastis(GeoBench2Dataset):
    """PASTIS (GEO-Bench-2 `aialliance/pastis`, 3 parts): S2 + S1 (both orbits) series, 20-class
    semantic segmentation (19 = void, the ignore_index). Splits are spread over the parts."""

    files = ("geobench_pastis.0000.part.tortilla", "geobench_pastis.0001.part.tortilla",
             "geobench_pastis.0002.part.tortilla")
    hf_name = "pastis"
    sar_orbits = ("s1a", "s1d")
    sar_channels = [0, 1]  # VV, VH; channel 2 (VV-VH) dropped

    available_sensors = (OPTICAL, SAR, "sar_desc")
    ORBIT_MODES = ("merge", "separate", "asc", "desc")

    def __init__(self, sar_orbit_stats: dict | None = None, sar_orbit_mode: str = "merge", **kwargs):
        """sar_orbit_stats: {orbit: {mean: [VV, VH], std: [VV, VH]}}: z-score each orbit (GEO-Bench-2
        normalises the orbits separately); the config's sar mean/std are then 0 / 1.
        sar_orbit_mode: merge (both orbits in `sar`, by date) | separate (`sar` ascending, `sar_desc`
        descending) | asc | desc (one orbit in `sar`)."""
        if sar_orbit_mode not in self.ORBIT_MODES:
            raise ValueError(f"sar_orbit_mode must be one of {self.ORBIT_MODES}, got {sar_orbit_mode!r}")
        self.sar_orbit_mode = sar_orbit_mode
        super().__init__(**kwargs)
        self.sar_orbit_stats = None
        if sar_orbit_stats:
            self.sar_orbit_stats = {o: (np.asarray(v["mean"], np.float32)[:, None, None],
                                        np.asarray(v["std"], np.float32)[:, None, None])
                                    for o, v in sar_orbit_stats.items()}

    def __getitem__(self, i: int) -> dict:
        inner = self.tortilla.inner(self.rows[i])
        pos = {str(k): n for n, k in enumerate(inner["tortilla:id"])}
        dates = {str(k): d for k, d in zip(inner["tortilla:id"], inner["dates"])}
        image, days = {}, {}
        if OPTICAL in self.sensors:
            s2 = read_hdf5(self.tortilla.read_bytes(self.rows[i], pos["s2"]))
            d2 = epoch_days_array(dates["s2"])
            # Frames that are entirely S2_FILL (no acquisition, ~0.5%) are dropped.
            keep = ~(s2 == S2_FILL).reshape(len(s2), -1).all(1)
            if not keep.all() and keep.any():
                s2, d2 = s2[keep], np.asarray(d2)[keep]
            image[OPTICAL], days[OPTICAL] = self.take_frames(s2, d2)
        orbits = {"merge": {SAR: ("s1a", "s1d")}, "separate": {SAR: ("s1a",), "sar_desc": ("s1d",)},
                  "asc": {SAR: ("s1a",)}, "desc": {SAR: ("s1d",)}}[self.sar_orbit_mode]
        for sensor, names in orbits.items():
            if sensor not in self.sensors:
                continue
            series, d = [], []
            for orbit in names:
                arr = read_hdf5(self.tortilla.read_bytes(self.rows[i], pos[orbit]))[:, self.sar_channels]
                if self.sar_orbit_stats is not None:
                    mean, std = self.sar_orbit_stats[orbit]
                    arr = (arr.astype(np.float32) - mean) / std
                series.append(arr)
                d.append(epoch_days_array(dates[orbit]))
            image[sensor], days[sensor] = self.take_frames(np.concatenate(series), np.concatenate(d))
        sem = read_hdf5(self.tortilla.read_bytes(self.rows[i], pos["semantic"]))
        target = torch.from_numpy(np.asarray(sem[0], dtype=np.int64))
        r = self.table.iloc[i]
        return self.make_sample(image, target, r["lat"], r["lon"], days)


MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")


def read_tif(data: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile

    with MemoryFile(BytesIO(data)) as mf, mf.open() as ds:
        return ds.read()


class GB2BioMassters(GeoBench2Dataset):
    """BioMassters (GEO-Bench-2 `aialliance/biomassters`, 7 parts): monthly S1 (12) and S2 (up to 12) composites of
    one year, September to August, and the above-ground biomass map (Mg/ha) to regress.

    Months carry no year: each is dated the 15th of a nominal September (nominal_year - 1) to August (nominal_year).
    S1: the two orbits are averaged in dB where both exist, else the one that does; pixels with neither get the
    configured sar mean; a month with neither anywhere is dropped. S2: the cloud probability band is dropped, and so
    is a month with more than `max_cloud` of its pixels cloudy (CLP > 50) or without data (CLP 255). Tiles have no
    georeference: lat/lon are a point of Finland, so seasons are those of the northern hemisphere."""

    files = tuple(f"geobench_biomassters.{k:04d}.part.tortilla" for k in range(7))
    hf_name = "biomassters"
    S1_FILL = -9999

    def __init__(self, max_cloud: float = 0.5, nominal_year: int = 2018, lat: float = 62.0, lon: float = 25.0,
                 target_mean: float = 0.0, target_std: float = 1.0, **kwargs):
        """target_mean / target_std: biomass statistics, read by the regression objective and evaluator."""
        super().__init__(**kwargs)
        self.target_mean, self.target_std = float(target_mean), float(target_std)
        self.max_cloud, self.nominal_year, self.lat, self.lon = float(max_cloud), int(nominal_year), lat, lon
        self.sar_fill = np.asarray(self.data_mean[SAR], np.float32)[:, None, None] if SAR in self.data_mean else 0.0

    def month_day(self, month: str) -> int:
        m = MONTHS.index(str(month)) + 1
        return epoch_days(f"{self.nominal_year - (m >= 9)}-{m:02d}-15")

    def sar_frame(self, a: np.ndarray) -> np.ndarray | None:
        asc, desc = a[:2], a[2:4]
        ok_a, ok_d = (asc > self.S1_FILL).all(0), (desc > self.S1_FILL).all(0)
        if not (ok_a | ok_d).any():
            return None
        both = np.where(ok_d, 0.5 * (asc + desc), asc)
        out = np.where(ok_a, both, np.where(ok_d, desc, self.sar_fill))
        return out.astype(np.float32)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        inner = self.tortilla.inner(row)
        series = {OPTICAL: ([], []), SAR: ([], [])}
        target, cloud = None, []
        for n, (name, modality, month) in enumerate(zip(inner["tortilla:id"], inner["modality"], inner["month"])):
            if str(name).endswith("_AGBM"):
                target = read_tif(self.tortilla.read_bytes(row, n))[0].astype(np.float32)
                continue
            sensor = {"S1": SAR, "S2": OPTICAL}.get(str(modality))
            if sensor not in self.sensors:
                continue
            a = read_tif(self.tortilla.read_bytes(row, n))
            if sensor == SAR:
                a = self.sar_frame(a)
                if a is None:
                    continue
            else:
                cloud.append(float((a[10] > 50).mean()))
                a = a[:10]
            series[sensor][0].append(a)
            series[sensor][1].append(self.month_day(month))
        if target is None:
            raise ValueError(f"{self.dataset_name}: sample {i} has no AGBM item")
        if cloud:  # the clear months, or the least cloudy one if none is clear
            keep = [k for k, c in enumerate(cloud) if c <= self.max_cloud] or [int(np.argmin(cloud))]
            series[OPTICAL] = tuple([v[k] for k in keep] for v in series[OPTICAL])
        image, days = {}, {}
        for sensor in self.sensors:
            frames, d = series[sensor]
            if not frames:
                raise ValueError(f"{self.dataset_name}: sample {i} has no usable {sensor} month")
            image[sensor], days[sensor] = self.take_frames(np.stack(frames), d)
        return self.make_sample(image, torch.from_numpy(target), self.lat, self.lon, days)
