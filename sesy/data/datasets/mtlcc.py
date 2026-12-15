"""MTLCC (Russwurm & Koerner 2018, IJGI 7(4):129; github.com/MarcCoru/MTLCC), also called MunichCrops: Sentinel-2
L1C series of 2016 and 2017 north of Munich with 17 crop classes, read from the .tfrecord.gz tiles of
data_IJGI18/datasets/full/<tile_size> (zenodo.org/record/5712933).

Each record holds int64 x10 [T, H, W, 4], x20 [T, H/2, W/2, 6], x60 [T, H/6, W/6, 3] (TOA reflectance x 1e4),
dates/doy and dates/year [T] (-1 = padded frame) and labels [T, H, W] (constant over the valid frames). The 20 m
and 60 m bands are brought to 10 m by repetition. Splits follow the original code: train = train_fold<fold>,
val = test_fold<fold>, test = eval. One sample per (tile, year); tiles without a file for a year are skipped.
"""

import configparser
import datetime as dt
import os

import numpy as np
import torch

from sesy.constants import OPTICAL
from sesy.data.datasets.base import EPOCH, SITSDataset
from sesy.data.tfrecord import parse_example, read_records

# x10 is stored red, green, blue, NIR (checked against B1 and B5 on real tiles); x20 and x60 in band order.
GROUPS = {"x10": ["B4", "B3", "B2", "B8"], "x20": ["B5", "B6", "B7", "B8A", "B11", "B12"], "x60": ["B1", "B9", "B10"]}
SPLIT_FILES = {"train": "train_fold{fold}", "val": "test_fold{fold}", "test": "eval"}
UNKNOWN = "unknown"


class MTLCC(SITSDataset):
    """calendar_year: dates of every year are moved to this year (same day of year), so 2016 and 2017 share the
    time encoding of the L-TAE; null keeps the acquisition dates."""

    available_sensors = (OPTICAL,)
    default_sensors = (OPTICAL,)
    download_hint = "Download data_IJGI18.zip from zenodo.org/record/5712933 and unzip it under the data root."

    def __init__(self, tile_size: int = 480, years=(2016, 2017), fold: int = 0, calendar_year: int | None = 2016,
                 **kwargs):
        super().__init__(**kwargs)
        self.base = os.path.join("datasets", "full", str(tile_size))
        self.check_root(os.path.join(self.base, "dataset.ini"), os.path.join(self.base, "classes.txt"))
        base = os.path.join(self.root_path, self.base)
        self.calendar_year = None if calendar_year is None else int(calendar_year)

        ini = configparser.ConfigParser()
        ini.read(os.path.join(base, "dataset.ini"))
        self.dirs = {int(y): os.path.join(base, ini[str(y)]["datadir"]) for y in years}
        self.pix10 = int(ini[str(years[0])]["pix10"])

        ids = self._read_ids(os.path.join(base, "tileids", SPLIT_FILES[self.split].format(fold=fold) + ".tileids"))
        self.samples = [(y, t) for y, d in self.dirs.items() for t in ids
                        if os.path.exists(os.path.join(d, f"{t}.tfrecord.gz"))]
        if not self.samples:
            raise FileNotFoundError(f"{self.dataset_name}: no tile of split {self.split} under {base}")

        self.lookup = self._class_lookup(os.path.join(base, "classes.txt"))
        source = [b for g in GROUPS.values() for b in g]
        missing = [b for b in self.bands[OPTICAL] if b not in source]
        if missing:
            raise ValueError(f"{self.dataset_name}: bands {missing} are not in the tiles ({source})")
        self.band_index = [source.index(b) for b in self.bands[OPTICAL]]
        self.latlon = self._tile_centers(os.path.join(base, "geotransforms.csv"))

    @staticmethod
    def _read_ids(path: str) -> list[int]:
        with open(path) as f:
            return [int(line) for line in f if line.strip()]

    def _class_lookup(self, path: str) -> np.ndarray:
        """Stored label id -> class index (classes.txt order without `unknown`); unknown, padding and ids missing
        from classes.txt -> ignore_index. The names must match the configured classes."""
        rows = []
        with open(path) as f:
            for line in f:
                if "|" in line:
                    k, name = line.strip().split("|", 1)
                    rows.append((int(k), name))
        known = [(k, n) for k, n in rows if n != UNKNOWN]
        names = [n.lower() for _, n in known]
        expected = [str(c).lower() for c in self.classes if c != self.classes[self.ignore_index]]
        if names != expected:
            raise ValueError(f"{self.dataset_name}: classes.txt {names} does not match the configured classes {expected}")
        lookup = np.full(max(k for k, _ in rows) + 2, self.ignore_index, np.int64)  # last entry: -1 and unlisted ids
        for idx, (k, _) in enumerate(known):
            lookup[k] = idx
        return lookup

    def _tile_centers(self, path: str) -> dict[int, tuple[float, float]]:
        from pyproj import Transformer

        rows = np.loadtxt(path, delimiter=",", ndmin=2)
        half = self.pix10 * 10 / 2
        out = {}
        for srid in np.unique(rows[:, 7]).astype(int):
            r = rows[rows[:, 7] == srid]
            to_wgs84 = Transformer.from_crs(f"EPSG:{srid}", "EPSG:4326", always_xy=True)
            lon, lat = to_wgs84.transform(r[:, 1] + half, r[:, 4] - half)
            out.update({int(i): (float(a), float(o)) for i, a, o in zip(r[:, 0], lat, lon)})
        return out

    def epoch_days(self, year: np.ndarray, doy: np.ndarray) -> np.ndarray:
        if self.calendar_year is not None:
            year = np.full_like(year, self.calendar_year)
        start = np.array([(dt.date(int(y), 1, 1) - EPOCH).days for y in year], np.int64)
        return start + doy - 1

    def read_tile(self, year: int, tile: int) -> dict:
        ex = parse_example(read_records(os.path.join(self.dirs[year], f"{tile}.tfrecord.gz"))[0])
        arr = {}
        for key in ("x10", "x20", "x60", "labels"):
            arr[key] = np.frombuffer(ex[f"{key}/data"][0], "<i8").reshape(ex[f"{key}/shape"])
        for key in ("doy", "year"):
            arr[key] = np.frombuffer(ex[f"dates/{key}"][0], "<i8")
        return arr

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        year, tile = self.samples[i]
        a = self.read_tile(year, tile)
        valid = np.flatnonzero(a["doy"] > 0)
        if valid.size == 0:
            raise ValueError(f"{self.dataset_name}: tile {tile} ({year}) has no valid frame")
        H = a["x10"].shape[1]
        stack = []
        for key in ("x10", "x20", "x60"):
            x = a[key][valid]
            r = H // x.shape[1]
            stack.append(np.repeat(np.repeat(x, r, axis=1), r, axis=2) if r > 1 else x)
        series = np.concatenate(stack, -1)[..., self.band_index].transpose(0, 3, 1, 2)  # [T, C, H, W]
        frames, days = self.take_frames(series.astype(np.float32), self.epoch_days(a["year"][valid], a["doy"][valid]))
        labels = a["labels"][valid[0]]
        labels = np.where((labels >= 0) & (labels < len(self.lookup) - 1), labels, -1)
        target = torch.from_numpy(self.lookup[labels])
        lat, lon = self.latlon[tile]
        return self.make_sample({OPTICAL: frames}, target, lat, lon, {OPTICAL: days})
