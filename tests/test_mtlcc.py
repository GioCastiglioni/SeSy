"""MTLCC reader and the TFRecord parser, on synthetic tiles in the layout of data_IJGI18 (and on the real data
when it is on disk)."""

import datetime as dt
import gzip
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sesy.data.datasets.base import EPOCH
from sesy.data.datasets.mtlcc import MTLCC
from sesy.data.tfrecord import parse_example, read_records

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
REAL_ROOT = Path(os.environ.get("SESY_DATA", Path.home() / "workspace" / "datasets")) / "data_IJGI18"
PIX = 12


def _varint(v: int) -> bytes:
    v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _field(num: int, payload: bytes) -> bytes:
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def _example(features: dict) -> bytes:
    entries = b""
    for key, value in features.items():
        if isinstance(value, bytes):
            feature = _field(1, _field(1, value))
        else:
            feature = _field(3, _field(1, b"".join(_varint(int(v)) for v in value)))
        entries += _field(1, _field(1, key.encode()) + _field(2, feature))
    return _field(1, entries)


def write_tfrecord(path, features: dict):
    payload = _example(features)
    with gzip.open(path, "wb") as f:
        f.write(struct.pack("<Q", len(payload)) + b"\0" * 4 + payload + b"\0" * 4)


def tile_arrays(doy, year, labels):
    T = len(doy)
    t = np.arange(T)[:, None, None, None]
    i = np.arange(PIX // 2)[None, :, None, None]
    j = np.arange(PIX // 2)[None, None, :, None]
    x10 = np.broadcast_to(np.array([4000, 3000, 2000, 8000]) + t, (T, PIX, PIX, 4))
    x20 = np.array([5000, 6000, 7000, 8500, 11000, 12000]) + 10 * i + j + 0 * t
    x60 = np.broadcast_to(np.array([1000, 9000, 10000]) + t, (T, PIX // 6, PIX // 6, 3))
    lab = np.broadcast_to(labels, (T, PIX, PIX)).copy()
    lab[np.asarray(doy) < 0] = -1
    arrays = {"x10": x10, "x20": x20, "x60": x60, "labels": lab}
    out = {}
    for k, a in arrays.items():
        a = np.ascontiguousarray(a, dtype="<i8")
        out[f"{k}/data"], out[f"{k}/shape"] = a.tobytes(), list(a.shape)
    out["dates/doy"] = np.asarray(doy, "<i8").tobytes()
    out["dates/year"] = np.asarray(year, "<i8").tobytes()
    out["dates/shape"] = [T]
    return out


def make_root(root: Path) -> Path:
    base = root / "datasets" / "full" / str(PIX * 10)
    (base / "tileids").mkdir(parents=True)
    (base / "dataset.ini").write_text("".join(f"[{y}]\npix10={PIX}\nnobs=5\ndatadir=data{y % 100}\n\n" for y in (2016, 2017)))
    (base / "classes.txt").write_text("0|unknown\n1|sugar beet\n3|meadow\n")
    for name, ids in (("train_fold0", [1, 2]), ("test_fold0", [3]), ("eval", [4])):
        (base / "tileids" / f"{name}.tileids").write_text("".join(f"{i}\n" for i in ids))
    (base / "geotransforms.csv").write_text("".join(f"{i}, 635000.0, 10, 0, {5345480.0 + 480 * i}, 0, -10, 32632\n"
                                                    for i in range(1, 5)))
    labels = np.zeros((PIX, PIX), np.int64)
    labels[:, 3:6], labels[:, 6:9], labels[:, 9:] = 1, 3, 7
    for d in ("data16", "data17"):
        (base / d).mkdir()
    for tile in (1, 2, 3, 4):
        write_tfrecord(base / "data16" / f"{tile}.tfrecord.gz",
                       tile_arrays([200, 10, 100, -1, -1], [2016, 2016, 2016, -1, -1], labels))
    write_tfrecord(base / "data17" / "1.tfrecord.gz", tile_arrays([40, 300, -1, -1, -1], [2017, 2017, -1, -1, -1], labels))
    return root


def build(root, split="train", **kw):
    args = dict(root_path=str(root), dataset_name="MTLCC", classes=["Sugar beet", "Meadow", "Unknown"], num_classes=3,
                ignore_index=2, img_size=PIX, bands={"optical": ["B1", "B2", "B3", "B4", "B5", "B8", "B8A", "B10"]},
                distribution=[0.3, 0.3, 0.4], data_mean={"optical": [0] * 8}, data_std={"optical": [1] * 8},
                tile_size=PIX * 10, years=[2016, 2017], fold=0)
    args.update(kw)
    return MTLCC(split=split, **args)


def test_parser_reads_back_bytes_and_negative_int64(tmp_path):
    path = tmp_path / "a.tfrecord.gz"
    write_tfrecord(path, {"blob": b"\x00\x01xyz", "ints": [3, -1, 2 ** 40]})
    ex = parse_example(read_records(path)[0])
    assert ex["blob"] == [b"\x00\x01xyz"]
    assert ex["ints"].tolist() == [3, -1, 2 ** 40]


def test_splits_years_and_missing_files(tmp_path):
    root = make_root(tmp_path)
    assert build(root).samples == [(2016, 1), (2016, 2), (2017, 1)]
    assert build(root, "val").samples == [(2016, 3)]
    assert build(root, "test", years=[2016]).samples == [(2016, 4)]


def test_bands_upsampling_padding_and_dates(tmp_path):
    ds = build(make_root(tmp_path))
    s = ds[0]
    x = s["image"]["optical"]
    assert x.shape == (8, 3, PIX, PIX)  # padded frames dropped
    # frames sorted by date: doy 10 (stored t=1), 100 (t=2), 200 (t=0)
    order = [1, 2, 0]
    assert x[:, :, 0, 0].tolist() == [[1000 + t for t in order], [2000 + t for t in order], [3000 + t for t in order],
                                      [4000 + t for t in order], [5000] * 3, [8000 + t for t in order], [8500] * 3,
                                      [10000 + t for t in order]]
    assert float(x[4, 0, 2 * 3 + 1, 2 * 5]) == 5000 + 10 * 3 + 5  # 20 m band repeated 2 x 2
    days = s["metadata"]["optical"]["epoch_days"].tolist()
    assert days == [(dt.date(2016, 1, 1) - EPOCH).days + d - 1 for d in (10, 100, 200)]
    assert 47 < float(s["metadata"]["lat_deg"]) < 49 and 10 < float(s["metadata"]["lon_deg"]) < 13


def test_labels_and_calendar_year(tmp_path):
    root = make_root(tmp_path)
    s = build(root)[2]  # the 2017 sample of tile 1
    t = s["target"]
    assert t[0, :3].unique().tolist() == [2] and t[0, 3:6].unique().tolist() == [0]
    assert t[0, 6:9].unique().tolist() == [1] and t[0, 9:].unique().tolist() == [2]  # id 7 is not in classes.txt
    assert s["metadata"]["optical"]["epoch_days"].tolist() == [(dt.date(2016, 1, 1) - EPOCH).days + d - 1 for d in (40, 300)]
    real = build(root, calendar_year=None)[2]["metadata"]["optical"]["epoch_days"].tolist()
    assert real == [(dt.date(2017, 1, 1) - EPOCH).days + d - 1 for d in (40, 300)]


def test_class_names_must_match_classes_txt(tmp_path):
    with pytest.raises(ValueError, match="classes.txt"):
        build(make_root(tmp_path), classes=["Meadow", "Sugar beet", "Unknown"])


@pytest.mark.skipif(not (REAL_ROOT / "datasets" / "full" / "480").is_dir(), reason="MTLCC not on disk")
def test_real_tile_through_the_config():
    with initialize_config_dir(CONFIGS, version_base=None):
        cfg = compose("train", ["dataset=mtlcc", f"paths.data_root={REAL_ROOT.parent}"])
    ds = instantiate(cfg.dataset, split="val", _convert_="all")
    s = ds[0]
    x, t = s["image"]["optical"], s["target"]
    assert x.shape[0] == 12 and x.shape[2:] == (48, 48) and x.shape[1] > 0
    assert t.shape == (48, 48) and int(t.min()) >= 0 and int(t.max()) <= 17
    days = s["metadata"]["optical"]["epoch_days"]
    assert bool((days >= (dt.date(2016, 1, 1) - EPOCH).days).all() and (days < (dt.date(2017, 1, 1) - EPOCH).days).all())
