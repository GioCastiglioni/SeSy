"""GEO-Bench-2 tortilla reader and datasets: tiny synthetic tortilla files written here (same layout as the
real ones: 18-byte header, nested per-sample tortillas, Parquet footers), plus light checks on the real
files when they are on disk."""

import datetime as dt
import io
import os
import pickle
import struct
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sesy.data.tortilla import Tortilla, TortillaFile

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs" / "dataset"
DATA_ROOT = Path(os.environ.get("SESY_DATA", Path.home() / "workspace" / "datasets"))
PASTIS_PARTS = [f"geobench_pastis.000{k}.part.tortilla" for k in range(3)]
SPLIT_OF = {"train": "train", "val": "validation", "test": "test"}


# writer ---------------------------------------------------------------------------------------

def tortilla_bytes(items: list[tuple[bytes, dict]]) -> bytes:
    """items: (payload, footer row without offset/length). Items start at byte 200 like the real files."""
    body, rows, pos = [], [], 200
    for payload, row in items:
        rows.append({**row, "tortilla:offset": pos, "tortilla:length": len(payload)})
        body.append(payload)
        pos += len(payload)
    buf = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf)
    footer = buf.getvalue()
    head = b"#y" + struct.pack("<QQ", pos, len(footer))
    return head + b"\0" * (200 - len(head)) + b"".join(body) + footer


def nested(items: list[tuple[str, str, bytes, dict]], split: str) -> bytes:
    return tortilla_bytes([(b, {"tortilla:id": i, "tortilla:file_format": fmt, "tortilla:data_split": split, **extra})
                           for i, fmt, b, extra in items])


def write_tortilla(path: Path, samples: list[tuple[bytes, str, dict]]):
    """samples: (nested tortilla bytes, split, outer metadata)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tortilla_bytes([
        (b, {"tortilla:id": f"sample_{k}", "tortilla:file_format": "TORTILLA", "tortilla:data_split": split, **meta})
        for k, (b, split, meta) in enumerate(samples)]))


def h5_bytes(arr) -> bytes:
    buf = io.BytesIO()
    with h5py.File(buf, "w") as h:
        h.create_dataset("data", data=arr)
    return buf.getvalue()


def tif_bytes(arr) -> bytes:
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile() as mf:
            with mf.open(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                         dtype=arr.dtype) as dst:
                dst.write(arr)
            return mf.read()


def ymd(days: int) -> int:
    return int((dt.date(1970, 1, 1) + dt.timedelta(days=int(days))).strftime("%Y%m%d"))


def build(name: str, split: str, data_root, **overrides):
    root = OmegaConf.create({"paths": {"data_root": str(data_root)}, "dataset": OmegaConf.load(CONFIGS / f"{name}.yaml")})
    for k, v in overrides.items():
        root.dataset[k] = v
    try:
        return instantiate(root.dataset, split=split, _convert_="all")
    except InstantiationException as e:
        raise e.__cause__ from None


def check_contract(sample, sensors):
    assert set(sample["image"]) == set(sensors)
    meta = sample["metadata"]
    for key in ("lat_deg", "lon_deg"):
        assert meta[key].dtype == torch.float32 and meta[key].dim() == 0
    for s, x in sample["image"].items():
        assert x.dtype == torch.float32 and x.dim() == 4
        e = meta[s]["epoch_days"]
        assert e.dtype == torch.int64 and e.shape == (x.shape[1],)
        assert bool((e[1:] >= e[:-1]).all())


# reader ---------------------------------------------------------------------------------------

def test_header_footer_and_nested_reads(tmp_path):
    a, b = b"first item", b"second, longer item"
    inner = nested([("x", "BYTES", a, {}), ("y", "BYTES", b, {})], "train")
    path = tmp_path / "one.tortilla"
    write_tortilla(path, [(inner, "train", {"labels": "L0"}), (inner[::-1], "test", {"labels": "L1"})])
    raw = path.read_bytes()
    assert raw[:2] == b"#y"
    off, length = struct.unpack("<QQ", raw[2:18])
    assert off + length == len(raw)

    t = Tortilla(path)
    m = t.metadata
    assert len(t) == 2 and m["labels"].tolist() == ["L0", "L1"] and m["tortilla:part"].tolist() == [0, 0]
    assert m["tortilla:offset"].iloc[0] == 200
    assert t.read_bytes(1) == inner[::-1]
    fi = t.inner(0)
    assert fi["tortilla:id"].tolist() == ["x", "y"]
    assert fi["tortilla:offset"].iloc[0] == 200 + 200  # made absolute: outer item start + inner offset
    assert t.read_bytes(0, 0) == a and t.read_bytes(0, 1) == b
    with pytest.raises(ValueError):
        t.inner(1)  # bytes reversed: no tortilla header there

    bad = tmp_path / "bad.tortilla"
    bad.write_bytes(b"xx" + raw[2:])
    with pytest.raises(ValueError):
        TortillaFile(bad)
    cut = tmp_path / "cut.tortilla"
    cut.write_bytes(raw[:-10])
    with pytest.raises(OSError):
        TortillaFile(cut)


def test_multi_part_and_pickle(tmp_path):
    parts = []
    for p in range(2):
        samples = [(nested([("v", "BYTES", f"p{p}s{k}".encode(), {})], "train"), "train", {"k": k}) for k in range(p + 2)]
        write_tortilla(tmp_path / f"p{p}.tortilla", samples)
        parts.append(tmp_path / f"p{p}.tortilla")
    t = Tortilla(parts)
    assert len(t) == 5 and t.metadata["tortilla:part"].tolist() == [0, 0, 1, 1, 1]
    assert [t.read_bytes(i, 0) for i in range(5)] == [b"p0s0", b"p0s1", b"p1s0", b"p1s1", b"p1s2"]
    t2 = pickle.loads(pickle.dumps(t))  # descriptors are open in t at this point
    assert t2.files[0]._fd is None and t2.read_bytes(4, 0) == b"p1s2"


# synthetic datasets ---------------------------------------------------------------------------

D0 = (dt.date(2018, 9, 17) - dt.date(1970, 1, 1)).days


def pastis_sample(seed: int, split: str, H=4):
    rng = np.random.default_rng(seed)
    s2_days = np.sort(D0 + rng.choice(400, 5, replace=False))
    s1a_days = np.sort(D0 + rng.choice(400, 4, replace=False))
    s1d_days = np.sort(D0 + rng.choice(400, 3, replace=False))
    s2 = np.stack([np.full((10, H, H), d, np.int16) for d in s2_days])

    def s1(days):
        return np.stack([np.stack([np.full((H, H), d), np.full((H, H), -d), np.full((H, H), 999.0)])
                         for d in days]).astype(np.float32)

    sem = np.zeros((3, H, H), np.uint8)
    sem[0] = rng.integers(0, 20, (H, H))
    sem[1:] = 77
    inner = nested([
        ("s2", "HDF5", h5_bytes(s2), {"dates": [ymd(d) for d in s2_days]}),
        ("s1a", "HDF5", h5_bytes(s1(s1a_days)), {"dates": [ymd(d) for d in s1a_days]}),
        ("s1d", "HDF5", h5_bytes(s1(s1d_days)), {"dates": [ymd(d) for d in s1d_days]}),
        ("semantic", "HDF5", h5_bytes(sem), {"dates": []}),
        ("instance", "HDF5", h5_bytes(np.zeros((H, H), np.int64)), {"dates": []}),
    ], split)
    meta = {"dates": [ymd(d) for d in s2_days], "tile": "t31tfj", "lon": 5.0 + seed, "lat": 45.0 + seed,
            "patch_id": str(seed)}
    return (inner, split, meta), dict(s2=s2_days, sar=np.sort(np.concatenate([s1a_days, s1d_days])), sem=sem[0])


@pytest.fixture
def pastis_root(tmp_path):
    # splits spread over the parts, as in the real files
    layout = [["train", "train"], ["train", "validation"], ["validation", "test", "test"]]
    truth, seed = {}, 0
    for part, splits in zip(PASTIS_PARTS, layout):
        samples = []
        for s in splits:
            smp, tr = pastis_sample(seed, s)
            samples.append(smp)
            truth.setdefault(s, []).append((seed, tr))
            seed += 1
        write_tortilla(tmp_path / "geobench2" / "pastis" / part, samples)
    return tmp_path, truth


def test_gb2_pastis(pastis_root):
    root, truth = pastis_root
    for split in ("train", "val", "test"):
        ds = build("gb2_pastis", split, root, sar_orbit_stats=None)  # raw dB values carry the dates here
        ref = truth[SPLIT_OF[split]]
        assert len(ds) == len(ref)
        for i, (seed, tr) in enumerate(ref):
            s = ds[i]
            check_contract(s, ["optical", "sar"])
            opt, sar = s["image"]["optical"], s["image"]["sar"]
            assert opt.shape == (10, 5, 4, 4) and sar.shape == (2, 7, 4, 4)
            assert s["metadata"]["optical"]["epoch_days"].tolist() == tr["s2"].tolist()
            assert s["metadata"]["sar"]["epoch_days"].tolist() == tr["sar"].tolist()  # both orbits, merged by date
            assert torch.equal(opt[3, :, 0, 0].long(), s["metadata"]["optical"]["epoch_days"])
            assert torch.equal(sar[0, :, 1, 2].long(), s["metadata"]["sar"]["epoch_days"])  # VV
            assert torch.equal(sar[1, :, 0, 0].long(), -s["metadata"]["sar"]["epoch_days"])  # VH; VV-VH dropped
            assert s["target"].dtype == torch.int64 and torch.equal(s["target"], torch.from_numpy(tr["sem"]).long())
            assert s["metadata"]["lat_deg"].item() == pytest.approx(45.0 + seed)
            assert s["metadata"]["lon_deg"].item() == pytest.approx(5.0 + seed)
    # per-orbit z-score (GEO-Bench-2 statistics of the config): each orbit with its own mean / std
    stats = {"s1a": {"mean": [1.0, 2.0], "std": [2.0, 4.0]}, "s1d": {"mean": [-3.0, 5.0], "std": [0.5, 8.0]}}
    raw = build("gb2_pastis", "train", root, sar_orbit_stats=None)[0]
    z = build("gb2_pastis", "train", root, sar_orbit_stats=stats)[0]
    assert torch.equal(raw["metadata"]["sar"]["epoch_days"], z["metadata"]["sar"]["epoch_days"])
    assert not torch.allclose(raw["image"]["sar"], z["image"]["sar"])
    assert build("gb2_pastis", "train", root).sar_orbit_stats is not None  # the config sets them
    opt_only = build("gb2_pastis", "val", root, sensors=["optical"], max_frames=2)
    s = opt_only[0]
    assert set(s["image"]) == {"optical"} and s["image"]["optical"].shape[1] == 2
    e = truth["validation"][0][1]["s2"]
    assert s["metadata"]["optical"]["epoch_days"].tolist() == [e[0], e[-1]]  # evenly spaced in val


def ben_sample(k: int, split: str, labels, H=3):
    s1 = np.stack([np.full((H, H), -19.0 - k), np.full((H, H), -12.0 - k)]).astype(np.float32)  # stored [VH, VV]
    s2 = np.stack([np.full((H, H), 100 * b + k) for b in range(12)]).astype(np.uint16)
    t = float((D0 + 10 * k) * 86400)
    inner = nested([("s1", "GTiff", tif_bytes(s1), {}), ("s2", "GTiff", tif_bytes(s2), {})], split)
    return inner, split, {"stac:time_start": t, "lat": 60.0 + k, "lon": 20.0 + k, "labels": labels, "patch_id": f"p{k}"}


@pytest.mark.parametrize("name", ["gb2_pastis"])
def test_missing_root_and_reference_date(name, tmp_path):
    with pytest.raises(FileNotFoundError, match="download_geobench2"):
        build(name, "train", tmp_path / "nowhere")
    cfg = OmegaConf.load(CONFIGS / f"{name}.yaml")
    dates = {"pastis": "2018-09-01", "benv2": "2017-06-13", "so2sat": None, "cloudsen12": "2018-01-02",
             "kuro_siwo": "2015-02-02"}
    assert dates[name[4:]] == cfg.reference_date
    for key in ("data_mean", "data_std", "data_min", "data_max"):
        assert set(cfg[key]) == set(cfg.bands)
        for s, v in cfg[key].items():
            assert len(v) == len(cfg.bands[s]), (key, s)
    assert len(cfg.classes) == cfg.num_classes == len(cfg.distribution)


# real files -----------------------------------------------------------------------------------

REAL = {
    "gb2_pastis": (DATA_ROOT / "geobench2" / "pastis", PASTIS_PARTS, (10, 2, 128)),
}


@pytest.mark.parametrize("name", list(REAL))
def test_real_files(name):
    root, files, (c_opt, c_sar, size) = REAL[name]
    if not all((root / f).is_file() for f in files):
        pytest.skip(f"{name}: real files not on disk")
    n = 2 if name != "gb2_pastis" else 1  # PASTIS samples are ~20 MB
    for split in ("train", "val", "test"):
        ds = build(name, split, DATA_ROOT)
        assert len(ds) > 0
        for i in np.linspace(0, len(ds) - 1, n).round().astype(int):
            s = ds[int(i)]
            check_contract(s, ["optical", "sar"])
            assert s["image"]["optical"].shape[0] == c_opt and s["image"]["sar"].shape[0] == c_sar
            assert s["image"]["optical"].shape[-2:] == (size, size) == s["image"]["sar"].shape[-2:]
            assert torch.isfinite(s["image"]["sar"]).all()
            t = s["target"]
            if name == "gb2_so2sat":
                assert t.dim() == 0 and 0 <= int(t) < 17
            elif name == "gb2_benv2":
                assert t.shape == (19,) and t.sum() >= 1
                assert s["image"]["sar"][0].mean() > s["image"]["sar"][1].mean()  # VV brighter than VH
            else:
                assert t.shape == (size, size) and int(t.min()) >= 0 and int(t.max()) <= 19
