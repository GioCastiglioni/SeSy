"""Download the pretrained weights of the reference foundation models into <dest>/<name>/.

Resumable and size-verified (complete files are skipped). Run it inside a job.
  python tools/download_weights.py croma_base terramind_base dofa_base seamo --dest "$SESY_WEIGHTS"
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sesy.data.remote import MB, download, remote_size  # noqa: E402

HF = "https://huggingface.co/{repo}/resolve/main/{path}"
WEIGHTS = {
    "croma_base": [("antofuller/CROMA", "CROMA_base.pt")],
    "dofa_base": [("earthflow/DOFA", "DOFA_ViT_base_e100.pth")],
    "terramind_base": [("ibm-esa-geospatial/TerraMind-1.0-base", "TerraMind_v1_base.pt")],
    "seamo": [("Moonboy12138/SeaMo", "SeaMo.pth")],  # backbone only
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", choices=sorted(WEIGHTS))
    ap.add_argument("--dest", required=True)
    ap.add_argument("--dry-run", action="store_true", help="only list the files and their sizes")
    args = ap.parse_args(argv)
    jobs = [(HF.format(repo=repo, path=path), os.path.join(args.dest, name, os.path.basename(path)))
            for name in args.names for repo, path in WEIGHTS[name]]
    total = 0
    for url, dest in jobs:
        size = remote_size(url)
        total += size
        print(f"{dest}: {size / MB:.0f} MB", flush=True)
    print(f"total {total / 2**30:.1f} GiB", flush=True)
    if not args.dry_run:
        for url, dest in jobs:
            download(url, dest)


if __name__ == "__main__":
    main()
