import os
import sys

# Tests run on the shared login node, where GPUs are visible but must never be used outside SLURM.
# Hide them before anything imports torch; tests are CPU-only by design.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("OMP_NUM_THREADS", "2")


def pytest_configure(config):
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible inside the test session; tests must never use a GPU")
