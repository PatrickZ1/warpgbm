"""The 'build' kernel source: setuptools compile without ninja, cached by source hash."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

REPO = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cpp_extension.CUDA_HOME is None,
    reason="needs a CUDA GPU and nvcc",
)

SNIPPET = r"""
import json
import numpy as np
import warpgbm.cuda
from warpgbm import WarpGBM

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 10)).astype(np.float32)
y = (X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=2000)).astype(np.float32)
model = WarpGBM(n_estimators=5, max_depth=3, num_bins=16, learning_rate=0.5)
model.fit(X, y)
pred = model.predict(X)
assert pred.shape == (2000,) and np.isfinite(pred).all()
assert np.corrcoef(pred, y)[0, 1] > 0.5
info = warpgbm.cuda.kernel_info()
print(json.dumps({"source": info["source"], "path": info["path"]}))
"""


def _run(build_dir):
    env = dict(os.environ)
    env.update(
        WARPGBM_KERNEL_SOURCE="build",
        WARPGBM_BUILD_DIR=str(build_dir),
        PYTHONPATH=str(REPO) + os.pathsep + env.get("PYTHONPATH", ""),
    )
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-c", SNIPPET], env=env, cwd=str(REPO), capture_output=True, text=True
    )
    elapsed = time.perf_counter() - start
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1]), elapsed


def test_build_source_compiles_and_reuses_cache(tmp_path):
    info, first = _run(tmp_path)
    assert info["source"] == "build"
    so = Path(info["path"])
    assert so.is_file() and so.parent == tmp_path / so.parent.parent.name / "setuptools"
    stamp = so.parent / "build_stamp.sha1"
    assert stamp.is_file()
    mtime = so.stat().st_mtime_ns

    info2, second = _run(tmp_path)
    assert info2 == info
    assert so.stat().st_mtime_ns == mtime, "cached .so was rebuilt"
    assert second < 60 and second < 0.5 * first, (first, second)
