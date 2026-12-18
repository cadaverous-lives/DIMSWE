"""Smoke test of the field-inversion training driver (workflows/fieldinv_train.py) on the 6×6 case."""

import json

import numpy as np
import pytest

pytest.importorskip("dimswe.inversion.backends.firedrake")
from workflows import fieldinv_train  # noqa: E402

COMMON = ["--cfg", "tests/mtswe-h1-moist.cfg", "--nsteps", "8", "--maxit", "3", "--every", "1",
          "--hidden", "8", "--obs-every", "2"]


@pytest.mark.integration
@pytest.mark.parametrize("method,extra", [("rollout", ["--k", "2"]), ("em0", ["--sweeps", "2"])])
def test_driver_runs_and_writes_results(tmp_path, method, extra):
    out = tmp_path / method
    fieldinv_train.main(COMMON + ["--method", method, "--setup", "B", "--out", str(out)] + extra)
    res = json.loads((out / "result.json").read_text())
    assert np.isfinite(res["work"]["fse"]) and res["work"]["fse"] > 0
    assert len(res["forecast"]["learned"]) == 4
    assert all(np.isfinite(v) for e in res["forecast"]["learned"] for v in e.values())
    if method == "em0":
        d = res["info"]["defects"]
        assert len(d) == 2 and d[1] < d[0]          # the projection sweeps pull onto the dynamics
    assert (out / "theta.npz").exists()
