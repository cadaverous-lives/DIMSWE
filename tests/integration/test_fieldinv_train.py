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
    for e in res["forecast"]["learned"]:
        assert np.isfinite(e["global"]) and np.isfinite(e["normalised"])
        # per-field errors, None for a field that is zero in the truth (rain before onset)
        assert all(e[f] is None if f in e["zero_truth"] else np.isfinite(e[f])
                   for f in ("v", "h", "S", "Qv", "Qc", "Qr"))
    if method == "em0":
        d = res["info"]["defects"]
        assert len(d) == 2 and d[1] < d[0]          # the projection sweeps pull onto the dynamics
    assert (out / "theta.npz").exists()


@pytest.mark.integration
def test_estep_reference_and_capped_inner_solves(tmp_path):
    """--method estep: the reference is saved and reused, and capped block solves stay near it."""
    full = ["--cfg", "tests/mtswe-h1-moist.cfg", "--nsteps", "2", "--spinup", "2", "--obs-fields", "all",
            "--obs-stride", "1", "--obs-every", "1", "--method", "estep"]
    ref = tmp_path / "ref"
    fieldinv_train.main(full + ["--out", str(ref), "--sweeps", "0", "--reference", "1",
                                "--reference-maxiter", "200"])
    assert (ref / "reference.npz").exists()
    cap = tmp_path / "cap"
    res = fieldinv_train.main(full + ["--out", str(cap), "--sweeps", "3", "--cg-maxiter", "5",
                                      "--reference-file", str(ref / "reference.npz")])
    sw = res["info"]["sweeps"]
    assert len(sw) == 3 and sw[-1]["cg"] <= 3 * 2 * 5          # 2 blocks per sweep, 5 iterations each
    assert sw[-1]["defect_rel"] < sw[0]["defect_rel"]
    assert sw[-1]["ref_dist_v"] < 0.2                            # near the exact projection
    assert sw[-1]["state_relerr"] < res["info"]["background"]["state_relerr"]   # the noise is filtered
    after, before = sw[-1]["state_relerr_fields"], res["info"]["background"]["state_relerr_fields"]
    assert after["normalised"] < before["normalised"]
    assert all(after[f] < before[f] for f in ("v", "h", "S", "Qv"))            # in every field


def test_summary_tables(tmp_path):
    """workflows/fieldinv_summary.py reads the study layout (pure Python)."""
    from workflows import fieldinv_summary
    row = {"sweep": 1, "seconds": 1.0, "cg": 10, "defect_rel": 1e-9, "state_relerr": 1e-4,
           "ref_dist_v": 0.02, "ref_dist_c": 0.04, "field_relerr": {"S": 2.0}}
    (tmp_path / "cgcap" / "cap5").mkdir(parents=True)
    (tmp_path / "cgcap" / "cap5" / "result.json").write_text(json.dumps({"info": {"sweeps": [row]}}))
    text = fieldinv_summary.main([str(tmp_path)])
    assert "| 5 | 1 | 1 | 10 |" in text and (tmp_path / "summary.md").exists()


@pytest.mark.integration
def test_em0_reuses_a_saved_estep(tmp_path):
    """--method em0 --fields-from fits to the fields of an earlier --method estep run."""
    common = ["--cfg", "tests/mtswe-h1-moist.cfg", "--nsteps", "4", "--maxit", "2", "--hidden", "8"]
    es = tmp_path / "estep"
    fieldinv_train.main(common + ["--method", "estep", "--sweeps", "1", "--cg-maxiter", "5", "--out", str(es)])
    assert (es / "fields.npz").exists()
    res = fieldinv_train.main(common + ["--method", "em0", "--setup", "A", "--fields-from", str(es),
                                        "--out", str(tmp_path / "em0")])
    assert res["info"]["fields_from"] == str(es) and len(res["info"]["sweeps"]) == 1
