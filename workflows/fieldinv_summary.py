"""Tables of a field-inversion study (``workflows/fieldinv_study.sh``) from its ``result.json`` files.

    python -m workflows.fieldinv_summary runs/fieldinv

Pure Python (no Firedrake): prints the reference, the inner-CG-cap sweep and the training runs,
and writes the same tables to ``<root>/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import pathlib


STATE_NOTE = ("State errors are relative, in the mass norm over all time points: global (all fields at once, "
              "dominated by the entropy density S), normalised (the RMS of the per-field relative errors over "
              "the fields with a nonzero truth) and per field (0: the field is zero in the truth).")


def _load(path: pathlib.Path):
    """The parsed ``result.json`` of a run directory, or ``None``."""
    f = path / "result.json"
    return json.loads(f.read_text()) if f.is_file() else None


def _fmt(x, spec=".2e"):
    """A number in ``spec``, or ``-`` when missing."""
    return "-" if x is None else format(x, spec)


def _fields(errs, keys=("v", "h", "S", "Qv", "Qc", "Qr")):
    """Per-field relative errors as ``f 1.2e-03 / ...`` (``0`` marks a field that is zero in the truth)."""
    if not errs:
        return "-"
    return " / ".join(f"{k} {'0' if errs.get(k) is None else _fmt(errs[k])}" for k in keys if k in errs)


def _table(head, rows):
    """A Markdown table."""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def reference_table(root: pathlib.Path) -> str:
    """The whole-window reference: its cost and its errors against the truth."""
    r = _load(root / "reference")
    if r is None:
        return ""
    ref = r["info"]["reference"]
    fields = ref.get("field_relerr", {})
    head = ["GN steps", "CG", "seconds", "defect per step", "state rel. err.", "background rel. err."]
    head += [f"field {f} rel. err." for f in fields]
    row = [len(ref["defects"]), ref["cg"], _fmt(ref["seconds"], ".0f"), " / ".join(_fmt(d) for d in ref["defects"]),
           _fmt(ref["state_relerr"]), _fmt(r["info"]["background"]["state_relerr"])]
    row += [_fmt(v) for v in fields.values()]
    return "## Reference (whole-window projection)\n\n" + _table(head, [row])


def cgcap_table(root: pathlib.Path) -> str:
    """Per inner CG cap: cost and the final sweep's distance to the reference and errors."""
    rows = []
    for d in sorted((root / "cgcap").glob("cap*"), key=lambda p: int(p.name[3:])):
        r = _load(d)
        if r is None:
            rows.append([d.name[3:], "missing"] + ["-"] * 10)
            continue
        sw = r["info"]["sweeps"]
        last = sw[-1]
        # first sweep whose relative defect is below 1e-8 (the dynamics satisfied)
        conv = next((s["sweep"] for s in sw if s["defect_rel"] < 1e-8), None)
        fe = last["field_relerr"]
        sf = last.get("state_relerr_fields", {})
        rows.append([d.name[3:], len(sw), conv or "-", last["cg"], _fmt(last["seconds"], ".0f"),
                     _fmt(last.get("ref_dist_v")), _fmt(last.get("ref_dist_c")), _fmt(last["state_relerr"]),
                     _fmt(sf.get("normalised")), _fields(sf),
                     " / ".join(f"{k} {_fmt(v, '.2f')}" for k, v in fe.items())])
    if not rows:
        return ""
    head = ["CG cap", "sweeps", "sweeps to defect < 1e-8", "CG total", "seconds", "dist. to ref. (v)",
            "dist. to ref. (c)", "state rel. err. (global)", "state rel. err. (normalised)", "state rel. err. per field",
            "field rel. err."]
    return ("## Inner CG cap\n\nDistances are relative to the reference's move from the background (v) and to "
            "its field (c). " + STATE_NOTE + "\n\n" + _table(head, rows))


def estep_table(root: pathlib.Path) -> str:
    """The training window's E-steps (one per seed): cost and errors after the last sweep."""
    rows = []
    for d in sorted((root / "estep").glob("seed*")):
        r = _load(d)
        if r is None:
            rows.append([d.name, "missing"] + ["-"] * 7)
            continue
        last = r["info"]["sweeps"][-1]
        bg = r["info"]["background"]
        rows.append([d.name, last["sweep"], last["cg"], _fmt(last["seconds"], ".0f"), _fmt(last["defect_rel"]),
                     f"{_fmt(last['state_relerr'])} ({_fmt(bg['state_relerr'])})",
                     f"{_fmt(last.get('state_relerr_fields', {}).get('normalised'))} "
                     f"({_fmt(bg.get('state_relerr_fields', {}).get('normalised'))})",
                     _fields(last.get("state_relerr_fields")),
                     " / ".join(f"{k} {_fmt(v, '.2f')}" for k, v in last["field_relerr"].items())])
    if not rows:
        return ""
    head = ["E-step", "sweeps", "CG total", "seconds", "defect (rel.)", "state rel. err. global (data)",
            "state rel. err. normalised (data)", "state rel. err. per field", "field rel. err."]
    return "## E-steps of the training window\n\n" + STATE_NOTE + "\n\n" + _table(head, rows)


def train_table(root: pathlib.Path) -> str:
    """Per training run: cost and the held-out forecast errors at the window's end."""
    rows = []
    for d in sorted((root / "train").glob("*")):
        r = _load(d)
        if r is None:
            rows.append([d.name, "missing"] + ["-"] * 10)
            continue
        fl, fn = r["forecast"]["learned"][-1], r["forecast"]["no_moist_physics"][-1]
        info = r["info"]
        rows.append([d.name, info.get("iterations", "-"), _fmt(r["work"]["train_seconds"], ".0f"),
                     _fmt(r["work"]["fse"], ".0f"),
                     f"{_fmt(fl.get('normalised'))} ({_fmt(fn.get('normalised'))})",
                     f"{_fmt(fl.get('global'))} ({_fmt(fn.get('global'))})"]
                    + [("0" if f in fl.get("zero_truth", ()) else f"{_fmt(fl.get(f))} ({_fmt(fn.get(f))})")
                       for f in ("v", "h", "S", "Qv", "Qc", "Qr")])
    if not rows:
        return ""
    head = ["run", "L-BFGS its", "seconds", "FSE", "normalised", "global", "v", "h", "S", "Qv", "Qc", "Qr"]
    return ("## Training\n\nHeld-out forecast relative error at the window's end, learned closure "
            "(no moist physics in brackets): field-normalised RMS, global, and per field (Euclidean norm of the "
            "dof values; 0: the field is zero in the truth).\n\n" + _table(head, rows))


def main(argv=None):
    """Print the study's tables and write them to ``<root>/summary.md``."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("root", type=pathlib.Path)
    args = p.parse_args(argv)
    text = "\n\n".join(t for t in (reference_table(args.root), cgcap_table(args.root), estep_table(args.root),
                                       train_table(args.root)) if t)
    print(text)
    (args.root / "summary.md").write_text(text + "\n")
    return text


if __name__ == "__main__":
    main()
