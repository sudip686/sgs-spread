"""Covariance-misspecification runs of protocol section 9 (R1): 8 datasets x 5 variants, 3 pairs, up to 400 realisations."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confirm_run import main  # noqa: E402

VARIANTS = [("fitted", 1.0, 0.0), ("range_x0.5", 0.5, 0.0), ("range_x2", 2.0, 0.0), ("nugget_p0.2", 1.0, 0.2), ("nugget_m0.2", 1.0, -0.2)]
DATASETS = [("tzcase", None), ("bc_36761_Cu", "bc"), ("bc_37584_Mo", "bc"), ("bc_38235_Cu", "bc"), ("sarig_Oxiana_EL3056_Au", "sarig"),
            ("sarig_OZ_EL4903_Au", "sarig"), ("sarig_Pasminco_EL2152_Au", "sarig"), ("sarig_Teck_EL3688_Co", "sarig")]
TZCASE = Path(os.environ["TZCASE_ASSAY_CSV"]) if os.environ.get("TZCASE_ASSAY_CSV") else None  # private dataset, not distributed; leave unset to skip it


def run() -> int:
    bc_dir, sarig_dir = Path(sys.argv[1]), Path(sys.argv[2])
    for v, (vname, rm, na) in enumerate(VARIANTS):
        for i, (name, kind) in enumerate(DATASETS):
            if kind is None and TZCASE is None:
                continue
            out = HERE.parent / "results_confirm" / "sensitivity" / vname
            if (out / f"{name}.json").exists():
                continue
            src = ["--tzcase", str(TZCASE)] if kind is None else ["--csv", f"{name}={(bc_dir if kind == 'bc' else sarig_dir) / (name + '.csv')}"]
            main([*src, "--out-dir", str(out), "--base-seed", str(20261400000 + 100000 * v + 1000 * i), "--pairs", "3", "--max-n", "400",
                  "--boot", "200", "--workers", "3", "--range-mult", str(rm), "--nugget-add", str(na)])
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
