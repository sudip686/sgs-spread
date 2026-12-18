"""Support runs (protocol section 9, R2) on the 8 robustness datasets with fresh seeds 20261500000+."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confirm_support import main  # noqa: E402
from launch_sensitivity import DATASETS, TZCASE  # noqa: E402


def run() -> int:
    bc_dir, sarig_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out = str(HERE.parent / "results_confirm" / "support")
    for i, (name, kind) in enumerate(DATASETS):
        if (Path(out) / f"{name}.json").exists():
            continue
        if kind is None and TZCASE is None:
            continue
        src = ["--tzcase", str(TZCASE)] if kind is None else ["--csv", f"{name}={(bc_dir if kind == 'bc' else sarig_dir) / (name + '.csv')}"]
        main([*src, "--out-dir", out, "--base-seed", str(20261500000 + 1000 * i), "--pairs", "3", "--k", "5", "--workers", "3"])
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
