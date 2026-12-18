"""Protocol section 13: second algorithm (KCS) on four datasets, seeds 20261900000+."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confirm_run import main  # noqa: E402
from launch_sensitivity import DATASETS, TZCASE  # noqa: E402

KEEP = ("tzcase", "bc_36761_Cu", "bc_38235_Cu", "sarig_Teck_EL3688_Co")


def run() -> int:
    bc_dir, sarig_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out = HERE.parent / "results_confirm" / "kcs"
    for i, (name, kind) in enumerate([d for d in DATASETS if d[0] in KEEP]):
        if (out / f"{name}.json").exists():
            continue
        if kind is None and TZCASE is None:
            continue
        src = ["--tzcase", str(TZCASE)] if kind is None else ["--csv", f"{name}={(bc_dir if kind == 'bc' else sarig_dir) / (name + '.csv')}"]
        main([*src, "--out-dir", str(out), "--base-seed", str(20261900000 + 1000 * i), "--pairs", "2", "--max-n", "200", "--boot", "200",
              "--workers", "3", "--algo", "kcs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
