"""Launch the protocol's re-estimation run (TZcase + 13 BC variables, fresh seeds) with confirm_run.main."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confirm_run import main  # noqa: E402

def run() -> int:
    BC_DIR = Path(sys.argv[1])
    tzcase = os.environ.get("TZCASE_ASSAY_CSV")  # private dataset, not distributed; leave unset to skip it
    items = [f"{p.stem}={p}" for p in sorted(BC_DIR.glob("bc_*.csv"))]
    return main([*(["--tzcase", tzcase] if tzcase else []), "--csv", *items, "--out-dir", str(HERE.parent / "results_confirm" / "reest2"),
                  "--base-seed", "20261216000", "--pairs", "10", "--workers", "3"])


if __name__ == "__main__":
    raise SystemExit(run())
