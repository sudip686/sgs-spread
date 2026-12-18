"""Launch the held-out SARIG confirmatory run (protocol section 3) with confirm_run.main."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confirm_run import main  # noqa: E402


def run() -> int:
    tables = Path(sys.argv[1])
    items = [f"{p.stem}={p}" for p in sorted(tables.glob("sarig_*.csv"))]
    return main(["--csv", *items, "--out-dir", str(HERE.parent / "results_confirm" / "sarig"),
                 "--base-seed", "20261300000", "--pairs", "10", "--workers", "3"])


if __name__ == "__main__":
    raise SystemExit(run())
