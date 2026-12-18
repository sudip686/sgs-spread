"""Batch 2 held-out run (protocol sections 11 and 15): raw confirm_run (seeds 20261700000+) and the RB/SM design (seeds 20262100000+)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_rb  # noqa: E402
import confirm_run  # noqa: E402


def run() -> int:
    tables = Path(sys.argv[1])
    items = [f"{p.stem}={p}" for p in sorted(tables.glob("sarig_*.csv"))]
    confirm_run.main(["--csv", *items, "--out-dir", str(HERE.parent / "results_confirm" / "sarig_b2"), "--base-seed", "20261700000",
                      "--pairs", "10", "--workers", "3"])
    confirm_rb.main(["--csv", *items, "--out-dir", str(HERE.parent / "results_confirm" / "rb_b2"), "--base-seed", "20262100000",
                     "--pairs", "3", "--workers", "3"])
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
