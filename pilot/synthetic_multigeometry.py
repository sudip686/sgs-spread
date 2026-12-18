"""EXPLORATORY: the synthetic known-spread checks repeated on many real sampling layouts, so that fields are independent across layouts.

The earlier synthetic runs (synthetic_truth.py, synthetic_baseline.py, synthetic_nongaussian.py) used two sampling layouts (geometries), so their
fields were not independent. Here every distinct project in the three table folders is a geometry (the first element alphabetically stands for
each project; only the coordinates are used). Per geometry:
  * exponential truth (as synthetic_truth.py, fitted model): 3 sigmas x 2 settings = 6 fields, each with the data-only kriging spread baseline
    (as synthetic_baseline.py) computed on the same field;
  * non-Gaussian truth (as synthetic_nongaussian.py): 3 ranges of the zone field = 3 fields, with composites of 3, 5 and 10 samples.
The functions are imported from the earlier scripts and are not modified, so the simulated quantities are defined exactly as before.
Each field is one task; tasks are spread over worker processes and written one file each (resumable). Seeds: exponential 20263000000 + 1000 k,
non-Gaussian 20263500000 + 1000 k, with k the task index within its kind. Nothing here is pre-registered.
Usage: python synthetic_multigeometry.py <bc_dir> <sarig_dir> <sarig_b2_dir> <out_dir> [workers] [--kind exp|ng|both] [--max-geometries N] [--reps R] [--time-test]
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

EXP_SEED0 = 20263000000
NG_SEED0 = 20263500000
SIGMAS = (0.5, 1.0, 1.5)
SETTINGS = ((150.0, 0.3), (60.0, 0.4))
NG_RANGES = (60.0, 100.0, 200.0)


def projects(dirs: list[Path]) -> list[tuple[str, Path]]:
    """One table per project (the alphabetically first element), in a fixed order."""
    out = []
    for d in dirs:
        groups: dict[str, Path] = {}
        for f in sorted(Path(d).glob("*.csv")):
            groups.setdefault(f.stem.rsplit("_", 1)[0], f)
        out += [(f.stem, f) for _, f in sorted(groups.items())]
    return out


def task_list(geoms: list[tuple[str, Path]], kind: str, reps: int = 1) -> list[dict]:
    """Replicate r of every field has index k = r * (fields per replicate) + position, so replicate 0 is the same whatever `reps` is."""
    tasks = []
    if kind in ("exp", "both"):
        k = 0
        for rep in range(reps):
            for name, path in geoms:
                for sigma in SIGMAS:
                    for rng_m, nugget in SETTINGS:
                        tasks.append({"kind": "exp", "k": k, "rep": rep, "geometry": name, "path": str(path), "sigma": sigma, "range": rng_m,
                                      "nugget": nugget, "seed": EXP_SEED0 + 1000 * k})
                        k += 1
    if kind in ("ng", "both"):
        k = 0
        for rep in range(reps):
            for name, path in geoms:
                for r1 in NG_RANGES:
                    tasks.append({"kind": "ng", "k": k, "rep": rep, "geometry": name, "path": str(path), "range_z1": r1, "seed": NG_SEED0 + 1000 * k})
                    k += 1
    return tasks


def run_task(task: dict, out_dir: str) -> dict:
    out = Path(out_dir) / f"{task['kind']}_{task['k']:04d}.json"
    if out.exists():
        return {"task": task["kind"] + str(task["k"]), "skipped": True}
    t0 = time.time()
    try:
        from run_second_dataset import load
        df = load(task["path"], 20)[["hole_id", "x", "y", "z", "tgc_pct"]]
        if task["kind"] == "exp":
            import synthetic_baseline as sb
            import synthetic_truth as st
            res = st.run_one(df, task["range"], task["nugget"], task["sigma"], task["seed"])
            res["baseline"] = sb.one_field(df, task["range"], task["nugget"], task["sigma"], task["seed"])
        else:
            import synthetic_nongaussian as sn
            res = sn.run_one(df, task["seed"], task["range_z1"])
        payload = {"task": {k: v for k, v in task.items() if k != "path"}, "result": res, "seconds": round(time.time() - t0, 1)}
    except Exception as exc:  # recorded, not hidden: failed fields are listed in the analysis
        payload = {"task": {k: v for k, v in task.items() if k != "path"}, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:],
                   "seconds": round(time.time() - t0, 1)}
    out.write_text(json.dumps(payload))
    return {"task": task["kind"] + str(task["k"]), "seconds": payload["seconds"], "error": payload.get("error")}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = sys.argv[1:]
    bc_dir, sarig_dir, b2_dir, out_dir = (Path(a) for a in args[:4])
    workers = int(args[4]) if len(args) > 4 else 8
    kind = flags[flags.index("--kind") + 1] if "--kind" in flags else "both"
    max_g = int(flags[flags.index("--max-geometries") + 1]) if "--max-geometries" in flags else None
    geoms = projects([bc_dir, sarig_dir, b2_dir])
    if max_g:
        geoms = geoms[:max_g]
    reps = int(flags[flags.index("--reps") + 1]) if "--reps" in flags else 1
    tasks = task_list(geoms, kind, reps)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(geoms)} geometries, {len(tasks)} tasks, {workers} workers", flush=True)
    if "--time-test" in flags:
        first = {t["kind"]: t for t in reversed(tasks)}
        tasks = list(first.values())
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_task, t, str(out_dir)) for t in tasks]
        for f in as_completed(futs):
            done += 1
            print(done, "/", len(tasks), f.result(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
