"""Stream the SARIG long-format chemistry CSV once and keep only rows for chosen samples and analytes.

The 23 GB file is not sorted by sample number, so it is read sequentially over HTTP (resumable with Range) and
filtered on the fly; nothing but the filtered rows is written to disk. Source: South Australian Resources
Information Gateway data package, Geological Survey of South Australia, CC BY (see the Disclaimer and CCBY.txt
file in the package). Run with a pickle of the wanted sample numbers made by sarig_select.
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import pickle
import time
import urllib.request
from pathlib import Path

URL = "https://dem-sdp.s3-ap-southeast-2.amazonaws.com/sarig_rs_chem_exp.csv"
CHUNK = 8 * 1024 * 1024
KEEP_ANALYTES = {"Cu", "Pb", "Zn", "Au", "Ag", "U", "Ni", "Co", "As", "Fe", "Mo", "Sn"}
KEEP_COLS = ("SAMPLE_NO", "DRILLHOLE_NUMBER", "DH_DEPTH_FROM", "DH_DEPTH_TO", "SAMPLE_ANALYSIS_NO",
             "CHEM_CODE", "VALUE", "UNIT", "CHEM_METHOD_CODE")
log = logging.getLogger("sarig_fetch")


def open_range(start: int):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-"})
    return urllib.request.urlopen(req, timeout=120)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True, help="pickle: set of wanted SAMPLE_NO")
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", required=True, help="text file holding the byte offset reached")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    wanted = pickle.loads(Path(a.samples).read_bytes())
    state, out = Path(a.state), Path(a.out)
    offset = int(state.read_text()) if state.exists() else 0
    first = offset == 0
    header = None
    log.info("%d wanted samples; starting at byte %d", len(wanted), offset)
    t0, kept, tail = time.time(), 0, b""
    with out.open("a", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        if first:
            w.writerow(KEEP_COLS)
        while True:
            try:
                resp = open_range(offset)
                while True:
                    blob = resp.read(CHUNK)
                    if not blob:
                        state.write_text(str(offset))
                        log.info("finished: %d rows kept in %.0f s", kept, time.time() - t0)
                        return 0
                    data = tail + blob
                    cut = data.rfind(b"\n")
                    body, tail = data[: cut + 1], data[cut + 1:]
                    rows = body.split(b"\n")
                    for line in rows:
                        if not line:
                            continue
                        head = line.split(b",", 1)[0]
                        if not head[:1].isdigit():
                            if head.startswith(b'"SAMPLE_NO'):
                                header = next(csv.reader([line.decode("cp1252")]))
                            continue
                        if int(head) not in wanted:
                            continue
                        rec = next(csv.reader([line.decode("cp1252", "replace")]))
                        d = dict(zip(header, rec))
                        if d["CHEM_CODE"] in KEEP_ANALYTES:
                            w.writerow([d[c] for c in KEEP_COLS])
                            kept += 1
                    offset += len(blob)
                    state.write_text(str(offset - len(tail)))
                    if (offset // CHUNK) % 25 == 0:
                        rate = offset / max(time.time() - t0, 1) / 1e6
                        log.info("read %.2f GB, kept %d rows, %.1f MB/s", offset / 1e9, kept, rate)
                        fo.flush()
            except Exception as exc:  # network hiccup: resume from the last complete line
                log.warning("connection problem (%s); resuming in 10 s", exc)
                offset = int(state.read_text()) if state.exists() else offset
                tail = b""
                time.sleep(10)


if __name__ == "__main__":
    raise SystemExit(main())
