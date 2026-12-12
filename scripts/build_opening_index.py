"""Offline build, independent recount and local read latency for aligned CT openings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from app.services.opening_index import build_index, query_index
from scripts.capture_opening_checks import sha256
from scripts.check_opening_counts import check, load_alignment


def main(folder, output):
    rows, digest = load_alignment(folder)
    output.mkdir(parents=True, exist_ok=False)
    target = output / "openings.sqlite"
    build_index(rows, target)
    cases = [([r for r in rows if r["map_uid"] == uid], team)
             for uid, team in sorted({(r["map_uid"], r["team"]) for r in rows if r["team"]})]

    def query(current, team):
        result = query_index(current, team, target)
        if result.pop("library_status") != "available" or not result.pop("slice_sha256"):
            raise ValueError("Index unavailable")
        return result

    # Include interpreter startup, import, file open, first query, and process exit.
    # Leave the OS filesystem cache alone. Feed the same current input via stdin.
    cold = []
    for current, team in cases:
        body = json.dumps([current, team]).encode()
        start = time.perf_counter()
        subprocess.run([sys.executable, "-c",
                        "import json, sys; from app.services.opening_index import query_index; "
                        "rows, team = json.load(sys.stdin.buffer); "
                        "sys.exit(query_index(rows, team, sys.argv[1])['library_status'] != 'available')",
                        str(target)], input=body, check=True)
        cold.append((time.perf_counter() - start) * 1000)
    cold.sort()
    process = psutil.Process()
    before = peak = process.memory_info().rss
    start = time.perf_counter()
    query(*cases[0])
    first = (time.perf_counter() - start) * 1000
    times = []
    for _ in range(10):
        for case in cases:
            start = time.perf_counter()
            query(*case)
            times.append((time.perf_counter() - start) * 1000)
            peak = max(peak, process.memory_info().rss)
    times.sort()
    metrics = dict(first_ms=first, cold_processes=len(cold), cold_p50_ms=cold[(len(cold)-1)//2],
                   cold_p95_ms=cold[(len(cold)*95-1)//100], warm_queries=len(times), p50_ms=times[(len(times)-1)//2],
                   p95_ms=times[(len(times)*95-1)//100], rss_before=before, rss_max_sampled=peak,
                   rounds=len(rows), index_bytes=target.stat().st_size, index_sha256=sha256(target),
                   rounds_sha256=digest)
    check(folder, output / "counts.json", query)
    print(json.dumps(metrics))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
