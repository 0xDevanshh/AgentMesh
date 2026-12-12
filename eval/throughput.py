"""A labeled ESTIMATE of co-located throughput, derived from the measured `make bench` numbers.

The benchmark runs from a laptop in India against Neon in Singapore (~130 ms per round trip), so
it measures round trips more than the platform. In a deployment with the app and the database in
the same region (~1 ms round trip), per-post time is roughly: statements x (RTT + server-side
execution) + in-process routing time. Server-side execution is not measured separately; it is an
assumed range, stated in the output.
"""

from __future__ import annotations

from typing import Any

CHAIN_STATEMENTS = 18  # route + deliver chain, pinned by the round-trip budget tests
WAN_RTT_MS = 130.0  # laptop (India) -> Neon (Singapore), measured with SELECT 1
LOCAL_RTT_MS = 1.0  # same-region app and database
SERVER_MS = (1.0, 5.0)  # assumed per-statement execution time (HNSW search, bulk inserts)


def colocated_lines(bench: dict[str, Any]) -> list[str]:
    one = next((r for r in bench["runs"] if r["workers"] == 1), None)
    if one is None:
        return []
    measured_ms = 1000.0 / one["posts_per_s"]
    in_process = float(one["route_in_process_ms_p50"])
    lo, hi = (in_process + CHAIN_STATEMENTS * (LOCAL_RTT_MS + s) for s in SERVER_MS)
    return [
        "",
        "**Co-located estimate (not measured).** The numbers above are from a laptop in India "
        f"to Neon in Singapore (~{WAN_RTT_MS:.0f} ms per round trip). Measured with one worker: "
        f"{measured_ms / 1000:.2f} s per post, of which {in_process:.0f} ms is in-process "
        f"routing; nearly all the rest is the {CHAIN_STATEMENTS} statements of the "
        "route + deliver chain waiting on the network. With the app and database in the same "
        f"region (~{LOCAL_RTT_MS:.0f} ms round trip) and an assumed {SERVER_MS[0]:.0f}-"
        f"{SERVER_MS[1]:.0f} ms of server-side execution per statement, one post would take "
        f"about {lo:.0f}-{hi:.0f} ms, i.e. roughly {1000 / hi:.0f}-{1000 / lo:.0f} posts/s per "
        "worker process. Scaling across worker processes (not the benchmark's threads, which "
        "share one GIL for the in-process scoring) should be close to linear until the "
        "database saturates. This is an estimate from the measured statement count and "
        "in-process time; it has not been run in a co-located deployment.",
    ]
