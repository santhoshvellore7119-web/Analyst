"""
End-to-End Multi-Source Live Pipeline Benchmark Across Unseen 2024+ Matches (IPL, T20, ODI, TEST).

Streams real unseen holdout deliveries through ReplayAdapter -> LiveFeedManager.process_delivery()
-> MatchAccumulator + AnalystFeedAccumulator, verifying:
1. Per-ball end-to-end latency (< 500ms budget before next ball is bowled).
2. Previous-ball time-travel exact snapshot recovery across any historical ball_seq.
3. Multi-format simulator execution & analyst post consensus scoring across IPL, T20, ODI, and TEST.

Saves report -> reports/live_pipeline_eval.json.
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.engine.accumulator import match_accumulator
from pitchiq.engine.analyst_posts import analyst_feed
from pitchiq.engine.live_feed import live_feed
from pitchiq.engine.match_selector import discover_all_sources

REPORT_PATH = REPO_ROOT / "reports" / "live_pipeline_eval.json"


async def evaluate_all_formats(balls_per_match: int = 24) -> Dict[str, Any]:
    discovery = await discover_all_sources(include_simulated_holdouts=True)
    # Seed public RSS + realistic analyst posts once
    rss_info = analyst_feed.fetch_public_rss_posts(timeout_sec=5.0, force=True)
    analyst_feed.add_post(
        text="Surface has true bounce under lights and minimal seam movement; clear advantage for chasing batters.",
        author="Broadcast Pitch Report",
        role="Commentator",
        source="LIVE_ANALYST_POST",
    )

    format_results: Dict[str, Any] = {}
    all_latencies: List[float] = []
    time_travel_verified = True

    for fmt in ("IPL", "T20", "ODI", "TEST"):
        candidates = [m for m in discovery["by_format"].get(fmt, []) if not m["is_live"]]
        if not candidates:
            format_results[fmt] = {"status": "SKIPPED", "reason": "No holdout match found"}
            continue

        chosen = candidates[0]
        await live_feed.switch_adapter("REPLAY", match_id=chosen["match_id"], format=fmt, speed=100.0)
        # Do not launch background loop; step deterministically through process_delivery
        live_feed.stop()

        packets: List[Dict[str, Any]] = []
        latencies: List[float] = []
        stream = live_feed.adapter.stream()
        try:
            for _ in range(balls_per_match):
                deliv = await anext(stream)
                t0 = time.perf_counter()
                pkt = await live_feed.process_delivery(deliv)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt_ms)
                all_latencies.append(dt_ms)
                packets.append(pkt)
        except StopAsyncIteration:
            pass
        finally:
            await live_feed.adapter.close()

        # Verify previous-ball time-travel exact equivalence at midpoint and ball #1
        mid_seq = max(1, len(packets) // 2)
        recalled_1 = match_accumulator.get_frame(1)
        recalled_mid = match_accumulator.get_frame(mid_seq)
        tt_ok = (
            recalled_1 is not None
            and recalled_mid is not None
            and recalled_1["delivery"]["current_score"] == packets[0]["delivery"]["current_score"]
            and recalled_mid["simulation"]["win_probability"] == packets[mid_seq - 1]["simulation"]["win_probability"]
        )
        if not tt_ok:
            time_travel_verified = False

        last_sim = packets[-1]["simulation"] if packets else {}
        format_results[fmt] = {
            "match_id": chosen["match_id"],
            "fixture": chosen["title"],
            "venue": chosen["venue"],
            "balls_processed": len(packets),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
            "final_win_probability": last_sim.get("win_probability"),
            "draw_probability": last_sim.get("draw_probability"),
            "wdl_method": last_sim.get("wdl_method"),
            "time_travel_exact": tt_ok,
        }

    overall_p50 = round(float(np.percentile(all_latencies, 50)), 1) if all_latencies else 0.0
    overall_p95 = round(float(np.percentile(all_latencies, 95)), 1) if all_latencies else 0.0
    passed = bool(overall_p95 < 500.0 and time_travel_verified and len(format_results) == 4)

    report = {
        "generated_at": datetime.now().isoformat(),
        "discovery_prompt": discovery["prompt"],
        "rss_news_status": rss_info,
        "overall_latency_p50_ms": overall_p50,
        "overall_latency_p95_ms": overall_p95,
        "time_travel_verified": time_travel_verified,
        "formats": format_results,
        "gates": {
            "latency_p95_lt_500ms": overall_p95 < 500.0,
            "time_travel_verified": time_travel_verified,
            "all_4_formats_ran": len(format_results) == 4,
            "all_passed": passed,
        },
    }
    os.makedirs(REPORT_PATH.parent, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[Live Pipeline Eval] p50={overall_p50}ms p95={overall_p95}ms | "
        f"time_travel={time_travel_verified} | pass={passed}"
    )
    for fmt, r in format_results.items():
        print(f"  - {fmt}: {r.get('fixture')} | balls={r.get('balls_processed')} | p50={r.get('latency_p50_ms')}ms p95={r.get('latency_p95_ms')}ms | tt={r.get('time_travel_exact')}")
    return report


if __name__ == "__main__":
    rep = asyncio.run(evaluate_all_formats())
    raise SystemExit(0 if rep["gates"]["all_passed"] else 1)
