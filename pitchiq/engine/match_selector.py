"""
All-Format Match Discovery & User Selection Coordinator.

Searches every configured live provider adapter (CricketData, Sportmonks, Cricbuzz,
EntitySports), sanctioned public ESPNcricinfo live-score RSS, and unseen (>=2024)
Cricsheet multi-format archives (IPL, T20, ODI, TEST) to prompt the user which match
to analyze. Never masks simulated replays as live streams.
"""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from pitchiq.engine.adapters import adapter_registry

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

FORMAT_MATCH_FILES = {
    "IPL": ("matches.parquet", "deliveries.parquet", "Indian Premier League (Simulated Live Holdout)"),
    "T20": ("matches_t20.parquet", "deliveries_t20.parquet", "T20 International (Simulated Live Holdout)"),
    "ODI": ("matches_odi.parquet", "deliveries_odi.parquet", "One Day International (Simulated Live Holdout)"),
    "TEST": ("matches_test.parquet", "deliveries_test.parquet", "Test Match (Simulated Live Holdout)"),
}

_HOLDOUT_CACHE: Optional[Dict[str, List[Dict[str, Any]]]] = None


def _load_holdout_matches_by_format(per_format_limit: int = 4) -> Dict[str, List[Dict[str, Any]]]:
    global _HOLDOUT_CACHE
    if _HOLDOUT_CACHE is not None:
        return _HOLDOUT_CACHE

    catalog: Dict[str, List[Dict[str, Any]]] = {}
    for fmt, (m_file, _, comp_label) in FORMAT_MATCH_FILES.items():
        m_path = DATA_DIR / m_file
        if not m_path.exists():
            catalog[fmt] = []
            continue
        df = pd.read_parquet(m_path)
        ho = df[df["season"] >= 2024].sort_values(["date", "match_id"], ascending=[False, False]).head(per_format_limit)
        items: List[Dict[str, Any]] = []
        for _, r in ho.iterrows():
            mid = str(r["match_id"])
            items.append({
                "match_id": f"sim_{fmt.lower()}_{mid}",
                "raw_match_id": mid,
                "provider": "REPLAY",
                "format": fmt,
                "team1": str(r["team1"]),
                "team2": str(r["team2"]),
                "title": f"{r['team1']} vs {r['team2']}",
                "venue": str(r["venue"]),
                "series": f"{comp_label} ({int(r['season'])})",
                "status": f"Unseen {int(r['season'])} Holdout ({str(r['date'])[:10]})",
                "is_live": False,
                "provenance_badge": "SIMULATED",
                "telemetry_tier": "BALL_BY_BALL",
            })
        catalog[fmt] = items

    _HOLDOUT_CACHE = catalog
    return catalog


def resolve_replay_target(match_selector_id: str) -> Dict[str, str]:
    """Extracts (format, raw_match_id, parquet_file) from selector IDs like 'sim_odi_12345' or raw IDs."""
    s = str(match_selector_id).strip()
    if s.startswith("sim_"):
        parts = s.split("_", 2)
        if len(parts) == 3:
            fmt = parts[1].upper()
            raw_id = parts[2]
            deliv_file = FORMAT_MATCH_FILES.get(fmt, ("", "deliveries.parquet", ""))[1]
            return {"format": fmt, "match_id": raw_id, "deliveries_file": deliv_file}
    if s.startswith("replay_"):
        return {"format": "IPL", "match_id": s[len("replay_"):], "deliveries_file": "deliveries.parquet"}
    return {"format": "IPL", "match_id": s, "deliveries_file": "deliveries.parquet"}


async def discover_all_sources(include_simulated_holdouts: bool = True) -> Dict[str, Any]:
    """Queries all configured commercial + public RSS adapters and multi-format holdout matches."""
    import os
    allow_rss = os.getenv("ALLOW_PUBLIC_RSS_DISPLAY", "true").lower() in ("1", "true", "yes")
    live_commercial, live_rss = await asyncio.gather(
        adapter_registry.discover_all_live_matches(),
        adapter_registry.discover_public_rss_matches() if allow_rss else asyncio.sleep(0, result=[]),
        return_exceptions=True,
    )
    live_raw: List[Any] = []
    if isinstance(live_commercial, list):
        live_raw.extend(live_commercial)
    if isinstance(live_rss, list):
        live_raw.extend(live_rss)
    provider_status = adapter_registry.get_status_report()

    # Deduplicate live candidates (prefer richer non-RSS adapter if same teams appear in both)
    seen_pairs: Dict[tuple, Dict[str, Any]] = {}
    for m in live_raw:
        md = m.model_dump() if hasattr(m, "model_dump") else (m.dict() if hasattr(m, "dict") else dict(m))
        t1 = str(md.get("team1", "")).strip().lower()
        t2 = str(md.get("team2", "")).strip().lower()
        pair_key = (tuple(sorted([t1, t2])), str(md.get("format", "T20")).upper())
        badge = "RSS_SCORE_ONLY" if md.get("provider") == "PUBLIC_RSS" else "LIVE"
        enriched = {
            "match_id": str(md.get("match_id", "")),
            "raw_match_id": str(md.get("provider_match_id") or md.get("match_id", "")),
            "provider": str(md.get("provider", "UNKNOWN")),
            "format": str(md.get("format", "T20")).upper(),
            "team1": str(md.get("team1", "Team A")),
            "team2": str(md.get("team2", "Team B")),
            "title": f"{md.get('team1', 'Team A')} vs {md.get('team2', 'Team B')}",
            "venue": str(md.get("venue", "Live Feed")),
            "series": str(md.get("series_name") or md.get("competition") or "Live Match"),
            "status": str(md.get("match_status", "In Progress")),
            "is_live": True,
            "provenance_badge": badge,
            "telemetry_tier": "SCORECARD_ONLY" if md.get("provider") == "PUBLIC_RSS" else "BALL_BY_BALL",
        }
        prev = seen_pairs.get(pair_key)
        if prev is None or (prev["provenance_badge"] == "RSS_SCORE_ONLY" and enriched["provenance_badge"] == "LIVE"):
            seen_pairs[pair_key] = enriched

    live_matches = list(seen_pairs.values())
    sim_catalog = _load_holdout_matches_by_format() if include_simulated_holdouts else {}
    simulated_matches: List[Dict[str, Any]] = []
    for fmt in ("IPL", "T20", "ODI", "TEST"):
        simulated_matches.extend(sim_catalog.get(fmt, []))

    by_format: Dict[str, List[Dict[str, Any]]] = {"IPL": [], "T20": [], "ODI": [], "TEST": []}
    for item in live_matches + simulated_matches:
        f = item["format"] if item["format"] in by_format else "T20"
        by_format[f].append(item)

    ball_by_ball_live_count = sum(1 for m in live_matches if m["telemetry_tier"] == "BALL_BY_BALL")
    rss_score_only_count = sum(1 for m in live_matches if m["provenance_badge"] == "RSS_SCORE_ONLY")

    if ball_by_ball_live_count > 0:
        prompt = (
            f"Found {ball_by_ball_live_count} ball-by-ball live match feed(s) "
            f"(+ {rss_score_only_count} RSS score-only headlines and {len(simulated_matches)} unseen multi-format replay matches). "
            "Which match would you like to start analyzing?"
        )
    elif rss_score_only_count > 0:
        prompt = (
            f"0 commercial ball-by-ball API feeds configured; found {rss_score_only_count} RSS score-only headlines "
            f"(aggregate scores only, not ball-by-ball) and {len(simulated_matches)} unseen multi-format replay matches. "
            "Choose a match to inspect or replay:"
        )
    else:
        prompt = (
            f"0 commercial live API keys or RSS headlines active right now. "
            f"Choose any unseen replay match ({len(simulated_matches)} available) below:"
        )

    return {
        "prompt": prompt,
        "generated_at": datetime.now().isoformat(),
        "live_count": ball_by_ball_live_count,
        "rss_score_only_count": rss_score_only_count,
        "simulated_holdout_count": len(simulated_matches),
        "live_matches": live_matches,
        "simulated_matches": simulated_matches,
        "by_format": by_format,
        "provider_status": provider_status,
    }
