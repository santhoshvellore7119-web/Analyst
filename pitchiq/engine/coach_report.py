"""
Evidence-Backed Post-Match & Scouting Coach Report Generator.

Generates structured batting, bowling, concession-zone, phase-efficiency, turning-point,
and multi-session progression reports grounded strictly in recorded deliveries. Never
fabricates speed, tracking, or player statistics when telemetry fields are absent.
"""

from __future__ import annotations

import html
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

from pitchiq.engine.persistence import runtime_store


def _academy_brand_meta(profile: Optional[Dict[str, Any]]) -> Dict[str, str]:
    p = profile if isinstance(profile, dict) else {}
    academy = str(p.get("academy_name") or "").strip()
    coach = str(p.get("coach_name") or "").strip()
    city = str(p.get("city") or "").strip()
    contact = str(p.get("contact") or "").strip()
    parts = [x for x in (academy, f"Coach: {coach}" if coach else "", city, contact) if x]
    return {
        "academy": academy,
        "coach": coach,
        "city": city,
        "contact": contact,
        "summary_line": " · ".join(parts),
    }


def _delivery_to_dict(item: Any) -> Dict[str, Any]:
    if hasattr(item, "model_dump"):
        return item.model_dump()
    if hasattr(item, "dict"):
        return item.dict()
    if isinstance(item, dict):
        if "delivery" in item and isinstance(item["delivery"], dict):
            merged = dict(item["delivery"])
            merged["_win_probability"] = (item.get("simulation") or {}).get("win_probability")
            merged["_ball_seq"] = item.get("ball_seq", merged.get("ball_seq"))
            return merged
        return dict(item)
    return {}


def _classify_bowling_family(bowler_type: Optional[str]) -> str:
    txt = str(bowler_type or "").strip().lower()
    if not txt:
        return "Unspecified"
    # Check pace/medium tokens first so e.g. "right-arm slow-medium" stays Pace
    if any(tok in txt for tok in ("medium", "pace", "fast", "seam", "swing")):
        return "Pace"
    # Match "slow" only inside genuine spin phrases ("slow left-arm orthodox", "left-arm slow")
    spin_phrases = (
        "spin",
        "orthodox",
        "chinaman",
        "legbreak",
        "offbreak",
        "googly",
        "slow left-arm",
        "left-arm slow",
        "slow left arm",
    )
    if any(tok in txt for tok in spin_phrases):
        return "Spin"
    return "Unspecified"


def _phase_bucket(fmt: str, over_num: int, phase_val: Optional[str]) -> str:
    if phase_val:
        return str(phase_val).lower()
    fmt_u = str(fmt or "T20").upper()
    if fmt_u in ("T20", "IPL"):
        if over_num < 6:
            return "powerplay"
        if over_num < 15:
            return "middle"
        return "death"
    if fmt_u == "ODI":
        if over_num < 10:
            return "powerplay_1"
        if over_num < 40:
            return "middle"
        return "death"
    return "session"


def _compute_multi_match_player_trends(
    current_match_id: str,
    player_names: List[str],
) -> List[Dict[str, Any]]:
    """Aggregates player stats across saved grassroots matches in RuntimeStore."""
    if not player_names:
        return []
    wanted = {p for p in player_names if p and p not in ("Striker", "Non-striker", "Bowler")}
    if not wanted:
        return []

    saved_list = runtime_store.list_scored_matches(limit=50)
    stats: Dict[str, Dict[str, Any]] = {}

    from pitchiq.engine.adapters import ManualScorerAdapter

    for meta in saved_list:
        mid = meta["match_id"]
        full = runtime_store.get_scored_match(mid)
        if not full or not full.get("actions"):
            continue
        tmp = ManualScorerAdapter(
            match_id=mid,
            format=full.get("format", "T20"),
            target=int(full.get("target") or 0),
            team1=full.get("team1", "Team 1"),
            team2=full.get("team2", "Team 2"),
            venue=full.get("venue", "Academy Ground"),
            persist=False,
        )
        tmp.action_log = list(full.get("actions") or [])
        deliveries = [_delivery_to_dict(d) for d in tmp._replay_action_log()]
        seen_batter_in_match = set()
        seen_bowler_in_match = set()

        for d in deliveries:
            batter = str(d.get("batter") or "")
            bowler = str(d.get("bowler") or "")
            extra_type = str(d.get("extra_type") or "").lower()
            is_wide = "wide" in extra_type
            is_legal = bool(d.get("is_legal", not is_wide and "noball" not in extra_type))
            rb = int(d.get("runs_batter", 0) or 0)
            tot = int(d.get("total_runs", 0) or 0)

            if batter in wanted:
                row = stats.setdefault(
                    batter,
                    {
                        "player": batter,
                        "role_seen": "Batter",
                        "matches": 0,
                        "runs": 0,
                        "balls_faced": 0,
                        "dots_faced": 0,
                        "boundaries": 0,
                        "dismissals": 0,
                        "dismissal_modes": defaultdict(int),
                        "balls_bowled": 0,
                        "runs_conceded": 0,
                        "wickets_taken": 0,
                    },
                )
                if mid not in seen_batter_in_match:
                    row["matches"] += 1
                    seen_batter_in_match.add(mid)
                row["runs"] += rb
                if not is_wide:
                    row["balls_faced"] += 1
                    if tot == 0 and rb == 0:
                        row["dots_faced"] += 1
                if rb in (4, 6):
                    row["boundaries"] += 1
                if d.get("is_wicket") and (d.get("dismissed_player") or batter) == batter:
                    row["dismissals"] += 1
                    kind = str(d.get("wicket_kind") or "out").strip()
                    btype = str(d.get("bowler_type") or "").strip()
                    key = f"{kind} ({btype})" if btype else kind
                    row["dismissal_modes"][key] += 1

            if bowler in wanted:
                row = stats.setdefault(
                    bowler,
                    {
                        "player": bowler,
                        "role_seen": "Bowler",
                        "matches": 0,
                        "runs": 0,
                        "balls_faced": 0,
                        "dots_faced": 0,
                        "boundaries": 0,
                        "dismissals": 0,
                        "dismissal_modes": defaultdict(int),
                        "balls_bowled": 0,
                        "runs_conceded": 0,
                        "wickets_taken": 0,
                    },
                )
                if mid not in seen_bowler_in_match and mid not in seen_batter_in_match:
                    row["matches"] += 1
                seen_bowler_in_match.add(mid)
                if row["balls_faced"] > 0 and row["role_seen"] == "Bowler":
                    row["role_seen"] = "All-Rounder"
                if is_legal:
                    row["balls_bowled"] += 1
                if "bye" not in extra_type or "noball" in extra_type:
                    row["runs_conceded"] += tot
                wk = str(d.get("wicket_kind") or "").lower()
                if d.get("is_wicket") and "run out" not in wk:
                    row["wickets_taken"] += 1

    trends: List[Dict[str, Any]] = []
    for p, row in sorted(stats.items(), key=lambda kv: (-kv[1]["matches"], -kv[1]["runs"])):
        bf = row["balls_faced"]
        bb = row["balls_bowled"]
        trends.append({
            "player": p,
            "matches_recorded": row["matches"],
            "runs": row["runs"],
            "balls_faced": bf,
            "strike_rate": round((row["runs"] * 100.0) / bf, 1) if bf > 0 else None,
            "dot_pct": round((row["dots_faced"] * 100.0) / bf, 1) if bf > 0 else None,
            "dismissals": row["dismissals"],
            "dismissal_modes": dict(row["dismissal_modes"]),
            "balls_bowled": bb,
            "runs_conceded": row["runs_conceded"],
            "wickets_taken": row["wickets_taken"],
            "economy": round((row["runs_conceded"] * 6.0) / bb, 2) if bb > 0 else None,
        })
    return trends


def generate_coach_report(
    deliveries: List[Any],
    match_meta: Optional[Dict[str, Any]] = None,
    timeline_frames: Optional[List[Dict[str, Any]]] = None,
    include_cross_match_trends: bool = True,
) -> Dict[str, Any]:
    """Builds an evidence-grounded Coach & Scouting Report from recorded deliveries."""
    meta = dict(match_meta or {})
    rows = [_delivery_to_dict(d) for d in deliveries]
    if not rows and timeline_frames:
        rows = [_delivery_to_dict(f) for f in timeline_frames]

    if not rows:
        return {
            "ready": False,
            "match_id": meta.get("match_id", "UNKNOWN"),
            "message": "No deliveries recorded yet. Score balls or load a match to generate an evidence-backed report.",
            "recommendations": [],
        }

    fmt = str(meta.get("format") or rows[0].get("format") or "T20").upper()
    match_id = str(meta.get("match_id") or rows[0].get("match_id") or "LIVE_MATCH")
    team1 = str(meta.get("team1") or "Home XI")
    team2 = str(meta.get("team2") or "Visitors XI")
    venue = str(meta.get("venue") or "Academy Ground")
    provenance = str(meta.get("provenance") or rows[0].get("provider") or "MANUAL")

    innings_totals: Dict[int, Dict[str, Any]] = {}
    phase_stats: Dict[str, Dict[str, Any]] = {}
    batting: Dict[str, Dict[str, Any]] = {}
    bowling: Dict[str, Dict[str, Any]] = {}
    zone_concession: Dict[str, Dict[str, int]] = defaultdict(lambda: {"runs": 0, "balls": 0, "boundaries": 0})
    length_concession: Dict[str, Dict[str, int]] = defaultdict(lambda: {"runs": 0, "balls": 0, "wickets": 0})
    extras_summary = {"wide": 0, "noball": 0, "bye": 0, "legbye": 0, "total": 0}
    player_names: List[str] = []

    for d in rows:
        inn = int(d.get("innings", 1) or 1)
        over_num = int(d.get("over", 0) or 0)
        extra_type = str(d.get("extra_type") or "").lower()
        is_wide = "wide" in extra_type
        is_noball = "noball" in extra_type or "no-ball" in extra_type or "no ball" in extra_type
        is_bye = "bye" in extra_type and "leg" not in extra_type
        is_legbye = "legbye" in extra_type or "leg-bye" in extra_type
        is_legal = bool(d.get("is_legal", not (is_wide or is_noball)))

        rb = int(d.get("runs_batter", 0) or 0)
        re = int(d.get("runs_extras", 0) or 0)
        tot = int(d.get("total_runs", rb + re) or 0)
        is_wkt = bool(d.get("is_wicket", False))
        wkt_kind = str(d.get("wicket_kind") or "").strip()
        batter = str(d.get("batter") or "Striker")
        bowler = str(d.get("bowler") or "Bowler")
        dismissed = str(d.get("dismissed_player") or (batter if is_wkt else ""))
        bhand = d.get("batter_hand") or ""
        btype = d.get("bowler_type") or ""
        shot_zone = d.get("shot_zone")
        pitch_len = d.get("pitch_length")
        pitch_line = d.get("pitch_line")

        if batter not in player_names:
            player_names.append(batter)
        if bowler not in player_names:
            player_names.append(bowler)

        # Innings summary
        it = innings_totals.setdefault(inn, {"innings": inn, "runs": 0, "wickets": 0, "legal_balls": 0})
        it["runs"] += tot
        if is_wkt:
            it["wickets"] += 1
        if is_legal:
            it["legal_balls"] += 1

        # Extras
        if re > 0:
            extras_summary["total"] += re
            if is_wide:
                extras_summary["wide"] += re
            elif is_noball:
                extras_summary["noball"] += re
            elif is_legbye:
                extras_summary["legbye"] += re
            elif is_bye:
                extras_summary["bye"] += re

        # Phase stats
        ph = _phase_bucket(fmt, over_num, d.get("phase"))
        ps = phase_stats.setdefault(ph, {"phase": ph, "runs": 0, "legal_balls": 0, "wickets": 0, "dots": 0, "boundaries": 0})
        ps["runs"] += tot
        if is_legal:
            ps["legal_balls"] += 1
            if tot == 0:
                ps["dots"] += 1
        if is_wkt:
            ps["wickets"] += 1
        if rb in (4, 6):
            ps["boundaries"] += 1

        # Batter analysis
        bt = batting.setdefault(
            batter,
            {
                "batter": batter,
                "batter_hand": bhand,
                "runs": 0,
                "balls": 0,
                "fours": 0,
                "sixes": 0,
                "dots": 0,
                "is_out": False,
                "dismissal": "not out",
                "dismissal_evidence": None,
                "zones": defaultdict(int),
                "vs_bowlers": defaultdict(lambda: {"runs": 0, "balls": 0, "outs": 0}),
                "vs_family": defaultdict(lambda: {"runs": 0, "balls": 0, "dots": 0, "outs": 0}),
            },
        )
        bt["runs"] += rb
        bfam = _classify_bowling_family(btype)
        if not is_wide:
            bt["balls"] += 1
            if rb == 0 and tot == 0:
                bt["dots"] += 1
            bt["vs_bowlers"][bowler]["runs"] += rb
            bt["vs_bowlers"][bowler]["balls"] += 1
            if bfam != "Unspecified":
                bt["vs_family"][bfam]["balls"] += 1
                bt["vs_family"][bfam]["runs"] += rb
                if rb == 0 and tot == 0:
                    bt["vs_family"][bfam]["dots"] += 1
        if rb == 4:
            bt["fours"] += 1
        elif rb == 6:
            bt["sixes"] += 1
        if shot_zone and rb > 0:
            bt["zones"][str(shot_zone)] += rb

        if is_wkt:
            target_bat = dismissed or batter
            if target_bat not in batting:
                batting[target_bat] = {
                    "batter": target_bat,
                    "batter_hand": "",
                    "runs": 0,
                    "balls": 0,
                    "fours": 0,
                    "sixes": 0,
                    "dots": 0,
                    "is_out": False,
                    "dismissal": "not out",
                    "dismissal_evidence": None,
                    "zones": defaultdict(int),
                    "vs_bowlers": defaultdict(lambda: {"runs": 0, "balls": 0, "outs": 0}),
                }
            batting[target_bat]["is_out"] = True
            kind_lbl = wkt_kind or "out"
            batting[target_bat]["dismissal"] = (
                f"{kind_lbl} b {bowler}".strip() if "run out" not in kind_lbl.lower() else kind_lbl
            )
            batting[target_bat]["dismissal_evidence"] = {
                "over_ball": f"{over_num}.{int(d.get('ball', 1) or 1)}",
                "bowler": bowler,
                "bowler_type": btype or "Unknown",
                "kind": kind_lbl,
                "pitch_length": pitch_len,
                "pitch_line": pitch_line,
                "shot_zone": shot_zone,
            }
            if target_bat == batter:
                bt["vs_bowlers"][bowler]["outs"] += 1
                if bfam != "Unspecified":
                    bt["vs_family"][bfam]["outs"] += 1

        # Bowler analysis
        bw = bowling.setdefault(
            bowler,
            {
                "bowler": bowler,
                "bowler_type": btype,
                "legal_balls": 0,
                "runs_conceded": 0,
                "wickets": 0,
                "dots": 0,
                "boundaries_conceded": 0,
                "wides": 0,
                "noballs": 0,
            },
        )
        if is_wide:
            bw["runs_conceded"] += re
            bw["wides"] += 1
        elif is_noball:
            bw["runs_conceded"] += rb + (1 if re >= 1 else 0)
            bw["noballs"] += 1
        elif is_bye or is_legbye:
            pass
        else:
            bw["runs_conceded"] += tot

        if is_legal:
            bw["legal_balls"] += 1
            if tot == 0:
                bw["dots"] += 1
        if rb in (4, 6):
            bw["boundaries_conceded"] += 1
        if is_wkt and "run out" not in wkt_kind.lower():
            bw["wickets"] += 1

        # Concession zones / lengths
        if shot_zone:
            zc = zone_concession[str(shot_zone)]
            zc["runs"] += rb
            zc["balls"] += 1
            if rb in (4, 6):
                zc["boundaries"] += 1
        if pitch_len:
            lc = length_concession[str(pitch_len)]
            lc["runs"] += tot
            lc["balls"] += 1
            if is_wkt:
                lc["wickets"] += 1

    # Format phase rows
    phases_out = []
    for ph, ps in phase_stats.items():
        lb = ps["legal_balls"]
        phases_out.append({
            "phase": ph,
            "runs": ps["runs"],
            "wickets": ps["wickets"],
            "overs": f"{lb // 6}.{lb % 6}",
            "run_rate": round((ps["runs"] * 6.0) / lb, 2) if lb > 0 else 0.0,
            "dot_pct": round((ps["dots"] * 100.0) / lb, 1) if lb > 0 else 0.0,
            "boundary_pct": round((ps["boundaries"] * 100.0) / lb, 1) if lb > 0 else 0.0,
        })

    # Format batting breakdown & coaching insights
    batting_out = []
    for name, bt in batting.items():
        balls = bt["balls"]
        runs = bt["runs"]
        sr = round((runs * 100.0) / balls, 1) if balls > 0 else 0.0
        dot_pct = round((bt["dots"] * 100.0) / balls, 1) if balls > 0 else 0.0
        top_zone = None
        if bt["zones"]:
            top_zone = max(bt["zones"].items(), key=lambda kv: kv[1])[0]

        notes: List[str] = []
        if balls < 6:
            notes.append(f"Small sample ({balls} balls faced) — combine with prior sessions before tactical changes.")
        else:
            if dot_pct >= 50.0:
                notes.append(f"High dot-ball rate ({dot_pct}% across {balls} balls) — focus on early strike rotation.")
            elif sr >= 145.0:
                notes.append(f"High-tempo scoring ({sr} SR across {balls} balls) — clear boundary/gap access.")
            else:
                notes.append(f"Steady tempo ({sr} SR, {dot_pct}% dots across {balls} balls).")
        if bt["dismissal_evidence"]:
            ev = bt["dismissal_evidence"]
            ctx_parts = [f"over {ev['over_ball']}", f"{ev['kind']} vs {ev['bowler']}"]
            if ev["bowler_type"] and ev["bowler_type"] != "Unknown":
                ctx_parts.append(f"({ev['bowler_type']})")
            if ev.get("pitch_length"):
                ctx_parts.append(f"length: {ev['pitch_length']}")
            notes.append("Dismissal pattern: " + " ".join(ctx_parts) + ".")

        matchup_rows = [
            {"bowler": bname, "runs": v["runs"], "balls": v["balls"], "outs": v["outs"]}
            for bname, v in sorted(bt["vs_bowlers"].items(), key=lambda kv: -kv[1]["balls"])
        ]
        pace_vs_spin = {
            fam: {
                "runs": fv["runs"],
                "balls": fv["balls"],
                "outs": fv["outs"],
                "strike_rate": round((fv["runs"] * 100.0) / fv["balls"], 1) if fv["balls"] > 0 else 0.0,
                "dot_pct": round((fv["dots"] * 100.0) / fv["balls"], 1) if fv["balls"] > 0 else 0.0,
            }
            for fam, fv in bt.get("vs_family", {}).items()
            if fv["balls"] > 0
        }
        batting_out.append({
            "batter": name,
            "runs": runs,
            "balls": balls,
            "fours": bt["fours"],
            "sixes": bt["sixes"],
            "dots": bt["dots"],
            "strike_rate": sr,
            "dot_pct": dot_pct,
            "dismissal": bt["dismissal"],
            "top_scoring_zone": top_zone,
            "pace_vs_spin": pace_vs_spin,
            "matchups": matchup_rows,
            "coaching_notes": notes,
        })

    # Format bowling breakdown & team concession insights
    bowling_out = []
    for name, bw in bowling.items():
        lb = bw["legal_balls"]
        rc = bw["runs_conceded"]
        econ = round((rc * 6.0) / lb, 2) if lb > 0 else 0.0
        dot_pct = round((bw["dots"] * 100.0) / lb, 1) if lb > 0 else 0.0
        notes = []
        if lb < 6:
            notes.append(f"Short spell ({lb} legal balls) — limited statistical confidence.")
        else:
            if dot_pct >= 45.0:
                notes.append(f"Strong control ({dot_pct}% dot balls, {econ} economy).")
            elif econ >= 9.5:
                notes.append(f"Expensive spell ({econ} economy, {bw['boundaries_conceded']} boundaries conceded).")
        if (bw["wides"] + bw["noballs"]) >= 2:
            notes.append(f"Discipline leak: {bw['wides']} wides and {bw['noballs']} no-balls conceded.")
        bowling_out.append({
            "bowler": name,
            "bowler_type": bw["bowler_type"] or "Unspecified",
            "overs": f"{lb // 6}.{lb % 6}",
            "legal_balls": lb,
            "runs_conceded": rc,
            "wickets": bw["wickets"],
            "economy": econ,
            "dot_pct": dot_pct,
            "boundaries_conceded": bw["boundaries_conceded"],
            "wides": bw["wides"],
            "noballs": bw["noballs"],
            "coaching_notes": notes,
        })

    # Turning points from timeline snapshots OR saved win_probability annotations
    turning_points: List[Dict[str, Any]] = []
    wp_source = timeline_frames if (timeline_frames and len(timeline_frames) >= 2) else rows
    if wp_source and len(wp_source) >= 2:
        prev_wp = None
        for idx, entry in enumerate(wp_source):
            if "delivery" in entry and isinstance(entry["delivery"], dict):
                d = entry["delivery"]
                wp = (entry.get("simulation") or {}).get("win_probability")
                seq_num = entry.get("ball_seq", idx + 1)
                ov_lbl = entry.get("over_ball_label") or f"{d.get('over', 0)}.{d.get('ball', 1)}"
            else:
                d = entry
                wp = entry.get("_win_probability")
                seq_num = entry.get("_ball_seq") or entry.get("ball_seq") or (idx + 1)
                ov_lbl = f"{d.get('over', 0)}.{d.get('ball', 1)}"

            if wp is not None:
                wp_pct = round(float(wp) * 100.0, 1)
                if prev_wp is not None:
                    delta = round(wp_pct - prev_wp, 1)
                    turning_points.append({
                        "ball_seq": seq_num,
                        "over_ball": ov_lbl,
                        "batter": d.get("batter", ""),
                        "bowler": d.get("bowler", ""),
                        "runs": int(d.get("total_runs", 0) or 0),
                        "is_wicket": bool(d.get("is_wicket", False)),
                        "win_prob_after_pct": wp_pct,
                        "wpa_pts": delta,
                    })
                prev_wp = wp_pct
        turning_points.sort(key=lambda x: abs(x["wpa_pts"]), reverse=True)
        turning_points = turning_points[:5]

    # Highest conceding zones & lengths
    top_zones = [
        {"zone": z, "runs": v["runs"], "balls": v["balls"], "boundaries": v["boundaries"]}
        for z, v in sorted(zone_concession.items(), key=lambda kv: (-kv[1]["runs"], -kv[1]["boundaries"]))[:5]
    ]
    top_lengths = [
        {"length": ln, "runs": v["runs"], "balls": v["balls"], "wickets": v["wickets"]}
        for ln, v in sorted(length_concession.items(), key=lambda kv: (-kv[1]["runs"], -kv[1]["balls"]))[:5]
    ]

    # Top-level evidence-backed coaching takeaways
    recommendations: List[str] = []
    if top_zones:
        tz = top_zones[0]
        recommendations.append(
            f"Primary scoring leak zone: {tz['zone']} ({tz['runs']} runs, {tz['boundaries']} boundaries across {tz['balls']} tagged balls)."
        )
    if extras_summary["total"] > 0:
        recommendations.append(
            f"Extras conceded: {extras_summary['total']} runs (Wides: {extras_summary['wide']}, No-balls: {extras_summary['noball']}, Byes/LB: {extras_summary['bye'] + extras_summary['legbye']})."
        )
    dismissed_batters = [b for b in batting_out if any(n.startswith("Dismissal pattern:") for n in b["coaching_notes"])]
    for db in dismissed_batters[:3]:
        ev_note = [n for n in db["coaching_notes"] if n.startswith("Dismissal pattern:")][0]
        recommendations.append(f"{db['batter']}: {ev_note}")
    if not recommendations:
        recommendations.append(
            f"Analyzed {len(rows)} deliveries cleanly. Tag shot zones and pitch lengths on more balls to unlock spatial concession alerts."
        )

    innings_list = []
    for inn_num in sorted(innings_totals.keys()):
        it = innings_totals[inn_num]
        lb = it["legal_balls"]
        innings_list.append({
            "innings": inn_num,
            "score": f"{it['runs']}/{it['wickets']}",
            "overs": f"{lb // 6}.{lb % 6}",
            "crr": round((it["runs"] * 6.0) / lb, 2) if lb > 0 else 0.0,
        })

    cross_trends = (
        _compute_multi_match_player_trends(match_id, player_names)
        if include_cross_match_trends
        else []
    )

    return {
        "ready": True,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "academy_profile": runtime_store.get_academy_profile(),
        "match_overview": {
            "match_id": match_id,
            "format": fmt,
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "provenance": provenance,
            "deliveries_analyzed": len(rows),
            "innings_summary": innings_list,
            "extras": extras_summary,
        },
        "phase_breakdown": phases_out,
        "batting_report": batting_out,
        "bowling_report": bowling_out,
        "concession_analysis": {
            "top_scoring_zones": top_zones,
            "pitch_lengths": top_lengths,
        },
        "turning_points": turning_points,
        "multi_match_trends": cross_trends,
        "recommendations": recommendations,
    }


def render_coach_report_markdown(report: Dict[str, Any]) -> str:
    """Renders a structured Coach Report JSON dictionary as shareable Markdown."""
    if not report.get("ready"):
        return f"# PitchIQ Coach Report\n\n{report.get('message', 'No deliveries recorded.')}\n"

    ov = report["match_overview"]
    brand = _academy_brand_meta(report.get("academy_profile"))
    heading = (
        f"# {brand['academy']} — Coach & Scouting Report — {ov['team1']} vs {ov['team2']}"
        if brand["academy"] and brand["academy"] != "PitchIQ Academy Studio"
        else f"# PitchIQ Coach & Scouting Report — {ov['team1']} vs {ov['team2']}"
    )
    lines: List[str] = [
        heading,
        "",
        *([f"- **Prepared By**: {brand['summary_line']}"] if brand["summary_line"] else []),
        f"- **Match ID**: `{ov['match_id']}` ({ov['format']} · `{ov['provenance']}`)",
        f"- **Venue**: {ov['venue']}",
        f"- **Deliveries Analyzed**: {ov['deliveries_analyzed']}",
        f"- **Generated (UTC)**: {report['generated_at']}",
        "",
        "## 1. Score & Extras Summary",
    ]
    for inn in ov.get("innings_summary", []):
        lines.append(f"- **Innings {inn['innings']}**: {inn['score']} ({inn['overs']} ov, CRR {inn['crr']})")
    ex = ov.get("extras", {})
    lines.append(
        f"- **Extras**: {ex.get('total', 0)} (Wides {ex.get('wide', 0)}, No-balls {ex.get('noball', 0)}, Byes {ex.get('bye', 0)}, Leg-byes {ex.get('legbye', 0)})"
    )

    lines.extend(["", "## 2. Actionable Coaching Takeaways"])
    for rec in report.get("recommendations", []):
        lines.append(f"- {rec}")

    if report.get("batting_report"):
        lines.extend(["", "## 3. Batting Performance & Dismissal Notes", "| Batter | Runs | Balls | 4s/6s | SR | Dot% | Dismissal | Notes |", "|---|---:|---:|---|---:|---:|---|---|"])
        for b in report["batting_report"]:
            note_txt = " ".join(b.get("coaching_notes", []))
            lines.append(
                f"| {b['batter']} | {b['runs']} | {b['balls']} | {b['fours']}/{b['sixes']} | {b['strike_rate']} | {b['dot_pct']}% | {b['dismissal']} | {note_txt} |"
            )

    if report.get("bowling_report"):
        lines.extend(["", "## 4. Bowling & Control Breakdown", "| Bowler | Style | Overs | Runs | Wkts | Econ | Dot% | Extras (W/NB) |", "|---|---|---:|---:|---:|---:|---:|---|"])
        for bw in report["bowling_report"]:
            lines.append(
                f"| {bw['bowler']} | {bw['bowler_type']} | {bw['overs']} | {bw['runs_conceded']} | {bw['wickets']} | {bw['economy']} | {bw['dot_pct']}% | {bw['wides']}/{bw['noballs']} |"
            )

    if report.get("phase_breakdown"):
        lines.extend(["", "## 5. Phase Efficiency", "| Phase | Overs | Runs | Wkts | Run Rate | Dot% | Boundary% |", "|---|---:|---:|---:|---:|---:|---:|"])
        for ph in report["phase_breakdown"]:
            lines.append(
                f"| {ph['phase']} | {ph['overs']} | {ph['runs']} | {ph['wickets']} | {ph['run_rate']} | {ph['dot_pct']}% | {ph['boundary_pct']}% |"
            )

    zones = (report.get("concession_analysis") or {}).get("top_scoring_zones") or []
    if zones:
        lines.extend(["", "## 6. Scoring Zones Conceded"])
        for z in zones:
            lines.append(f"- **{z['zone']}**: {z['runs']} runs ({z['boundaries']} boundaries across {z['balls']} tagged balls)")

    tps = report.get("turning_points") or []
    if tps:
        lines.extend(["", "## 7. Turning Points (Win-Probability Swing)"])
        for tp in tps:
            w_tag = " [WICKET]" if tp["is_wicket"] else ""
            lines.append(
                f"- **Over {tp['over_ball']}** ({tp['bowler']} to {tp['batter']}){w_tag}: {tp['runs']} runs -> WP {tp['win_prob_after_pct']}% (`{tp['wpa_pts']:+.1f} pts`)"
            )

    trends = report.get("multi_match_trends") or []
    if trends:
        lines.extend(["", "## 8. Multi-Match Academy / Squad Trends"])
        for tr in trends:
            lines.append(
                f"- **{tr['player']}** ({tr['matches_recorded']} matches): {tr['runs']} runs ({tr['balls_faced']} balls, SR {tr['strike_rate']}), {tr['wickets_taken']} wkts (Econ {tr['economy']})"
            )

    lines.append("")
    return "\n".join(lines)


def render_coach_report_html(report: Dict[str, Any]) -> str:
    """Renders a self-contained printable HTML Coach Report (Save as PDF / Share)."""
    if not report.get("ready"):
        msg = html.escape(str(report.get("message", "No deliveries recorded.")))
        return f"<!doctype html><html><body style='font-family:sans-serif;padding:24px'><h1>PitchIQ Coach Report</h1><p>{msg}</p></body></html>"

    ov = report["match_overview"]
    recs_html = "".join(f"<li>{html.escape(r)}</li>" for r in report.get("recommendations", []))
    bat_rows = "".join(
        f"<tr><td><strong>{html.escape(b['batter'])}</strong></td><td>{b['runs']}</td><td>{b['balls']}</td>"
        f"<td>{b['fours']}/{b['sixes']}</td><td>{b['strike_rate']}</td><td>{b['dot_pct']}%</td>"
        f"<td>{html.escape(b['dismissal'])}</td><td>{html.escape(' '.join(b.get('coaching_notes', [])))}</td></tr>"
        for b in report.get("batting_report", [])
    )
    bowl_rows = "".join(
        f"<tr><td><strong>{html.escape(bw['bowler'])}</strong></td><td>{html.escape(bw['bowler_type'])}</td>"
        f"<td>{bw['overs']}</td><td>{bw['runs_conceded']}</td><td>{bw['wickets']}</td>"
        f"<td>{bw['economy']}</td><td>{bw['dot_pct']}%</td><td>{bw['wides']}W / {bw['noballs']}NB</td></tr>"
        for bw in report.get("bowling_report", [])
    )
    inn_html = " · ".join(
        f"Innings {i['innings']}: <strong>{html.escape(i['score'])}</strong> ({i['overs']} ov, CRR {i['crr']})"
        for i in ov.get("innings_summary", [])
    )

    brand = _academy_brand_meta(report.get("academy_profile"))
    brand_title = html.escape(brand["academy"] or "PitchIQ")
    brand_sub = f"<div><strong>Prepared By:</strong> {html.escape(brand['summary_line'])}</div>" if brand["summary_line"] else ""

    top_zones = ((report.get("concession_analysis") or {}).get("top_scoring_zones") or [])[:8]
    zones_svg = ""
    if top_zones:
        import math as _math

        zone_angles = {
            "Straight": 0.0, "Long On": 15.0, "Mid-On": 22.0, "Midwicket": 55.0,
            "Cow Corner": 62.0, "Square Leg": 90.0, "Backward Square Leg": 112.0,
            "Fine Leg": 135.0, "Third Man": 210.0, "Gully": 222.0,
            "Backward Point": 245.0, "Point": 265.0, "Cover Point": 285.0,
            "Cover": 298.0, "Deep Cover": 298.0, "Extra Cover": 312.0,
            "Deep Extra Cover": 312.0, "Mid-Off": 338.0, "Long Off": 345.0,
        }
        max_r = max(int(z.get("runs") or 0) for z in top_zones) or 1
        bars_svg = []
        wheel_spokes = []
        cx, cy, max_rad = 110, 110, 88
        for idx, z in enumerate(top_zones):
            y = 14 + idx * 28
            val = int(z.get("runs") or 0)
            bdy = int(z.get("boundaries") or 0)
            w = max(12, int((val / max_r) * 200))
            lbl = html.escape(str(z.get("zone") or ""))
            bars_svg.append(
                f'<text x="4" y="{y + 13}" font-size="11" fill="#0f172a" font-weight="600">{lbl}</text>'
                f'<rect x="125" y="{y}" width="{w}" height="18" rx="4" fill="#0d9488"/>'
                f'<text x="{132 + w}" y="{y + 13}" font-size="11" fill="#334155">{val}r ({bdy} bdy)</text>'
            )
            deg = zone_angles.get(str(z.get("zone") or ""), (idx * 45.0) % 360.0)
            rad = _math.radians(deg)
            len_r = max(24.0, (val / max_r) * max_rad)
            x2 = round(cx + len_r * _math.sin(rad), 1)
            y2 = round(cy + len_r * _math.cos(rad), 1)
            stroke = "#e11d48" if bdy > 0 else "#0d9488"
            wheel_spokes.append(
                f'<line x1="{cx}" y1="{cy}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="3" stroke-linecap="round"/>'
                f'<circle cx="{x2}" cy="{y2}" r="4" fill="{stroke}"/>'
            )

        svg_h = max(220, 20 + len(top_zones) * 28)
        wheel_svg = (
            f'<svg width="220" height="220" viewBox="0 0 220 220" style="background:#0f172a;border-radius:12px;flex-shrink:0">'
            f'<circle cx="110" cy="110" r="96" fill="#064e3b" stroke="#34d399" stroke-width="2" opacity="0.45"/>'
            f'<circle cx="110" cy="110" r="54" fill="none" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1"/>'
            f'<rect x="104" y="88" width="12" height="44" rx="2" fill="#d6b384"/>'
            + "".join(wheel_spokes)
            + "</svg>"
        )
        zones_svg = (
            f'<h2>Scoring &amp; Concession Zone Map (Wagon Wheel)</h2>'
            f'<div style="display:flex;flex-wrap:wrap;gap:16px;align-items:center;background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:12px">'
            + wheel_svg
            + f'<svg width="420" height="{svg_h}" viewBox="0 0 420 {svg_h}" style="max-width:100%">'
            + "".join(bars_svg)
            + "</svg></div>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{brand_title} Coach Report — {html.escape(ov['team1'])} vs {html.escape(ov['team2'])}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; color: #0f172a; margin: 32px auto; max-width: 960px; line-height: 1.5; }}
  h1, h2 {{ color: #0f172a; margin-bottom: 8px; }}
  .meta {{ color: #475569; font-size: 14px; margin-bottom: 18px; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 18px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
  th {{ background: #e2e8f0; }}
  @media print {{ .no-print {{ display: none; }} body {{ margin: 10px; }} }}
</style>
</head>
<body>
  <div class="no-print" style="margin-bottom:14px">
    <button onclick="window.print()" style="padding:8px 14px;background:#0d9488;color:#fff;border:0;border-radius:6px;cursor:pointer;font-weight:600">Print / Save as PDF</button>
  </div>
  <h1>{brand_title} — Coach &amp; Scouting Report</h1>
  <div class="meta">
    {brand_sub}
    <strong>{html.escape(ov['team1'])} vs {html.escape(ov['team2'])}</strong> · {html.escape(ov['format'])} · {html.escape(ov['venue'])} · Provenance: {html.escape(ov['provenance'])} · {ov['deliveries_analyzed']} deliveries
    <br />{inn_html}
  </div>
  <div class="card">
    <h2 style="margin-top:0">Evidence-Backed Coaching Takeaways</h2>
    <ul>{recs_html}</ul>
  </div>
  <h2>Batting Performance &amp; Vulnerability Notes</h2>
  <table>
    <thead><tr><th>Batter</th><th>R</th><th>B</th><th>4/6</th><th>SR</th><th>Dot%</th><th>Dismissal</th><th>Notes</th></tr></thead>
    <tbody>{bat_rows}</tbody>
  </table>
  <h2>Bowling &amp; Discipline Breakdown</h2>
  <table>
    <thead><tr><th>Bowler</th><th>Style</th><th>O</th><th>R</th><th>W</th><th>Econ</th><th>Dot%</th><th>Extras</th></tr></thead>
    <tbody>{bowl_rows}</tbody>
  </table>
  {zones_svg}
</body>
</html>"""


def build_fan_pulse(
    snapshot: Dict[str, Any],
    timeline: Optional[List[Dict[str, Any]]] = None,
    venue_stats: Optional[Dict[str, Any]] = None,
    matchup: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds a fan-ready live match pulse, chase equation, momentum swings, and shareable text."""
    latest = snapshot.get("latest_delivery") or {}
    d = latest.get("delivery") or latest
    sim = latest.get("simulation") or {}
    team1 = snapshot.get("team1") or d.get("batting_team") or "Batting XI"
    team2 = snapshot.get("team2") or d.get("bowling_team") or "Bowling XI"
    venue = snapshot.get("current_venue") or d.get("venue") or "Ground"
    fmt = snapshot.get("current_format") or d.get("format") or "T20"

    score = int(d.get("current_score") or 0)
    wickets = int(d.get("wickets") or 0)
    over = int(d.get("over") or 0)
    ball = int(d.get("ball") or 0)
    target = int(d.get("target") or 0)
    balls_rem = int(d.get("balls_remaining") or 0)
    crr = float(d.get("crr") or 0.0)
    rrr = float(d.get("rrr") or 0.0)
    wp_pct = round(float(sim.get("win_probability", 0.5)) * 100.0, 1)
    p50 = sim.get("projected_score_p50")

    if target > 0:
        needed = max(0, target - score)
        chase_eq = f"Need {needed} runs off {balls_rem} balls (RRR {rrr:.2f} vs CRR {crr:.2f})"
    elif p50:
        chase_eq = f"1st Innings CRR {crr:.2f} · Projected Final {int(round(float(p50)))}"
    else:
        chase_eq = f"{score}/{wickets} after {over}.{ball} ov (CRR {crr:.2f})"

    # Extract top recent turning swings directly from observed timeline frames
    frames = list(timeline or [])
    recent_events: List[Dict[str, Any]] = []
    if len(frames) >= 2:
        prev_wp = float((frames[0].get("simulation") or {}).get("win_probability", 0.5)) * 100.0
        swings = []
        for f in frames[1:]:
            fd = f.get("delivery") or {}
            fs = f.get("simulation") or {}
            cur_wp = float(fs.get("win_probability", 0.5)) * 100.0
            delta = round(cur_wp - prev_wp, 1)
            swings.append({
                "over_ball": f"{int(fd.get('over', 0))}.{int(fd.get('ball', 1))}",
                "batter": fd.get("batter") or "Batter",
                "bowler": fd.get("bowler") or "Bowler",
                "runs": int(fd.get("total_runs") or 0),
                "is_wicket": bool(fd.get("is_wicket")),
                "win_prob_pct": round(cur_wp, 1),
                "wp_delta_pts": delta,
            })
            prev_wp = cur_wp
        recent_events = sorted(swings, key=lambda x: abs(x["wp_delta_pts"]), reverse=True)[:4]

    venue_par_note = ""
    if venue_stats and venue_stats.get("found"):
        par = venue_stats.get("par_score")
        chase_pct = venue_stats.get("chase_win_pct")
        venue_par_note = f"{venue_stats['venue']}: Avg 1st Inn {par} · Chasing side wins {chase_pct}% across {venue_stats['matches']} matches."

    momentum_note = (
        f"Biggest swing: Over {recent_events[0]['over_ball']} ({'+' if recent_events[0]['wp_delta_pts'] >= 0 else ''}{recent_events[0]['wp_delta_pts']} pts WP)"
        if recent_events
        else "Live win probability and momentum tracking active."
    )
    headline = f"{team1} vs {team2} ({fmt}) · {score}/{wickets} ({over}.{ball} ov)"
    share_text = f"{headline} | {chase_eq} | Win Prob: {wp_pct}% | {momentum_note}"

    return {
        "match_id": snapshot.get("current_match_id"),
        "provenance": snapshot.get("provenance_badge"),
        "headline": headline,
        "venue": venue,
        "score_summary": f"{score}/{wickets} ({over}.{ball} ov)",
        "win_prob_pct": wp_pct,
        "chase_equation": chase_eq,
        "momentum_note": momentum_note,
        "venue_par_note": venue_par_note,
        "venue_stats": venue_stats if (venue_stats and venue_stats.get("found")) else None,
        "key_battle": matchup if (matchup and matchup.get("found")) else None,
        "top_swings": recent_events,
        "share_text": share_text,
    }


def generate_scouting_dossier(
    player: Optional[str] = None,
    team: Optional[str] = None,
) -> Dict[str, Any]:
    """Generates a pre-match Scouting & Multi-Session Player/Opposition Dossier.

    Combines recorded academy matches in RuntimeStore with optional read-only historical
    archives from DuckDB (kept explicitly separated by provenance badge).
    """
    from pitchiq.engine.adapters import ManualScorerAdapter
    from pitchiq.engine.research_engine import research_engine

    q_player = str(player or "").strip()
    q_team = str(team or "").strip()
    q_player_low = q_player.lower()
    q_team_low = q_team.lower()

    saved_list = runtime_store.list_scored_matches(limit=50)
    sessions: List[Dict[str, Any]] = []
    agg_bat = {
        "runs": 0, "balls": 0, "dots": 0, "fours": 0, "sixes": 0, "dismissals": 0,
        "dismissal_modes": defaultdict(int),
        "zones": defaultdict(int),
        "pace_vs_spin": defaultdict(lambda: {"runs": 0, "balls": 0, "dots": 0, "outs": 0}),
    }
    agg_bowl = {
        "legal_balls": 0, "runs_conceded": 0, "wickets": 0, "dots": 0, "wides": 0, "noballs": 0,
    }
    team_zones: Dict[str, int] = defaultdict(int)
    team_matches = 0
    matched_bat_balls = 0
    matched_bowl_balls = 0

    for meta in reversed(saved_list):
        mid = meta["match_id"]
        full = runtime_store.get_scored_match(mid)
        if not full or not full.get("actions"):
            continue

        t1 = str(full.get("team1") or "")
        t2 = str(full.get("team2") or "")
        if q_team_low and q_team_low not in t1.lower() and q_team_low not in t2.lower():
            continue

        tmp = ManualScorerAdapter(
            match_id=mid,
            format=full.get("format", "T20"),
            target=int(full.get("target") or 0),
            team1=t1,
            team2=t2,
            venue=full.get("venue", "Academy Ground"),
            persist=False,
        )
        tmp.action_log = list(full.get("actions") or [])
        deliveries = [_delivery_to_dict(d) for d in tmp._replay_action_log()]
        if not deliveries:
            continue

        if q_team_low:
            team_matches += 1

        sess_bat = {"runs": 0, "balls": 0, "dots": 0, "fours": 0, "sixes": 0, "dismissal": "not out"}
        sess_bowl = {"legal_balls": 0, "runs_conceded": 0, "wickets": 0, "dots": 0}
        player_seen_in_match = False

        for d in deliveries:
            batter = str(d.get("batter") or "")
            bowler = str(d.get("bowler") or "")
            dismissed = str(d.get("dismissed_player") or batter)
            extra_type = str(d.get("extra_type") or "").lower()
            is_wide = "wide" in extra_type
            is_noball = "noball" in extra_type or "no ball" in extra_type
            is_bye = "bye" in extra_type and "leg" not in extra_type
            is_legbye = "legbye" in extra_type or "leg-bye" in extra_type
            is_legal = bool(d.get("is_legal", not (is_wide or is_noball)))
            rb = int(d.get("runs_batter", 0) or 0)
            re = int(d.get("runs_extras", 0) or 0)
            tot = int(d.get("total_runs", rb + re) or 0)
            btype = d.get("bowler_type") or ""
            bfam = _classify_bowling_family(btype)
            sz = d.get("shot_zone")
            if sz and rb > 0:
                team_zones[str(sz)] += rb

            matches_player_bat = (not q_player_low) or (q_player_low in batter.lower())
            if matches_player_bat and q_player_low:
                player_seen_in_match = True
                matched_bat_balls += 1
                agg_bat["runs"] += rb
                sess_bat["runs"] += rb
                if not is_wide:
                    agg_bat["balls"] += 1
                    sess_bat["balls"] += 1
                    if rb == 0 and tot == 0:
                        agg_bat["dots"] += 1
                        sess_bat["dots"] += 1
                    if bfam != "Unspecified":
                        pf = agg_bat["pace_vs_spin"][bfam]
                        pf["balls"] += 1
                        pf["runs"] += rb
                        if rb == 0 and tot == 0:
                            pf["dots"] += 1
                if rb == 4:
                    agg_bat["fours"] += 1
                    sess_bat["fours"] += 1
                elif rb == 6:
                    agg_bat["sixes"] += 1
                    sess_bat["sixes"] += 1
                if sz and rb > 0:
                    agg_bat["zones"][str(sz)] += rb
                if d.get("is_wicket") and q_player_low in dismissed.lower():
                    agg_bat["dismissals"] += 1
                    kind = str(d.get("wicket_kind") or "out").strip()
                    label = f"{kind} ({btype})" if btype else kind
                    agg_bat["dismissal_modes"][label] += 1
                    sess_bat["dismissal"] = label
                    if bfam != "Unspecified":
                        agg_bat["pace_vs_spin"][bfam]["outs"] += 1

            if q_player_low and q_player_low in bowler.lower():
                player_seen_in_match = True
                matched_bowl_balls += 1
                rc = re if is_wide else (rb + (1 if re >= 1 else 0) if is_noball else (0 if (is_bye or is_legbye) else tot))
                agg_bowl["runs_conceded"] += rc
                sess_bowl["runs_conceded"] += rc
                if is_legal:
                    agg_bowl["legal_balls"] += 1
                    sess_bowl["legal_balls"] += 1
                    if tot == 0:
                        agg_bowl["dots"] += 1
                        sess_bowl["dots"] += 1
                if is_wide:
                    agg_bowl["wides"] += 1
                if is_noball:
                    agg_bowl["noballs"] += 1
                if d.get("is_wicket") and "run out" not in str(d.get("wicket_kind") or "").lower():
                    agg_bowl["wickets"] += 1
                    sess_bowl["wickets"] += 1

        if (q_player_low and player_seen_in_match) or (not q_player_low and q_team_low):
            sb = sess_bat["balls"]
            slb = sess_bowl["legal_balls"]
            sessions.append({
                "match_id": mid,
                "fixture": f"{t1} vs {t2}",
                "date": time.strftime("%Y-%m-%d", time.gmtime(float(full.get("updated_at") or time.time()))),
                "runs": sess_bat["runs"],
                "balls": sb,
                "strike_rate": round((sess_bat["runs"] * 100.0) / sb, 1) if sb > 0 else None,
                "dot_pct": round((sess_bat["dots"] * 100.0) / sb, 1) if sb > 0 else None,
                "dismissal": sess_bat["dismissal"],
                "wickets": sess_bowl["wickets"],
                "economy": round((sess_bowl["runs_conceded"] * 6.0) / slb, 2) if slb > 0 else None,
            })

    historical_archive = None
    if q_player and research_engine.is_ready():
        prof = research_engine.get_player_profile(q_player)
        if prof.get("found"):
            historical_archive = prof

    pvs_out = {
        fam: {
            "runs": fv["runs"],
            "balls": fv["balls"],
            "dismissals": fv["outs"],
            "strike_rate": round((fv["runs"] * 100.0) / fv["balls"], 1) if fv["balls"] > 0 else 0.0,
            "dot_pct": round((fv["dots"] * 100.0) / fv["balls"], 1) if fv["balls"] > 0 else 0.0,
        }
        for fam, fv in agg_bat["pace_vs_spin"].items()
        if fv["balls"] > 0
    }

    recs: List[str] = []
    if agg_bat["balls"] > 0:
        sr = round((agg_bat["runs"] * 100.0) / agg_bat["balls"], 1)
        dot_p = round((agg_bat["dots"] * 100.0) / agg_bat["balls"], 1)
        if agg_bat["balls"] < 6:
            recs.append(
                f"Academy sample is small ({agg_bat['balls']} balls faced; {agg_bat['runs']} runs, {sr} SR) — log additional sessions before locking matchups."
            )
        else:
            if "Spin" in pvs_out and pvs_out["Spin"]["balls"] >= 4:
                sp = pvs_out["Spin"]
                recs.append(
                    f"vs Spin (Academy): {sp['runs']} off {sp['balls']} balls ({sp['strike_rate']} SR, {sp['dot_pct']}% dots, {sp['dismissals']} outs)."
                )
            if "Pace" in pvs_out and pvs_out["Pace"]["balls"] >= 4:
                pc = pvs_out["Pace"]
                recs.append(
                    f"vs Pace (Academy): {pc['runs']} off {pc['balls']} balls ({pc['strike_rate']} SR, {pc['dot_pct']}% dots, {pc['dismissals']} outs)."
                )
            if dot_p >= 45.0:
                recs.append(f"Dot-ball exposure: {dot_p}% dots across {agg_bat['balls']} balls; prioritize single-rotation drills.")
        if agg_bat["dismissal_modes"]:
            top_mode, top_cnt = max(agg_bat["dismissal_modes"].items(), key=lambda kv: kv[1])
            recs.append(f"Primary dismissal mode: {top_mode} ({top_cnt}x across recorded matches).")

    if historical_archive and historical_archive.get("batting"):
        hb = historical_archive["batting"]
        hpvs = hb.get("pace_vs_spin") or {}
        if "Spin" in hpvs and hpvs["Spin"]["balls"] > 0:
            sp = hpvs["Spin"]
            recs.append(
                f"Historical Cricsheet ({historical_archive['player']}) vs Spin: {sp['runs']} runs / {sp['balls']} balls ({sp['strike_rate']} SR, {sp['dot_pct']}% dots, {sp['dismissals']} outs)."
            )
        if "Pace" in hpvs and hpvs["Pace"]["balls"] > 0:
            pc = hpvs["Pace"]
            recs.append(
                f"Historical Cricsheet ({historical_archive['player']}) vs Pace: {pc['runs']} runs / {pc['balls']} balls ({pc['strike_rate']} SR, {pc['dot_pct']}% dots, {pc['dismissals']} outs)."
            )

    if team_zones:
        top_tz = max(team_zones.items(), key=lambda kv: kv[1])
        recs.append(f"Team scoring/concession hotspot ({q_team or 'Academy'}): {top_tz[0]} ({top_tz[1]} tagged runs).")

    ready = bool(sessions or historical_archive)
    return {
        "ready": ready,
        "academy_profile": runtime_store.get_academy_profile(),
        "query": {"player": q_player or None, "team": q_team or None},
        "academy_summary": {
            "provenance": "MANUAL_SCORED",
            "matches_matched": len(sessions) if q_player else team_matches,
            "batting": {
                "runs": agg_bat["runs"],
                "balls": agg_bat["balls"],
                "strike_rate": round((agg_bat["runs"] * 100.0) / agg_bat["balls"], 1) if agg_bat["balls"] > 0 else 0.0,
                "dot_pct": round((agg_bat["dots"] * 100.0) / agg_bat["balls"], 1) if agg_bat["balls"] > 0 else 0.0,
                "fours": agg_bat["fours"],
                "sixes": agg_bat["sixes"],
                "dismissals": agg_bat["dismissals"],
                "dismissal_modes": dict(agg_bat["dismissal_modes"]),
                "pace_vs_spin": pvs_out,
                "top_scoring_zones": dict(sorted(agg_bat["zones"].items(), key=lambda kv: -kv[1])[:5]),
            } if matched_bat_balls > 0 else None,
            "bowling": {
                "overs": f"{agg_bowl['legal_balls'] // 6}.{agg_bowl['legal_balls'] % 6}",
                "legal_balls": agg_bowl["legal_balls"],
                "runs_conceded": agg_bowl["runs_conceded"],
                "wickets": agg_bowl["wickets"],
                "economy": round((agg_bowl["runs_conceded"] * 6.0) / agg_bowl["legal_balls"], 2) if agg_bowl["legal_balls"] > 0 else 0.0,
                "wides": agg_bowl["wides"],
                "noballs": agg_bowl["noballs"],
            } if matched_bowl_balls > 0 else None,
            "team_scoring_zones": dict(sorted(team_zones.items(), key=lambda kv: -kv[1])[:5]),
            "session_progression": sessions,
        },
        "historical_archive": historical_archive,
        "recommendations": recs if recs else ["No recorded academy or historical balls matched that player/team yet."],
    }


def render_scouting_dossier_markdown(dossier: Dict[str, Any]) -> str:
    q = dossier.get("query") or {}
    label = q.get("player") or q.get("team") or "Squad"
    brand = _academy_brand_meta(dossier.get("academy_profile"))
    heading = (
        f"# {brand['academy']} — Pre-Match Scouting & Player Dossier — {label}"
        if brand["academy"] and brand["academy"] != "PitchIQ Academy Studio"
        else f"# PitchIQ Pre-Match Scouting & Player Dossier — {label}"
    )
    lines = [heading, ""]
    if brand["summary_line"]:
        lines.extend([f"- **Prepared By**: {brand['summary_line']}", ""])
    lines.append("## Coaching & Opposition Takeaways")
    for r in dossier.get("recommendations", []):
        lines.append(f"- {r}")

    acad = dossier.get("academy_summary") or {}
    if acad.get("batting"):
        ab = acad["batting"]
        lines.extend([
            "",
            "## Academy / Grassroots Batting (MANUAL_SCORED)",
            f"- Totals: {ab['runs']} runs ({ab['balls']} balls, SR {ab['strike_rate']}, Dot% {ab['dot_pct']}%, {ab['dismissals']} outs)",
        ])
        for fam, fv in (ab.get("pace_vs_spin") or {}).items():
            lines.append(f"- vs {fam}: {fv['runs']} off {fv['balls']} balls (SR {fv['strike_rate']}, Dot% {fv['dot_pct']}%, {fv['dismissals']} outs)")

    if acad.get("session_progression"):
        lines.extend(["", "## Multi-Match Progression", "| Date | Fixture | Runs | Balls | SR | Dot% | Dismissal |", "|---|---|---:|---:|---:|---:|---|"])
        for s in acad["session_progression"]:
            lines.append(f"| {s['date']} | {s['fixture']} | {s['runs']} | {s['balls']} | {s['strike_rate']} | {s['dot_pct']}% | {s['dismissal']} |")

    hist = dossier.get("historical_archive") or {}
    if hist.get("found") and hist.get("batting"):
        hb = hist["batting"]
        lines.extend([
            "",
            f"## Historical Cricsheet Reference — {hist.get('player')} (HISTORICAL_DB)",
            f"- {hb['runs']} runs / {hb['balls']} balls across {hb['matches']} matches (SR {hb['strike_rate']}, Dot% {hb['dot_pct']}%)",
        ])
        for fam, fv in (hb.get("pace_vs_spin") or {}).items():
            lines.append(f"- vs {fam}: {fv['runs']} off {fv['balls']} balls (SR {fv['strike_rate']}, Dot% {fv['dot_pct']}%, {fv['dismissals']} outs)")
    lines.append("")
    return "\n".join(lines)


def render_scouting_dossier_html(dossier: Dict[str, Any]) -> str:
    q = dossier.get("query") or {}
    label = html.escape(str(q.get("player") or q.get("team") or "Squad"))
    brand = _academy_brand_meta(dossier.get("academy_profile"))
    brand_title = html.escape(brand["academy"] or "PitchIQ")
    brand_sub = f"<p style=\"background:#f8fafc;border:1px solid #e2e8f0;padding:8px 12px;border-radius:6px\"><strong>Prepared By:</strong> {html.escape(brand['summary_line'])}</p>" if brand["summary_line"] else ""
    recs = "".join(f"<li>{html.escape(str(r))}</li>" for r in dossier.get("recommendations", []))
    acad = dossier.get("academy_summary") or {}
    prog_rows = "".join(
        f"<tr><td>{html.escape(str(s['date']))}</td><td>{html.escape(str(s['fixture']))}</td>"
        f"<td>{s['runs']}</td><td>{s['balls']}</td><td>{s['strike_rate']}</td>"
        f"<td>{s['dot_pct']}%</td><td>{html.escape(str(s['dismissal']))}</td></tr>"
        for s in acad.get("session_progression", [])
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><title>{brand_title} Scouting — {label}</title>
<style>body{{font-family:system-ui,sans-serif;margin:32px auto;max-width:920px;color:#0f172a}}
table{{width:100%;border-collapse:collapse;margin-top:12px}}th,td{{border:1px solid #cbd5e1;padding:8px;text-align:left}}th{{background:#e2e8f0}}</style></head>
<body><h1>{brand_title} Pre-Match Scouting Dossier — {label}</h1>
{brand_sub}
<ul>{recs}</ul>
<h2>Session-by-Session Progression</h2>
<table><thead><tr><th>Date</th><th>Fixture</th><th>R</th><th>B</th><th>SR</th><th>Dot%</th><th>Dismissal</th></tr></thead>
<tbody>{prog_rows}</tbody></table></body></html>"""
