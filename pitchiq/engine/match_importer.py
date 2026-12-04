"""
Academy Match Onboarding Utilities:
1. Imports Cricsheet JSON matches or simple ball-by-ball CSV files into RuntimeStore.
2. Creates clearly labeled DEMO_ACADEMY sample sessions on explicit user request so
   coaches can explore Pace-vs-Spin reports and multi-match progression immediately.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional

from pitchiq.engine.adapters import ManualScorerAdapter


def _normalize_import_format(raw_fmt: Any) -> str:
    val = str(raw_fmt or "T20").upper().strip()
    if "ODI" in val:
        return "ODI"
    if "TEST" in val:
        return "TEST"
    return "T20"


def import_match_payload(
    content: str,
    file_format: str = "auto",
    match_id: Optional[str] = None,
    team1: Optional[str] = None,
    team2: Optional[str] = None,
    venue: Optional[str] = None,
    match_format: Optional[str] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    """Parses Cricsheet JSON or ball-by-ball CSV and saves a validated scored match."""
    raw_text = str(content or "").strip()
    if not raw_text:
        raise ValueError("Empty match import payload.")

    fmt_hint = file_format.lower().strip()
    is_json = fmt_hint == "json" or (fmt_hint == "auto" and raw_text.startswith("{"))

    if is_json:
        try:
            doc = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if "innings" not in doc or not isinstance(doc["innings"], list):
            raise ValueError("JSON import requires Cricsheet format with 'innings' list.")

        info = doc.get("info") or {}
        teams = info.get("teams") or ["Team 1", "Team 2"]
        resolved_mid = str(match_id or f"IMPORT_{abs(hash(raw_text[:120])) % 100000}").strip()
        resolved_fmt = _normalize_import_format(match_format or info.get("match_type") or "T20")
        scorer = ManualScorerAdapter(
            match_id=resolved_mid,
            format=resolved_fmt,
            team1=team1 or str(teams[0]),
            team2=team2 or (str(teams[1]) if len(teams) > 1 else "Visitors XI"),
            venue=venue or str(info.get("venue") or "Academy Ground"),
            persist=False,
        )
        for inn_idx, inn_obj in enumerate(doc.get("innings") or [], start=1):
            if inn_idx > 1:
                scorer.start_next_innings()
            for ov_obj in inn_obj.get("overs") or []:
                for dl in ov_obj.get("deliveries") or []:
                    extras = dl.get("extras") or {}
                    extra_type = None
                    if extras.get("wides"):
                        extra_type = "wide"
                    elif extras.get("noballs"):
                        extra_type = "noball"
                    elif extras.get("legbyes"):
                        extra_type = "legbye"
                    elif extras.get("byes"):
                        extra_type = "bye"
                    runs_obj = dl.get("runs") or {}
                    wkts = dl.get("wickets") or []
                    is_wkt = len(wkts) > 0
                    scorer.submit_ball(
                        batter=str(dl.get("batter") or "Batter"),
                        bowler=str(dl.get("bowler") or "Bowler"),
                        non_striker=str(dl.get("non_striker") or "Non-striker"),
                        runs_batter=int(runs_obj.get("batter", 0) or 0),
                        extra_runs=int(runs_obj.get("extras", 0) or 0),
                        extra_type=extra_type,
                        is_wicket=is_wkt,
                        wicket_kind=str(wkts[0].get("kind", "")) if is_wkt else "",
                        dismissed_player=str(wkts[0].get("player_out", "")) if is_wkt else "",
                        batter_hand=str(dl.get("batter_hand") or "RHB"),
                        bowler_type=str(dl.get("bowler_type") or "Right-arm Pace"),
                        shot_zone=dl.get("shot_zone"),
                        pitch_length=dl.get("pitch_length"),
                        enqueue=False,
                    )
    else:
        reader = csv.DictReader(io.StringIO(raw_text))
        rows = list(reader)
        if not rows or "batter" not in (reader.fieldnames or []) or "bowler" not in (reader.fieldnames or []):
            raise ValueError("CSV import requires header columns including 'batter' and 'bowler'.")

        resolved_mid = str(match_id or f"CSV_IMPORT_{abs(hash(raw_text[:120])) % 100000}").strip()
        resolved_fmt = _normalize_import_format(match_format or "T20")
        scorer = ManualScorerAdapter(
            match_id=resolved_mid,
            format=resolved_fmt,
            team1=team1 or "Home XI",
            team2=team2 or "Visitors XI",
            venue=venue or "Academy Ground",
            persist=False,
        )
        cur_inn = 1
        for r in rows:
            r_inn = int(r.get("innings") or 1)
            if r_inn > cur_inn:
                scorer.start_next_innings()
                cur_inn = r_inn
            raw_wkt = str(r.get("is_wicket") or "").strip().lower()
            is_wkt = raw_wkt in ("1", "true", "yes", "w", "out")
            scorer.submit_ball(
                batter=str(r.get("batter") or "Batter").strip(),
                bowler=str(r.get("bowler") or "Bowler").strip(),
                non_striker=str(r.get("non_striker") or "").strip() or None,
                runs_batter=int(r.get("runs_batter") or 0),
                extra_runs=int(r.get("extra_runs") or 0),
                extra_type=(str(r.get("extra_type") or "").strip() or None),
                is_wicket=is_wkt,
                wicket_kind=str(r.get("wicket_kind") or ("caught" if is_wkt else "")).strip(),
                dismissed_player=str(r.get("dismissed_player") or "").strip(),
                batter_hand=str(r.get("batter_hand") or "RHB").strip() or "RHB",
                bowler_type=str(r.get("bowler_type") or "Right-arm Pace").strip() or "Right-arm Pace",
                shot_zone=(str(r.get("shot_zone") or "").strip() or None),
                pitch_length=(str(r.get("pitch_length") or "").strip() or None),
                enqueue=False,
            )

    scorer.persist = persist
    scorer._persist_state()
    sc = scorer.state_mgr.get_full_scorecard()
    ball_count = sum(1 for a in scorer.action_log if a.get("kind") == "BALL")
    return {
        "success": True,
        "match_id": scorer.match_id,
        "balls_imported": ball_count,
        "deliveries_imported": ball_count,
        "scorecard": sc,
    }


def load_demo_academy_pack() -> List[Dict[str, Any]]:
    """Loads two clearly labeled DEMO_ACADEMY practice sessions into RuntimeStore."""
    sessions = [
        {
            "match_id": "DEMO_ACADEMY_01",
            "team1": "U19 Blue Academy",
            "team2": "City Club XI",
            "venue": "Academy Main Turf",
            "format": "T20",
            "balls": [
                ("R Sharma (U19)", "K Nair", "Right-arm Pace", 4, 0, None, False, "", "Extra Cover", "Full"),
                ("R Sharma (U19)", "K Nair", "Right-arm Pace", 1, 0, None, False, "", "Mid-On", "Good"),
                ("A Iyer (U19)", "K Nair", "Right-arm Pace", 6, 0, None, False, "", "Midwicket", "Short"),
                ("A Iyer (U19)", "K Nair", "Right-arm Pace", 0, 1, "wide", False, "", None, None),
                ("A Iyer (U19)", "S Rao", "Left-arm Spin", 0, 0, None, False, "", "Extra Cover", "Good"),
                ("A Iyer (U19)", "S Rao", "Left-arm Spin", 0, 0, None, False, "", "Mid-Off", "Good"),
                ("A Iyer (U19)", "S Rao", "Left-arm Spin", 0, 0, None, False, "", "Square Leg", "Full"),
                ("A Iyer (U19)", "S Rao", "Left-arm Spin", 0, 0, None, True, "lbw", None, "Full"),
            ],
        },
        {
            "match_id": "DEMO_ACADEMY_02",
            "team1": "U19 Blue Academy",
            "team2": "Metro Strikers",
            "venue": "Academy Net 2",
            "format": "T20",
            "balls": [
                ("A Iyer (U19)", "D Kulkarni", "Right-arm Pace", 4, 0, None, False, "", "Backward Point", "Short"),
                ("A Iyer (U19)", "D Kulkarni", "Right-arm Pace", 4, 0, None, False, "", "Extra Cover", "Full"),
                ("A Iyer (U19)", "M Ali", "Off-spin", 0, 0, None, False, "", "Mid-On", "Good"),
                ("A Iyer (U19)", "M Ali", "Off-spin", 1, 0, None, False, "", "Square Leg", "Good"),
                ("A Iyer (U19)", "M Ali", "Off-spin", 0, 0, None, True, "caught", "Midwicket", "Good"),
                ("R Sharma (U19)", "M Ali", "Off-spin", 2, 0, None, False, "", "Midwicket", "Full"),
            ],
        },
    ]
    out: List[Dict[str, Any]] = []
    for s in sessions:
        scorer = ManualScorerAdapter(
            match_id=s["match_id"],
            format=s["format"],
            team1=s["team1"],
            team2=s["team2"],
            venue=s["venue"],
            persist=True,
        )
        for bat, bowl, btype, rb, ex, ex_t, wkt, wk_kind, zone, plen in s["balls"]:
            scorer.submit_ball(
                batter=bat,
                bowler=bowl,
                bowler_type=btype,
                runs_batter=rb,
                extra_runs=ex,
                extra_type=ex_t,
                is_wicket=wkt,
                wicket_kind=wk_kind,
                shot_zone=zone,
                pitch_length=plen,
                enqueue=False,
            )
        out.append({"match_id": s["match_id"], "balls": len(s["balls"])})
    return out
