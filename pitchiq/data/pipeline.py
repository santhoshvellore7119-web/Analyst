"""
PitchIQ Data Pipeline & Canonical Schema Builder
Parses Cricsheet ball-by-ball JSON data, resolves entities, computes point-in-time game states,
and exports to Parquet and DuckDB.
"""

import os
import json
import zipfile
import re
from datetime import datetime
import pandas as pd
import numpy as np
import duckdb

RAW_ZIP_PATH = os.path.join(os.path.dirname(__file__), "raw", "ipl_json.zip")
PLAYERS_CSV_PATH = os.path.join(os.path.dirname(__file__), "raw", "2024_players_details.csv")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "processed")
DUCKDB_PATH = os.path.join(os.path.dirname(__file__), "pitchiq.duckdb")

CRICSHEET_URLS = {
    "ipl": "https://cricsheet.org/downloads/ipl_json.zip",
    "t20": "https://cricsheet.org/downloads/t20s_json.zip",
    "odi": "https://cricsheet.org/downloads/odis_json.zip",
    "test": "https://cricsheet.org/downloads/tests_json.zip"
}

def download_cricsheet_data(format_key: str = "ipl", force: bool = False) -> str:
    """Downloads Cricsheet multi-format JSON zip archive if not present on disk."""
    fmt = format_key.lower().strip()
    url = CRICSHEET_URLS.get(fmt, CRICSHEET_URLS["ipl"])
    filename = f"{fmt}_json.zip" if fmt != "ipl" else "ipl_json.zip"
    raw_dir = os.path.join(os.path.dirname(__file__), "raw")
    os.makedirs(raw_dir, exist_ok=True)
    target_path = os.path.join(raw_dir, filename)

    if os.path.exists(target_path) and not force:
        print(f"Cricsheet archive ({fmt.upper()}) already present at: {target_path}")
        return target_path

    print(f"Downloading Cricsheet {fmt.upper()} dataset from {url}...")
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "PitchIQ-CricketPlatform/2.0"})
    with urllib.request.urlopen(req) as resp, open(target_path, "wb") as out_f:
        out_f.write(resp.read())
    print(f"Downloaded Cricsheet archive ({os.path.getsize(target_path):,} bytes) to {target_path}")
    return target_path

def normalize_name(name: str) -> str:
    """Normalize player names for entity resolution."""
    if not name or not isinstance(name, str):
        return "Unknown"
    # Remove accents, dots, hyphens, and multiple spaces
    cleaned = re.sub(r'[^a-zA-Z\s]', '', name).strip().lower()
    return " ".join(cleaned.split())

def build_player_metadata_lookup():
    """Build canonical player metadata mapping from players CSV."""
    player_lookup = {}
    if os.path.exists(PLAYERS_CSV_PATH):
        try:
            df = pd.read_csv(PLAYERS_CSV_PATH)
            for _, row in df.iterrows():
                name = str(row.get('Name', '')).strip()
                long_name = str(row.get('longName', '')).strip()
                bat_name = str(row.get('battingName', '')).strip()
                b_style = (
                    str(row.get('longBattingStyles', '')) + " " + str(row.get('battingStyles', ''))
                ).lower()
                bow_code = str(row.get('bowlingStyles', '')).strip().lower()
                bow_style = (
                    str(row.get('longBowlingStyles', '')) + " " + bow_code
                ).lower()
                role = str(row.get('playingRoles', '')).lower()

                hand = "RHB"
                if "left" in b_style or bow_code == "lhb" or "lhb" in b_style:
                    hand = "LHB"

                bowler_type = "Right-arm Pace"
                if any(k in bow_style for k in ['medium', 'fast', 'pace', 'seam', 'swing']):
                    bowler_type = "Left-arm Pace" if ("left" in bow_style or bow_code.startswith('l')) else "Right-arm Pace"
                elif any(k in bow_style for k in ['spin', 'orthodox', 'break', 'googly', 'chinaman', 'slow left-arm', 'left-arm slow']) or bow_code in {'ob', 'lb', 'lbg', 'sla', 'lc', 'lws', 'rws'}:
                    if "left" in bow_style or bow_code in {'sla', 'lc', 'lws'}:
                        bowler_type = "Left-arm Spin"
                    elif "leg" in bow_style or bow_code in {'lb', 'lbg'}:
                        bowler_type = "Leg-spin"
                    else:
                        bowler_type = "Off-spin"
                elif "left" in bow_style or bow_code.startswith('l'):
                    bowler_type = "Left-arm Pace"
                elif "right" in bow_style or bow_code.startswith('r'):
                    bowler_type = "Right-arm Pace"

                info = {
                    "hand": hand,
                    "bowler_type": bowler_type,
                    "role": role if role != 'nan' else "Player",
                    "original_name": name
                }
                for cand in (name, long_name, bat_name):
                    if cand and cand.lower() != 'nan':
                        player_lookup[normalize_name(cand)] = info
        except Exception as e:
            print(f"Warning loading player metadata: {e}")
    return player_lookup

def classify_bowler_type_fallback(bowler_name: str, lookup: dict) -> str:
    norm = normalize_name(bowler_name)
    if norm in lookup:
        return lookup[norm]["bowler_type"]
    
    # Common known players heuristic fallback when CSV lacks legacy retirees
    spinners = {
        "rashid khan": "Leg-spin", "ys chahal": "Leg-spin", "yuzvendra chahal": "Leg-spin",
        "kuldeep yadav": "Left-arm Spin", "ra jadeja": "Left-arm Spin", "ravindra jadeja": "Left-arm Spin",
        "r ashwin": "Off-spin", "ravichandran ashwin": "Off-spin", "sp narine": "Off-spin",
        "sunil narine": "Off-spin", "ar patel": "Left-arm Spin", "axar patel": "Left-arm Spin",
        "cv varun": "Leg-spin", "varun chakravarthy": "Leg-spin", "m theekshana": "Off-spin",
        "kh pandya": "Left-arm Spin", "krunal pandya": "Left-arm Spin", "washington sundar": "Off-spin",
        "mm ali": "Off-spin", "moeen ali": "Off-spin", "pp chawla": "Leg-spin", "a mishra": "Leg-spin",
        "harbhajan singh": "Off-spin", "imran tahir": "Leg-spin", "sk warne": "Leg-spin",
        "m muralitharan": "Off-spin", "a kumble": "Leg-spin", "ravi bishnoi": "Leg-spin",
        "mujeeb ur rahman": "Off-spin", "noor ahmad": "Left-arm Spin", "yuvraj singh": "Left-arm Spin",
        "shakib al hasan": "Left-arm Spin", "mj santner": "Left-arm Spin", "a zampa": "Leg-spin",
        "au rashid": "Leg-spin", "dl vettori": "Left-arm Spin", "gj maxwell": "Off-spin",
        "shahbaz ahmed": "Left-arm Spin", "r sai kishore": "Left-arm Spin", "m ashwin": "Leg-spin",
        "rd chahar": "Leg-spin", "sandeep lamichhane": "Leg-spin", "abhishek sharma": "Left-arm Spin"
    }
    left_arm_pacers = {
        "ta boult": "Left-arm Pace", "trent boult": "Left-arm Pace", "arshdeep singh": "Left-arm Pace",
        "t natarajan": "Left-arm Pace", "ma starc": "Left-arm Pace", "mitchell starc": "Left-arm Pace",
        "khaleel ahmed": "Left-arm Pace", "mustafizur rahman": "Left-arm Pace", "sm curran": "Left-arm Pace",
        "sam curran": "Left-arm Pace", "z khan": "Left-arm Pace", "a nehra": "Left-arm Pace",
        "rp singh": "Left-arm Pace", "mg johnson": "Left-arm Pace", "mclenaghan": "Left-arm Pace"
    }
    for k, v in spinners.items():
        if k in norm:
            return v
    for k, v in left_arm_pacers.items():
        if k in norm:
            return v
    return "Right-arm Pace"


def backfill_bowler_styles_in_duckdb(db_path: str = DUCKDB_PATH) -> dict:
    """Updates existing DuckDB deliveries bowler_type & batter_hand using real CSV + fallback styles."""
    if not os.path.exists(db_path):
        return {"updated": False, "reason": "DuckDB missing"}
    lookup = build_player_metadata_lookup()
    con = duckdb.connect(db_path, read_only=False)
    try:
        bowlers = [r[0] for r in con.execute("SELECT DISTINCT bowler FROM deliveries").fetchall() if r[0]]
        batters = [r[0] for r in con.execute("SELECT DISTINCT batter FROM deliveries").fetchall() if r[0]]
        for bw in bowlers:
            btype = classify_bowler_type_fallback(bw, lookup)
            con.execute("UPDATE deliveries SET bowler_type = ? WHERE bowler = ?", [btype, bw])
            try:
                con.execute("UPDATE player_bowling_summary SET bowler_type = ? WHERE bowler = ?", [btype, bw])
            except Exception:
                pass
        for bt in batters:
            hand = classify_batter_hand_fallback(bt, lookup)
            con.execute("UPDATE deliveries SET batter_hand = ? WHERE batter = ?", [hand, bt])
        counts = con.execute("SELECT bowler_type, COUNT(*) FROM deliveries GROUP BY 1 ORDER BY 2 DESC").fetchall()
        return {"updated": True, "bowler_type_distribution": counts}
    finally:
        con.close()

def classify_batter_hand_fallback(batter_name: str, lookup: dict) -> str:
    norm = normalize_name(batter_name)
    if norm in lookup:
        return lookup[norm]["hand"]
    lhb = [
        "warner", "dhawan", "raina", "pant", "jaddu", "jadeja", "curran", "de kock", "q de kock",
        "pooran", "hetmyer", "shivam dube", "dube", "miller", "gail", "gayle", "head", "tm head",
        "tilak varma", "varma", "kishan", "ishan kishan", "yashasvi jaiswal", "jaiswal", "abhishek sharma",
        "rinku singh", "narine", "stokes", "moeen"
    ]
    if any(k in norm for k in lhb):
        return "LHB"
    return "RHB"

def extract_cricsheet_data(
    zip_path: str = None,
    format_override: str = None,
    max_matches: int = None,
    incremental: bool = True,
    sync_duckdb: bool = True,
):
    """
    Parses Cricsheet JSON matches from ZIP.
    Extracts matches table, deliveries table, and point-in-time features with multi-format support.
    Supports incremental ingestion: ignores already ingested matches to eliminate duplicates.
    """
    target_zip = zip_path or RAW_ZIP_PATH
    if not os.path.exists(target_zip):
        fmt = format_override or "ipl"
        print(f"Archive not found at {target_zip}, initiating automated download for {fmt.upper()}...")
        target_zip = download_cricsheet_data(format_key=fmt)

    print(f"Opening Cricsheet archive: {target_zip}")
    player_lookup = build_player_metadata_lookup()

    # Check existing match IDs for incremental deduplication
    existing_match_ids = set()
    if incremental and os.path.exists(DUCKDB_PATH):
        try:
            con_check = duckdb.connect(DUCKDB_PATH, read_only=True)
            tbls = [r[0] for r in con_check.execute("SHOW TABLES").fetchall()]
            if "matches" in tbls:
                rows = con_check.execute("SELECT DISTINCT match_id FROM matches").fetchall()
                existing_match_ids = {str(r[0]) for r in rows}
            con_check.close()
            print(f"  [Incremental Check] Found {len(existing_match_ids):,} previously ingested matches in DuckDB.")
        except Exception as e:
            print(f"  [Incremental Check Warning] {e}")

    matches = []
    deliveries = []

    with zipfile.ZipFile(target_zip, 'r') as z:
        file_list = [f for f in z.namelist() if f.endswith('.json')]
        total_files = len(file_list)
        print(f"Archive contains {total_files} match files.")

        processed_count = 0
        skipped_count = 0

        for idx, fname in enumerate(file_list):
            match_id = os.path.splitext(os.path.basename(fname))[0]
            if incremental and match_id in existing_match_ids:
                skipped_count += 1
                continue

            if max_matches and processed_count >= max_matches:
                break

            processed_count += 1
            if processed_count > 0 and processed_count % 200 == 0:
                print(f"  Parsed {processed_count} new matches ({len(deliveries):,} deliveries)...")
            try:
                raw = z.read(fname)
                data = json.loads(raw)
            except Exception:
                continue

            info = data.get("info", {})
            dates = info.get("dates", ["2020-01-01"])
            match_date = dates[0] if dates else "2020-01-01"
            season_str = str(info.get("season", "Unknown"))
            if "/" in season_str and len(match_date) >= 4 and match_date[:4].isdigit():
                # Cricsheet labels 2008 IPL as "2007/08" and 2010 IPL as "2009/10"; use actual match calendar year
                season_year = int(match_date[:4])
            elif season_str[:4].isdigit():
                season_year = int(season_str[:4])
            elif len(match_date) >= 4 and match_date[:4].isdigit():
                season_year = int(match_date[:4])
            else:
                season_year = 2020

            # Determine format
            match_type_raw = str(info.get("match_type", "")).upper()
            if format_override:
                fmt = format_override.upper()
            elif "TEST" in match_type_raw or "MD" in match_type_raw:
                fmt = "TEST"
            elif "ODI" in match_type_raw:
                fmt = "ODI"
            else:
                fmt = "T20"

            venue = info.get("venue", "Unknown Venue")
            city = info.get("city", "")
            teams = info.get("teams", ["Team A", "Team B"])
            team1 = teams[0] if len(teams) > 0 else "Team 1"
            team2 = teams[1] if len(teams) > 1 else "Team 2"

            toss = info.get("toss", {})
            toss_winner = toss.get("winner", "")
            toss_decision = toss.get("decision", "bat")

            outcome = info.get("outcome", {})
            winner = outcome.get("winner", "Tie/No Result")
            pom = info.get("player_of_match", [""])[0] if info.get("player_of_match") else ""

            # Innings analysis
            innings_list = data.get("innings", [])
            inn_scores = {}
            for inn_idx, inn_data in enumerate(innings_list):
                inn_num = inn_idx + 1
                batting_team = inn_data.get("team", "")
                tot = sum(
                    d.get("runs", {}).get("total", 0)
                    for over_obj in inn_data.get("overs", [])
                    for d in over_obj.get("deliveries", [])
                )
                inn_scores[inn_num] = {"team": batting_team, "score": tot}

            if fmt == "TEST":
                if len(innings_list) >= 4:
                    target_runs = max(0, (inn_scores.get(1, {}).get("score", 0) + inn_scores.get(3, {}).get("score", 0)) - inn_scores.get(2, {}).get("score", 0) + 1)
                else:
                    target_runs = 0
            else:
                target_runs = (inn_scores.get(1, {}).get("score", 0) + 1) if len(innings_list) > 1 else 0

            matches.append({
                "match_id": match_id,
                "format": fmt,
                "season": season_year,
                "date": match_date,
                "venue": venue,
                "city": city,
                "team1": team1,
                "team2": team2,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "winner": winner,
                "player_of_match": pom,
                "target_score": target_runs
            })

            # Process deliveries
            max_balls = 300 if fmt == "ODI" else (600 if fmt == "TEST" else 120)

            for inn_idx, inn_data in enumerate(innings_list):
                inn_num = inn_idx + 1
                batting_team = inn_data.get("team", "")
                bowling_team = team2 if batting_team == team1 else team1

                current_score = 0
                wickets_fallen = 0
                legal_balls = 0

                overs = inn_data.get("overs", [])
                for over_obj in overs:
                    over_num = over_obj.get("over", 0)
                    if fmt == "ODI":
                        phase = "powerplay_1" if over_num < 10 else ("powerplay_2" if over_num < 40 else "powerplay_3")
                    elif fmt == "TEST":
                        phase = f"session_{(over_num // 30) % 3 + 1}"
                    else:
                        phase = "powerplay" if over_num < 6 else ("middle" if over_num < 15 else "death")

                    delivs = over_obj.get("deliveries", [])
                    for ball_in_over, d in enumerate(delivs, 1):
                        runs = d.get("runs", {})
                        batter_runs = runs.get("batter", 0)
                        extra_runs = runs.get("extras", 0)
                        total_runs = runs.get("total", 0)

                        batter = d.get("batter", "Unknown")
                        bowler = d.get("bowler", "Unknown")
                        non_striker = d.get("non_striker", "Unknown")

                        extras = d.get("extras", {})
                        is_wide = "wides" in extras
                        is_noball = "noballs" in extras
                        is_legal = not (is_wide or is_noball)

                        is_wicket = 1 if "wickets" in d else 0
                        wicket_kind = d.get("wickets", [{}])[0].get("kind", "") if is_wicket else ""
                        dismissed_player = d.get("wickets", [{}])[0].get("player_out", "") if is_wicket else ""

                        balls_remaining = max(0, max_balls - legal_balls)
                        crr = (current_score / (legal_balls / 6.0)) if legal_balls > 0 else 0.0
                        
                        if fmt == "TEST":
                            target = target_runs if inn_num == 4 else 0
                            runs_needed = max(0, target - current_score) if inn_num == 4 else 0
                            rrr = 0.0
                        else:
                            target = target_runs if inn_num == 2 else 0
                            runs_needed = max(0, target - current_score) if inn_num == 2 else 0
                            rrr = (runs_needed / (balls_remaining / 6.0)) if (inn_num == 2 and balls_remaining > 0) else 0.0

                        b_hand = classify_batter_hand_fallback(batter, player_lookup)
                        bw_type = classify_bowler_type_fallback(bowler, player_lookup)

                        outcome_class = 0
                        if is_wicket:
                            outcome_class = 7
                        elif is_wide or is_noball or extra_runs > 0:
                            outcome_class = 8
                        elif batter_runs in [0, 1, 2, 3, 4, 6]:
                            outcome_class = batter_runs
                        else:
                            outcome_class = 1

                        deliveries.append({
                            "match_id": match_id,
                            "format": fmt,
                            "season": season_year,
                            "date": match_date,
                            "venue": venue,
                            "innings": inn_num,
                            "over": over_num,
                            "ball": ball_in_over,
                            "phase": phase,
                            "batting_team": batting_team,
                            "bowling_team": bowling_team,
                            "batter": batter,
                            "bowler": bowler,
                            "non_striker": non_striker,
                            "batter_hand": b_hand,
                            "bowler_type": bw_type,
                            "current_score": current_score,
                            "wickets": wickets_fallen,
                            "balls_bowled": legal_balls,
                            "balls_remaining": balls_remaining,
                            "crr": round(crr, 2),
                            "target": target,
                            "runs_needed": runs_needed,
                            "rrr": round(rrr, 2),
                            "batter_runs": batter_runs,
                            "extra_runs": extra_runs,
                            "total_runs": total_runs,
                            "is_wicket": is_wicket,
                            "wicket_kind": wicket_kind,
                            "dismissed_player": dismissed_player,
                            "outcome_class": outcome_class
                        })

                        current_score += total_runs
                        if is_wicket:
                            wickets_fallen += 1
                        if is_legal:
                            legal_balls += 1

    matches_df = pd.DataFrame(matches)
    deliveries_df = pd.DataFrame(deliveries)

    print(f"Extraction summary: {len(matches_df):,} new matches parsed ({skipped_count:,} skipped via deduplication), {len(deliveries_df):,} deliveries.")

    if not matches_df.empty:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        fmt_tag = (format_override or "all").lower()
        matches_parquet = os.path.join(PROCESSED_DIR, f"matches_{fmt_tag}.parquet")
        deliveries_parquet = os.path.join(PROCESSED_DIR, f"deliveries_{fmt_tag}.parquet")

        matches_df.to_parquet(matches_parquet, index=False)
        deliveries_df.to_parquet(deliveries_parquet, index=False)
        # Canonical unsuffixed parquet exports consumed by train_models.py
        if fmt_tag in ("all", "ipl"):
            matches_df.to_parquet(os.path.join(PROCESSED_DIR, "matches.parquet"), index=False)
            deliveries_df.to_parquet(os.path.join(PROCESSED_DIR, "deliveries.parquet"), index=False)

        # Append or merge into DuckDB database
        if sync_duckdb:
            print(f"Syncing records into DuckDB ({DUCKDB_PATH})...")
            con = duckdb.connect(DUCKDB_PATH)
            tbls = [r[0] for r in con.execute("SHOW TABLES").fetchall()]

            def _upsert_by_match_id(table_name: str, src_df: pd.DataFrame):
                con.register("_tmp_src", src_df)
                try:
                    if table_name not in tbls:
                        con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_src")
                        return
                    existing_cols = {r[0] for r in con.execute(f"DESCRIBE {table_name}").fetchall()}
                    common_cols = [c for c in src_df.columns if c in existing_cols]
                    col_list = ", ".join(common_cols)
                    ids = src_df["match_id"].astype(str).unique().tolist()
                    if ids:
                        placeholders = ",".join(["?"] * len(ids))
                        con.execute(f"DELETE FROM {table_name} WHERE match_id IN ({placeholders})", ids)
                    con.execute(f"INSERT INTO {table_name} ({col_list}) SELECT {col_list} FROM _tmp_src")
                finally:
                    con.unregister("_tmp_src")

            _upsert_by_match_id("matches", matches_df)
            _upsert_by_match_id("deliveries", deliveries_df)

            # Create/refresh aggregate analytical views
            con.execute("""
                CREATE OR REPLACE VIEW player_batting_summary AS
                SELECT 
                    batter,
                    COUNT(DISTINCT match_id) as matches,
                    SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) as balls_faced,
                    SUM(batter_runs) as total_runs,
                    ROUND(SUM(batter_runs) * 100.0 / NULLIF(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END), 0), 2) as strike_rate,
                    SUM(is_wicket) as dismissals,
                    ROUND(SUM(batter_runs) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as average,
                    SUM(CASE WHEN batter_runs = 4 THEN 1 ELSE 0 END) as fours,
                    SUM(CASE WHEN batter_runs >= 6 THEN 1 ELSE 0 END) as sixes
                FROM deliveries
                GROUP BY batter
            """)

            con.execute("""
                CREATE OR REPLACE VIEW player_bowling_summary AS
                SELECT 
                    bowler,
                    bowler_type,
                    COUNT(DISTINCT match_id) as matches,
                    SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) as legal_balls,
                    ROUND(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) / 6.0, 1) as overs,
                    SUM(total_runs) as runs_conceded,
                    SUM(is_wicket) as wickets,
                    ROUND(SUM(total_runs) * 6.0 / NULLIF(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END), 0), 2) as economy,
                    ROUND(SUM(total_runs) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as bowling_average,
                    ROUND(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as strike_rate
                FROM deliveries
                GROUP BY bowler, bowler_type
            """)

            con.close()
            print("DuckDB multi-format sync and views complete!")

    return matches_df, deliveries_df

if __name__ == "__main__":
    extract_cricsheet_data()
