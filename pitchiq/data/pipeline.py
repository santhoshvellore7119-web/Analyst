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
CRICSHEET_IPL_URL = "https://cricsheet.org/downloads/ipl_json.zip"

def download_cricsheet_data(force: bool = False) -> str:
    """Downloads Cricsheet IPL JSON zip archive if not present on disk."""
    raw_dir = os.path.dirname(RAW_ZIP_PATH)
    os.makedirs(raw_dir, exist_ok=True)
    if os.path.exists(RAW_ZIP_PATH) and not force:
        print(f"Cricsheet archive already present at: {RAW_ZIP_PATH}")
        return RAW_ZIP_PATH

    print(f"Downloading Cricsheet IPL dataset from {CRICSHEET_IPL_URL}...")
    import urllib.request
    req = urllib.request.Request(CRICSHEET_IPL_URL, headers={"User-Agent": "PitchIQ/0.1.0"})
    with urllib.request.urlopen(req) as resp, open(RAW_ZIP_PATH, "wb") as out_f:
        out_f.write(resp.read())
    print(f"Downloaded Cricsheet archive ({os.path.getsize(RAW_ZIP_PATH):,} bytes) to {RAW_ZIP_PATH}")
    return RAW_ZIP_PATH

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
                b_style = str(row.get('battingStyles', '')).lower()
                bow_style = str(row.get('bowlingStyles', '')).lower()
                role = str(row.get('playingRoles', '')).lower()

                hand = "RHB"
                if "left" in b_style:
                    hand = "LHB"

                bowler_type = "Pace"
                if any(k in bow_style for k in ['spin', 'orthodox', 'break', 'googly', 'chinaman']):
                    if "left" in bow_style:
                        bowler_type = "Left-arm Spin"
                    elif "leg" in bow_style:
                        bowler_type = "Leg-spin"
                    else:
                        bowler_type = "Off-spin"
                elif "left" in bow_style:
                    bowler_type = "Left-arm Pace"
                elif "right" in bow_style:
                    bowler_type = "Right-arm Pace"

                info = {
                    "hand": hand,
                    "bowler_type": bowler_type,
                    "role": role if role != 'nan' else "Player",
                    "original_name": name
                }
                if name:
                    player_lookup[normalize_name(name)] = info
                if long_name:
                    player_lookup[normalize_name(long_name)] = info
        except Exception as e:
            print(f"Warning loading player metadata: {e}")
    return player_lookup

def classify_bowler_type_fallback(bowler_name: str, lookup: dict) -> str:
    norm = normalize_name(bowler_name)
    if norm in lookup:
        return lookup[norm]["bowler_type"]
    
    # Common known players heuristic fallback
    spinners = {
        "rashid khan": "Leg-spin", "ys chahal": "Leg-spin", "yuzvendra chahal": "Leg-spin",
        "kuldeep yadav": "Left-arm Spin", "ra jadeja": "Left-arm Spin", "ravindra jadeja": "Left-arm Spin",
        "r ashwin": "Off-spin", "ravichandran ashwin": "Off-spin", "sp narine": "Off-spin",
        "sunil narine": "Off-spin", "ar patel": "Left-arm Spin", "axar patel": "Left-arm Spin",
        "varun chakravarthy": "Leg-spin", "aditya tare": "Off-spin", "m theekshana": "Off-spin",
        "krunal pandya": "Left-arm Spin", "washington sundar": "Off-spin", "moeen ali": "Off-spin"
    }
    left_arm_pacers = {
        "ta boult": "Left-arm Pace", "trent boult": "Left-arm Pace", "arshdeep singh": "Left-arm Pace",
        "t natarajan": "Left-arm Pace", "ma starc": "Left-arm Pace", "mitchell starc": "Left-arm Pace",
        "khaleel ahmed": "Left-arm Pace", "mustafizur rahman": "Left-arm Pace", "sam curran": "Left-arm Pace"
    }
    for k, v in spinners.items():
        if k in norm:
            return v
    for k, v in left_arm_pacers.items():
        if k in norm:
            return v
    return "Right-arm Pace"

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

def extract_cricsheet_data(max_matches: int = None):
    """
    Parses Cricsheet JSON matches from ZIP.
    Extracts matches table, deliveries table, and point-in-time features.
    """
    if not os.path.exists(RAW_ZIP_PATH):
        print(f"Archive not found at {RAW_ZIP_PATH}, initiating automated download...")
        download_cricsheet_data()

    print(f"Opening Cricsheet archive: {RAW_ZIP_PATH}")
    player_lookup = build_player_metadata_lookup()

    matches = []
    deliveries = []

    with zipfile.ZipFile(RAW_ZIP_PATH, 'r') as z:
        file_list = [f for f in z.namelist() if f.endswith('.json')]
        if max_matches:
            file_list = file_list[:max_matches]
        total_files = len(file_list)
        print(f"Parsing {total_files} matches...")

        for idx, fname in enumerate(file_list):
            if idx > 0 and idx % 200 == 0:
                print(f"  Processed {idx}/{total_files} matches ({len(deliveries)} deliveries)...")
            try:
                raw = z.read(fname)
                data = json.loads(raw)
            except Exception:
                continue

            info = data.get("info", {})
            match_id = os.path.splitext(os.path.basename(fname))[0]
            season_str = str(info.get("season", "Unknown"))
            # clean season e.g. "2020/21" -> "2020", "2024" -> "2024"
            season_year = int(season_str[:4]) if season_str[:4].isdigit() else 2020

            dates = info.get("dates", ["2020-01-01"])
            match_date = dates[0] if dates else "2020-01-01"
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

            target_runs = (inn_scores.get(1, {}).get("score", 0) + 1) if len(innings_list) > 1 else 0

            matches.append({
                "match_id": match_id,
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

                        # Game situation BEFORE this ball
                        balls_remaining = max(0, 120 - legal_balls)
                        crr = (current_score / (legal_balls / 6.0)) if legal_balls > 0 else 0.0
                        
                        target = target_runs if inn_num == 2 else 0
                        runs_needed = max(0, target - current_score) if inn_num == 2 else 0
                        rrr = (runs_needed / (balls_remaining / 6.0)) if (inn_num == 2 and balls_remaining > 0) else 0.0

                        # Batter & Bowler canonical characteristics
                        b_hand = classify_batter_hand_fallback(batter, player_lookup)
                        bw_type = classify_bowler_type_fallback(bowler, player_lookup)

                        # Outcome class for ML model:
                        # 0: dot, 1: 1 run, 2: 2 runs, 3: 3 runs, 4: 4 runs, 6: 6 runs, 7: wicket, 8: extra/other
                        outcome_class = 0
                        if is_wicket:
                            outcome_class = 7
                        elif is_wide or is_noball or extra_runs > 0:
                            outcome_class = 8
                        elif batter_runs == 0:
                            outcome_class = 0
                        elif batter_runs == 1:
                            outcome_class = 1
                        elif batter_runs == 2:
                            outcome_class = 2
                        elif batter_runs == 3:
                            outcome_class = 3
                        elif batter_runs == 4:
                            outcome_class = 4
                        elif batter_runs >= 6:
                            outcome_class = 6
                        else:
                            outcome_class = 1

                        deliveries.append({
                            "match_id": match_id,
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

                        # State update AFTER this ball
                        current_score += total_runs
                        if is_wicket:
                            wickets_fallen += 1
                        if is_legal:
                            legal_balls += 1

    matches_df = pd.DataFrame(matches)
    deliveries_df = pd.DataFrame(deliveries)

    print(f"Extraction complete! Matches: {len(matches_df)}, Deliveries: {len(deliveries_df)}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    matches_parquet = os.path.join(PROCESSED_DIR, "matches.parquet")
    deliveries_parquet = os.path.join(PROCESSED_DIR, "deliveries.parquet")

    matches_df.to_parquet(matches_parquet, index=False)
    deliveries_df.to_parquet(deliveries_parquet, index=False)
    print(f"Saved Parquet files to {PROCESSED_DIR}")

    # Build DuckDB database
    print(f"Creating DuckDB database at {DUCKDB_PATH}...")
    con = duckdb.connect(DUCKDB_PATH)
    con.execute("CREATE OR REPLACE TABLE matches AS SELECT * FROM read_parquet(?)", [matches_parquet])
    con.execute("CREATE OR REPLACE TABLE deliveries AS SELECT * FROM read_parquet(?)", [deliveries_parquet])
    
    # Pre-create indexes and aggregates for high-speed query engine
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
    print("DuckDB views and tables successfully initialized!")
    return matches_df, deliveries_df

if __name__ == "__main__":
    extract_cricsheet_data()
