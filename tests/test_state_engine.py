"""
Unit tests for PitchIQ Stage 1:
- Canonical schema validation and deduplication hashing
- Format-aware MatchStateManager (T20, ODI, Test)
- Strike rotation, legal ball counting, and extra attribution
- Partnership and Fall-of-Wickets (FOW) tracking
- DuckDB relational schema migrations and table integrity
"""

import unittest
import os
import duckdb
from datetime import datetime

from pitchiq.data.schema import (
    CanonicalDelivery,
    CanonicalMatch,
    CanonicalInnings,
    CanonicalPlayer,
    CanonicalTeam,
    MatchEvent,
    MatchPrediction,
    AnalyticsSnapshot
)
from pitchiq.engine.state_engine import MatchStateManager
from pitchiq.data.database import DatabaseManager


class TestCanonicalSchemaAndStateEngine(unittest.TestCase):

    def test_01_canonical_delivery_hashing_and_deduplication(self):
        """Verifies deterministic SHA-256 event_id generation."""
        d1 = CanonicalDelivery(
            match_id="t20_ind_pak_2024",
            innings=1,
            over=3,
            ball=2,
            ball_seq=20,
            batter="Rohit Sharma",
            non_striker="Virat Kohli",
            bowler="Shaheen Afridi",
            runs_batter=4,
            runs_extras=0,
            total_runs=4,
            current_score=28,
            wickets=0,
            format="T20"
        )
        self.assertIsNotNone(d1.event_id)
        self.assertEqual(len(d1.event_id), 16, "event_id is a 16-character SHA-256 prefix")

        # Create another delivery with identical attributes
        d2 = CanonicalDelivery(
            match_id="t20_ind_pak_2024",
            innings=1,
            over=3,
            ball=2,
            ball_seq=20,
            batter="Rohit Sharma",
            non_striker="Virat Kohli",
            bowler="Shaheen Afridi",
            runs_batter=4,
            runs_extras=0,
            total_runs=4,
            current_score=28,
            wickets=0,
            format="T20"
        )
        self.assertEqual(d1.event_id, d2.event_id, "Identical deliveries must produce identical event_id")

    def test_02_t20_format_state_initialization(self):
        """Verifies T20 match rules (20 overs, powerplay phases)."""
        manager = MatchStateManager(
            match_id="m_t20_test",
            format="T20",
            team1="CSK",
            team2="MI"
        )
        self.assertEqual(manager.max_overs, 20)
        self.assertEqual(manager.format, "T20")
        self.assertEqual(manager.max_legal_balls, 120)

        # Verify phase progression
        manager.over = 3
        self.assertEqual(manager.get_phase(), "powerplay")
        manager.over = 10
        self.assertEqual(manager.get_phase(), "middle")
        manager.over = 18
        self.assertEqual(manager.get_phase(), "death")

    def test_03_odi_format_rules_and_phases(self):
        """Verifies ODI match rules (50 overs, P1/P2/P3 powerplays)."""
        manager = MatchStateManager(
            match_id="m_odi_test",
            format="ODI",
            team1="IND",
            team2="AUS"
        )
        self.assertEqual(manager.max_overs, 50)
        self.assertEqual(manager.format, "ODI")
        self.assertEqual(manager.max_legal_balls, 300)

        manager.over = 5
        self.assertEqual(manager.get_phase(), "powerplay_1")
        manager.over = 25
        self.assertEqual(manager.get_phase(), "powerplay_2")
        manager.over = 45
        self.assertEqual(manager.get_phase(), "powerplay_3")

    def test_04_test_format_rules_and_sessions(self):
        """Verifies Test match rules (unlimited overs, 3 daily sessions)."""
        manager = MatchStateManager(
            match_id="m_test_test",
            format="TEST",
            team1="ENG",
            team2="AUS"
        )
        self.assertIsNone(manager.max_overs)
        self.assertEqual(manager.format, "TEST")

        manager.over = 15
        self.assertEqual(manager.get_phase(), "session_1")
        manager.over = 45
        self.assertEqual(manager.get_phase(), "session_2")
        manager.over = 75
        self.assertEqual(manager.get_phase(), "session_3")

    def test_05_strike_rotation_and_legal_ball_counting(self):
        """Verifies cricket laws: strike rotation on odd runs and over ends."""
        manager = MatchStateManager(
            match_id="m_strike_test",
            format="T20",
            team1="RCB",
            team2="KKR"
        )

        # Ball 1: Single (odd run) -> strike rotates to Faf
        d1 = manager.process_delivery(
            batter="Virat Kohli",
            bowler="Mitchell Starc",
            non_striker="Faf du Plessis",
            runs_batter=1,
            extra_runs=0
        )
        self.assertEqual(d1.total_runs, 1)
        self.assertEqual(manager.striker, "Faf du Plessis")
        self.assertEqual(manager.non_striker, "Virat Kohli")
        self.assertEqual(manager.current_score, 1)
        self.assertEqual(manager.legal_balls, 1)
        self.assertEqual(manager.over, 0)
        self.assertEqual(manager.ball, 1)

        # Ball 2: Dot ball (even run) -> strike stays with Faf
        d2 = manager.process_delivery(
            batter=manager.striker,
            bowler="Mitchell Starc",
            non_striker=manager.non_striker,
            runs_batter=0,
            extra_runs=0
        )
        self.assertEqual(manager.striker, "Faf du Plessis")
        self.assertEqual(manager.legal_balls, 2)
        self.assertEqual(manager.ball, 2)

        # Ball 3: Boundary (4 runs) -> strike stays with Faf
        d3 = manager.process_delivery(
            batter=manager.striker,
            bowler="Mitchell Starc",
            non_striker=manager.non_striker,
            runs_batter=4,
            extra_runs=0
        )
        self.assertEqual(manager.striker, "Faf du Plessis")
        self.assertEqual(manager.legal_balls, 3)

        # Ball 4: Wide ball (+1 extra, illegal ball) -> no legal ball, strike does not change
        d4 = manager.process_delivery(
            batter=manager.striker,
            bowler="Mitchell Starc",
            non_striker=manager.non_striker,
            runs_batter=0,
            extra_runs=1,
            extra_type="wide"
        )
        self.assertFalse(d4.is_legal)
        self.assertEqual(manager.striker, "Faf du Plessis")
        self.assertEqual(manager.legal_balls, 3, "Wide should NOT advance legal ball count")
        self.assertEqual(manager.ball, 3)

        # Ball 5 (4th legal): 2 runs -> strike stays with Faf
        d5 = manager.process_delivery(
            batter=manager.striker,
            bowler="Mitchell Starc",
            non_striker=manager.non_striker,
            runs_batter=2,
            extra_runs=0
        )
        self.assertEqual(manager.striker, "Faf du Plessis")
        self.assertEqual(manager.legal_balls, 4)

        # Ball 6 (5th legal): 1 run -> strike rotates to Virat
        d6 = manager.process_delivery(
            batter=manager.striker,
            bowler="Mitchell Starc",
            non_striker=manager.non_striker,
            runs_batter=1,
            extra_runs=0
        )
        self.assertEqual(manager.striker, "Virat Kohli")
        self.assertEqual(manager.legal_balls, 5)

        # Ball 7 (6th legal, end of over): 0 runs -> end of over rotates strike to Faf
        d7 = manager.process_delivery(
            batter=manager.striker,
            bowler="Mitchell Starc",
            non_striker=manager.non_striker,
            runs_batter=0,
            extra_runs=0
        )
        self.assertEqual(manager.legal_balls, 6)
        self.assertEqual(manager.over, 1, "Completed over count should advance to 1")
        self.assertEqual(manager.ball, 0)
        self.assertEqual(manager.striker, "Faf du Plessis", "End of over rotates strike to non-striker")

    def test_06_wicket_and_partnership_tracking(self):
        """Verifies wicket processing, partnership reset, and FOW history."""
        manager = MatchStateManager(
            match_id="m_wicket_test",
            format="T20",
            team1="IND",
            team2="SA"
        )

        # 4 runs off bat
        manager.process_delivery(
            batter="Rohit Sharma",
            bowler="Keshav Maharaj",
            non_striker="Virat Kohli",
            runs_batter=4,
            extra_runs=0
        )
        self.assertEqual(manager.partnership_runs, 4)
        self.assertEqual(manager.partnership_balls, 1)

        # Wicket falls: Rohit caught
        manager.process_delivery(
            batter="Rohit Sharma",
            bowler="Keshav Maharaj",
            non_striker="Virat Kohli",
            runs_batter=0,
            extra_runs=0,
            is_wicket=True,
            wicket_kind="caught",
            dismissed_player="Rohit Sharma"
        )
        self.assertEqual(manager.wickets, 1)
        self.assertEqual(len(manager.fall_of_wickets), 1)
        fow = manager.fall_of_wickets[0]
        self.assertEqual(fow["player"], "Rohit Sharma")
        self.assertEqual(fow["score"], 4)
        self.assertEqual(fow["wicket"], 1)

        # Partnership should reset for new batter
        self.assertEqual(manager.partnership_runs, 0)
        self.assertEqual(manager.partnership_balls, 0)

    def test_08_mcc_laws_strike_rotation_and_extras(self):
        """Verifies MCC Laws 18, 21, 22: byes/leg-byes, no-balls with byes, and run-outs."""
        manager = MatchStateManager(
            match_id="m_mcc_laws",
            format="T20",
            team1="IND",
            team2="AUS"
        )
        manager.striker = "Rohit Sharma"
        manager.non_striker = "Shubman Gill"

        # 1. Bye single: 1 bye extra -> legal ball advances, 0 runs to batter, 0 to bowler, strike rotates!
        d1 = manager.process_delivery(
            batter=manager.striker,
            bowler="PJ Cummins",
            runs_batter=0,
            extra_runs=1,
            extra_type="bye"
        )
        self.assertTrue(d1.is_legal)
        self.assertEqual(manager.current_score, 1)
        self.assertEqual(manager.legal_balls, 1)
        self.assertEqual(manager.striker, "Shubman Gill", "1 bye must rotate strike to non-striker")
        self.assertEqual(manager.batting_scorecard["Rohit Sharma"]["runs"], 0)
        self.assertEqual(manager.batting_scorecard["Rohit Sharma"]["balls"], 1)
        self.assertEqual(manager.bowling_scorecard["PJ Cummins"]["runs_conceded"], 0, "Byes are not charged to bowler")

        # 2. Leg-bye 2 runs: 2 leg-byes -> legal ball advances, strike DOES NOT rotate (even physical runs)
        d2 = manager.process_delivery(
            batter=manager.striker,
            bowler="PJ Cummins",
            runs_batter=0,
            extra_runs=2,
            extra_type="legbye"
        )
        self.assertTrue(d2.is_legal)
        self.assertEqual(manager.current_score, 3)
        self.assertEqual(manager.legal_balls, 2)
        self.assertEqual(manager.striker, "Shubman Gill", "2 legbyes must NOT rotate strike")
        self.assertEqual(manager.bowling_scorecard["PJ Cummins"]["runs_conceded"], 0)

        # 3. No-ball with 1 run off bat: illegal ball, 1 noball penalty charged to bowler + 1 run to batter.
        # Batter ran 1 run -> strike rotates!
        d3 = manager.process_delivery(
            batter=manager.striker,
            bowler="PJ Cummins",
            runs_batter=1,
            extra_runs=1,
            extra_type="noball"
        )
        self.assertFalse(d3.is_legal)
        self.assertEqual(manager.current_score, 5) # 3 + 1 + 1 = 5
        self.assertEqual(manager.legal_balls, 2, "No-ball does not advance legal balls")
        self.assertEqual(manager.striker, "Rohit Sharma", "1 run off bat on no-ball rotates strike")
        self.assertEqual(manager.bowling_scorecard["PJ Cummins"]["runs_conceded"], 2, "Noball extra + batter run charged to bowler")

        # 4. Run out of non-striker: dismissed player is non-striker (Shubman Gill), replaced by Virat Kohli
        d4 = manager.process_delivery(
            batter=manager.striker,
            bowler="PJ Cummins",
            runs_batter=0,
            extra_runs=0,
            is_wicket=True,
            wicket_kind="run out",
            dismissed_player="Shubman Gill",
            new_batter="Virat Kohli"
        )
        self.assertEqual(manager.wickets, 1)
        self.assertEqual(manager.striker, "Rohit Sharma", "Striker remains striker when non-striker is run out")
        self.assertEqual(manager.non_striker, "Virat Kohli", "New batter takes non-striker's place")
        self.assertEqual(manager.bowling_scorecard["PJ Cummins"]["wickets"], 0, "Run out is not credited to bowler")

    def test_09_test_match_dynamics_and_remaining_balls(self):
        """Verifies Test match session progression and accurate remaining ball calculations."""
        manager = MatchStateManager(
            match_id="m_test_dynamics",
            format="TEST",
            team1="ENG",
            team2="AUS",
            day=3,
            session=2,
            scheduled_overs_per_day=90
        )
        # Day 3, Session 2
        manager.over = 45 # halfway through day 3
        self.assertEqual(manager.get_phase(), "session_2")

        # Balls remaining:
        # Day 3 has 45 overs left. Days 4 and 5 have 90 each. Total overs left = 45 + 180 = 225 overs = 1,350 balls
        balls_remaining = manager.get_balls_remaining()
        self.assertEqual(balls_remaining, 1350)

        # Update to Day 5, Session 3, with scheduled 20 overs remaining
        manager.update_day_session(day=5, session=3, scheduled_overs_remaining=20)
        self.assertEqual(manager.get_phase(), "session_3")
        self.assertEqual(manager.get_balls_remaining(), 120, "20 overs remaining must equal 120 balls")

    def test_07_database_manager_migrations(self):
        """Verifies DuckDB schema migrations create all 11 tables and 3 views."""
        test_db_path = os.path.join(os.path.dirname(__file__), "test_stage1_migration.duckdb")
        if os.path.exists(test_db_path):
            try:
                os.remove(test_db_path)
            except Exception:
                pass

        try:
            db = DatabaseManager(db_path=test_db_path)
            db.init_database()

            conn = db.get_read_connection()
            tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
            conn.close()

            expected_tables = [
                "providers", "matches", "teams", "players", "innings",
                "deliveries", "batting_statistics", "bowling_statistics",
                "match_events", "predictions", "analytics_snapshots"
            ]
            for t in expected_tables:
                self.assertIn(t, tables, f"Expected table '{t}' in DuckDB schema")

            # Check views
            self.assertIn("v_match_summary", tables)
            self.assertIn("v_delivery_details", tables)
            self.assertIn("v_player_form", tables)

        finally:
            if os.path.exists(test_db_path):
                try:
                    os.remove(test_db_path)
                except Exception:
                    pass

    def test_08_non_striker_run_out_and_dismissal_crossing_rules(self):
        """Verifies non-striker run-out, caught-no-cross (MCC Law 18.11), and end-of-over interaction."""
        m = MatchStateManager(match_id="m_laws_1", format="T20")
        m.striker = "Rohit"
        m.non_striker = "Gill"

        # Non-striker backed up too far -> run out without crossing
        m.process_delivery(
            batter="Rohit",
            non_striker="Gill",
            bowler="Starc",
            runs_batter=0,
            is_wicket=True,
            wicket_kind="run out",
            dismissed_player="Gill",
            new_batter="Kohli",
        )
        self.assertEqual(m.striker, "Rohit")
        self.assertEqual(m.non_striker, "Kohli")
        self.assertEqual(m.bowling_scorecard["Starc"]["wickets"], 0, "Run-out must not credit bowler")
        self.assertTrue(m.batting_scorecard["Gill"]["is_out"])

        # Striker & non-striker cross for 1 run, then Kohli (former non-striker) is run out going for 2nd
        m.process_delivery(
            batter="Rohit",
            non_striker="Kohli",
            bowler="Starc",
            runs_batter=1,
            is_wicket=True,
            wicket_kind="run out",
            dismissed_player="Kohli",
            new_batter="Surya",
        )
        # After 1 completed run, Kohli became striker-end and was replaced by Surya; Rohit is at non-striker
        self.assertEqual(m.striker, "Surya")
        self.assertEqual(m.non_striker, "Rohit")

        # MCC Law 18.11: Caught dismissal does NOT cross even if batters crossed mid-air
        m.process_delivery(
            batter="Surya",
            non_striker="Rohit",
            bowler="Starc",
            runs_batter=1,
            is_wicket=True,
            wicket_kind="caught",
            dismissed_player="Surya",
            new_batter="Pant",
        )
        self.assertEqual(m.striker, "Pant")
        self.assertEqual(m.non_striker, "Rohit")
        self.assertEqual(m.bowling_scorecard["Starc"]["wickets"], 1)

    def test_09_noball_with_byes_wides_with_runs_and_over_end_strike(self):
        """Verifies no-ball+byes/leg-byes, wides with completed runs, and 6th-ball odd-run strike."""
        m = MatchStateManager(match_id="m_laws_2", format="T20")
        m.striker = "A"
        m.non_striker = "B"

        # 1. No-ball + 1 bye (total extras = 2: 1 nb + 1 bye); odd physical run swaps A and B
        m.process_delivery(batter="A", non_striker="B", bowler="Bowler1", runs_batter=0, extra_runs=2, extra_type="noball+bye")
        self.assertEqual(m.legal_balls, 0)
        self.assertEqual(m.current_score, 2)
        self.assertEqual(m.extras["noball"], 1)
        self.assertEqual(m.extras["bye"], 1)
        self.assertEqual(m.bowling_scorecard["Bowler1"]["runs_conceded"], 1, "Bye on no-ball is not charged to bowler")
        self.assertEqual(m.striker, "B")
        self.assertEqual(m.non_striker, "A")

        # 2. Wide + 1 completed run (total extras = 2: 2 wides); odd physical run swaps B and A back
        m.process_delivery(batter="B", non_striker="A", bowler="Bowler1", runs_batter=0, extra_runs=2, extra_type="wide")
        self.assertEqual(m.legal_balls, 0)
        self.assertEqual(m.current_score, 4)
        self.assertEqual(m.extras["wide"], 2)
        self.assertEqual(m.bowling_scorecard["Bowler1"]["runs_conceded"], 3)
        self.assertEqual(m.batting_scorecard["B"]["balls"], 0, "Wide does not count as ball faced")
        self.assertEqual(m.striker, "A")
        self.assertEqual(m.non_striker, "B")

        # 3. Complete 6 legal balls, finishing with 1 run on 6th ball -> double swap keeps A on strike!
        for i in range(5):
            m.process_delivery(batter=m.striker, non_striker=m.non_striker, bowler="Bowler1", runs_batter=0)
        self.assertEqual(m.striker, "A")
        m.process_delivery(batter=m.striker, non_striker=m.non_striker, bowler="Bowler1", runs_batter=1)
        self.assertEqual(m.over, 1)
        self.assertEqual(m.ball, 0)
        self.assertEqual(m.striker, "A", "1 run on 6th ball + over-end swap keeps A on strike")
        self.assertEqual(m.non_striker, "B")

    def test_10_innings_transition_test_sessions_and_scorecard_reconciliation(self):
        """Verifies innings transition, Test session auto-calculation, and full scorecard reconciliation."""
        m = MatchStateManager(match_id="m_reconcile", format="T20", team1="IND", team2="ENG")
        m.process_delivery(batter="Open1", non_striker="Open2", bowler="Fast1", runs_batter=4)
        m.process_delivery(batter="Open1", non_striker="Open2", bowler="Fast1", runs_batter=0, extra_runs=1, extra_type="legbye")
        m.process_delivery(batter="Open1", non_striker="Open2", bowler="Fast1", runs_batter=0, extra_runs=2, extra_type="wide")
        m.process_delivery(
            batter="Open1",
            non_striker="Open2",
            bowler="Fast1",
            runs_batter=0,
            is_wicket=True,
            wicket_kind="bowled",
            dismissed_player="Open1",
            new_batter="Bat3",
        )
        sc1 = m.get_full_scorecard()["innings"][0]
        bat_runs = sum(row["runs"] for row in sc1["batting"])
        self.assertEqual(sc1["total_runs"], bat_runs + sc1["extras"]["total"])
        bowl_runs = sum(row["runs_conceded"] for row in sc1["bowling"])
        self.assertEqual(sc1["total_runs"], bowl_runs + sc1["extras"]["bye"] + sc1["extras"]["legbye"])
        self.assertEqual(len(sc1["fall_of_wickets"]), sc1["wickets"])

        # Transition to innings 2
        m.start_next_innings()
        self.assertEqual(m.innings, 2)
        self.assertEqual(m.target, 8)
        self.assertEqual(m.current_score, 0)
        self.assertEqual(m.wickets, 0)
        full = m.get_full_scorecard()
        self.assertEqual(len(full["innings"]), 2)
        self.assertEqual(full["innings"][0]["total_runs"], 7)

        # Test match auto-session calculation when session is None
        tm = MatchStateManager(match_id="m_test_sess", format="TEST")
        tm.over = 10
        self.assertEqual(tm.get_phase(), "session_1")
        tm.over = 40
        self.assertEqual(tm.get_phase(), "session_2")
        tm.over = 75
        self.assertEqual(tm.get_phase(), "session_3")


if __name__ == "__main__":
    unittest.main()
