"""
PitchIQ AI Cricket Analyst Copilot
Integrates local Ollama AI (Claude Code / Qwen / Llama) with PitchIQ's
statistical simulation models, empirical Bayes matchups, and historical analytics
to generate real-time broadcast commentary, tactical field setups, and executive briefs.
"""

import os
import json
import time
import urllib.request
import urllib.error
from typing import Dict, Any, Optional, List

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")


class AICricketCopilot:
    """Manages AI-driven tactical analysis and live ball-by-ball commentary."""

    def __init__(self):
        self.is_ollama_available = False
        self.available_models: List[str] = []
        self.active_model = OLLAMA_MODEL
        self._check_ollama()

    def _check_ollama(self) -> bool:
        """Checks if local Ollama daemon is responsive and discovers installed models."""
        from pitchiq.engine.ai_provider import check_ollama_health
        res = check_ollama_health()
        self.available_models = res.get("models", [])
        self.is_ollama_available = bool(res.get("available"))
        if res.get("active_model"):
            self.active_model = res["active_model"]
        return self.is_ollama_available

    def query_ollama(self, prompt: str, system: Optional[str] = None, timeout: float = 4.0) -> Optional[str]:
        """Queries configured local Ollama instance with timeout safety."""
        from pitchiq.engine.ai_provider import generate_text, resolve_llm_config
        cfg = resolve_llm_config(provider="ollama", model=self.active_model)
        txt, _ = generate_text(prompt, system=system, config=cfg, timeout=timeout, max_tokens=220, temperature=0.4)
        return txt

    def generate_ball_commentary(self, delivery_data: Dict[str, Any], sim_data: Optional[Dict[str, Any]] = None) -> str:
        """Generates dynamic broadcast commentary for a single delivery."""
        if sim_data is None:
            sim_data = {}
        striker = delivery_data.get("batter", "Batter")
        bowler = delivery_data.get("bowler", "Bowler")
        runs = delivery_data.get("runs_batter", 0)
        extras = delivery_data.get("runs_extras", 0)
        is_wicket = delivery_data.get("is_wicket", False)
        wicket_kind = delivery_data.get("wicket_kind", "out")
        over = delivery_data.get("over", 0)
        ball = delivery_data.get("ball", 1)
        raw_speed = delivery_data.get("speed_kmh") or delivery_data.get("live_speed_kmh")
        speed_note = f" at {float(raw_speed):.1f} km/h" if raw_speed and float(raw_speed) > 0 else ""
        win_p = round(float(sim_data.get("win_probability", 0.5)) * 100, 1)

        if is_wicket:
            action = f"WICKET! {striker} is {wicket_kind}! Big breakthrough for {bowler}{speed_note}!"
            analysis = f"Win probability drops sharply to {win_p}%. Pressure shifts completely to the batting side."
        elif runs == 6:
            action = f"SIX! Massive blow from {striker}! Sits back and launches the delivery{speed_note} over the boundary rope."
            analysis = f"Crucial momentum shift. Win probability rises to {win_p}%."
        elif runs == 4:
            action = f"FOUR! Superb timing from {striker}, cracking the delivery off {bowler}{speed_note} through the vacant gap."
            analysis = f"Calculated aggression. Pressure metric relaxes as run rate climbs."
        elif runs == 0 and extras == 0:
            action = f"Dot ball. {bowler} hits a disciplined hard length{speed_note}. {striker} defends cautiously."
            analysis = f"Pressure index builds. Required rate nudging upward."
        else:
            total = runs + extras
            action = f"{total} run{'s' if total > 1 else ''}. Pushed into the outfield by {striker} off {bowler}{speed_note}."
            analysis = f"Steady rotation of strike. Win probability stable at {win_p}%."

        return f"{over}.{ball}: {action} {analysis}"

    def _gather_match_and_player_evidence(
        self,
        state: Dict[str, Any],
        user_query: Optional[str],
    ) -> Dict[str, Any]:
        """Collects verifiable statistics from active Coach Report, SQLite academy records, and DuckDB."""
        from pitchiq.engine.coach_report import generate_scouting_dossier
        from pitchiq.engine.research_engine import research_engine

        query_txt = str(user_query or "").strip()
        query_low = query_txt.lower()
        sources_used: List[str] = []
        facts: List[str] = []
        sample_balls = 0

        striker = state.get("batter") or state.get("striker") or ""
        bowler = state.get("bowler") or ""
        if striker in ("Striker", "Batter", "New Batter", "--"):
            striker = ""
        if bowler in ("Bowler", "--"):
            bowler = ""

        # Resolve target player name from query against active/saved players or capitalized spans
        target_player = str(state.get("focus_player") or "").strip()
        coach_rep = state.get("active_coach_report") or {}
        if not target_player and coach_rep.get("ready"):
            for b_row in coach_rep.get("batting_report", []):
                bname = str(b_row.get("batter") or "")
                if bname and bname.lower() in query_low:
                    target_player = bname
                    break
            if not target_player:
                for bw_row in coach_rep.get("bowling_report", []):
                    bwname = str(bw_row.get("bowler") or "")
                    if bwname and bwname.lower() in query_low:
                        target_player = bwname
                        break
        if not target_player:
            target_player = striker

        # 1. Active match Coach Report facts (if present)
        if coach_rep.get("ready"):
            sources_used.append("ACTIVE_MATCH_REPORT")
            ov = coach_rep.get("match_overview") or {}
            sample_balls = max(sample_balls, int(ov.get("deliveries_analyzed") or 0))
            for rec in (coach_rep.get("recommendations") or [])[:3]:
                facts.append(rec)
            for b_row in coach_rep.get("batting_report", []):
                if target_player and target_player.lower() in str(b_row.get("batter", "")).lower():
                    pvs = b_row.get("pace_vs_spin") or {}
                    if "spin" in query_low and "Spin" in pvs:
                        sp = pvs["Spin"]
                        facts.append(
                            f"Active match ({b_row['batter']} vs Spin): {sp['runs']} off {sp['balls']} balls "
                            f"({sp['strike_rate']} SR, {sp['dot_pct']}% dots, {sp['outs']} outs)."
                        )
                    elif "pace" in query_low and "Pace" in pvs:
                        pc = pvs["Pace"]
                        facts.append(
                            f"Active match ({b_row['batter']} vs Pace): {pc['runs']} off {pc['balls']} balls "
                            f"({pc['strike_rate']} SR, {pc['dot_pct']}% dots, {pc['outs']} outs)."
                        )
                    else:
                        facts.append(
                            f"Active match ({b_row['batter']}): {b_row['runs']} off {b_row['balls']} balls "
                            f"(SR {b_row['strike_rate']}, Dot% {b_row['dot_pct']}%)."
                        )

        # 2. Multi-match grassroots scouting dossier (SQLite WAL) + Historical archive (DuckDB)
        candidate_query = target_player
        if not candidate_query and query_txt:
            # Extract non-stopword capitalized tokens or pairs from query (e.g. "Player One" or "Kohli")
            import re
            caps = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{1,20}(?:\s+[A-Z][a-zA-Z0-9_-]{1,20})?\b", query_txt)
            stop = {"Why", "What", "How", "Where", "When", "Who", "Which", "Is", "Suggest", "Give", "Tell", "Analyze"}
            filtered_caps = [c for c in caps if c.split()[0] not in stop]
            if filtered_caps:
                candidate_query = filtered_caps[0]

        if candidate_query:
            dossier = generate_scouting_dossier(player=candidate_query)
            if dossier.get("ready"):
                acad = dossier.get("academy_summary") or {}
                if acad.get("batting"):
                    sources_used.append("SQLITE_ACADEMY_RECORDS")
                    ab = acad["batting"]
                    sample_balls = max(sample_balls, int(ab.get("balls") or 0))
                    pvs = ab.get("pace_vs_spin") or {}
                    if "spin" in query_low and "Spin" in pvs:
                        sp = pvs["Spin"]
                        facts.append(
                            f"Academy records ({candidate_query} vs Spin): {sp['runs']} runs off {sp['balls']} balls "
                            f"({sp['strike_rate']} SR, {sp['dot_pct']}% dots, {sp['dismissals']} outs)."
                        )
                    elif "pace" in query_low and "Pace" in pvs:
                        pc = pvs["Pace"]
                        facts.append(
                            f"Academy records ({candidate_query} vs Pace): {pc['runs']} runs off {pc['balls']} balls "
                            f"({pc['strike_rate']} SR, {pc['dot_pct']}% dots, {pc['dismissals']} outs)."
                        )
                    else:
                        facts.append(
                            f"Academy records ({candidate_query}): {ab['runs']} runs / {ab['balls']} balls across "
                            f"{acad['matches_matched']} matches (SR {ab['strike_rate']}, Dot% {ab['dot_pct']}%)."
                        )
                    if ab.get("dismissal_modes"):
                        top_m, top_c = max(ab["dismissal_modes"].items(), key=lambda kv: kv[1])
                        facts.append(f"Most frequent academy dismissal: {top_m} ({top_c}x).")

                hist = dossier.get("historical_archive") or {}
                if hist.get("found") and hist.get("batting"):
                    sources_used.append("DUCKDB_CRICSHEET")
                    hb = hist["batting"]
                    sample_balls = max(sample_balls, int(hb.get("balls") or 0))
                    hpvs = hb.get("pace_vs_spin") or {}
                    if "spin" in query_low and "Spin" in hpvs:
                        sp = hpvs["Spin"]
                        facts.append(
                            f"Cricsheet archive ({hist['player']} vs Spin): {sp['runs']} off {sp['balls']} balls "
                            f"(SR {sp['strike_rate']}, Dot% {sp['dot_pct']}%, {sp['dismissals']} outs)."
                        )
                    elif "pace" in query_low and "Pace" in hpvs:
                        pc = hpvs["Pace"]
                        facts.append(
                            f"Cricsheet archive ({hist['player']} vs Pace): {pc['runs']} off {pc['balls']} balls "
                            f"(SR {pc['strike_rate']}, Dot% {pc['dot_pct']}%, {pc['dismissals']} outs)."
                        )
                    else:
                        facts.append(
                            f"Cricsheet archive ({hist['player']}): {hb['runs']} runs / {hb['balls']} balls "
                            f"(SR {hb['strike_rate']}, Dot% {hb['dot_pct']}%, {hb['dismissals']} outs)."
                        )

        # 3. Direct Batter vs Bowler Empirical Bayes matchup if both known
        if striker and bowler and research_engine.is_ready():
            mu = research_engine.get_empirical_bayes_matchup(striker, bowler)
            if mu.get("found"):
                sources_used.append("EMPIRICAL_BAYES_MATCHUP")
                facts.append(
                    f"Head-to-head ({mu['batter']} vs {mu['bowler']}): {mu['runs_scored']} runs / {mu['balls_faced']} balls, "
                    f"{mu['dismissals']} outs (raw SR {mu['raw_strike_rate']}, shrunk SR {mu['shrunk_strike_rate']})."
                )

        # 4. Schema-aware / NL-SQL DuckDB lookup for arbitrary analytical questions
        if query_txt and research_engine.is_ready() and any(
            k in query_low for k in ("top ", "most ", "best ", "economy", "death", "powerplay", "venue", "wankhede", "chepauk", "chinnaswamy", "eden", "spin", "pace")
        ):
            from pitchiq.engine.nl_query import query_engine
            qres = query_engine.smart_query(query_txt, llm_config=state.get("_llm_config"))
            if qres.get("success") and qres.get("data"):
                sources_used.append(str(qres.get("sql_engine") or "DUCKDB_NL_SQL"))
                for row in qres["data"][:3]:
                    row_summary = ", ".join(f"{k}={v}" for k, v in list(row.items())[:5] if v != "")
                    if row_summary:
                        facts.append(f"SQL lookup: {row_summary}")

        # Deduplicate preserving order
        seen = set()
        unique_facts = []
        for f in facts:
            if f not in seen:
                seen.add(f)
                unique_facts.append(f)

        return {
            "evidence_facts": unique_facts,
            "sources_used": sorted(set(sources_used)),
            "sample_balls": sample_balls,
            "target_player": target_player or candidate_query or None,
        }

    def get_tactical_copilot_advice(
        self,
        state: Dict[str, Any],
        user_query: Optional[str] = None,
        llm_config: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """
        Produces data-grounded tactical and coaching answers combining live match state,
        recorded SQLite academy deliveries, Coach Report findings, and DuckDB archives.
        """
        from pitchiq.engine.ai_provider import generate_text, get_provider_status

        score = state.get("current_score", 0)
        wickets = state.get("wickets", 0)
        over = state.get("over", 0)
        ball = state.get("ball", 1)
        target = state.get("target", 0)
        crr = float(state.get("crr", 0.0) or 0.0)
        rrr = float(state.get("rrr", 0.0) or 0.0)
        striker = state.get("batter") or state.get("striker") or "Striker"
        bowler = state.get("bowler") or "Bowler"
        phase = state.get("phase", "middle")

        enriched_state = dict(state)
        if llm_config:
            enriched_state["_llm_config"] = llm_config
        ev = self._gather_match_and_player_evidence(enriched_state, user_query)
        evidence_facts = ev["evidence_facts"]
        evidence_block = " | ".join(evidence_facts) if evidence_facts else "No recorded historical/match samples matched yet."

        prompt = (
            f"Cricket context: Score {score}/{wickets} in over {over}.{ball}. Target: {target}. "
            f"CRR: {crr}, RRR: {rrr}. Striker: {striker}, Bowler: {bowler}, Phase: {phase}.\n"
            f"Verified match & player data: {evidence_block}\n"
            f"Coach/Analyst question: {user_query or 'Provide tactical recommendation grounded strictly in the verified data.'}"
        )
        system_prompt = (
            "You are PitchIQ's Data-Grounded Cricket Coach & Analyst. Answer in 2-3 concise sentences "
            "citing ONLY the verified numbers above. Never invent unseen percentages or speeds."
        )

        llm_response = None
        llm_meta: Dict[str, Any] = {"provider": "grounded_rule_engine", "model": "PitchIQ Grounded Engine", "used_llm": False}
        prov_status = get_provider_status(llm_config)
        if prov_status.get("is_llm_available"):
            llm_response, llm_meta = generate_text(prompt, system=system_prompt, config=llm_config, timeout=6.0, max_tokens=260, temperature=0.3)

        if not llm_response:
            state_summary = (
                f"Match state {score}/{wickets} ({over}.{ball} ov, phase: {phase}, CRR {crr}"
                + (f", RRR {rrr} chasing {target}" if target and target > 0 else "")
                + ")."
            )
            if evidence_facts:
                llm_response = f"{state_summary} Recorded evidence: {' '.join(evidence_facts[:3])}"
            elif target and rrr > 0:
                delta = round(rrr - crr, 2)
                tempo_note = f"chasing side trails required rate by {delta} RPO" if delta > 0 else f"chasing side leads required rate by {abs(delta)} RPO"
                llm_response = (
                    f"{state_summary} Currently {tempo_note}. Record additional tagged deliveries or load a saved match "
                    f"for player Pace/Spin and zone breakdowns."
                )
            else:
                llm_response = (
                    f"{state_summary} No prior player-specific deliveries recorded yet for {striker} or {bowler}; "
                    f"log ball-by-ball outcomes with shot zones or bowler styles to unlock data-backed weakness analysis."
                )

        if evidence_facts:
            key_rec = evidence_facts[0]
        elif phase == "powerplay" or int(over or 0) < 6:
            key_rec = f"Powerplay phase ({over}.{ball}): monitor boundary leak zones via tagged deliveries."
        else:
            key_rec = f"Current phase ({phase}): track dot% and matchup runs vs {striker}."

        return {
            "query": user_query or "Tactical situation assessment",
            "tactical_advice": llm_response,
            "engine": (
                f"{str(llm_meta.get('provider', 'llm')).title()} ({llm_meta.get('model')}) [Data-Grounded]"
                if llm_meta.get("used_llm")
                else "PitchIQ Grounded Evidence Engine"
            ),
            "timestamp": time.strftime("%H:%M:%S UTC"),
            "key_recommendation": key_rec,
            "evidence_facts": evidence_facts,
            "evidence_sources": ev["sources_used"] or ["LIVE_MATCH_STATE"],
            "sample_balls": ev["sample_balls"],
        }

    def synthesize_match_brief(self, match_details: Dict[str, Any]) -> Dict[str, Any]:
        """Generates an evidence-backed executive match brief directly from match deliveries."""
        from pitchiq.engine.coach_report import generate_coach_report

        info = match_details.get("match_info") or {}
        deliveries = match_details.get("deliveries") or []
        team1 = info.get("team1", "Team 1")
        team2 = info.get("team2", "Team 2")
        winner = info.get("winner") or "Result not recorded"
        venue = info.get("venue", "Stadium")
        pom = info.get("player_of_match") or "Not specified"

        if deliveries:
            rep = generate_coach_report(deliveries, match_meta=info, include_cross_match_trends=False)
            ov = rep["match_overview"]
            inn_txt = ", ".join(f"Inn {i['innings']}: {i['score']} ({i['overs']} ov)" for i in ov.get("innings_summary", []))
            top_bat = max(rep.get("batting_report", []), key=lambda b: b["runs"], default=None)
            top_bowl = max(rep.get("bowling_report", []), key=lambda b: (b["wickets"], -b["economy"]), default=None)
            bat_note = f" Top batter: {top_bat['batter']} {top_bat['runs']}({top_bat['balls']})." if top_bat else ""
            bowl_note = f" Top bowler: {top_bowl['bowler']} {top_bowl['wickets']}/{top_bowl['runs_conceded']} ({top_bowl['overs']} ov)." if top_bowl else ""
            brief = (
                f"{team1} vs {team2} at {venue} — {inn_txt}. Winner: {winner}. "
                f"Extras: {ov['extras']['total']}.{bat_note}{bowl_note}"
            ).strip()
            theme = (rep.get("recommendations") or ["Evidence-backed delivery analysis complete"])[0]
            key_perf = (top_bat["batter"] if top_bat else pom)
        else:
            brief = (
                f"Match Summary: {team1} vs {team2} at {venue}. Winner: {winner}. Player of the Match: {pom}. "
                f"Detailed tactical notes require ball-by-ball delivery records."
            )
            theme = "Match metadata summary (no delivery records provided)"
            key_perf = pom

        return {
            "match_id": info.get("match_id"),
            "executive_brief": brief,
            "key_performer": key_perf,
            "tactical_theme": theme,
        }


ai_copilot = AICricketCopilot()
