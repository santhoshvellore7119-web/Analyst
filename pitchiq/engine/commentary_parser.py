"""
PitchIQ Commentary Intelligence Parser (Work Package 3 / Task 2)
Extracts structured cricket events (shot direction zone, angle, shot type, pitch length,
pitch line, dismissal detail, fielder involved) from ball-by-ball commentary text.
All outputs carry explicit source='FROM_COMMENTARY' and extraction confidence.
"""

import re
from typing import Dict, Any, Optional, List, Tuple


# Ordered longest/most-specific first to avoid partial matches
ZONE_RULES: List[Tuple[str, str, float]] = [
    (r"\bdeep extra cover\b", "Deep Extra Cover", 308.0),
    (r"\bextra cover\b", "Extra Cover", 308.0),
    (r"\bcover[- ]point\b", "Cover Point", 285.0),
    (r"\bdeep cover\b|\bsweeper cover\b|\bsweeper\b", "Deep Cover", 295.0),
    (r"\bcovers?\b", "Cover", 295.0),
    (r"\bbackward point\b", "Backward Point", 242.0),
    (r"\bdeep point\b", "Deep Point", 262.0),
    (r"\bpoint\b", "Point", 262.0),
    (r"\bgully\b", "Gully", 218.0),
    (r"\bdeep third man\b|\bthird man\b", "Third Man", 205.0),
    # Bare "third" only in batting/fielding location prepositions, never "third umpire/ball/over/review"
    (r"(?:\bto|\btowards|\bpast|\bover|\bthrough)\s+third\b(?!\s+(?:umpire|ball|over|wicket|stump|slip|man|time|day|session))", "Third Man", 205.0),
    (r"\bslips?\b|\bfirst slip\b|\bsecond slip\b|\bthird slip\b", "Slip", 192.0),
    (r"\bwicket[- ]?keeper\b|\bkeeper\b", "Wicketkeeper", 180.0),
    (r"\bfine leg\b|\blong leg\b|\bshort fine leg\b|\bdeep fine leg\b", "Fine Leg", 132.0),
    (r"\bdeep backward square leg\b|\bbackward square leg\b", "Backward Square Leg", 112.0),
    (r"\bdeep square leg\b|\bsquare leg\b", "Square Leg", 90.0),
    (r"\bcow corner\b", "Cow Corner", 58.0),
    (r"\bdeep mid[- ]?wicket\b|\bmid[- ]?wicket\b", "Midwicket", 55.0),
    (r"\blong[- ]?on\b", "Long On", 15.0),
    (r"\blong[- ]?off\b", "Long Off", 345.0),
    (r"\bmid[- ]?on\b", "Mid-On", 18.0),
    (r"\bmid[- ]?off\b", "Mid-Off", 342.0),
    (r"\bstraight down the ground\b|\bdown the ground\b|\bstraight boundary\b|\bsightscreen\b", "Straight", 2.0),
]

SHOT_TYPE_RULES: List[Tuple[str, str]] = [
    (r"\breverse[- ]?swept\b|\breverse[- ]?sweeps?\b|\bswitch[- ]?hit\b", "Reverse Sweep"),
    (r"\bslog[- ]?swept\b|\bslog[- ]?sweeps?\b", "Slog Sweep"),
    (r"\bpaddled\b|\bpaddles?\b|\bpaddle[- ]?sweeps?\b|\bpaddle[- ]?swept\b|\bscoop(?:ed|s)?\b|\bramp(?:ed|s)?\b|\bdilscoop\b", "Scoop / Paddle"),
    (r"\bswept\b|\bsweeps?\b", "Sweep"),
    (r"\bcover[- ]?drive\b|\bcover[- ]?driven\b", "Cover Drive"),
    (r"\bstraight drive\b|\bon drive\b|\boff drive\b|\bdrives?\b|\bdriven\b|\bdrove\b", "Drive"),
    (r"\bupper[- ]?cut\b|\blate[- ]?cut\b|\bsquare cut\b|\bcuts?\b", "Cut"),
    (r"\bhook(?:ed|s)?\b", "Hook"),
    (r"\bpulls?\b|\bpulled\b", "Pull"),
    (r"\bflicks?\b|\bflicked\b|\bclipped\b|\bclips?\b|\bwhips?\b|\bwhipped\b|\bglances?\b|\bglanced\b", "Flick / Clip"),
    (r"\bdug out\b|\bdig(?:s)? out\b", "Dug Out"),
    (r"\bpushed\b|\bpushes\b", "Push"),
    (r"\bnudged\b|\bnudges\b|\btucked\b|\btucks\b|\bworked\b|\bdabbed\b|\bguided\b", "Nudge / Tuck"),
    (r"\blofts?\b|\blofted\b|\bslogs?\b|\bslogged\b|\bheaves?\b|\bsmash(?:ed|es)?\b|\bhammers?\b|\bhammered\b", "Lofted Hit"),
    (r"\bnick(?:ed|s)?\b|\bedge(?:d|s)?\b|\boutside edge\b|\binside edge\b", "Edge"),
    (r"\bdefends?\b|\bdefended\b|\bblocks?\b|\bblocked\b|\bforward defensive\b", "Defensive"),
    (r"\bleft alone\b|\bleaves?\b|\bshouldered arms\b", "Leave"),
]

LENGTH_RULES: List[Tuple[str, str, float]] = [
    (r"\bfull toss\b|\blow full toss\b|\bbeamer\b", "Full Toss", 19.3),
    (r"\byorker\b|\btoe[- ]?crusher\b|\bblockhole\b", "Yorker", 18.6),
    (r"\bhalf[- ]?volley\b|\boverpitched\b|\bfull length\b|\bpitches it up\b|\btossed up\b|\bfull\b", "Full", 16.5),
    (r"\bback of a length\b|\bback of length\b|\bhard length\b|\bshort of a length\b|\bshort of good length\b", "Back of Length", 12.2),
    (r"\bbouncer\b|\bshort ball\b|\bshort pitched\b|\bshort\b|\bdug in\b", "Short", 10.5),
    (r"\bgood length\b|\bon a length\b|\blength ball\b", "Good Length", 14.5),
]

LINE_RULES: List[Tuple[str, str, float]] = [
    (r"\bwide outside off\b|\bfifth stump\b|\bsixth stump\b|\bwide of off\b", "Wide Outside Off", -0.42),
    (r"\boutside off\b|\bcorridor of uncertainty\b|\boff[- ]?side\b", "Outside Off", -0.22),
    (r"\boff stump\b|\bmiddle and off\b|\boff pole\b", "Off Stump", -0.09),
    (r"\bmiddle stump\b|\bon middle\b|\bmiddle and leg\b|\bat the stumps\b", "Middle Stump", 0.0),
    (r"\bleg stump\b|\bon the pads\b|\bon leg\b", "Leg Stump", 0.10),
    (r"\bdown (?:the )?leg\b|\bdown leg side\b", "Down Leg", 0.25),
]

DISMISSAL_RULES: List[Tuple[str, str]] = [
    (r"\bbowled\b|\bclean bowled\b|\bcastled\b|\bstumps shattered\b", "bowled"),
    (r"\blbw\b|\btrapped in front\b|\bplumb in front\b", "lbw"),
    (r"\brun out\b", "run out"),
    (r"\bstumped\b", "stumped"),
    (r"\bhit wicket\b", "hit wicket"),
    (r"\bcaught\b|\bc &\s*b\b|\btaken at\b|\bheld at\b", "caught"),
]

NEGATIVE_REVIEW_CONTEXT = re.compile(
    r"\b(?:third umpire|drs|ball[- ]?tracking|ultra[- ]?edge|snicko|replays?\s+confirm|checking\s+for|upstairs\s+to|tv\s+umpire)\b",
    re.IGNORECASE,
)


class CommentaryIntelligenceParser:
    """Extracts structured tracking-like clues from ball commentary text."""

    MIN_ZONE_CONFIDENCE = 0.40

    def parse(self, commentary_text: Optional[str]) -> Dict[str, Any]:
        if not commentary_text or not isinstance(commentary_text, str):
            return {
                "source": "FROM_COMMENTARY",
                "has_commentary": False,
                "shot_zone": None,
                "shot_angle_deg": None,
                "shot_type": None,
                "pitch_length": None,
                "pitch_y_est_m": None,
                "pitch_line": None,
                "pitch_x_est_m": None,
                "fielder_involved": None,
                "dismissal_kind": None,
                "confidence": 0.0,
            }

        txt = commentary_text.strip()
        lower = txt.lower()
        is_umpire_review_only = bool(NEGATIVE_REVIEW_CONTEXT.search(lower))

        # Remove negative review/third-umpire clauses before extracting shot zone
        zone_text = re.sub(
            r"\b(?:the\s+)?third umpire[^.!?;]*",
            " ",
            lower,
        )
        zone_text = re.sub(
            r"\b(?:third ball|third over|third six|third four|third boundary|third wicket|third wicketkeeper)[^,.;!?]*",
            " ",
            zone_text,
        )

        shot_type = None
        for pattern, stype in SHOT_TYPE_RULES:
            if re.search(pattern, lower):
                shot_type = stype
                break

        shot_zone = None
        shot_angle = None
        # Prefer explicit destination clauses ("to deep third man", "into deep cover") over bypassed inner fielders ("past gully")
        for prep in (r"\b(?:to|towards|into|down to)\s+", ""):
            for pattern, zone, angle in ZONE_RULES:
                if re.search(prep + pattern if prep else pattern, zone_text):
                    shot_zone = zone
                    shot_angle = angle
                    break
            if shot_zone is not None:
                break

        # Treat bare "fine" after sweep/glance/flick/clip/paddle as Fine Leg
        if shot_zone is None and re.search(r"\b(?:swept|sweep|glance|glanced|flick|flicked|clipped|clip|paddled|paddle|tickle|tickled)\b[^.!?;]*\bfine\b", zone_text):
            shot_zone = "Fine Leg"
            shot_angle = 132.0

        pitch_length = None
        pitch_y = None
        for pattern, plen, py in LENGTH_RULES:
            if re.search(pattern, lower):
                pitch_length = plen
                pitch_y = py
                break

        pitch_line = None
        pitch_x = None
        for pattern, pline, px in LINE_RULES:
            if re.search(pattern, lower):
                pitch_line = pline
                pitch_x = px
                break

        dismissal_kind = None
        if not re.search(r"\bnot out\b|\bchecking for\b|\bappeals?\s+for\b", lower):
            for pattern, dkind in DISMISSAL_RULES:
                if re.search(pattern, lower):
                    dismissal_kind = dkind
                    break

        fielder = None
        m_caught = re.search(
            r"\bcaught(?:\s+by)?\s+([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+)?)(?=\s+at\b|\s+on\b|[,.!;\s]|$)",
            txt,
        )
        if m_caught and not re.search(r"\bnot out\b|\bchecking for\b", lower):
            fielder = m_caught.group(1)
        elif re.search(r"\bc\s*&\s*b\b", lower):
            fielder = "Bowler (c&b)"

        #Suppress speculative zone when commentary is an umpire review notice without a shot action
        if is_umpire_review_only and shot_type is None and shot_zone in ("Slip", "Wicketkeeper", "Third Man", "Cover", "Point"):
            shot_zone = None
            shot_angle = None

        signals_found = sum(
            1 for v in (shot_zone, shot_type, pitch_length, pitch_line, dismissal_kind) if v is not None
        )
        confidence = round(min(0.95, 0.20 + signals_found * 0.20), 2) if signals_found > 0 else 0.0

        # Confidence threshold: return None rather than a low-confidence wrong zone
        if shot_zone is not None and confidence < self.MIN_ZONE_CONFIDENCE:
            shot_zone = None
            shot_angle = None

        return {
            "source": "FROM_COMMENTARY",
            "has_commentary": True,
            "shot_zone": shot_zone,
            "shot_angle_deg": shot_angle,
            "shot_type": shot_type,
            "pitch_length": pitch_length,
            "pitch_y_est_m": pitch_y,
            "pitch_line": pitch_line,
            "pitch_x_est_m": pitch_x,
            "fielder_involved": fielder,
            "dismissal_kind": dismissal_kind,
            "confidence": confidence,
        }


commentary_parser = CommentaryIntelligenceParser()


def parse_quick_delivery_command(spoken_text: str) -> Dict[str, Any]:
    """Parses spoken or typed coach commands (e.g. 'Short outside off, pulled to midwicket for 4') into structured delivery fields."""
    txt = str(spoken_text or "").strip()
    lower = txt.lower()
    intel = commentary_parser.parse(txt)

    runs_val = 0
    if re.search(r"\b(?:6|six|sixer|maximum)\b", lower):
        runs_val = 6
    elif re.search(r"\b(?:4|four|boundary)\b", lower):
        runs_val = 4
    elif re.search(r"\b(?:3|three)\b", lower):
        runs_val = 3
    elif re.search(r"\b(?:2|two|double|couple)\b", lower):
        runs_val = 2
    elif re.search(r"\b(?:1|one|single)\b", lower):
        runs_val = 1
    elif re.search(r"\b(?:0|zero|dot|no run|defended|blocked|left)\b", lower):
        runs_val = 0

    extra_type = None
    extra_runs = 0
    runs_batter = runs_val

    if re.search(r"\bwides?\b", lower):
        extra_type = "wide"
        extra_runs = 1 + (runs_val if runs_val > 0 and "wide and" in lower else 0)
        m_w = re.search(r"\b([2-5])\s*wides?\b", lower)
        if m_w:
            extra_runs = int(m_w.group(1))
        runs_batter = 0
    elif re.search(r"\bno[- ]?balls?\b", lower):
        extra_type = "noball"
        extra_runs = 1
    elif re.search(r"\bleg[- ]?byes?\b", lower):
        extra_type = "legbye"
        extra_runs = max(1, runs_val)
        runs_batter = 0
    elif re.search(r"\bbyes?\b", lower):
        extra_type = "bye"
        extra_runs = max(1, runs_val)
        runs_batter = 0

    is_wicket = False
    wicket_kind = ""
    if not re.search(r"\bnot out\b|\bchecking for\b|\bno wicket\b", lower):
        if intel.get("dismissal_kind") or re.search(r"\b(?:wicket|out|dismissed|gone|clean bowled|caught|lbw|stumped|run out|hit wicket)\b", lower):
            is_wicket = True
            wicket_kind = str(intel.get("dismissal_kind") or "caught")
            if "wide" not in lower:
                runs_batter = 0 if not extra_type and "run out" not in lower else runs_batter

    return {
        "raw_text": txt,
        "runs_batter": runs_batter,
        "extra_runs": extra_runs,
        "extra_type": extra_type,
        "is_wicket": is_wicket,
        "wicket_kind": wicket_kind,
        "shot_zone": intel.get("shot_zone"),
        "shot_type": intel.get("shot_type"),
        "pitch_length": intel.get("pitch_length"),
        "pitch_line": intel.get("pitch_line"),
    }
