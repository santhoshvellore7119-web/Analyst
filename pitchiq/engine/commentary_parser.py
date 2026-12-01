"""
PitchIQ Commentary Intelligence Parser (Work Package 3)
Extracts structured cricket events (shot direction zone, angle, shot type, pitch length,
pitch line, dismissal detail, fielder involved) from ball-by-ball commentary text.
All outputs carry explicit source='FROM_COMMENTARY' and extraction confidence.
"""

import re
from typing import Dict, Any, Optional, List, Tuple


# Ordered longest/most-specific first to avoid partial matches (e.g., "deep extra cover" before "cover")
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
    (r"\bdeep third man\b|\bthird man\b|\bthird\b", "Third Man", 205.0),
    (r"\bslips?\b|\bfirst slip\b|\bsecond slip\b", "Slip", 192.0),
    (r"\bwicket[- ]?keeper\b|\bkeeper\b", "Wicketkeeper", 180.0),
    (r"\bfine leg\b|\blong leg\b|\bshort fine leg\b", "Fine Leg", 132.0),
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
    (r"\breverse[- ]?sweep\b|\bswitch[- ]?hit\b", "Reverse Sweep"),
    (r"\bslog[- ]?sweep\b", "Slog Sweep"),
    (r"\bpaddle[- ]?sweep\b|\bscoop\b|\bramp\b|\bdilscoop\b", "Scoop / Ramp"),
    (r"\bsweep\b", "Sweep"),
    (r"\bcover drive\b", "Cover Drive"),
    (r"\bstraight drive\b|\bon drive\b|\boff drive\b|\bdrives?\b|\bdriven\b", "Drive"),
    (r"\bupper[- ]?cut\b|\blate[- ]?cut\b|\bsquare cut\b|\bcuts?\b", "Cut"),
    (r"\bhook\b", "Hook"),
    (r"\bpulls?\b|\bpulled\b", "Pull"),
    (r"\bflicks?\b|\bflicked\b|\bwhips?\b|\bglances?\b", "Flick / Glance"),
    (r"\blofts?\b|\blofted\b|\bslogs?\b|\bheaves?\b|\bsmash\b|\bhammers?\b", "Lofted Hit"),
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


class CommentaryIntelligenceParser:
    """Extracts structured tracking-like clues from ball commentary text."""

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

        shot_zone = None
        shot_angle = None
        for pattern, zone, angle in ZONE_RULES:
            if re.search(pattern, lower):
                shot_zone = zone
                shot_angle = angle
                break

        shot_type = None
        for pattern, stype in SHOT_TYPE_RULES:
            if re.search(pattern, lower):
                shot_type = stype
                break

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
        for pattern, dkind in DISMISSAL_RULES:
            if re.search(pattern, lower):
                dismissal_kind = dkind
                break

        fielder = None
        m_caught = re.search(r"\bcaught(?:\s+by)?\s+([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+)?)", txt)
        if m_caught:
            fielder = m_caught.group(1)
        elif re.search(r"\bc\s*&\s*b\b", lower):
            fielder = "Bowler (c&b)"

        signals_found = sum(
            1 for v in (shot_zone, shot_type, pitch_length, pitch_line, dismissal_kind) if v is not None
        )
        confidence = round(min(0.95, 0.20 + signals_found * 0.20), 2) if signals_found > 0 else 0.0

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
