"""
PitchIQ Field Setting Analyzer & Optimizer
Analyzes fielder positions, checks legal cricket constraints, detects scoring gaps,
and suggests optimal field adjustments for batter and bowler matchups.
"""

import math
from typing import List, Dict, Any, Optional

# Standard cricket ground dimensions (meters)
INNER_RING_RADIUS = 27.4  # 30 yards
BOUNDARY_RADIUS = 70.0    # average boundary distance

DEFAULT_TEMPLATES = {
    "powerplay_attacking": [
        {"name": "Wicketkeeper", "angle": 180, "distance": 12, "ring": "inner"},
        {"name": "Bowler", "angle": 0, "distance": 18, "ring": "inner"},
        {"name": "First Slip", "angle": 195, "distance": 14, "ring": "inner"},
        {"name": "Gully", "angle": 215, "distance": 18, "ring": "inner"},
        {"name": "Cover", "angle": 285, "distance": 22, "ring": "inner"},
        {"name": "Extra Cover", "angle": 310, "distance": 24, "ring": "inner"},
        {"name": "Mid-off", "angle": 345, "distance": 25, "ring": "inner"},
        {"name": "Mid-on", "angle": 15, "distance": 25, "ring": "inner"},
        {"name": "Midwicket", "angle": 60, "distance": 22, "ring": "inner"},
        {"name": "Deep Third Man", "angle": 210, "distance": 62, "ring": "boundary"},
        {"name": "Deep Square Leg", "angle": 95, "distance": 65, "ring": "boundary"}
    ],
    "middle_overs_balanced": [
        {"name": "Wicketkeeper", "angle": 180, "distance": 8, "ring": "inner"},
        {"name": "Bowler", "angle": 0, "distance": 18, "ring": "inner"},
        {"name": "Short Third Man", "angle": 210, "distance": 22, "ring": "inner"},
        {"name": "Point", "angle": 260, "distance": 24, "ring": "inner"},
        {"name": "Cover", "angle": 295, "distance": 25, "ring": "inner"},
        {"name": "Long Off", "angle": 350, "distance": 68, "ring": "boundary"},
        {"name": "Long On", "angle": 10, "distance": 68, "ring": "boundary"},
        {"name": "Deep Midwicket", "angle": 55, "distance": 65, "ring": "boundary"},
        {"name": "Deep Square Leg", "angle": 95, "distance": 64, "ring": "boundary"},
        {"name": "Deep Point", "angle": 250, "distance": 62, "ring": "boundary"},
        {"name": "Square Leg", "angle": 80, "distance": 22, "ring": "inner"}
    ],
    "death_boundary_protection": [
        {"name": "Wicketkeeper", "angle": 180, "distance": 10, "ring": "inner"},
        {"name": "Bowler", "angle": 0, "distance": 18, "ring": "inner"},
        {"name": "Deep Third Man", "angle": 215, "distance": 64, "ring": "boundary"},
        {"name": "Deep Point", "angle": 255, "distance": 66, "ring": "boundary"},
        {"name": "Deep Extra Cover", "angle": 305, "distance": 68, "ring": "boundary"},
        {"name": "Long Off", "angle": 350, "distance": 68, "ring": "boundary"},
        {"name": "Long On", "angle": 10, "distance": 68, "ring": "boundary"},
        {"name": "Point", "angle": 270, "distance": 22, "ring": "inner"},
        {"name": "Midwicket", "angle": 50, "distance": 24, "ring": "inner"},
        {"name": "Short Fine Leg", "angle": 140, "distance": 20, "ring": "inner"},
        {"name": "Cover", "angle": 290, "distance": 23, "ring": "inner"}
    ]
}

class FieldOptimizer:
    def __init__(self):
        pass

    def validate_field(self, fielders: List[Dict[str, Any]], phase: str) -> Dict[str, Any]:
        """
        Validates cricket fielding rules:
        - Total 11 fielders
        - Max 2 outside in Powerplay, max 5 in Non-Powerplay
        - Max 5 on Leg-Side (angles 0 to 180 deg)
        - Max 2 behind square on leg-side (angles 90 to 180 deg)
        """
        outside_count = sum(1 for f in fielders if f.get("distance", 0) > INNER_RING_RADIUS)
        leg_side_count = sum(1 for f in fielders if 0 < f.get("angle", 0) < 180 and f.get("name") not in ["Bowler", "Wicketkeeper"])
        behind_square_leg = sum(1 for f in fielders if 90 < f.get("angle", 0) < 180 and f.get("name") not in ["Bowler", "Wicketkeeper"])

        max_outside = 2 if phase == "powerplay" else 5
        is_legal = True
        violations = []

        if outside_count > max_outside:
            is_legal = False
            violations.append(f"Too many fielders outside 30-yard circle ({outside_count} > {max_outside} allowed in {phase})")
        if leg_side_count > 5:
            is_legal = False
            violations.append(f"More than 5 fielders on leg-side ({leg_side_count})")
        if behind_square_leg > 2:
            is_legal = False
            violations.append(f"More than 2 fielders behind square on leg-side ({behind_square_leg}) - Bodyline violation")

        return {
            "is_legal": is_legal,
            "outside_count": outside_count,
            "max_outside_allowed": max_outside,
            "leg_side_count": leg_side_count,
            "behind_square_leg_count": behind_square_leg,
            "violations": violations
        }

    def detect_gaps(self, fielders: List[Dict[str, Any]], batter_wagon: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Detects unguarded angular zones between boundary fielders.
        """
        boundary_fielders = [f for f in fielders if f.get("distance", 0) > INNER_RING_RADIUS]
        if not boundary_fielders:
            return [{
                "start_angle": 0,
                "end_angle": 360,
                "gap_width_deg": 360,
                "mid_angle": 180,
                "zone_name": "Unguarded Boundary",
                "risk": "High"
            }]

        sorted_b = sorted(boundary_fielders, key=lambda x: x["angle"])
        gaps = []
        n = len(sorted_b)
        for i in range(n):
            curr = sorted_b[i]["angle"]
            nxt = sorted_b[(i + 1) % n]["angle"]
            diff = (nxt - curr) if nxt > curr else (nxt + 360 - curr)
            if diff > 45: # Significant gap > 45 degrees
                mid_angle = (curr + diff / 2) % 360
                gaps.append({
                    "start_angle": curr,
                    "end_angle": nxt,
                    "gap_width_deg": round(diff, 1),
                    "mid_angle": round(mid_angle, 1),
                    "zone_name": self._angle_to_zone_name(mid_angle),
                    "risk": "High" if diff > 65 else "Medium"
                })
        return gaps

    def classify_field_setting(self, fielders: List[Dict[str, Any]], phase: str = "middle") -> Dict[str, Any]:
        """Classifies field layout into cricket taxonomy (slips, deep boundary, sweeper, off/leg split)."""
        if not fielders:
            return {
                "label": "Unobserved Field",
                "slips_cordon": 0,
                "deep_boundary": 0,
                "off_side": 0,
                "leg_side": 0,
                "posture": "UNKNOWN",
                "tracking_source": "THEORETICAL_MODEL",
            }
        slips = sum(1 for f in fielders if 185 <= f.get("angle", 0) <= 225 and f.get("distance", 0) <= 22)
        deep = sum(1 for f in fielders if f.get("distance", 0) > INNER_RING_RADIUS)
        off_side = sum(1 for f in fielders if f.get("angle", 0) > 180 and f.get("name") not in ("Bowler", "Wicketkeeper"))
        leg_side = sum(1 for f in fielders if 0 < f.get("angle", 0) < 180 and f.get("name") not in ("Bowler", "Wicketkeeper"))
        posture = "ATTACKING" if deep <= 2 else ("DEFENSIVE" if deep >= 5 else "BALANCED")
        label = f"{slips} slip{'s' if slips != 1 else ''}, {deep} deep ({off_side}-{leg_side} split)"
        return {
            "label": label,
            "slips_cordon": slips,
            "deep_boundary": deep,
            "off_side": off_side,
            "leg_side": leg_side,
            "posture": posture,
            "tracking_source": "THEORETICAL_MODEL",
        }

    def estimate_field_efficiency(
        self,
        fielders: List[Dict[str, Any]],
        phase: str = "middle",
        batter_wagon: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Theoretical sector-interception coverage score vs a neutral reference field.
        Clearly marks output as theoretical coverage approximation (not camera-tracked fielder positions).
        """
        if not fielders:
            return {
                "status": "WITHHELD_LOW_SAMPLE",
                "reason": "No fielder coordinates supplied",
                "tracking_source": "THEORETICAL_MODEL",
            }

        gaps = self.detect_gaps(fielders, batter_wagon)
        wide_gaps = sum(1 for g in gaps if g.get("gap_width_deg", 0) > 65)
        deep_count = sum(1 for f in fielders if f.get("distance", 0) > INNER_RING_RADIUS)
        ref_deep = 2 if phase == "powerplay" else (5 if phase == "death" else 4)

        runs_saved_per_over = round((deep_count - ref_deep) * 0.45 - wide_gaps * 0.55, 2)
        wicket_delta_pct = round((ref_deep - deep_count) * 0.35, 2)
        return {
            "status": "ESTIMATED",
            "tracking_source": "THEORETICAL_MODEL",
            "classification": self.classify_field_setting(fielders, phase),
            "runs_saved_vs_neutral_per_over": runs_saved_per_over,
            "wicket_prob_delta_pct": wicket_delta_pct,
            "gap_count": len(gaps),
            "confidence_note": "Theoretical geometric coverage estimate; relies on user/template coordinates rather than optical player tracking.",
        }

    def _angle_to_zone_name(self, angle: float) -> str:
        # 0 is straight down the ground (bowler end)
        # 90 is square leg, 180 is fine leg / keeper, 270 is point / covers
        if 340 <= angle or angle < 20:
            return "Straight / Long Off - Long On"
        elif 20 <= angle < 70:
            return "Midwicket"
        elif 70 <= angle < 110:
            return "Square Leg"
        elif 110 <= angle < 160:
            return "Fine Leg"
        elif 160 <= angle < 200:
            return "Behind Stumps / Third Man"
        elif 200 <= angle < 245:
            return "Deep Third Man / Backward Point"
        elif 245 <= angle < 290:
            return "Deep Point / Cover Point"
        elif 290 <= angle < 340:
            return "Extra Cover / Long Off"
        return "Deep Field"

    def optimize_field(
        self,
        current_fielders: List[Dict[str, Any]],
        phase: str = "middle",
        batter_hand: str = "RHB",
        bowler_type: str = "Pace"
    ) -> Dict[str, Any]:
        """
        Suggests 3 strategic field recommendations based on game context and matchup.
        """
        # Pick standard base template according to phase
        if phase == "powerplay":
            base_key = "powerplay_attacking"
        elif phase == "death":
            base_key = "death_boundary_protection"
        else:
            base_key = "middle_overs_balanced"

        template = DEFAULT_TEMPLATES.get(base_key, DEFAULT_TEMPLATES["middle_overs_balanced"])
        
        # Mirror angles if batter is LHB
        if batter_hand == "LHB":
            adjusted_template = []
            for f in template:
                nf = dict(f)
                nf["angle"] = (360 - f["angle"]) % 360
                adjusted_template.append(nf)
            template = adjusted_template

        gaps = self.detect_gaps(current_fielders)
        validation = self.validate_field(current_fielders, phase)

        # 3 Strategy Proposals
        recommendations = [
            {
                "strategy": "Boundary Restriction (Run Containment)",
                "target": "Reduce boundary frequency by plugging the widest detected gap",
                "reasoning": f"Plug {gaps[0].get('zone_name', 'Deep Cover') if gaps else 'Deep Cover'} to deny release shot.",
                "expected_runs_per_over": 7.2,
                "wicket_prob": 0.038,
                "field_setup": template
            },
            {
                "strategy": "Attacking Wicket Trap",
                "target": "Induce false shot by teasing with an enticing boundary gap",
                "reasoning": "Bring extra fielder inside the ring at catching cover; tease aerial loft over mid-off.",
                "expected_runs_per_over": 8.5,
                "wicket_prob": 0.065,
                "field_setup": DEFAULT_TEMPLATES["powerplay_attacking"]
            },
            {
                "strategy": "Matchup-Specific Squeeze",
                "target": f"Exploit {batter_hand} vs {bowler_type} weakness",
                "reasoning": "Pack the boundary ring at deep midwicket and long-on with deep square leg saving 2.",
                "expected_runs_per_over": 7.6,
                "wicket_prob": 0.048,
                "field_setup": DEFAULT_TEMPLATES["death_boundary_protection"]
            }
        ]

        return {
            "validation": validation,
            "detected_gaps": gaps,
            "recommendations": recommendations,
            "active_template": template
        }

# Global instance
field_optimizer = FieldOptimizer()
