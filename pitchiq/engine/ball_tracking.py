"""
PitchIQ 3D Ball Trajectory & LBW Physics Simulator
Deterministic aerodynamic trajectory solver using user/radar input parameters
(speed, release angles, pitch point, swing, spin turn, restitution) with
simulated LBW evaluation.

NOTE: This module is a physics simulator, NOT computer-vision/camera tracking.
PitchIQ has no video detection pipeline and cannot measure trajectories from video.
"""

import math
import numpy as np

# Real cricket regulations (meters and SI units)
PITCH_LENGTH = 20.12       # 22 yards: bowling crease to popping crease
STUMPS_HEIGHT = 0.711      # 28 inches
STUMPS_WIDTH = 0.228       # 9 inches (-0.114m to +0.114m)
BALL_RADIUS = 0.036        # 72mm diameter cricket ball
GRAVITY = 9.81             # m/s^2
AIR_DENSITY = 1.225        # kg/m^3
DRAG_COEFF = 0.35          # cricket ball drag coefficient
BALL_MASS = 0.160          # 160 grams
CROSS_SECTION = math.pi * (BALL_RADIUS ** 2)

class TrajectorySolver:
    def __init__(self):
        pass

    def simulate_delivery(
        self,
        speed_kmh: float = 138.0,
        release_x: float = 0.35,      # bowler release sideways offset (-0.5m to 0.5m)
        release_z: float = 2.10,      # bowler arm height
        release_angle_vert: float = -4.5, # degrees downward
        release_angle_horiz: float = -1.2, # degrees towards stumps
        pitch_y: float = 15.2,        # pitching distance down the pitch (meters)
        swing_accel: float = 0.8,     # lateral swing m/s^2 (+ right/leg, - left/off)
        spin_turn_deg: float = 0.0,   # degrees deviation off the pitch
        restitution_z: float = 0.55,  # pitch vertical bounce factor
        friction_y: float = 0.78,     # pitch horizontal speed retention
        batter_impact_y: float = 18.8 # batter position (m)
    ) -> dict:
        """
        Solves trajectory equations of motion step-by-step from bowler hand (y=0)
        to batter impact and onward to stumps plane (y=20.12).
        """
        v0 = speed_kmh / 3.6  # m/s
        theta_v = math.radians(release_angle_vert)
        theta_h = math.radians(release_angle_horiz)

        # Initial velocity components
        vy = v0 * math.cos(theta_v) * math.cos(theta_h)
        vx = v0 * math.cos(theta_v) * math.sin(theta_h)
        vz = v0 * math.sin(theta_v)

        dt = 0.005  # 5 ms time steps
        t = 0.0
        x, y, z = release_x, 0.0, release_z

        points = [{"x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "t": round(t, 3)}]
        has_pitched = False
        pitch_point = None
        impact_point = None

        # Pre-bounce and Post-bounce simulation
        max_y = 21.0
        while y < max_y and z >= -0.1 and t < 1.5:
            # Drag force
            v_mag = math.sqrt(vx**2 + vy**2 + vz**2)
            f_drag = 0.5 * AIR_DENSITY * DRAG_COEFF * CROSS_SECTION * (v_mag ** 2)
            a_drag_x = -(f_drag / BALL_MASS) * (vx / v_mag)
            a_drag_y = -(f_drag / BALL_MASS) * (vy / v_mag)
            a_drag_z = -(f_drag / BALL_MASS) * (vz / v_mag) - GRAVITY

            # Lateral swing / drift before pitching
            a_swing = swing_accel if not has_pitched else (swing_accel * 0.3)

            vx += (a_drag_x + a_swing) * dt
            vy += a_drag_y * dt
            vz += a_drag_z * dt

            x += vx * dt
            y += vy * dt
            z += vz * dt
            t += dt

            # Pitch Bounce detection
            if not has_pitched and (z <= BALL_RADIUS or y >= pitch_y):
                has_pitched = True
                z = BALL_RADIUS
                vz = -vz * restitution_z
                vy = vy * friction_y
                # Turn off the pitch (spin/seam)
                if spin_turn_deg != 0.0:
                    turn_rad = math.radians(spin_turn_deg)
                    vx += vy * math.tan(turn_rad)

                pitch_point = {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)}

            # Batter impact point
            if impact_point is None and y >= batter_impact_y:
                impact_point = {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)}

            points.append({"x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "t": round(t, 3)})

        if pitch_point is None and points:
            pitch_point = points[len(points) // 2]
        if impact_point is None and points:
            impact_point = points[-1]

        # Interpolate exact point at stumps plane (y = 20.12 m)
        stump_x, stump_z = self._interpolate_at_y(points, PITCH_LENGTH)

        # LBW Decision Evaluation
        lbw_verdict = self.evaluate_lbw(pitch_point, impact_point, stump_x, stump_z)

        # Length and Line Classifications
        length_label = self._classify_length(pitch_point["y"])
        line_label = self._classify_line(pitch_point["x"])

        return {
            "speed_kmh": round(speed_kmh, 1),
            "release_speed_mph": round(speed_kmh * 0.621371, 1),
            "pitch_point": pitch_point,
            "impact_point": impact_point,
            "stumps_intersection": {"x": round(stump_x, 3), "z": round(stump_z, 3)},
            "trajectory_3d": points,
            "length_label": length_label,
            "line_label": line_label,
            "lbw": lbw_verdict
        }

    def _interpolate_at_y(self, points: list, target_y: float) -> tuple:
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i+1]
            if p1["y"] <= target_y <= p2["y"]:
                dy = p2["y"] - p1["y"]
                if dy == 0:
                    return p1["x"], p1["z"]
                ratio = (target_y - p1["y"]) / dy
                x = p1["x"] + ratio * (p2["x"] - p1["x"])
                z = p1["z"] + ratio * (p2["z"] - p1["z"])
                return x, z
        if points:
            return points[-1]["x"], points[-1]["z"]
        return 0.0, 0.5

    def _classify_length(self, py: float) -> str:
        # Distance from batter stumps (20.12 - py)
        dist_from_batter = PITCH_LENGTH - py
        if dist_from_batter <= 2.2:
            return "Yorker"
        elif dist_from_batter <= 4.2:
            return "Full"
        elif dist_from_batter <= 7.0:
            return "Good Length"
        elif dist_from_batter <= 9.5:
            return "Back of Length"
        else:
            return "Short"

    def _classify_line(self, px: float) -> str:
        # -x is off-side, +x is leg-side for RHB
        if px < -0.35:
            return "Wide Outside Off"
        elif px < -0.15:
            return "Outside Off"
        elif px < -0.05:
            return "Off Stump"
        elif px <= 0.05:
            return "Middle Stump"
        elif px <= 0.15:
            return "Leg Stump"
        else:
            return "Down Leg"

    def evaluate_lbw(self, pitch: dict, impact: dict, stump_x: float, stump_z: float) -> dict:
        """
        Simulated LBW decision rules (aerodynamic physics approximation, not Hawk-Eye camera tracking):
        1. Pitching: In-line (|x| <= 0.114), Outside Off, Outside Leg
        2. Impact: In-line (|x| <= 0.114), Outside Off
        3. Wickets: Hitting, Umpire's Call, Missing Off, Missing Leg, Missing Over
        """
        half_width = STUMPS_WIDTH / 2.0  # 0.114 m

        # 1. Pitching
        if pitch["x"] < -half_width:
            pitching = "Outside Off"
        elif pitch["x"] > half_width:
            pitching = "Outside Leg"  # Cannot be Out LBW if pitches outside leg!
        else:
            pitching = "In Line"

        # 2. Impact
        if impact["x"] < -half_width:
            impact_verdict = "Outside Off"
        elif impact["x"] > half_width:
            impact_verdict = "Outside Leg"
        else:
            impact_verdict = "In Line"

        # 3. Wickets Hitting
        # Stumps boundary box: x in [-0.114, 0.114], z in [0.0, 0.711]
        dist_x_from_center = abs(stump_x)
        # Check if ball center is inside stumps
        center_in_x = dist_x_from_center <= half_width
        center_in_z = (0.0 <= stump_z <= STUMPS_HEIGHT)

        # Check edge overlap (Umpire's call margin = ball radius 0.036m)
        edge_touches_x = dist_x_from_center <= (half_width + BALL_RADIUS)
        edge_touches_z = (stump_z <= STUMPS_HEIGHT + BALL_RADIUS) and (stump_z >= -BALL_RADIUS)

        wickets_verdict = "Hitting"
        is_umpires_call = False

        if center_in_x and center_in_z:
            wickets_verdict = "Hitting"
        elif edge_touches_x and edge_touches_z:
            wickets_verdict = "Umpire's Call"
            is_umpires_call = True
        elif stump_x < -(half_width + BALL_RADIUS):
            wickets_verdict = "Missing Off"
        elif stump_x > (half_width + BALL_RADIUS):
            wickets_verdict = "Missing Leg"
        elif stump_z > (STUMPS_HEIGHT + BALL_RADIUS):
            wickets_verdict = "Missing Over"
        else:
            wickets_verdict = "Missing"

        # Overall LBW Out verdict
        is_out = (
            (pitching != "Outside Leg") and
            (impact_verdict == "In Line") and
            (wickets_verdict in ["Hitting", "Umpire's Call"])
        )

        return {
            "pitching": pitching,
            "impact": impact_verdict,
            "wickets": wickets_verdict,
            "is_out": is_out,
            "is_umpires_call": is_umpires_call,
            "stump_x_cm": round(stump_x * 100, 1),
            "stump_z_cm": round(stump_z * 100, 1)
        }

# Global trajectory solver instance
ball_tracker = TrajectorySolver()
