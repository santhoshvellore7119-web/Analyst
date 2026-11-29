"""
PitchIQ Live WebSocket Stream Test
Tests sub-second pipeline processing and real-time packet delivery over WebSocket.
"""

import asyncio
import json
import websockets
import time
import subprocess
import sys
import os

async def run_ws_verification():
    server_script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "start_pitchiq.py")
    print(f"Launching server: {server_script}")
    proc = subprocess.Popen([sys.executable, server_script])
    
    # Wait for server to be responsive
    uri = "ws://127.0.0.1:8000/ws/live"
    connected = False
    for attempt in range(15):
        await asyncio.sleep(1.0)
        try:
            ws = await websockets.connect(uri)
            connected = True
            break
        except Exception as e:
            if proc.poll() is not None:
                raise RuntimeError("Server exited prematurely")
            print(f"Waiting for server... (attempt {attempt+1})")

    if not connected:
        raise RuntimeError("Failed to connect to WebSocket server after 12 attempts")

    try:
        # Receive initial state
        raw_init = await asyncio.wait_for(ws.recv(), timeout=5.0)
        init_pkt = json.loads(raw_init)
        print("1. Received:", init_pkt.get("type"))
        assert init_pkt.get("type") == "INITIAL_SNAPSHOT"

        # Receive 2 consecutive live deliveries
        for i in range(2):
            raw_deliv = await asyncio.wait_for(ws.recv(), timeout=6.0)
            pkt = json.loads(raw_deliv)
            print(f"\n2. Received Live Delivery Event #{i+1}:")
            d = pkt["delivery"]
            print(f"   Score: {d['current_score']}/{d['wickets']} (Over {d['over']}.{d['ball']})")
            print(f"   Matchup: {d['batter']} vs {d['bowler']}")
            
            sim = pkt["simulation"]
            print(f"   Win Probability: {round(sim['win_probability']*100, 1)}%")
            print(f"   Projected Score: {sim['projected_score']} (80% Band: {sim['p10']} - {sim['p90']})")
            print(f"   Pressure Index: {sim['pressure_index']} / 100")

            traj = pkt["ball_tracking"]
            lbw = traj["lbw"]
            print(f"   Hawk-Eye Tracking: {traj['speed_kmh']} km/h, {traj['length_label']}, {traj['line_label']}")
            print(f"   LBW Protocol: Pitching [{lbw['pitching']}] -> Impact [{lbw['impact']}] -> Wickets [{lbw['wickets']}]")
            print(f"   Pipeline Latency: {pkt['pipeline_latency_ms']} ms (< 1000 ms target)")

            assert pkt["type"] == "LIVE_DELIVERY"
            assert "win_probability" in sim
            assert "trajectory_3d" in traj
            assert pkt["pipeline_latency_ms"] < 1000.0

        await ws.close()
        print("\n>>> All Live WebSocket verification assertions PASSED!")
    finally:
        proc.terminate()

if __name__ == "__main__":
    asyncio.run(run_ws_verification())
