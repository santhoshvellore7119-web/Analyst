"""
PitchIQ Launcher
Starts the PitchIQ Cricket Analytics Platform web server and API.
"""

import sys
import os
import webbrowser
import uvicorn

# Ensure parent and current directory are in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from pitchiq.api.server import app

def main():
    port = 8000
    host = "127.0.0.1"
    url = f"http://{host}:{port}"

    # Pre-flight check: ensure DuckDB database exists on fresh clone
    db_path = os.path.join(CURRENT_DIR, "pitchiq", "data", "pitchiq.duckdb")
    if not os.path.exists(db_path):
        print("=" * 65)
        print("  Notice: PitchIQ database not found. Initializing dataset...")
        print("=" * 65)
        try:
            from pitchiq.data.pipeline import extract_cricsheet_data
            extract_cricsheet_data()
        except Exception as e:
            print(f"  [Warning] Automatic database initialization failed: {e}")
            print("  Run 'python -m pitchiq.cli build-data' to build dataset.")

    print("=" * 65)
    print("  PitchIQ: Free Professional Cricket Analytics Platform")
    print("=" * 65)
    print(f"  • Web Application:  {url}")
    print(f"  • Swagger API Docs: {url}/docs")
    print(f"  • Model Card:       {os.path.join(CURRENT_DIR, 'reports', 'evaluation_report.md')}")
    print("=" * 65)
    print("Starting server... Press Ctrl+C to terminate.")

    # Open browser
    try:
        webbrowser.open(url)
    except Exception:
        pass

    uvicorn.run(app, host=host, port=port, log_level="info")

if __name__ == "__main__":
    main()
