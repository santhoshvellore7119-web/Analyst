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
