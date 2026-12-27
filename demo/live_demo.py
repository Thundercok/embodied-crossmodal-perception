#!/usr/bin/env python3
"""
ECP Launcher — starts the ECP v0.2 FastAPI Real-Sensor Studio (`server.studio`).
Use `--headless-check` to run automated verification without launching a browser.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.studio import main

if __name__ == "__main__":
    raise SystemExit(main())
