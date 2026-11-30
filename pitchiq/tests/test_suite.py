"""
Test suite bridge allowing test execution via `python -m unittest discover pitchiq/tests`.
"""

import sys
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.test_adapters import *
from tests.test_ai_copilot import *
from tests.test_live_ws import *
from tests.test_models import *
from tests.test_pitchiq import *
from tests.test_sql_safety import *
from tests.test_tracking import *
