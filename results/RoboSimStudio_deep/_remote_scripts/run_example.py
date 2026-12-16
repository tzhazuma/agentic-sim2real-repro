"""Run a RoboSimStudio example headlessly with rss.view stubbed out."""
import os
import runpy
import sys

import robosimstudio as rss

rss.view = lambda *a, **k: None  # noqa: E731
try:
    rss.viewer = lambda *a, **k: None  # noqa: E731
except Exception:
    pass

path = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
sys.argv = [path]
runpy.run_path(path, run_name="__main__")
