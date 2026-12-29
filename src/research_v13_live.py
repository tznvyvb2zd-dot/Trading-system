import os, runpy
from pathlib import Path
os.environ["TS_VARIANT"] = "live"
runpy.run_path(str(Path(__file__).with_name("research_v13_survivorship.py")), run_name="__main__")
