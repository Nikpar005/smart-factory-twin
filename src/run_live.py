"""Ξεκινά το εικονικό εργοστάσιο και τον ζωντανό twin μαζί.  python src/run_live.py [--sec 1.0]"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--sec", default="1.0", help="δευτερόλεπτα ανά ώρα προσομοίωσης")
a = ap.parse_args()
plant = subprocess.Popen([sys.executable, str(here / "live_plant.py"), "--sec", a.sec])
time.sleep(2)
twin = subprocess.Popen([sys.executable, str(here / "live_twin.py")])
try:
    twin.wait()
except KeyboardInterrupt:
    pass
finally:
    for p in (twin, plant):
        p.terminate()
