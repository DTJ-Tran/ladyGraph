"""
Runs every core lesson in order. Each lesson is also runnable on its own:

    PYTHONPATH=. python ladygraph/tutorial/01_core/04_registry.py
"""
import runpy
import sys
from pathlib import Path

here = Path(__file__).parent
sys.path.insert(0, str(here))        # so lessons can `import sample_data`

for lesson in sorted(here.glob("0[1-9]_*.py")):
    runpy.run_path(str(lesson), run_name="__main__")
