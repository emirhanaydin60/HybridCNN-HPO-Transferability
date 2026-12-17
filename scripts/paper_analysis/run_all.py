"""Re-run all paper analysis steps (CPU only). Usage: python -I scripts/paper_analysis/run_all.py"""
import subprocess, sys, pathlib, os
here = pathlib.Path(__file__).resolve().parent
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
for s in ["p01_parse_candidates", "p02_stats", "p03_candidates", "p04_landscape", "p05_fidelity",
          "p07_cost", "p08_transfer"]:
    print("==", s, flush=True)
    subprocess.run([sys.executable, "-I", str(here / f"{s}.py")], check=True, env=env)
