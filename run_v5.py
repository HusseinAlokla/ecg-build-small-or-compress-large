"""v5 – the same experiment with MORE TRAINING DATA (MIT-BIH DS1 + SVDB).

    conda activate csc689
    cd <repo folder>
    python run_v5.py

About 5–7 hours on the RTX 3060. Logs to results_v5\\run_v5.log, stops at the first
error, and skips finished steps when run again (same behaviour as run_all.py).

What changes against v4: only the training set (DS1 + SVDB, 100 patients, 13,137 S beats
instead of 943). Inputs, models, budgets, seeds, recipe, tuning budget and statistics are
identical. Test sets: MIT-BIH DS2 and INCART (SVDB is training data now, so it is never
used for testing). v4 results (results_v4\\) are not touched; v4 stays the standard-protocol
result that is compared with the published benchmarks.
"""
import sys

import run_all as RA

PY = sys.executable
V5 = {"CSC689_TRAIN": "ds1+svdb", "CSC689_RUN": "v5"}

RA.RUN_DIR = RA.ROOT / "results_v5"
RA.DONE = RA.RUN_DIR / ".done"
RA.OPTIONAL = set()
RA.STEPS = [
    ("check_gpu", RA.STEPS[0][1], {}, "seconds"),
    ("check_caches", [PY, "-c", "import config as C; import sys; m=[n for n in ('ds1','ds2','svdb','incartdb') "
                      "if not (C.CACHE_DIR/(n+'.npz')).exists()]; sys.exit('missing caches: '+str(m)) if m else print('caches ok')"], V5, "seconds"),
    ("smoke_test", [PY, "run_core.py", "--quick"], {**V5, "CSC689_RUN": "smoketest_v5"}, "2 min"),
    ("tune", [PY, "tune.py"], V5, "2-2.5 h"),
    ("core_32k", [PY, "run_core.py"], V5, "1.5-2 h"),
    ("stats_core", [PY, "stats.py"], V5, "5 min"),
    ("alarms_core", [PY, "alarms.py"], V5, "1 min"),
    ("core_8k", [PY, "run_core.py", "--budget", "8"], V5, "1-1.5 h"),
    ("stats_8k", [PY, "stats.py", "--dir", "core_8k"], V5, "5 min"),
    ("external", [PY, "external.py", "--dbs", "incartdb"], V5, "5 min"),
    ("stats_incart", [PY, "stats.py", "--dir", "external_incartdb", "--R", "500"], V5, "10-30 min"),
]

if __name__ == "__main__":
    RA.RUN_DIR.mkdir(parents=True, exist_ok=True)
    RA.main()
