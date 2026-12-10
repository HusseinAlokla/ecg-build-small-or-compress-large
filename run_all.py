"""ONE command for the whole v4 experiment (MSI, RTX 3060):

    conda activate csc689
    cd <repo folder>
    python run_all.py

Runs every step in order, each in its own process, logs to results_v4/run_all.log,
and stops at the first error. Re-running skips the steps that already finished
(marker files in results_v4/.done/), so after a crash or a reboot just run it again.
`python run_all.py --list` shows the steps; `--from <step>` restarts from one.

The frozen v3 results (results/, checkpoints/) are never touched.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "results_v4"
DONE = RUN_DIR / ".done"
PY = sys.executable

CAUSAL_ENV = {"CSC689_FEATS": "rr6+med+irr+tmpl+dif_only+causal", "CSC689_RUN": "v4_causal"}

STEPS = [
    # name, command, extra env, rough time on the RTX 3060
    ("check_gpu", [PY, "-c", "import torch; assert torch.cuda.is_available(), 'CUDA not available - activate the csc689 env'; print(torch.__version__, torch.cuda.get_device_name(0))"], {}, "seconds"),
    ("data_mitdb", [PY, "data.py"], {}, "3 min"),
    ("check_data", [PY, "check_data.py"], {}, "seconds"),
    ("data_detected", [PY, "data.py", "--detected"], {}, "3 min"),
    ("smoke_test", [PY, "run_core.py", "--quick"], {"CSC689_RUN": "smoketest"}, "1 min"),
    ("tune", [PY, "tune.py"], {}, "30 min"),
    ("core_32k", [PY, "run_core.py"], {}, "25 min"),
    ("stats_core", [PY, "stats.py"], {}, "3 min"),
    ("alarms_core", [PY, "alarms.py"], {}, "1 min"),
    ("core_8k", [PY, "run_core.py", "--budget", "8"], {}, "15 min"),
    ("stats_8k", [PY, "stats.py", "--dir", "core_8k"], {}, "3 min"),
    ("robust", [PY, "robust.py"], {}, "10 min"),
    ("ablation", [PY, "run_ablation.py"], {}, "40 min"),
    ("stats_ablation", [PY, "stats.py", "--dir", "ablation"], {}, "3 min"),
    ("causal_core", [PY, "run_core.py"], CAUSAL_ENV, "25 min"),
    ("stats_causal", [PY, "stats.py"], CAUSAL_ENV, "3 min"),
    # external databases last: PhysioNet downloads can fail (502); these steps are
    # OPTIONAL – a failure is reported but does not stop the run. Run again later.
    ("data_external", [PY, "data.py", "--external", "svdb", "incartdb"], {}, "5-30 min (download)"),
    ("external", [PY, "external.py"], {}, "10 min"),
    ("stats_svdb", [PY, "stats.py", "--dir", "external_svdb", "--R", "500"], {}, "10-30 min"),
    ("stats_incart", [PY, "stats.py", "--dir", "external_incartdb", "--R", "500"], {}, "10-30 min"),
]
OPTIONAL = {"data_external", "external", "stats_svdb", "stats_incart"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.list:
        for n, cmd, env, t in STEPS:
            print(f"{n:16s} {t:22s} {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))} {env or ''}")
        return
    DONE.mkdir(parents=True, exist_ok=True)
    log = open(RUN_DIR / "run_all.log", "a", encoding="utf-8")

    def say(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); log.write(line + "\n"); log.flush()

    names = [s[0] for s in STEPS]
    if a.start:
        for n in names[names.index(a.start):]:
            (DONE / n).unlink(missing_ok=True)
    say(f"run_all start  python {sys.version.split()[0]}")
    t_all = time.time()
    failed_optional = []
    for n, cmd, env, t in STEPS:
        if a.only is not None and n not in a.only:
            continue
        if (DONE / n).exists():
            say(f"skip {n} (done)")
            continue
        if n == "causal_core":        # the causal run uses the learning rates tuned for v4
            dst = ROOT / "results_v4_causal"
            dst.mkdir(exist_ok=True)
            shutil.copy(RUN_DIR / "lr.json", dst / "lr.json")
        say(f"START {n}  (~{t})")
        t0 = time.time()
        e = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **env)
        with open(RUN_DIR / f"step_{n}.log", "w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, cwd=ROOT, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line); f.write(line)
            p.wait()
        if p.returncode != 0 and n in OPTIONAL:
            say(f"WARNING optional step {n} failed (exit {p.returncode}) - see results_v4/step_{n}.log; continuing. "
                f"Run  python run_all.py  again later to retry it.")
            failed_optional.append(n)
            continue
        if p.returncode != 0:
            say(f"FAILED {n} (exit {p.returncode}) after {(time.time()-t0)/60:.1f} min - see results_v4/step_{n}.log")
            say("fix the problem, then run  python run_all.py  again")
            sys.exit(1)
        (DONE / n).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        say(f"done  {n} in {(time.time()-t0)/60:.1f} min")
    if failed_optional:
        say(f"DONE in {(time.time()-t_all)/60:.0f} min, except optional steps {failed_optional} - run again later to retry")
    else:
        say(f"ALL DONE in {(time.time()-t_all)/60:.0f} min")


if __name__ == "__main__":
    main()
