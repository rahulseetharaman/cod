"""
Runs the remaining grid of bench/run_bench.py on Modal (one CPU container, HTTP clients only), so the laptop can
sleep. Data, results and logs live on the `bench-vol` volume (/data, /results, /logs); results are committed
every 2 minutes, so partial progress is visible and a restart resumes.

  modal volume put bench-vol <local data dir> /data ; modal volume put bench-vol <local results dir> /results
  modal run --detach bench/modal_runner.py
  modal volume get bench-vol /results/bench <local dir>      # pull results back

Secrets: kev-serve-key (KEV_API_KEY, Modal endpoints), jev-key (JEV_API_KEY). Endpoint URLs come from the
deploying environment (KEV4B_URL ... TEACH9B_URL) and are passed into the container env.
"""

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
URL_VARS = ("KEV4B_URL", "KEV9B_URL", "GEN4B_URL", "GEN9B_URL", "TEACH4B_URL", "TEACH9B_URL")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({k: os.environ.get(k, "") for k in URL_VARS} | {"PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE, "/root/webshop/bench", ignore=["__pycache__"])
    .add_local_dir(HERE.parent / "musr", "/root/webshop/musr", ignore=["__pycache__", "*.md"])
    .add_local_dir(HERE.parent / "cladder", "/root/webshop/cladder", ignore=["__pycache__", "*.md"])
)
app = modal.App("bench-runner")
vol = modal.Volume.from_name("bench-vol")

N = "100"   # trimmed from 250 (cost); the 100-subset is nested in the 250-subset (same hash order)
JOBS = [  # (log name, args) — every unfinished run, restricted to the fixed N-question subset
    *[(f"{d}_readout_q9b", ["--dataset", d, "--arm", "readout", "--teacher", "q9b", "--n", N, "--workers", "1"])
      for d in ("musr", "cladder", "bbh", "crux")],
    *[(f"{d}_readout_q4b", ["--dataset", d, "--arm", "readout", "--teacher", "q4b", "--n", N, "--workers", "1"])
      for d in ("bbh", "crux")],
    *[(f"{d}_tot_w9b_{k}", ["--dataset", d, "--arm", "tot", "--writer", "9b", "--decider", k, "--n", N,
                            "--workers", "1"]) for d in ("musr", "cladder", "bbh", "crux") for k in ("kev9b", "jev")],
    *[(f"{d}_tot_w4b_{k}", ["--dataset", d, "--arm", "tot", "--writer", "4b", "--decider", k, "--n", N,
                            "--workers", "1"]) for d in ("bbh", "crux") for k in ("kev4b", "jev")],
    ("crux_direct_kev4b", ["--dataset", "crux", "--arm", "direct", "--decider", "kev4b", "--workers", "4"]),
]


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=4096, timeout=86400,
              secrets=[modal.Secret.from_name("kev-serve-key"), modal.Secret.from_name("jev-key")])
def run_grid(jobs: list | None = None):
    import subprocess
    import threading
    import time

    root = Path("/root/webshop")
    for name in ("data", "results"):
        (root / name).symlink_to(f"/vol/{name}")
    Path("/vol/logs").mkdir(exist_ok=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            vol.commit()

    threading.Thread(target=committer, daemon=True).start()
    procs = []
    for name, args in (jobs or JOBS):
        log = open(f"/vol/logs/{name}.log", "a")
        procs.append((name, subprocess.Popen(["python3", "bench/run_bench.py", "run", *args], cwd=root,
                                             stdout=log, stderr=subprocess.STDOUT)))
    for name, p in procs:
        rc = p.wait()
        print(f"{name}: exit {rc}", flush=True)
    stop.set()
    Path("/vol/logs/ALL_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    vol.commit()


@app.local_entrypoint()
def main():
    run_grid.remote()
