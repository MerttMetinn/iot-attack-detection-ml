"""Resumable experiment runner.

Every unit of work (one model x task x setting) is a *job* with a stable key.
The driver runs each job in its own child process, with a wall-clock timeout,
and the child writes its result to

    results/runs/<experiment>/<key>.json

the moment it finishes. On restart the driver skips every key that already has
a JSON file, so a crash or power loss costs at most the job that was running.
A job that hits the timeout is recorded as ``status: "timeout"`` (that is a
result too: "did not finish within N seconds") and is skipped as well, unless
``--retry-failed`` is given.

Logs are appended line by line (flushed) to logs/<experiment>.log.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import config


def cap_threads(n: int = config.N_JOBS) -> None:
    """Limit BLAS/OpenMP pools of already imported libraries."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except ImportError:
        pass


def keep_awake() -> None:
    """Stop Windows from sleeping while this process runs (no settings change).

    ES_CONTINUOUS | ES_SYSTEM_REQUIRED stays in force until the process exits.
    The display may still turn off. A sleep would only pause a run, but it
    stretches wall time and can land inside a timed fit/predict.
    """
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


class Logger:
    def __init__(self, name: str):
        self.path = config.LOGS_DIR / ("%s.log" % name)
        self.fh = open(self.path, "a", encoding="utf-8")

    def __call__(self, msg) -> None:
        line = "%s  %s" % (datetime.now().strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


class ResultStore:
    def __init__(self, experiment: str):
        self.dir = config.RESULTS_DIR / "runs" / experiment
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.dir / ("%s.json" % key)

    def get(self, key: str):
        p = self.path(key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def done(self, key: str, retry_failed: bool = False) -> bool:
        rec = self.get(key)
        if rec is None:
            return False
        return not (retry_failed and rec.get("status") != "ok")

    def save(self, key: str, record: dict) -> None:
        # write-then-rename, so a crash never leaves a half-written file
        tmp = self.path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.path(key))

    def all(self) -> list:
        return [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(self.dir.glob("*.json"))]


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a job and its joblib/loky workers (proc.kill() would orphan them)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
    else:
        proc.kill()
    proc.communicate()


def run_jobs(script: str, experiment: str, keys: list, timeout: float, log: Logger,
             extra_args=(), retry_failed: bool = False) -> None:
    """Run ``python <script> --worker <key>`` for every pending key."""
    store = ResultStore(experiment)
    pending = [k for k in keys if not store.done(k, retry_failed)]
    log("%s: %d jobs, %d already done, %d to run (timeout %ds each)"
        % (experiment, len(keys), len(keys) - len(pending), len(pending), timeout))
    for i, key in enumerate(pending, 1):
        log("[%d/%d] start %s" % (i, len(pending), key))
        cmd = [sys.executable, script, "--worker", key, *extra_args]
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, cwd=Path(script).resolve().parent)
        try:
            out, err_text = proc.communicate(timeout=timeout)
            if proc.returncode != 0:
                err = (err_text or "").strip().splitlines()[-1:] or ["?"]
                log("  %s FAILED (exit %d): %s" % (key, proc.returncode, err[0]))
                store.save(key, {"key": key, "status": "error", "error": err[0],
                                 "stderr_tail": (err_text or "")[-2000:]})
            else:
                for line in out.strip().splitlines():
                    log("  " + line)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            log("  %s TIMEOUT after %ds" % (key, timeout))
            store.save(key, {"key": key, "status": "timeout", "timeout_s": timeout})
        log("[%d/%d] end   %s (%.1fs)" % (i, len(pending), key, time.perf_counter() - t0))


def run_batches(script: str, experiment: str, batches: list, timeout_per_key: float,
                log: Logger, extra_args=(), parallel: int = 1,
                retry_failed: bool = False) -> None:
    """Run groups of keys, one child process per group, ``parallel`` at a time.

    The worker gets ``--worker k1,k2,...`` and must save each key's JSON as soon
    as that key finishes. A group's timeout is ``timeout_per_key * len(group)``;
    on timeout the first key without a result is recorded as the timed-out one
    and the rest of the group is re-queued, so one slow key never takes its
    neighbours down with it.
    """
    store = ResultStore(experiment)
    queue = [[k for k in b if not store.done(k, retry_failed)] for b in batches]
    queue = [b for b in queue if b]
    n_keys = sum(len(b) for b in queue)
    log("%s: %d keys pending in %d groups, %d parallel"
        % (experiment, n_keys, len(queue), parallel))

    def one(group):
        while group:
            cmd = [sys.executable, script, "--worker", ",".join(group), *extra_args]
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, cwd=Path(script).resolve().parent)
            try:
                out, err_text = proc.communicate(timeout=timeout_per_key * len(group))
                for line in out.strip().splitlines():
                    log("  " + line)
                if proc.returncode != 0:
                    err = (err_text or "").strip().splitlines()[-1:] or ["?"]
                    bad = next((k for k in group if not store.done(k)), group[0])
                    log("  %s FAILED (exit %d): %s" % (bad, proc.returncode, err[0]))
                    store.save(bad, {"key": bad, "status": "error", "error": err[0],
                                     "stderr_tail": (err_text or "")[-2000:]})
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                bad = next((k for k in group if not store.done(k)), group[0])
                log("  %s TIMEOUT (group of %d, %.0fs)"
                    % (bad, len(group), time.perf_counter() - t0))
                store.save(bad, {"key": bad, "status": "timeout",
                                 "timeout_s": timeout_per_key})
            left = [k for k in group if not store.done(k)]
            if len(left) == len(group):  # clean exit but nothing saved: do not spin
                store.save(left[0], {"key": left[0], "status": "error",
                                     "error": "worker exited without saving a result"})
                left = left[1:]
            group = left

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        list(ex.map(one, queue))
