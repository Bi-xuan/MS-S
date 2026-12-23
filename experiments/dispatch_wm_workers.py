"""Dispatch one-hour, five-CPU shared executor workers on WM Slurm clusters."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


PARTITIONS = (
    ("bora", "batch", "hchen23"),
    ("bora", "hima", "hchen23"),
    ("femto", "batch", "hchen23"),
    ("gulf", "batch", "hchen23"),
    ("gulf", "gz", "hchen23"),
    ("astral", "batch", "hchen23"),
    ("kuro", "serial", "hchen23"),
    ("gust", "batch", "undefined"),
)
CPUS = 5
WALLTIME = "01:00:00"


@dataclass(frozen=True)
class Placement:
    cluster: str
    partition: str
    account: str
    node: str = ""
    gpu: bool = False


@dataclass
class Worker:
    placement: Placement
    job_id: str
    submitted: float
    state: str = "PENDING"
    start: str = "N/A"


def remote(cluster, command):
    environment = os.environ.copy()
    if environment.get("SSH_AUTH_SOCK"):
        # UNIX socket paths are length-limited; resolve the reconnectable link
        # before invoking SSH, especially inside a deeply nested run directory.
        environment["SSH_AUTH_SOCK"] = os.path.realpath(environment["SSH_AUTH_SOCK"])
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
         f"{cluster}.sciclone.wm.edu", "bash -ls"],
        input=command + "\n", capture_output=True, text=True, timeout=35,
        env=environment,
    )


def parallel(function, items):
    with ThreadPoolExecutor(max_workers=12) as pool:
        return list(pool.map(function, items))


def resources(placement):
    options = [f"--partition={placement.partition}", f"--account={placement.account}",
               "--nodes=1", "--ntasks=1", f"--cpus-per-task={CPUS}",
               "--mem=4G", f"--time={WALLTIME}"]
    if placement.node:
        options.append(f"--nodelist={placement.node}")
    return options


def available_nodes(cluster):
    try:
        result = remote(cluster, "sinfo -N -h -o 'NODE|%N|%P|%a|%C|%T|%G'")
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode:
        return []
    accounts = {(c, p): a for c, p, a in PARTITIONS}
    placements = []
    for line in result.stdout.splitlines():
        if not line.startswith("NODE|"):
            continue
        _, node, partition, up, counts, state, gres = line.split("|", 6)
        partition = partition.rstrip("*")
        account = accounts.get((cluster, partition))
        idle = int(counts.split("/")[1])
        if account and up == "up" and state in ("idle", "mixed") and idle >= CPUS:
            placements.append(Placement(cluster, partition, account, node, "gpu" in gres))
    return placements


def estimate(placement):
    try:
        result = remote(placement.cluster, shlex.join(
            ["sbatch", "--test-only", *resources(placement), "--wrap=true"]
        ))
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"to start at (\S+) using \d+ processors on nodes (\S+)",
                      result.stdout + result.stderr)
    if result.returncode or match is None:
        return None
    try:
        start = datetime.fromisoformat(match.group(1))
    except ValueError:
        return None
    return start, placement


def placements_for(count, active):
    clusters = sorted({cluster for cluster, _, _ in PARTITIONS})
    occupied = {(w.placement.cluster, w.placement.node) for w in active}
    candidates = [p for nodes in parallel(available_nodes, clusters) for p in nodes
                  if (p.cluster, p.node) not in occupied]
    estimated = [x for x in parallel(estimate, candidates) if x is not None]
    if len(estimated) < count:
        fallback = [Placement(*spec) for spec in PARTITIONS]
        estimated.extend(x for x in parallel(estimate, fallback) if x is not None)
    # Scheduler tests within the next minute all describe practically immediate
    # allocations. Spread those across clusters and prefer non-GPU nodes.
    immediate = datetime.now() + timedelta(seconds=60)
    chosen = []
    counts = {c: sum(w.placement.cluster == c for w in active) for c in clusters}
    while estimated and len(chosen) < count:
        start, placement = min(estimated, key=lambda item: (
            item[0] > immediate,
            item[0] if item[0] > immediate else datetime.min,
            item[1].gpu, counts[item[1].cluster], item[1].cluster, item[1].node,
        ))
        estimated.remove((start, placement))
        counts[placement.cluster] += 1
        chosen.append((start, placement))
    return chosen


def submit(placement, script, root):
    log = root / "logs" / f"worker_{placement.cluster}_%j.out"
    command = shlex.join(["sbatch", "--parsable", *resources(placement),
                         "--job-name=mss_piscines_worker", f"--output={log}",
                         str(script), str(root)])
    result = remote(placement.cluster, f"job=$({command}) && printf 'JOB|%s\\n' \"$job\"")
    match = re.search(r"^JOB\|(\d+)", result.stdout, re.MULTILINE)
    if result.returncode or not match:
        raise RuntimeError(f"Slurm submission on {placement.cluster} failed: {result.stderr}")
    worker = Worker(placement, match.group(1), time.time())
    with (root / "workers.tsv").open("a") as stream:
        stream.write(f"{placement.cluster}\t{placement.partition}\t{placement.node}\t"
                     f"{worker.job_id}\t{CPUS}\t{WALLTIME}\n")
    print(f"Submitted {placement.cluster}/{placement.partition}/{placement.node or 'any'} "
          f"job {worker.job_id}", flush=True)
    return worker


def states(cluster):
    try:
        result = remote(cluster, "squeue -h -u \"$USER\" -o 'JOB|%i|%T|%S|%N'")
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    return {job: (state, start, node) for _, job, state, start, node in
            (line.split("|", 4) for line in result.stdout.splitlines()
             if line.startswith("JOB|"))}


def cancel(worker):
    try:
        result = remote(worker.placement.cluster, f"scancel {worker.job_id}")
        if result.returncode == 0:
            print(f"Canceled {worker.placement.cluster} worker {worker.job_id}", flush=True)
            return True
    except (OSError, subprocess.TimeoutExpired):
        print(f"Unable to cancel {worker.placement.cluster} worker {worker.job_id}", flush=True)
    return False


def refresh(workers):
    clusters = sorted({worker.placement.cluster for worker in workers})
    listings = dict(zip(clusters, parallel(states, clusters)))
    active = []
    for worker in workers:
        listing = listings[worker.placement.cluster]
        if listing is None:
            active.append(worker)
        elif worker.job_id in listing:
            worker.state, worker.start, _ = listing[worker.job_id]
            active.append(worker)
        else:
            print(f"Worker {worker.placement.cluster}/{worker.job_id} left the queue", flush=True)
    return active


def waiting_for_resources(worker):
    if worker.state != "PENDING" or time.time() - worker.submitted < 60:
        return False
    try:
        return datetime.fromisoformat(worker.start) > datetime.now() + timedelta(minutes=1)
    except ValueError:
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worker-script", type=Path, required=True)
    parser.add_argument("--coordinator-script", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    queue = root / "task_queue"
    queue.mkdir()
    (root / "workers.tsv").write_text("cluster\tpartition\tnode\tjob_id\tcpus\twalltime\n")
    workers = []
    with (root / "coordinator.log").open("w") as output:
        coordinator = subprocess.Popen(["bash", str(args.coordinator_script), str(root)],
                                       stdout=output, stderr=subprocess.STDOUT)
        try:
            while coordinator.poll() is None:
                workers = refresh(workers)
                missing = args.count - len(workers)
                if missing:
                    for start, placement in placements_for(missing, workers):
                        if coordinator.poll() is not None:
                            break
                        try:
                            workers.append(submit(placement, args.worker_script, root))
                        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                            print(exc, flush=True)
                elif waiting := [worker for worker in workers if waiting_for_resources(worker)]:
                    # A slot that becomes available elsewhere can replace a long
                    # pending request without interrupting any running worker.
                    alternatives = placements_for(len(waiting), workers)
                    for worker, (start, placement) in zip(waiting, alternatives):
                        if coordinator.poll() is not None or start > datetime.now() + timedelta(seconds=30):
                            break
                        current = states(worker.placement.cluster)
                        if current is None or current.get(worker.job_id, (None,))[0] != "PENDING":
                            continue
                        if cancel(worker):
                            workers.remove(worker)
                            try:
                                workers.append(submit(placement, args.worker_script, root))
                            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                                print(exc, flush=True)
                print(f"Active allocations: {len(workers)}; running: "
                      f"{sum(w.state == 'RUNNING' for w in workers)}", flush=True)
                try:
                    coordinator.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            (queue / "STOP").touch()
            for worker in refresh(workers):
                cancel(worker)
            if coordinator.poll() is None:
                coordinator.terminate()
                coordinator.wait()
    raise SystemExit(coordinator.returncode)


if __name__ == "__main__":
    main()
