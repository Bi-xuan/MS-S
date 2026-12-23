"""Optional shared-filesystem task executor for independently scheduled nodes."""

import argparse
from collections import OrderedDict
import multiprocessing
import os
from pathlib import Path
import pickle
import random
import threading
import time
import traceback
import uuid


QUEUE_ENV = "MS_S_TASK_QUEUE"
HEARTBEAT_SECONDS = 5
CLAIM_TIMEOUT_SECONDS = 90
POLL_SECONDS = 0.5


def shared_executor_enabled():
    return bool(os.environ.get(QUEUE_ENV))


def queue_directories(root):
    directories = tuple(root / name for name in ("tasks", "claims", "results"))
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def write_pickle(path, value, *, first_writer=False):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        if first_writer:
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def iter_shared_results(function, tasks, *, max_pending, ordered=False):
    """Queue bounded batches and yield results as workers complete them.

    Expired claims are released when a worker disappears before returning a
    result. Each task retains its arguments, including seeds and warm starts.
    """
    if max_pending < 1:
        raise ValueError("max_pending must be positive.")
    root = Path(os.environ[QUEUE_ENV])
    task_dir, claim_dir, result_dir = queue_directories(root)
    batch = uuid.uuid4().hex
    task_iter = enumerate(tasks)
    pending = OrderedDict()
    completed = {}
    next_result = 0

    def enqueue():
        while len(pending) < max_pending:
            try:
                index, task = next(task_iter)
            except StopIteration:
                break
            name = f"{batch}-{index:08d}.pkl"
            pending[name] = index
            write_pickle(task_dir / name, (function, task))

    enqueue()
    while pending:
        if (root / "STOP").exists():
            raise RuntimeError("The shared executor was stopped before completing its tasks.")
        ready = []
        for name in pending:
            if (result_dir / name).is_file():
                ready.append(name)
        for name in ready:
            success, result = read_pickle(result_dir / name)
            # Remove the task first, so another worker cannot claim it anew.
            (task_dir / name).unlink(missing_ok=True)
            (claim_dir / name).unlink(missing_ok=True)
            (result_dir / name).unlink(missing_ok=True)
            index = pending.pop(name)
            if not success:
                raise RuntimeError(f"A shared worker failed:\n{result}")
            enqueue()
            if ordered:
                completed[index] = result
                while next_result in completed:
                    yield completed.pop(next_result)
                    next_result += 1
            else:
                yield result

        if not ready:
            now = time.time()
            for name in pending:
                claim = claim_dir / name
                try:
                    expired = now - claim.stat().st_mtime > CLAIM_TIMEOUT_SECONDS
                    if expired and not (result_dir / name).exists():
                        claim.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
            time.sleep(POLL_SECONDS)


def heartbeat(claim, token, finished):
    while not finished.wait(HEARTBEAT_SECONDS):
        try:
            if claim.read_text() != token:
                return
            os.utime(claim, None)
        except FileNotFoundError:
            return


def worker_loop(root):
    """Execute claimed tasks until the coordinator stops the shared pool."""
    task_dir, claim_dir, result_dir = queue_directories(root)
    token = uuid.uuid4().hex
    while not (root / "STOP").exists():
        claims = set(os.listdir(claim_dir))
        results = set(os.listdir(result_dir))
        available = [name for name in os.listdir(task_dir)
                     if name.endswith(".pkl") and not name.startswith(".")
                     and name not in claims and name not in results]
        random.shuffle(available)
        for name in available:
            claim = claim_dir / name
            try:
                with claim.open("x") as stream:
                    stream.write(token)
            except FileExistsError:
                continue
            try:
                function, task = read_pickle(task_dir / name)
            except FileNotFoundError:
                claim.unlink(missing_ok=True)
                continue

            finished = threading.Event()
            pulse = threading.Thread(target=heartbeat, args=(claim, token, finished), daemon=True)
            pulse.start()
            try:
                try:
                    value = (True, function(task))
                except Exception:
                    value = (False, traceback.format_exc())
                if (task_dir / name).exists():
                    write_pickle(result_dir / name, value, first_writer=True)
            finally:
                finished.set()
                pulse.join()
            break
        else:
            time.sleep(POLL_SECONDS + random.random() * POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=worker_loop, args=(args.queue,))
                 for _ in range(args.workers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode != 0 for process in processes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
