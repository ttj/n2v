"""The work of one question of ``n2v batch``, done in a process of its own (see n2v.cli.batch)."""

import os
import signal
import threading
import time
from typing import Any, Mapping, Optional, Tuple

import numpy as np

import n2v
from n2v._budget import out_of_memory

# What `n2v.verify` says in capitals, in the words of the VNN-LIB standard.
_WORDS = {"SAT": "sat", "UNSAT": "unsat", "UNKNOWN": "unknown"}

# (verdict, method, note, counterexample as (x, y))
Answer = Tuple[str, str, str, Optional[Tuple[np.ndarray, np.ndarray]]]


def ask(question, options: Mapping[str, Any], workers: int) -> Answer:
    """The answer of `n2v.verify` to the question."""
    n2v.set_parallel(workers > 1, n_workers=workers)
    result = n2v.verify(question.network, question.property, **options)
    if result.verdict == "UNKNOWN":
        outcomes = [stage.outcome for stage in result.stages]
        verdict = "timed-out" if outcomes[-1:] == ["timeout"] else "memory" if "memory" in outcomes else "unknown"
        return verdict, "", result.reason, None
    found = result.counterexample
    return (_WORDS[result.verdict], result.stages[-1].method, result.reason,
            None if found is None else (np.asarray(found.x), np.asarray(found.y)))


def _limit_memory(gib: float) -> None:
    """Let an allocation fail that takes this process over the limit, so that a method can end and the next one run.

    The system counts what is reserved. That is more than what is in use, so what is only reserved now is added.
    """
    import resource               # Windows has none
    held = {"VmData": 0, "RssAnon": 0}
    with open("/proc/self/status") as status:
        for line in status:
            name, _, value = line.partition(":")
            if name in held:
                held[name] = int(value.split()[0]) * 1024
    _, most = resource.getrlimit(resource.RLIMIT_DATA)
    limit = int(gib * 2 ** 30) + max(0, held["VmData"] - held["RssAnon"])
    resource.setrlimit(resource.RLIMIT_DATA, (limit if most == resource.RLIM_INFINITY else min(limit, most), most))


def serve(work, question, options, workers: int, memory: Optional[float], answers, lifeline) -> None:
    """The body of the process: send what `work` returns, or an error as an answer, with the time of its end."""
    os.setsid()                   # a process group of its own, which the command stops as a whole
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_DFL)

    def stop_with_the_command():
        try:
            lifeline.recv()       # ends when the command is gone, however it ended
        except (EOFError, OSError):
            pass
        os.killpg(0, signal.SIGKILL)

    threading.Thread(target=stop_with_the_command, daemon=True).start()
    try:
        if memory is not None:
            _limit_memory(memory)
        answer = work(question, options, workers)
    except Exception as error:    # one question that fails leaves the others
        text = " ".join(f"{type(error).__name__}: {error}".split())
        full = out_of_memory(error)
        if full and memory is not None:
            text = f"over the limit of {memory:g} GiB. {text}"
        answer = ("memory" if full else "error", "", text, None)
    answers.send((time.monotonic(), answer))      # one clock for all processes of the system
