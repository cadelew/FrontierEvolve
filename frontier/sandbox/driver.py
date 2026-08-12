"""Trusted evaluator driver with a separately sandboxed candidate worker.

Invoked as: python3 -m frontier.sandbox.driver <response_fd>

Reads a JSON request from **stdin**, applies rlimits, imports the trusted
evaluator, starts a separately sandboxed candidate worker, and calls the
evaluator with an RPC proxy for the candidate symbols. It writes a JSON
response to an **inherited file descriptor**. Almost everything is wrapped so
failures become a response payload rather than an uncaught exception — the
runner (frontier.eval.local) has much less information to work with if it has
to synthesize a result from exit code and stderr alone, so every
distinguishable failure mode gets its own explicit `kind` in the response.

Neither channel is a path, and that is the point. Seatbelt's rules are
path-based, and the profile has to grant the candidate write access to the
scratch directory, so any file the driver could write there the candidate
could write too — and any file the driver could read, the candidate could
read. Descriptors are capabilities rather than paths, so:

  - the candidate can no longer read its own stage, shard_id, or seed, which
    it could previously just read back out of request.json in its cwd; and
  - the candidate worker never inherits the driver's response channel; and
  - the response channel is closed immediately after the driver writes to it,
    so nothing running later can append to it.

Response `kind` values and what they mean to the runner:

  "outcome"                -> a genuine EvalOutcome from evaluate() completing.
                               Only this kind can ever resolve to EvalStatus.OK.
  "candidate_import_error" -> the CANDIDATE's source didn't load. Candidate's
                               fault (NO_PARSE / NO_COMPILE), not ours.
  "candidate_crash"        -> evaluate() raised — including an exception
                               raised by candidate code the evaluator called
                               into. Candidate's fault (CRASH), not ours.
  "driver_error"           -> the EVALUATOR module (task-author code, not the
                               candidate) failed to load, is missing
                               evaluate(), or evaluate() returned something
                               that isn't an EvalOutcome. Our fault
                               (INFRA_ERROR): the task definition is broken,
                               not the candidate.

If the process dies before writing any response at all — a signal, an
os._exit() call, a closed channel — there is nothing for the runner to read,
by construction. This is deliberate: it means a candidate cannot fake a
success by exiting early (e.g. `sys.exit(0)`) hoping a clean exit code reads
as "passed" — the runner never treats a missing response as anything but a
failure attributable to the candidate (see frontier.eval.local's
result-synthesis rule).
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import json
import os
import struct
import subprocess
import sys
import time
import traceback
import types
from collections.abc import Callable
from typing import Any

from frontier.sandbox.rlimits import apply_rlimits

# As early as possible: everything after this point (module loads, and the
# candidate's own imports) is charged against the stage's wall-clock limit but
# is invisible to the candidate's own clock. See _run().
_STARTED_AT = time.monotonic()

# Kept in sync with frontier.eval.local._TIME_BUDGET_ENV. Not imported from
# there: this module runs inside the sandbox, where importing the runner would
# pull the whole engine in behind it.
_TIME_BUDGET_ENV = "FRONTIER_TIME_BUDGET_S"

# Tracebacks are the only unbounded field in a response, and the response now
# travels through a pipe with a finite buffer. The runner truncates to 2000
# characters anyway, so this bound discards nothing anyone reads while
# keeping the whole payload far below any plausible pipe capacity.
_TRACEBACK_LIMIT = 4000
_MAX_FRAME = 64 * 1024 * 1024

# QOS_CLASS_USER_INITIATED from Apple's sys/qos.h, verified empirically
# against this machine (pthread_set_qos_class_self_np + a readback via
# pthread_get_qos_class_np both confirm 0x19 round-trips correctly) rather
# than trusted from memory. Best-effort only — see _elevate_qos below; the
# plan is explicit that QoS hints *bias* scheduling toward P-cores without
# *guaranteeing* placement, so this can never be more than a nudge.
_QOS_CLASS_USER_INITIATED = 0x19


def _elevate_qos() -> None:
    """Ask the scheduler to prefer a performance core for this process.
    Only called for measurement-mode stages (see main()) — throughput-mode
    stages want normal scheduling so they don't starve everything else.
    Silently no-ops on any failure: wrong symbol name, non-Darwin platform,
    a future macOS removing the API. None of those should turn a timing run
    into a hard failure."""
    try:
        libc = ctypes.CDLL(None)
        fn = libc.pthread_set_qos_class_self_np
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_uint32, ctypes.c_int]
        fn(_QOS_CLASS_USER_INITIATED, 0)
    except (OSError, AttributeError):
        pass


def _tb() -> str:
    return traceback.format_exc()[-_TRACEBACK_LIMIT:]


def _load_module(path: str, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module spec from {path!r}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # SyntaxError and any other import-time
    # exception in the target file propagate from here.
    return module


def _read_exact(fd: int, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("candidate worker closed its response channel")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(fd: int) -> dict:
    size = struct.unpack("!I", _read_exact(fd, 4))[0]
    if size > _MAX_FRAME:
        raise ValueError(f"candidate worker frame too large: {size}")
    value = json.loads(_read_exact(fd, size))
    if not isinstance(value, dict):
        raise ValueError("candidate worker response is not an object")
    return value


def _write_all(fd: int, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        offset += os.write(fd, data[offset:])


def _write_frame(fd: int, payload: dict) -> None:
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    _write_all(fd, struct.pack("!I", len(data)) + data)


class CandidateImportError(Exception):
    def __init__(self, error_type: str, remote_traceback: str) -> None:
        super().__init__(remote_traceback)
        self.error_type = error_type
        self.remote_traceback = remote_traceback


class CandidateProxy:
    """Evaluator-facing module proxy backed by one sandboxed worker."""

    def __init__(self, request: dict) -> None:
        to_worker_read, self._to_worker = os.pipe()
        self._from_worker, from_worker_write = os.pipe()
        command = [
            "/usr/bin/sandbox-exec",
            "-f",
            request["profile_path"],
            request["python_path"],
            "-B",
            request["worker_path"],
            str(to_worker_read),
            str(from_worker_write),
            request["candidate_path"],
            json.dumps(request.get("required_symbols", [])),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                close_fds=True,
                pass_fds=(to_worker_read, from_worker_write),
                env={
                    **os.environ,
                    "PYTHONFAULTHANDLER": "1",
                    "PYTHONNOUSERSITE": "1",
                },
            )
        finally:
            os.close(to_worker_read)
            os.close(from_worker_write)
        try:
            ready = _read_frame(self._from_worker)
        except BaseException as exc:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._process.wait(timeout=0.2)
            code = self._process.poll()
            self.close()
            raise RuntimeError(f"candidate worker handshake failed (exit={code}): {exc}") from exc
        if ready.get("kind") == "import_error":
            self.close()
            raise CandidateImportError(str(ready.get("error_type")), str(ready.get("traceback", "")))
        if ready.get("kind") != "ready":
            self.close()
            raise RuntimeError(f"invalid candidate worker handshake: {ready!r}")

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                _write_frame(self._to_worker, {"name": name, "args": list(args), "kwargs": kwargs})
                response = _read_frame(self._from_worker)
            except (BrokenPipeError, EOFError) as exc:
                raise RuntimeError("candidate worker exited without returning a value") from exc
            if response.get("kind") == "return":
                return response.get("value")
            if response.get("kind") == "call_error":
                raise RuntimeError(str(response.get("traceback", "candidate call failed")))
            raise RuntimeError(f"invalid candidate worker response: {response!r}")

        return call

    def close(self) -> None:
        for name in ("_to_worker", "_from_worker"):
            fd = getattr(self, name, None)
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
                setattr(self, name, None)
        process = getattr(self, "_process", None)
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.5)
            if process.poll() is None:
                process.kill()
                process.wait()


def _run(request: dict) -> dict:
    evaluator_path = request["evaluator_path"]
    stage = request["stage"]
    shard_id = request["shard_id"]
    seed = request["seed"]

    # Load the evaluator (trusted task-author code). A failure here is ours.
    try:
        evaluator_module = _load_module(evaluator_path, "frontier_evaluator")
    except BaseException:
        return {
            "kind": "driver_error",
            "message": "failed to load evaluator module",
            "traceback": _tb(),
        }

    evaluate_fn = getattr(evaluator_module, "evaluate", None)
    if evaluate_fn is None or not callable(evaluate_fn):
        return {
            "kind": "driver_error",
            "message": "evaluator module has no callable evaluate() function",
            "traceback": "",
        }

    # Restate the time budget as what is actually *left*, now that both
    # modules are loaded.
    #
    # The runner sets FRONTIER_TIME_BUDGET_S to the stage's wall-clock limit,
    # but that clock starts at process spawn while a candidate's own
    # time.monotonic() starts when its code runs. Everything between —
    # sandbox-exec, interpreter startup, and the candidate's own imports — is
    # charged to the limit and invisible to the candidate. Importing numpy and
    # scipy alone measures 0.65s, and total startup 0.77s.
    #
    # Against the 30s scoring stage that is 2.6% and harmless. Against the 5s
    # screening stages it is 15%, so a candidate spending the 90% of its
    # budget the contract recommends overruns and scores nothing. Measured: 33
    # of 108 candidates in one run read the variable, budgeted correctly
    # against it, and were still killed at s0_import.
    elapsed = time.monotonic() - _STARTED_AT
    budget = os.environ.get(_TIME_BUDGET_ENV)
    if budget is not None:
        # Unparseable: leave whatever the runner set rather than guess.
        with contextlib.suppress(ValueError):
            os.environ[_TIME_BUDGET_ENV] = f"{max(0.0, float(budget) - elapsed):g}"

    # Import the candidate only after the trusted evaluator is ready. The
    # worker receives the *remaining* stage budget and never sees stage,
    # shard, seed, evaluator path, or the driver's response descriptor.
    try:
        candidate_module = CandidateProxy(request)
    except CandidateImportError as exc:
        return {
            "kind": "candidate_import_error",
            "error_type": exc.error_type,
            "traceback": exc.remote_traceback,
        }
    except BaseException:
        return {"kind": "candidate_import_error", "error_type": "no_compile", "traceback": _tb()}

    # Call evaluate(). Any exception here — including one raised by
    # candidate code the evaluator calls into — is the candidate's fault:
    # scoring a misbehaving candidate is exactly what CRASH means, and the
    # evaluator is not expected to be defensive against every way a
    # candidate can blow up.
    try:
        try:
            outcome = evaluate_fn(candidate_module, stage, shard_id, seed)
        except BaseException:
            return {
                "kind": "candidate_crash",
                "traceback": _tb(),
            }
    finally:
        candidate_module.close()

    # Deferred import: only needed for the isinstance check below, and
    # importing it before this point would count against the evaluator's
    # own import-failure handling above for no reason.
    from frontier.spec import EvalOutcome

    if not isinstance(outcome, EvalOutcome):
        return {
            "kind": "driver_error",
            "message": f"evaluate() must return an EvalOutcome, got {type(outcome)!r}",
            "traceback": "",
        }

    return {"kind": "outcome", "outcome": outcome.to_json_dict()}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <response_fd>", file=sys.stderr)
        return 2

    response_fd = int(argv[1])
    request = json.loads(sys.stdin.read())

    apply_rlimits(cpu_seconds=float(request["cpu_seconds"]))
    if request.get("elevate_qos", False):
        _elevate_qos()

    response = _run(request)

    # Last, simplest possible operation: minimize the chance that the
    # response-write step itself is where an unhandled failure happens.
    # One newline-terminated frame, then close — closing is what stops
    # anything running after us (an atexit handler registered by candidate
    # code) from appending a second frame the runner would read instead.
    payload = (json.dumps(response) + "\n").encode("utf-8")
    try:
        os.write(response_fd, payload)
    finally:
        os.close(response_fd)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
