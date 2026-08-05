"""Entry point that runs INSIDE the sandboxed subprocess.

Invoked as: python3 -m frontier.sandbox.driver <request_path> <response_path>

Reads a JSON request describing what to evaluate, applies rlimits, imports
the candidate module, imports the evaluator module, calls its evaluate(),
and writes a JSON response. Almost everything is wrapped so failures become
a response payload rather than an uncaught exception — the runner
(frontier.eval.local) has much less information to work with if it has to
synthesize a result from exit code and stderr alone, so every distinguishable
failure mode gets its own explicit `kind` in the response.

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

If the process dies before writing any response file at all — a signal, an
os._exit() call, a disk-full on the final write — there is no response for
the runner to read, by construction. This is deliberate: it means a
candidate cannot fake a success by exiting early (e.g. `sys.exit(0)`) hoping
a clean exit code reads as "passed" — the runner never treats a missing
response as anything but a failure attributable to the candidate (see
frontier.eval.local's result-synthesis rule).
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import sys
import traceback
import types

from frontier.sandbox.rlimits import apply_rlimits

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


def _load_module(path: str, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module spec from {path!r}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # SyntaxError and any other import-time
    # exception in the target file propagate from here.
    return module


def _run(request: dict) -> dict:
    candidate_path = request["candidate_path"]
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
            "traceback": traceback.format_exc(),
        }

    evaluate_fn = getattr(evaluator_module, "evaluate", None)
    if evaluate_fn is None or not callable(evaluate_fn):
        return {
            "kind": "driver_error",
            "message": "evaluator module has no callable evaluate() function",
            "traceback": "",
        }

    # Load the candidate. A failure here is the candidate's.
    try:
        candidate_module = _load_module(candidate_path, "frontier_candidate")
    except SyntaxError:
        return {
            "kind": "candidate_import_error",
            "error_type": "no_parse",
            "traceback": traceback.format_exc(),
        }
    except BaseException:
        return {
            "kind": "candidate_import_error",
            "error_type": "no_compile",
            "traceback": traceback.format_exc(),
        }

    # Call evaluate(). Any exception here — including one raised by
    # candidate code the evaluator calls into — is the candidate's fault:
    # scoring a misbehaving candidate is exactly what CRASH means, and the
    # evaluator is not expected to be defensive against every way a
    # candidate can blow up.
    try:
        outcome = evaluate_fn(candidate_module, stage, shard_id, seed)
    except BaseException:
        return {
            "kind": "candidate_crash",
            "traceback": traceback.format_exc(),
        }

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
    if len(argv) != 3:
        print(f"usage: {argv[0]} <request_path> <response_path>", file=sys.stderr)
        return 2

    request_path, response_path = argv[1], argv[2]

    with open(request_path, "r", encoding="utf-8") as f:
        request = json.load(f)

    apply_rlimits(cpu_seconds=float(request["cpu_seconds"]))
    if request.get("elevate_qos", False):
        _elevate_qos()

    response = _run(request)

    # Last, simplest possible operation: minimize the chance that the
    # response-write step itself is where an unhandled failure happens.
    with open(response_path, "w", encoding="utf-8") as f:
        json.dump(response, f)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
