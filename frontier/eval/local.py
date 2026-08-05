"""Subprocess-based local Runner.

Sandboxes each evaluation in a fresh process (Seatbelt profile + rlimits +
memory watchdog + wall-clock timeout — see frontier/sandbox/__init__.py for
why all four layers exist), and turns the driver's JSON response — or its
deliberate absence — into an `EvalResult` via the taxonomy documented in
frontier/sandbox/driver.py's module docstring.

Two evaluation disciplines, selected by `StageSpec.mode` (see frontier.spec
for why both exist — this machine has 4 P-cores / 6 E-cores and no OS-level
CPU-affinity API, so a throughput-mode timing number cannot be trusted):

  THROUGHPUT — one sandboxed run, no repeats.
  MEASUREMENT — `stage.repeats` sequential runs at concurrency 1 with an
    elevated QoS hint, merged into (mean, variance, n). If the coefficient
    of variation for any metric exceeds `stage.max_coefficient_of_variation`,
    the result is rejected as untrustworthy (INFRA_ERROR) rather than
    reported — a noisy number recorded as fact is worse than an honest
    "couldn't measure this reliably."
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import shutil
import signal
import statistics
import sys
import tempfile
import time
import uuid

from frontier.sandbox.seatbelt import write_profile
from frontier.sandbox.watchdog import MemoryLimitExceeded, kill_process_group, watch_memory
from frontier.spec import EvalMode, EvalOutcome, StageSpec
from frontier.store import ContentStore
from frontier.types import STDOUT_HEAD_BYTES, EvalResult, EvalStatus, FailureKind, Metric

# Forces every BLAS backend a candidate might import (numpy, scipy, ...) to
# run single-threaded. Without this, N concurrent evaluator subprocesses
# each spin up their own BLAS thread pool -> N^2 thread oversubscription on
# a 4-P-core machine. See the plan's throughput design.
_THREAD_PIN_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

# Grace period between a wall-clock-timeout SIGKILL and giving up on
# reaping the process. Should never actually be hit — SIGKILL is
# unblockable — but a process wedged in uninterruptible kernel I/O can, in
# principle, delay reaping past the signal itself.
_REAP_GRACE_S = 2.0


class LocalRunner:
    """Runner implementation: sandboxed subprocess on this machine."""

    def __init__(
        self,
        *,
        store: ContentStore | None = None,
        machine_class: str = "local-dev",
        work_root: pathlib.Path | str | None = None,
        keep_scratch: bool = False,
    ) -> None:
        self.store = store
        self.machine_class = machine_class
        self.work_root = (
            pathlib.Path(work_root) if work_root else pathlib.Path(tempfile.gettempdir()) / "frontier-eval"
        )
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.keep_scratch = keep_scratch

    async def evaluate(
        self,
        *,
        candidate_path: pathlib.Path,
        evaluator_path: pathlib.Path,
        stage: StageSpec,
        shard_id: str,
        seed: int,
        evaluator_version: str = "unknown",
    ) -> EvalResult:
        if stage.mode is EvalMode.THROUGHPUT:
            return await self._run_once(
                candidate_path, evaluator_path, stage, shard_id, seed, evaluator_version, elevate_qos=False
            )
        return await self._run_measurement(candidate_path, evaluator_path, stage, shard_id, seed, evaluator_version)

    # -- measurement mode: sequential repeats, merged with variance check --

    async def _run_measurement(
        self,
        candidate_path: pathlib.Path,
        evaluator_path: pathlib.Path,
        stage: StageSpec,
        shard_id: str,
        seed: int,
        evaluator_version: str,
    ) -> EvalResult:
        results: list[EvalResult] = []
        for _ in range(stage.repeats):
            # Same seed every repeat, deliberately: measurement mode exists
            # to isolate machine/timing noise, not to sample the
            # candidate's own behavior across seeds — varying the seed
            # would conflate two different sources of variance.
            r = await self._run_once(
                candidate_path, evaluator_path, stage, shard_id, seed, evaluator_version, elevate_qos=True
            )
            if r.status is EvalStatus.FAILED:
                # No point measuring a broken candidate repeatedly, and a
                # failure on repeat 1 is exactly as informative as one on
                # repeat N — short-circuit for throughput.
                return r
            results.append(r)

        metric_names = {m.name for r in results for m in r.metrics}
        merged: list[Metric] = []
        rejected_reason: str | None = None

        for name in metric_names:
            values = [r.metric(name).mean for r in results]
            mean = statistics.fmean(values)
            variance = statistics.pvariance(values, mu=mean) if len(values) > 1 else 0.0
            cv = (variance**0.5) / abs(mean) if mean != 0 else float("inf")
            if cv > stage.max_coefficient_of_variation:
                rejected_reason = (
                    f"metric {name!r}: coefficient of variation {cv:.3f} exceeds "
                    f"threshold {stage.max_coefficient_of_variation:.3f} across "
                    f"{len(values)} repeats (values={values!r})"
                )
            merged.append(Metric(name=name, mean=mean, variance=variance, n=len(values)))

        total_duration = sum(r.duration_s for r in results)

        if rejected_reason is not None:
            return EvalResult(
                status=EvalStatus.FAILED,
                stage=stage.name,
                duration_s=total_duration,
                failure_kind=FailureKind.INFRA_ERROR,
                failure_signature=rejected_reason,
                machine_class=self.machine_class,
                evaluator_version=evaluator_version,
            )

        return EvalResult(
            status=EvalStatus.OK,
            stage=stage.name,
            duration_s=total_duration,
            metrics=tuple(merged),
            machine_class=self.machine_class,
            evaluator_version=evaluator_version,
        )

    # -- one sandboxed subprocess execution --

    async def _run_once(
        self,
        candidate_path: pathlib.Path,
        evaluator_path: pathlib.Path,
        stage: StageSpec,
        shard_id: str,
        seed: int,
        evaluator_version: str,
        *,
        elevate_qos: bool,
    ) -> EvalResult:
        run_id = uuid.uuid4().hex
        scratch = self.work_root / run_id
        scratch.mkdir(parents=True)
        try:
            request_path = scratch / "request.json"
            response_path = scratch / "response.json"
            request_path.write_text(
                json.dumps(
                    {
                        "candidate_path": str(pathlib.Path(candidate_path).resolve()),
                        "evaluator_path": str(pathlib.Path(evaluator_path).resolve()),
                        "stage": stage.name,
                        "shard_id": shard_id,
                        "seed": seed,
                        "cpu_seconds": stage.effective_cpu_seconds,
                        "elevate_qos": elevate_qos,
                    }
                ),
                encoding="utf-8",
            )

            profile = write_profile(scratch, dest=scratch / "profile.sb")
            cmd = profile.command_prefix() + [
                sys.executable,
                "-B",  # don't attempt .pyc cache writes — scratch-only fs anyway
                "-m",
                "frontier.sandbox.driver",
                str(request_path),
                str(response_path),
            ]
            env = {
                **_THREAD_PIN_ENV,
                "PATH": "/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
            }

            start = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(scratch),
                env=env,
                start_new_session=True,  # own process group -> killpg reaches everything
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            timed_out, oom, stdout, stderr = await self._supervise(proc, stage.timeout_s, stage.memory_limit_bytes)
            duration_s = time.monotonic() - start

            response = self._read_response(response_path)
            stdout_head, stdout_hash = self._capture_output(stdout)
            stderr_head, stderr_hash = self._capture_output(stderr)

            return self._build_result(
                stage=stage,
                duration_s=duration_s,
                response=response,
                timed_out=timed_out,
                oom=oom,
                returncode=proc.returncode,
                stdout_head=stdout_head,
                stdout_hash=stdout_hash,
                stderr_head=stderr_head,
                stderr_hash=stderr_hash,
                evaluator_version=evaluator_version,
            )
        finally:
            if not self.keep_scratch:
                shutil.rmtree(scratch, ignore_errors=True)

    async def _supervise(
        self, proc: asyncio.subprocess.Process, timeout_s: float, memory_limit_bytes: int
    ) -> tuple[bool, bool, bytes, bytes]:
        """Race the process's natural exit against the memory watchdog and
        the wall-clock timeout. Returns (timed_out, oom, stdout, stderr)."""
        watchdog_task = asyncio.create_task(watch_memory(proc.pid, memory_limit_bytes))
        wait_task = asyncio.create_task(proc.communicate())

        timed_out = False
        oom = False

        done, _pending = await asyncio.wait(
            {watchdog_task, wait_task}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED
        )

        if not done:
            # Neither finished in time -- true wall-clock timeout. Kill it
            # ourselves; the watchdog didn't and wasn't going to in time.
            timed_out = True
            kill_process_group(proc.pid)
        elif watchdog_task in done and wait_task not in done:
            exc = watchdog_task.exception()
            if isinstance(exc, MemoryLimitExceeded):
                oom = True
            # else: watchdog returned normally (process vanished right as
            # it polled) -- not an OOM, wait_task below will resolve it.

        watchdog_task.cancel()

        try:
            stdout, stderr = await asyncio.wait_for(wait_task, timeout=_REAP_GRACE_S)
        except asyncio.TimeoutError:
            # SIGKILL didn't get reaped in time -- e.g. stuck in
            # uninterruptible I/O. Extremely unusual; give up cleanly
            # rather than hang the whole controller on one candidate.
            stdout, stderr = b"", b""

        return timed_out, oom, stdout, stderr

    def _read_response(self, response_path: pathlib.Path) -> dict | None:
        try:
            text = response_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def _capture_output(self, data: bytes) -> tuple[str, str | None]:
        head = data[:STDOUT_HEAD_BYTES].decode("utf-8", errors="replace")
        digest = self.store.put(data) if (self.store is not None and data) else None
        return head, digest

    def _build_result(
        self,
        *,
        stage: StageSpec,
        duration_s: float,
        response: dict | None,
        timed_out: bool,
        oom: bool,
        returncode: int | None,
        stdout_head: str,
        stdout_hash: str | None,
        stderr_head: str,
        stderr_hash: str | None,
        evaluator_version: str,
    ) -> EvalResult:
        common = dict(
            stage=stage.name,
            duration_s=duration_s,
            exit_code=returncode,
            timed_out=timed_out,
            stdout_head=stdout_head,
            stderr_head=stderr_head,
            stdout_hash=stdout_hash,
            stderr_hash=stderr_hash,
            machine_class=self.machine_class,
            evaluator_version=evaluator_version,
        )

        # A forced kill (timeout or OOM) always wins over file content, even
        # if response_path happens to contain something parseable.
        #
        # Why this ordering matters: response_path lives inside the same
        # scratch subpath the candidate can write to (the driver needs
        # write access there for its own legitimate response, and denying
        # candidate writes to that one path specifically isn't practical
        # under Seatbelt's path-based rules without also blocking the
        # driver). Normally that's harmless — the driver always computes
        # its response in memory and writes it *after* evaluate() returns,
        # strictly overwriting anything the candidate wrote earlier in the
        # same single-threaded run, with no concurrent writer that could
        # land afterward (fork is denied, so nothing can race that final
        # write under ordinary execution). The one case where a candidate
        # *could* win the race is if we forcibly kill the process
        # mid-flight: the driver's own final write might never happen, and
        # a forged `{"kind": "outcome", "outcome": {"ok": true, ...}}` a
        # malicious candidate wrote earlier could be the only thing on
        # disk. So: once we know we had to force a kill, we no longer trust
        # anything response_path contains, regardless of how well-formed it
        # looks — the taxonomy synthesized from what *we* observed
        # (timed_out / oom) is authoritative instead.
        if timed_out or oom:
            response = None

        if response is not None:
            kind = response.get("kind")

            if kind == "outcome":
                outcome = EvalOutcome.from_json_dict(response["outcome"])
                if outcome.ok:
                    metrics = tuple(Metric(name=n, mean=v) for n, v in outcome.metrics)
                    return EvalResult(status=EvalStatus.OK, metrics=metrics, **common)
                return EvalResult(
                    status=EvalStatus.FAILED,
                    failure_kind=outcome.failure_kind,
                    failure_signature=outcome.failure_signature,
                    **common,
                )

            if kind == "candidate_import_error":
                fk = FailureKind.NO_PARSE if response.get("error_type") == "no_parse" else FailureKind.NO_COMPILE
                return EvalResult(
                    status=EvalStatus.FAILED,
                    failure_kind=fk,
                    failure_signature=response.get("traceback", "")[-2000:],
                    **common,
                )

            if kind == "candidate_crash":
                return EvalResult(
                    status=EvalStatus.FAILED,
                    failure_kind=FailureKind.CRASH,
                    failure_signature=response.get("traceback", "")[-2000:],
                    **common,
                )

            if kind == "driver_error":
                return EvalResult(
                    status=EvalStatus.FAILED,
                    failure_kind=FailureKind.INFRA_ERROR,
                    failure_signature=response.get("message", ""),
                    **common,
                )

            # Unrecognized kind: our own driver/runner contract drifted out
            # of sync. Our bug, not the candidate's.
            return EvalResult(
                status=EvalStatus.FAILED,
                failure_kind=FailureKind.INFRA_ERROR,
                failure_signature=f"unrecognized driver response kind: {kind!r}",
                **common,
            )

        # No response at all. By construction (see driver.py's module
        # docstring) this can never resolve to EvalStatus.OK — a candidate
        # cannot fake success by exiting early.
        if timed_out:
            return EvalResult(
                status=EvalStatus.FAILED,
                failure_kind=FailureKind.TIMEOUT,
                failure_signature="wall-clock timeout exceeded",
                **common,
            )
        if oom:
            return EvalResult(
                status=EvalStatus.FAILED,
                failure_kind=FailureKind.OOM,
                failure_signature="memory watchdog killed the process",
                **common,
            )
        if returncode is not None and returncode < 0:
            sig = -returncode
            if sig == signal.SIGXCPU:
                return EvalResult(
                    status=EvalStatus.FAILED,
                    failure_kind=FailureKind.TIMEOUT,
                    failure_signature="CPU time rlimit exceeded (SIGXCPU)",
                    **common,
                )
            return EvalResult(
                status=EvalStatus.FAILED,
                failure_kind=FailureKind.CRASH,
                failure_signature=f"killed by signal {sig}",
                **common,
            )
        return EvalResult(
            status=EvalStatus.FAILED,
            failure_kind=FailureKind.CRASH,
            failure_signature=f"process exited (code={returncode}) without producing a result",
            **common,
        )
