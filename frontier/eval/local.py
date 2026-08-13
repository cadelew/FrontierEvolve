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
import os
import pathlib
import shutil
import signal
import statistics
import sys
import sysconfig
import tempfile
import time
import uuid
from typing import Any

from frontier.sandbox.seatbelt import write_profile
from frontier.sandbox.watchdog import MemoryLimitExceeded, kill_process_group, watch_memory
from frontier.spec import EvalMode, EvalOutcome, StageSpec
from frontier.store import ContentStore
from frontier.types import STDOUT_HEAD_BYTES, EvalResult, EvalStatus, FailureKind, Metric

# Forces every BLAS backend a candidate might import (numpy, scipy, ...) to
# run single-threaded. Without this, N concurrent evaluator subprocesses
# each spin up their own BLAS thread pool -> N^2 thread oversubscription on
# a 4-P-core machine. See the plan's throughput design.
# The candidate's wall-clock allowance for the stage it is running, in
# seconds. Read from inside the sandbox so a program can scale its own work
# instead of guessing from the instance size. Named in the task contract.
_TIME_BUDGET_ENV = "FRONTIER_TIME_BUDGET_S"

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


def _drain_fd(fd: int) -> bytes:
    """Read a descriptor to EOF and close it. Runs on a worker thread.

    Draining concurrently with the subprocess rather than after it removes any
    dependence on the pipe's buffer capacity: a response larger than the
    buffer would otherwise block the driver's final write forever, which
    presents as a wall-clock timeout on a candidate that actually succeeded.
    """
    chunks: list[bytes] = []
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
    except OSError:
        pass
    finally:
        os.close(fd)
    return b"".join(chunks)


class LocalRunner:
    """Runner implementation: sandboxed subprocess on this machine."""

    def __init__(
        self,
        *,
        store: ContentStore | None = None,
        machine_class: str = "local-dev",
        work_root: pathlib.Path | str | None = None,
        keep_scratch: bool = False,
        required_symbols: tuple[str, ...] = (),
    ) -> None:
        self.store = store
        self.machine_class = machine_class
        root = pathlib.Path(work_root) if work_root else pathlib.Path(tempfile.gettempdir()) / "frontier-eval"
        root.mkdir(parents=True, exist_ok=True)
        # Absolute, always. The child is launched with `cwd=scratch`, and the
        # Seatbelt profile is passed to sandbox-exec by path -- so a relative
        # work root resolves against the scratch dir instead of the caller's
        # cwd, and sandbox-exec looks for the profile nested inside itself.
        # It fails before Python starts, with exit 65 and no traceback.
        #
        # This was not hypothetical: the default moved from tempfile.mkdtemp()
        # (absolute) to `.frontier` (relative) to stop losing program sources
        # on reboot, and that one difference made every evaluation in the next
        # run fail identically. Resolving here rather than at the callers
        # covers all of them at once.
        self.work_root = root.resolve()
        self.keep_scratch = keep_scratch
        self.required_symbols = required_symbols

    @staticmethod
    def _candidate_read_paths(candidate_path: pathlib.Path, worker_path: pathlib.Path) -> tuple[pathlib.Path, ...]:
        """Interpreter/package roots plus the two files candidate execution needs."""
        paths = {
            pathlib.Path(sys.executable),
            pathlib.Path(sys.prefix) / "pyvenv.cfg",
            candidate_path.resolve(),
            worker_path.resolve(),
            pathlib.Path("/System"),
            pathlib.Path("/usr"),
            pathlib.Path("/Library"),
            pathlib.Path("/private/var"),
            pathlib.Path("/private/etc"),
            pathlib.Path("/opt/miniconda3"),
            pathlib.Path(sys.prefix),
            pathlib.Path("/dev/null"),
            pathlib.Path("/dev/random"),
            pathlib.Path("/dev/urandom"),
        }
        for value in sysconfig.get_paths().values():
            path = pathlib.Path(value)
            if path.exists() and ("site-packages" in path.parts or not str(path).startswith(str(pathlib.Path.cwd()))):
                paths.add(path)
        return tuple(path for path in paths if path.exists())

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
        read_fd: int | None = None
        write_fd: int | None = None
        try:
            # Request goes over stdin, response over an inherited descriptor.
            # Neither is a path the candidate can reach -- see driver.py's
            # module docstring for why that matters.
            request = json.dumps(
                {
                    "candidate_path": str(pathlib.Path(candidate_path).resolve()),
                    "evaluator_path": str(pathlib.Path(evaluator_path).resolve()),
                    "stage": stage.name,
                    "shard_id": shard_id,
                    "seed": seed,
                    "cpu_seconds": stage.effective_cpu_seconds,
                    "elevate_qos": elevate_qos,
                    "required_symbols": list(self.required_symbols),
                }
            ).encode("utf-8")

            worker_source = pathlib.Path(__file__).parent.parent / "sandbox" / "candidate_worker.py"
            worker_path = scratch / "candidate_worker.py"
            sandbox_candidate = scratch / "candidate.py"
            shutil.copyfile(worker_source, worker_path)
            shutil.copyfile(candidate_path, sandbox_candidate)
            profile = write_profile(
                scratch,
                dest=scratch / "profile.sb",
                read_paths=self._candidate_read_paths(sandbox_candidate, worker_path),
                deny_read_paths=(pathlib.Path.home(), pathlib.Path(evaluator_path)),
            )
            request_payload = json.loads(request)
            request_payload["candidate_path"] = str(sandbox_candidate)
            request_payload["profile_path"] = str(profile.path)
            request_payload["worker_path"] = str(worker_path.resolve())
            request_payload["python_path"] = str(pathlib.Path(sys.executable).resolve())
            request = json.dumps(request_payload).encode("utf-8")
            read_fd, write_fd = os.pipe()
            os.set_inheritable(write_fd, True)
            cmd = [
                sys.executable,
                "-B",  # don't attempt .pyc cache writes — scratch-only fs anyway
                "-m",
                "frontier.sandbox.driver",
                str(write_fd),
            ]
            env = {
                **_THREAD_PIN_ENV,
                "PATH": "/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
                # How long this stage will let the candidate run. Without it a
                # candidate has to infer its budget from the instance size,
                # which is a guess that breaks outright on held-out shards
                # whose sizes are opaque by design.
                #
                # Measured cost of not passing it: of 41 candidates killed at
                # s0_import (5s limit) across two runs, 41 budgeted against a
                # wall clock -- every single one. The screening stages call
                # pack() for real, so a program told by the contract to "keep
                # improving until the time is nearly gone" runs 25s at stage 0
                # and dies before it is ever scored. A hand-written program
                # scoring 2.635983 at s2_full fails s0_import for this reason.
                # The cascade was selecting for programs that ignore the
                # contract.
                _TIME_BUDGET_ENV: f"{stage.timeout_s:g}",
            }

            start = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(scratch),
                env=env,
                start_new_session=True,  # own process group -> killpg reaches everything
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                pass_fds=(write_fd,),
            )
            # Drop our copy of the write end immediately: while we hold it the
            # child's exit never produces an EOF and the drain never finishes.
            os.close(write_fd)
            write_fd = None

            reader = asyncio.create_task(asyncio.to_thread(_drain_fd, read_fd))
            read_fd = None  # the drain thread owns it and closes it

            try:
                timed_out, oom, stdout, stderr = await self._supervise(
                    proc, stage.timeout_s, stage.memory_limit_bytes, request
                )
            except asyncio.CancelledError:
                # Nothing else kills this process: it is in its own session, so
                # it never sees the terminal's SIGINT, and the `finally` below
                # is about to delete the scratch directory out from under it.
                #
                # Measured with this handler removed: the orphan does not just
                # burn a core until its CPU rlimit fires, it also keeps the
                # event loop from closing, so the *cancelling* process hangs
                # too. The controller cancels evaluations routinely (Ctrl-C,
                # budget kill, lease expiry), so this path is load-bearing
                # rather than defensive.
                kill_process_group(proc.pid)
                reader.cancel()  # the kill EOFs the pipe; the thread self-closes
                raise

            duration_s = time.monotonic() - start

            response = self._parse_response(await reader)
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
            for fd in (read_fd, write_fd):
                if fd is not None:
                    os.close(fd)
            if not self.keep_scratch:
                shutil.rmtree(scratch, ignore_errors=True)

    async def _supervise(
        self, proc: asyncio.subprocess.Process, timeout_s: float, memory_limit_bytes: int, stdin_bytes: bytes
    ) -> tuple[bool, bool, bytes, bytes]:
        """Race the process's natural exit against the memory watchdog and
        the wall-clock timeout. Returns (timed_out, oom, stdout, stderr)."""
        watchdog_task = asyncio.create_task(watch_memory(proc.pid, memory_limit_bytes))
        wait_task = asyncio.create_task(proc.communicate(input=stdin_bytes))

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
        except TimeoutError:
            # SIGKILL didn't get reaped in time -- e.g. stuck in
            # uninterruptible I/O. Extremely unusual; give up cleanly
            # rather than hang the whole controller on one candidate.
            stdout, stderr = b"", b""

        return timed_out, oom, stdout, stderr

    def _parse_response(self, data: bytes) -> dict | None:
        """Decode the driver's response frame.

        The *last* well-formed line wins. A candidate that guesses the
        descriptor number can write to the channel, but only before evaluate()
        returns — the driver writes its own frame after that and then closes
        the descriptor, so the real response is always last.
        """
        for line in reversed(data.decode("utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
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
        common: dict[str, Any] = {
            "stage": stage.name,
            "duration_s": duration_s,
            "exit_code": returncode,
            "timed_out": timed_out,
            "stdout_head": stdout_head,
            "stderr_head": stderr_head,
            "stdout_hash": stdout_hash,
            "stderr_hash": stderr_hash,
            "machine_class": self.machine_class,
            "evaluator_version": evaluator_version,
        }

        # A forced kill (timeout or OOM) always wins over channel content,
        # even if what we read parses cleanly.
        #
        # Why this ordering matters: a candidate can guess the response
        # descriptor's number and write to it. Under ordinary execution that
        # is harmless — the driver computes its response in memory, writes it
        # *after* evaluate() returns, and closes the descriptor, so its frame
        # is always the last one and nothing can append afterward (fork is
        # denied, and the close defeats an atexit handler). The one case where
        # a candidate could win is if we forcibly kill the process mid-flight:
        # the driver's own write never happens, and a forged
        # `{"kind": "outcome", "outcome": {"ok": true, ...}}` written earlier
        # could be the only frame on the channel. So: once we know we had to
        # force a kill, we no longer trust anything we read, regardless of how
        # well-formed it looks — the taxonomy synthesized from what *we*
        # observed (timed_out / oom) is authoritative instead.
        if timed_out or oom:
            response = None

        if response is not None:
            kind = response.get("kind")

            if kind == "outcome":
                outcome = EvalOutcome.from_json_dict(response["outcome"])
                if outcome.ok:
                    try:
                        metrics = tuple(Metric(name=n, mean=float(v)) for n, v in outcome.metrics)
                    except (TypeError, ValueError) as exc:
                        # NaN and inf round-trip through JSON, so an evaluator
                        # can report one without noticing — a candidate
                        # returning infinite radii is enough. Metric rejects
                        # non-finite means, and unguarded that ValueError takes
                        # down the controller task rather than the candidate.
                        # The plan requires NaN/inf be rejected explicitly;
                        # rejecting them is the candidate's failure, not ours.
                        return EvalResult(
                            status=EvalStatus.FAILED,
                            failure_kind=FailureKind.WRONG_ANSWER,
                            failure_signature=f"evaluator reported an unusable metric value: {exc}",
                            **common,
                        )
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
