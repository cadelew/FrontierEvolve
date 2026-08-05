"""Process isolation for running untrusted candidate code.

Layered defense, none of which is sufficient alone:

  1. Fresh subprocess per evaluation (frontier.eval.local) — no in-process
     state ever survives across candidates, which structurally rules out
     cross-candidate contamination via monkeypatching.
  2. Seatbelt profile (frontier.sandbox.seatbelt) — denies network and
     filesystem writes outside the scratch dir, and (by omitting
     process-exec/process-fork allow rules) denies spawning any child
     process at all.
  3. rlimits (frontier.sandbox.rlimits) — CPU-time cap, enforced by the
     kernel via SIGXCPU.
  4. A memory watchdog (frontier.sandbox.watchdog) — polls RSS and kills the
     process group on overrun. This exists because RLIMIT_AS/RLIMIT_DATA
     are not enforceable on Darwin (verified empirically: setrlimit returns
     EINVAL regardless of the requested value) — there is no kernel-level
     memory cap on this platform, only a userspace poll-and-kill.
  5. Wall-clock timeout, enforced by the caller from outside the sandboxed
     process (frontier.eval.local) — the only defense against a process
     that isn't CPU-bound (e.g. blocked in an unkillable-by-rlimit I/O
     wait) or against a fork bomb that got past denial by using CPU-cheap
     forks.

See frontier/sandbox/driver.py for the entry point that runs *inside* the
sandbox and frontier/eval/local.py for the orchestration that sets it up.
"""
