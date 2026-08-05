"""macOS Seatbelt (sandbox-exec / SBPL) profile for the evaluation sandbox.

Every rule below was verified empirically against this machine (see the
session's shell transcript, not reproduced here) before being written down,
because SBPL is undocumented-by-Apple and easy to get subtly wrong in a way
that either silently under-sandboxes or hard-fails process startup. Two
findings drove the design:

  * `/tmp` is a symlink to `/private/tmp` on macOS, and Seatbelt matches the
    kernel-resolved path, not the literal one passed to `open()`. A
    `(subpath "/tmp/...")` rule silently never matches anything — it must
    be the realpath. `scratch_dir` is realpath-resolved before being
    embedded in the profile.
  * `sandbox-exec`'s own initial launch of the target binary requires
    `(allow process-exec)` in the profile (the policy applies starting at
    that exec, and the exec itself is a mediated operation) — omitting it
    makes even `python3 -c "print(1)"` fail with EPERM before any
    candidate code runs at all. Granting it does NOT by itself let candidate
    code spawn subprocesses: `subprocess.Popen`/`os.fork` both need a
    `fork()` first, and `process-fork` is denied by omission (no allow rule
    for it), so `fork()` fails with EPERM before `exec()` is ever reached.
    Verified: `subprocess.run(["/bin/echo"])` and raw `os.fork()` both raise
    `PermissionError` under this profile.

Known gap: `os.execv()` (replace-in-place, no fork) is not blocked by the
missing process-fork rule, since it doesn't fork. It remains confined by
every other rule in the same profile (no network, no write outside scratch,
still no fork for whatever it execs into), so it cannot escalate — the
candidate would just be running as some other program under the identical
restrictions — but it's not a nothing-happened no-op either, so it's
recorded here rather than left implicit.
"""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile


_PROFILE_TEMPLATE = """\
(version 1)
(deny default)
(deny network*)

;; Required for sandbox-exec's own initial launch of the interpreter; does
;; not by itself permit spawning further processes (see module docstring).
(allow process-exec)

;; Candidate and evaluator code share this process (see frontier/spec.py's
;; module docstring for why) and both need to import the interpreter,
;; stdlib, and installed packages — broad read access is the trust
;; boundary being deliberately NOT drawn here.
(allow file-read*)

;; The only place this process may write.
(allow file-write* (subpath "{scratch_dir}"))
(allow file-write* (literal "/dev/null"))

;; Baseline OS services Python/numpy touch during ordinary startup
;; (cpu_count(), locale/timezone lookups, etc). Read-only information
;; disclosure, not part of the threat model (network/write/fork are).
(allow sysctl-read)
(allow mach-lookup)
"""


@dataclasses.dataclass(frozen=True, slots=True)
class SeatbeltProfile:
    """A materialized Seatbelt profile file, ready to prefix a command with
    `sandbox-exec -f <path>`."""

    path: pathlib.Path

    def command_prefix(self) -> list[str]:
        return ["/usr/bin/sandbox-exec", "-f", str(self.path)]


def render_profile(scratch_dir: pathlib.Path) -> str:
    resolved = scratch_dir.resolve()
    if not resolved.is_dir():
        raise ValueError(f"scratch_dir must exist and be a directory: {scratch_dir}")
    return _PROFILE_TEMPLATE.format(scratch_dir=str(resolved))


def write_profile(scratch_dir: pathlib.Path, *, dest: pathlib.Path | None = None) -> SeatbeltProfile:
    """Write a profile scoped to `scratch_dir`. If `dest` is omitted, a temp
    file is created and its path returned; the caller owns cleanup either
    way (`SeatbeltProfile.path.unlink()`)."""
    text = render_profile(scratch_dir)
    if dest is None:
        fd, name = tempfile.mkstemp(suffix=".sb", prefix="frontier-sandbox-")
        import os

        with os.fdopen(fd, "w") as f:
            f.write(text)
        dest = pathlib.Path(name)
    else:
        dest.write_text(text)
    return SeatbeltProfile(path=dest)
