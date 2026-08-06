"""Held-out shard parameters for stage 3 verification.

**Never shown to a model.** The prompt builder is given `contract.md`, never
this file and never `evaluator.py`. Keeping the values in their own module
makes that rule mechanically checkable -- a test can assert no rendered
prompt contains any string from here -- rather than a convention someone has
to remember.

The shard names are deliberately opaque (`holdout_a`, not `n21`): a name that
encodes its own parameter leaks it through `StageSpec.shard_ids`, which does
appear in run configuration and logs.

Honest limits of this, recorded so nobody mistakes it for more than it is.
Stage 3 defends against the *LLM*, which never sees these values and so
cannot special-case them, and against overfitting to the stage-2 instance. It
does not defend against a *candidate* that goes looking: candidate and
evaluator share a process, so a determined one can reach this module through
`sys.modules`. Closing that needs evaluator/candidate process separation,
which is M0-scope rework. See the plan's R4.
"""

from __future__ import annotations

HOLDOUT_N: dict[str, int] = {
    "holdout_a": 21,
    "holdout_b": 32,
}
