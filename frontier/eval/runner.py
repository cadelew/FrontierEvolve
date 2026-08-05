"""The Runner protocol: the interface the scheduler depends on.

Location-transparent by design. `LocalRunner` (frontier.eval.local) runs
candidates in a sandboxed subprocess on this machine; a future
`RemoteRunner` (M6, Modal-hosted GPU) will run them elsewhere. Nothing above
this layer — the cascade, the scheduler, the archive — knows or needs to
know which one is in use; `machine_class` on the resulting `EvalResult` is
what makes results from different runners correctly non-comparable in the
cache key (see the plan's "Cache correctness" edge case).
"""

from __future__ import annotations

import pathlib
from typing import Protocol

from frontier.spec import StageSpec
from frontier.types import EvalResult


class Runner(Protocol):
    async def evaluate(
        self,
        *,
        candidate_path: pathlib.Path,
        evaluator_path: pathlib.Path,
        stage: StageSpec,
        shard_id: str,
        seed: int,
        evaluator_version: str,
    ) -> EvalResult: ...
