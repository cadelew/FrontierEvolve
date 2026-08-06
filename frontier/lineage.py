"""Storing candidates as a base plus a patch chain, and reading them back.

The plan is explicit that a candidate stores `base_ref` + a patch chain
rather than a full copy, and re-snapshots every 20 patches so materialization
stays O(1) amortized. A diff is a fraction of the size of the program it
edits, and a run producing thousands of candidates that each differ by three
lines should not store thousands of near-identical programs.

`materialize` is the reason this is a module rather than two columns. A patch
chain nothing ever reconstructs from is data whose correctness cannot be
checked -- it would be written for a hundred runs and only discovered broken
when M2 first tried to reconstruct an archive elite. Storing and reading go
in together, with a test that round-trips.
"""

from __future__ import annotations

import dataclasses
import uuid

import psycopg
from psycopg.rows import DictRow

from frontier.graph import queries as q
from frontier.patch import apply_response
from frontier.store import ContentStore

# Re-snapshot at this depth. Bounded by a CHECK on the table too, so a caller
# that forgets to snapshot gets an error rather than an unbounded chain.
SNAPSHOT_INTERVAL = 20


@dataclasses.dataclass(frozen=True, slots=True)
class Storage:
    """How one candidate is written: either a snapshot or a link plus a diff."""

    base_ref: uuid.UUID | None
    patch_depth: int
    source_hash: str | None
    patch_hash: str | None

    @property
    def is_snapshot(self) -> bool:
        return self.source_hash is not None


def plan_storage(
    *,
    store: ContentStore,
    source: str,
    diff_text: str | None,
    parent_id: uuid.UUID | None,
    parent_depth: int,
) -> Storage:
    """Decide whether this candidate is a snapshot or a patch on its parent.

    A candidate with no parent, or one whose diff we do not have, has to be a
    snapshot -- there is nothing to be a patch *of*. Otherwise it extends the
    chain until the interval, then starts a new one.
    """
    if parent_id is None or diff_text is None or parent_depth + 1 >= SNAPSHOT_INTERVAL:
        return Storage(base_ref=None, patch_depth=0, source_hash=store.put_text(source), patch_hash=None)
    return Storage(
        base_ref=parent_id,
        patch_depth=parent_depth + 1,
        source_hash=None,
        patch_hash=store.put_text(diff_text),
    )


async def materialize(cx: psycopg.AsyncConnection[DictRow], store: ContentStore, candidate_id: uuid.UUID) -> str:
    """Reconstruct a candidate's source from its chain.

    Walks back to the nearest snapshot and replays the diffs forward. A diff
    that fails to re-apply is raised rather than swallowed: it means the
    stored chain does not describe the program it claims to, and a silently
    wrong reconstruction would be scored as though it were the candidate.
    """
    chain = await q.candidate_chain(cx, candidate_id)
    root = chain[0]
    assert root.source_hash is not None
    source = store.get_text(root.source_hash)

    for link in chain[1:]:
        assert link.patch_hash is not None
        result = apply_response(source, store.get_text(link.patch_hash))
        if not result.ok or result.text is None:
            raise ValueError(
                f"candidate {link.id}: stored patch no longer applies to its base "
                f"({result.failure.value if result.failure else 'unknown'}) -- "
                "the chain does not describe this program"
            )
        source = result.text

    return source
