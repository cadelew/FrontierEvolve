"""The non-LLM gate.

Every proposal passes through here before any subprocess is spawned. It
checks **hard constraints only** -- does the patch apply, does the result
parse, does it define what the task needs, have we seen it before. It makes
no quality judgement whatsoever.

That restraint is the point. An LLM critic gating on "plausibility" or
"novelty" homogenizes the population toward the critic's taste and silently
kills the diversity the search depends on. Quality judgements come from the
evaluator, which is the only thing here that measures rather than opines.

Checks run cheapest-first, so the common failure (the patch did not apply)
costs a string search rather than an AST parse.
"""

from __future__ import annotations

import ast
import dataclasses
import enum

from frontier.normalize import program_hashes
from frontier.patch import PatchResult, apply_response
from frontier.spec import TaskSpec


class GateRejection(enum.Enum):
    """Closed, like the other taxonomies here. A rejection with no typed
    reason is one the M1 criterion "zero unhandled patch failures" cannot
    distinguish from a crash."""

    PATCH_FAILED = "patch_failed"
    NO_PARSE = "no_parse"
    MISSING_SYMBOL = "missing_symbol"
    DENIED_IMPORT = "denied_import"
    TOO_LARGE = "too_large"
    DUPLICATE_EXACT = "duplicate_exact"
    DUPLICATE_NORMALIZED = "duplicate_normalized"


@dataclasses.dataclass(frozen=True, slots=True)
class GateVerdict:
    admitted: bool
    rejection: GateRejection | None = None
    detail: str = ""
    source: str | None = None
    exact_hash: str | None = None
    norm_hash: str | None = None
    patch: PatchResult | None = None


class SeenIndex:
    """Programs already proposed in this run.

    In-memory in front of the `candidate` table's unique index on
    (run_id, norm_hash). The index is the source of truth; this only avoids
    a round-trip for the common case.
    """

    def __init__(self) -> None:
        self._exact: set[str] = set()
        self._norm: set[str] = set()

    def seen_exact(self, exact_hash: str) -> bool:
        return exact_hash in self._exact

    def seen_normalized(self, norm_hash: str) -> bool:
        return norm_hash in self._norm

    def add(self, exact_hash: str, norm_hash: str) -> None:
        self._exact.add(exact_hash)
        self._norm.add(norm_hash)

    def __len__(self) -> int:
        return len(self._norm)


# A filter, explicitly NOT a security boundary -- the sandbox is that. This
# only spares us a process spawn for a candidate that was obviously never
# going to be allowed to do what it is trying to do.
DEFAULT_DENIED_IMPORTS = frozenset({"socket", "subprocess", "urllib", "http", "ctypes", "multiprocessing"})


class Gate:
    def __init__(
        self,
        task: TaskSpec,
        seen: SeenIndex | None = None,
        *,
        max_source_bytes: int = 256 * 1024,
        denied_imports: frozenset[str] = DEFAULT_DENIED_IMPORTS,
    ) -> None:
        self.task = task
        self.seen = seen if seen is not None else SeenIndex()
        self.max_source_bytes = max_source_bytes
        self.denied_imports = denied_imports
        self.rejections: dict[GateRejection, int] = {}

    def _reject(self, kind: GateRejection, detail: str, patch: PatchResult | None = None) -> GateVerdict:
        self.rejections[kind] = self.rejections.get(kind, 0) + 1
        return GateVerdict(admitted=False, rejection=kind, detail=detail, patch=patch)

    def check(self, *, parent_source: str, diff_text: str, stop_reason: str | None = None) -> GateVerdict:
        patch = apply_response(parent_source, diff_text, stop_reason=stop_reason)
        if not patch.ok:
            # Covers no-op replies too: a diff that changes nothing is not a
            # candidate, and counting it as one would inflate every rate the
            # milestone reports.
            assert patch.failure is not None
            return self._reject(GateRejection.PATCH_FAILED, f"{patch.failure.value}: {patch.detail}", patch)

        source = patch.text
        assert source is not None

        if len(source.encode("utf-8")) > self.max_source_bytes:
            return self._reject(GateRejection.TOO_LARGE, f"{len(source)} characters", patch)

        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return self._reject(GateRejection.NO_PARSE, f"{exc.msg} at line {exc.lineno}", patch)

        missing = self._missing_symbols(tree)
        if missing:
            return self._reject(GateRejection.MISSING_SYMBOL, f"does not define {', '.join(sorted(missing))}", patch)

        denied = self._denied_imports(tree)
        if denied:
            return self._reject(GateRejection.DENIED_IMPORT, f"imports {', '.join(sorted(denied))}", patch)

        exact_hash, norm_hash = program_hashes(source.encode("utf-8"), mode=self.task.normalization)

        if self.seen.seen_exact(exact_hash):
            return self._reject(GateRejection.DUPLICATE_EXACT, "byte-identical to an earlier candidate", patch)
        if self.seen.seen_normalized(norm_hash):
            return self._reject(
                GateRejection.DUPLICATE_NORMALIZED, "identical after normalization to an earlier candidate", patch
            )

        self.seen.add(exact_hash, norm_hash)
        return GateVerdict(admitted=True, source=source, exact_hash=exact_hash, norm_hash=norm_hash, patch=patch)

    def _missing_symbols(self, tree: ast.Module) -> set[str]:
        if not self.task.required_symbols:
            return set()
        defined = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        }
        defined |= {
            target.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        return set(self.task.required_symbols) - defined

    def _denied_imports(self, tree: ast.Module) -> set[str]:
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
        return found & self.denied_imports
