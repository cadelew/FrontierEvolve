"""Approach artifacts and transformation-level credit.

An approach is deliberately separate from a program. A useful mechanism can
therefore accumulate evidence across several imperfect implementations rather
than disappearing when one whole program loses an archive comparison.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import uuid
from collections.abc import Iterable

from frontier.types import MetricDirection

_FIELDS = frozenset(
    {
        "title",
        "hypothesis",
        "mechanism",
        "implementation_steps",
        "required_capabilities",
        "risks",
    }
)
_TOKEN = re.compile(r"[a-z0-9_+.]+")
_MISSING_MODULE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")


class ApproachParseError(ValueError):
    pass


@dataclasses.dataclass(frozen=True, slots=True)
class Approach:
    title: str
    hypothesis: str
    mechanism: str
    implementation_steps: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    risks: tuple[str, ...]
    id: uuid.UUID | None = None
    inherited: bool = False

    @property
    def canonical_text(self) -> str:
        parts = (
            self.title,
            self.hypothesis,
            self.mechanism,
            *self.implementation_steps,
            *self.required_capabilities,
            *self.risks,
        )
        return " ".join(" ".join(_TOKEN.findall(part.lower())) for part in parts).strip()

    @property
    def norm_hash(self) -> str:
        return "ap1:" + hashlib.sha256(self.canonical_text.encode()).hexdigest()

    def to_json_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "hypothesis": self.hypothesis,
            "mechanism": self.mechanism,
            "implementation_steps": list(self.implementation_steps),
            "required_capabilities": list(self.required_capabilities),
            "risks": list(self.risks),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class ApproachCredit:
    attempts: int
    successes: int
    effect_sum: float

    @property
    def trusted(self) -> bool:
        return self.attempts >= 2

    @property
    def mean_effect(self) -> float:
        """Two zero-valued prior observations prevent one lucky edit winning."""
        return self.effect_sum / (self.attempts + 2)

    @property
    def pass_rate(self) -> float:
        return (self.successes + 1) / (self.attempts + 2)


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApproachParseError(f"{field} must be a non-empty string")
    return value.strip()


def _string_list(value: object, field: str, *, minimum: int = 1) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) < minimum:
        raise ApproachParseError(f"{field} must contain at least {minimum} item(s)")
    return tuple(_nonempty_string(item, field) for item in value)


def parse_approaches(text: str, *, expected: int | None = None) -> tuple[Approach, ...]:
    """Parse a raw JSON array. Markdown fences and explanatory prose fail."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ApproachParseError(f"approach response is not raw JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ApproachParseError("approach response must be a JSON array")
    if expected is not None and len(payload) != expected:
        raise ApproachParseError(f"expected {expected} approaches, got {len(payload)}")

    out: list[Approach] = []
    for i, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ApproachParseError(f"approach {i} must be an object")
        unknown = set(item) - _FIELDS
        missing = _FIELDS - set(item)
        if unknown or missing:
            raise ApproachParseError(
                f"approach {i} fields mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        out.append(
            Approach(
                title=_nonempty_string(item["title"], "title"),
                hypothesis=_nonempty_string(item["hypothesis"], "hypothesis"),
                mechanism=_nonempty_string(item["mechanism"], "mechanism"),
                implementation_steps=_string_list(item["implementation_steps"], "implementation_steps", minimum=2),
                required_capabilities=_string_list(item["required_capabilities"], "required_capabilities", minimum=0),
                risks=_string_list(item["risks"], "risks", minimum=0),
            )
        )
    return tuple(out)


def _shingles(approach: Approach, width: int = 3) -> set[tuple[str, ...]]:
    tokens = approach.canonical_text.split()
    if len(tokens) < width:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + width]) for i in range(len(tokens) - width + 1)}


def similarity(a: Approach, b: Approach) -> float:
    left, right = _shingles(a), _shingles(b)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def deduplicate(
    proposals: Iterable[Approach], existing: Iterable[Approach] = (), *, threshold: float = 0.85
) -> tuple[Approach, ...]:
    accepted = list(existing)
    novel: list[Approach] = []
    hashes = {item.norm_hash for item in accepted}
    for proposal in proposals:
        if proposal.norm_hash in hashes or any(similarity(proposal, prior) >= threshold for prior in accepted):
            continue
        accepted.append(proposal)
        novel.append(proposal)
        hashes.add(proposal.norm_hash)
    return tuple(novel)


def transformation_effect(
    *,
    parent_score: float,
    child_score: float | None,
    direction: MetricDirection,
    archive_span: float,
    seed_score: float,
) -> float:
    if child_score is None:
        return -1.0
    signed = child_score - parent_score
    if direction is MetricDirection.MINIMIZE:
        signed = -signed
    scale = max(archive_span, 0.01 * abs(seed_score), 1e-9)
    return max(-1.0, min(1.0, signed / scale))


def ucb_index(credit: ApproachCredit, *, total_attempts: int, exploration: float = 0.25) -> float:
    if credit.attempts == 0:
        return math.inf
    return credit.mean_effect + exploration * math.sqrt(math.log(max(total_attempts, 2)) / credit.attempts)


def missing_module(signature: str | None) -> str | None:
    if not signature:
        return None
    match = _MISSING_MODULE.search(signature)
    return match.group(1).split(".", 1)[0] if match else None


def ideation_prompt(
    *, contract: str, existing: Iterable[Approach] = (), evidence: str | None = None, count: int = 3
) -> tuple[str, str]:
    """A cache-friendly prompt that asks for plans without suggesting one."""
    stable = f"""# Task\n\n{contract.strip()}\n\n# Approach response format

Return a raw JSON array with exactly {count} objects and no Markdown or prose.
Each object must have exactly these fields:
`title`, `hypothesis`, `mechanism`, `implementation_steps`,
`required_capabilities`, and `risks`. The last three are arrays of strings;
`implementation_steps` needs at least two items.

An approach must name a concrete mechanism and a falsifiable reason it may
improve the score. Do not write code. Do not assume any library is installed.
Capabilities should be stated independently from any particular package."""
    summaries = [f"- {item.title}: {item.mechanism}" for item in existing]
    volatile = ["Propose materially distinct approaches to the task."]
    if summaries:
        volatile.extend(("Do not duplicate these existing approaches:", *summaries))
    if evidence:
        volatile.extend(("Measured evidence from prior attempts:", evidence))
    return stable, "\n".join(volatile)
