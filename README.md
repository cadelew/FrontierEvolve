# FrontierEvolve

A graph-directed evolutionary coding agent, built clean-room from the
AlphaEvolve paper. See [`docs/plan.md`](docs/plan.md) for the full design —
thesis, architecture, cost/routing model, edge cases, and milestones — and
[`PROVENANCE.md`](PROVENANCE.md) for how this relates to OpenEvolve.

## Status: M1 complete

The first end-to-end run works: an async controller drives a Generator
against a Postgres search graph, through a non-LLM gate, into a memoized
cascade of sandboxed evaluations.

```bash
docker compose up -d db && uv run frontier db migrate
uv run frontier run --task circle_packing --max-candidates 200 --adapter fake
```

`--adapter fake` runs the entire pipeline with no API key and no cost, which
is how the milestone's criteria were rehearsed before any real spend.

### What M1 delivers

- **Memoized evaluation** keyed on `(normalized program, task, evaluator
  version, stage, stage spec, shard, seed, runtime image, machine class,
  harness version)`. Re-evaluating a seen program costs zero subprocesses.
- **Cascade with early kill** — import, smoke, full, held-out. A candidate
  that fails to import costs one process spawn instead of five.
- **SEARCH/REPLACE patcher** with a closed failure taxonomy. Ambiguous
  matches are rejected rather than applied to the first hit.
- **Async controller** that never awaits a specific result, with independent
  sampler and evaluator pools and a shared/exclusive gate so measurement-mode
  evaluations run alone.
- **Budget governor** that hard-stops, reading cost from the API's own usage
  fields rather than estimating.

### Measured on the verification run

| | |
|---|---|
| cacheable prefix | 4292 tokens on Haiku (floor 4096) |
| prefix cache reads | 69/69 samples after the first, 90.4% of all input |
| cost per sample | ~$0.004 |
| evaluation | ~72 ms per stage |
| gate rejections | all typed, zero unhandled |
| best score at `s2_full` | 2.303, against 2.167 for the seed grid |

### Two findings worth reading before M2

**This workload is sampler-bound, and the plan assumed otherwise.**
circle_packing evaluates in ~72 ms per stage while a Haiku sample takes
several seconds, so the evaluator sits ~95% idle. It is not a tuning problem:
per-candidate bookkeeping alone costs more than an evaluation, so the
evaluator cannot be saturated even by an adapter that returns instantly. This
is the plan's own design precondition — "the graph only pays for itself when
evaluation is expensive" — failing, quantified. `frontier run` detects the
condition and reports the two utilization criteria as not applicable rather
than failed, because failing them would be reporting the wrong thing.

**Gate dedup shadows the memo within a run.** The gate rejects a re-proposed
program before the cascade sees it, so `cache_hits` is structurally zero in a
single cold run. The memo earns its keep across runs, where a repeat pass cut
subprocess spawns from 66 to 36. The two layers are counted and reported
separately for exactly this reason — one combined number would look like
success either way.

## Setup

```bash
uv sync --extra dev --extra numpy
```

The API key, if you want live runs, goes in `.env` as `ANTHROPIC_API_KEY`
(gitignored).

## Tests

```bash
uv run python -m pytest -q          # 288 tests, ~40s, offline and free
uv run python -m pytest -q -m db    # needs `docker compose up -d db`
uv run python -m pytest -m live -q  # costs money; ~$0.02
```

Markers: `db`, `sandbox`, `slow`, `network` (free, hits the API),
`live` (billed). The default run excludes `network` and `live`, and `db`
tests skip cleanly when no Postgres is reachable.

The adversarial sandbox suite covers network exfiltration, filesystem escape,
fork bombs, cross-candidate contamination, forged evaluation responses, and
several reward-hacking scenarios (`tests/test_sandbox_adversarial.py`), plus
the M0 go/no-go checks for thread pinning and measurement variance.

## Layout

```
frontier/
  types.py            failure taxonomy, EvalResult, Metric
  spec.py             TaskSpec, StageSpec, the evaluator contract
  store.py            content-addressed artifact store
  normalize.py        AST canonicalization for dedup
  patch.py            SEARCH/REPLACE parse, apply, conflict detection
  tasks.py            TaskSpec loading by reference
  run.py              wiring: the pieces assembled into a run
  cli.py              frontier db | run
  sandbox/            rlimits, Seatbelt profile, memory watchdog, driver
  eval/
    runner.py          Runner protocol (location-transparent)
    local.py           LocalRunner: sandboxed subprocess on this machine
    key.py             the evaluation cache key
    cascade.py         staged, memoized evaluation
  graph/
    migrations/        schema as raw SQL
    store.py           pooling and migrations
    queries.py         every SQL statement in the system
  llm/
    adapter.py         per-tier request shaping; Anthropic implementation
    pricing.py         cost from usage fields
    routing.py         tier selection, circuit breaker
    prompt.py          cache-aware prompt layout
    cache_policy.py    minimum cacheable prefix, startup preflight
    fake.py            scripted, recording, replay, and mutating adapters
  control/
    pool.py            worker pools, measurement gate
    loop.py            the async controller
  agents/
    gate.py            non-LLM admission checks
    generator.py       one LLM round-trip
bench/
  registry.py         named tasks
  tasks/circle_packing/  the benchmark (AlphaEvolve's own objective)
  tasks/sleep_probe/     test infrastructure, not a benchmark
tests/
docs/plan.md            the design doc
```
