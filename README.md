# FrontierEvolve

A graph-directed evolutionary coding agent, built clean-room from the
AlphaEvolve paper. See [`docs/plan.md`](docs/plan.md) for the full design —
thesis, architecture, cost/routing model, edge cases, and milestones — and
[`PROVENANCE.md`](PROVENANCE.md) for how this relates to OpenEvolve.

## Status: M0 complete

Task spec format, sandboxed evaluator behind a location-transparent runner
interface, throughput/measurement evaluation modes, content-addressed
artifact store, and the failure taxonomy. No LLM yet — see `docs/plan.md`'s
milestone table for M1 onward.

## Setup

```bash
uv sync --extra dev --extra numpy
```

## Run the tests

```bash
uv run python -m pytest -q
```

46 tests, ~9s. Includes an adversarial sandbox suite (network exfiltration,
filesystem escape, fork bombs, cross-candidate contamination, and several
reward-hacking scenarios — see `tests/test_sandbox_adversarial.py`) and the
M0 go/no-go checks for thread pinning and measurement-mode timing variance
on this machine (`tests/test_measurement_variance.py`).

## Layout

```
frontier/
  types.py            failure taxonomy, EvalResult, Metric
  spec.py             TaskSpec, StageSpec, the evaluator contract
  store.py            content-addressed artifact store
  sandbox/            process isolation: rlimits, Seatbelt profile, memory
                       watchdog, and the driver that runs inside the sandbox
  eval/
    runner.py          Runner protocol (location-transparent)
    local.py            LocalRunner: sandboxed subprocess on this machine
bench/
  tasks/circle_packing/  first benchmark task (AlphaEvolve's own objective)
tests/
docs/plan.md            the design doc
```
