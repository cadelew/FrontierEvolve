# FrontierEvolve — a graph-directed evolutionary coding agent

## Context

`FrontierEvolve` is an empty repo (LICENSE + README only). The goal is an AlphaEvolve-class
evolutionary coding agent, built clean-room from the published paper, whose organizing idea is a
**persistent typed search graph** rather than an iteration loop — Andrew Ng's agentic patterns
(reflection, tool use, planning, multi-agent) applied as *graph structure* instead of nested loops.

Two constraints drive the design:

1. **Throughput.** The AlphaEvolve paper is explicit that the system is *"optimized for throughput
   (rather than the speed of any one particular computation), in order to maximize the number of
   ideas that can be proposed and evaluated"*, and that the evaluator is the bottleneck because of
   its large timeouts. Any successor has to beat it on ideas-evaluated-per-dollar-per-hour, not on
   single-candidate latency.
2. **Cost-effective routing.** AlphaEvolve itself routes across a Gemini Flash/Pro ensemble for
   exactly this reason: Flash *"enables a higher rate of candidate generation"*, Pro provides
   *"occasional, higher-quality suggestions"*. We make routing conditional on graph node type and
   accumulated per-arm statistics rather than a fixed mix.

Decisions already made: math/combinatorial benchmark domain; single-box but scale-ready execution;
multi-provider model ensemble; research-weighted (ablation harness is a first-class deliverable).

---

## Thesis (stated so it can be falsified)

> A persistent typed search graph that makes lineage, failure, and transformation-outcome
> relationships **first-class scheduler and context-retrieval inputs** achieves a higher rate of
> verified improvement per dollar than an iteration-centric evolutionary agent.

Three independently ablatable mechanisms, in expected order of effect size:

| # | Mechanism | Why it should pay |
|---|---|---|
| M1 | **Memoized evaluation keyed by content hash** | LLMs regenerate identical patches constantly; evaluation is the bottleneck. Pure win, no quality risk. |
| M2 | **Cost-aware routing by node type** | Output tokens dominate LLM cost; small diffs on a cheap tier are ~4× cheaper (worked numbers below). |
| M3 | **Relational context assembly** | Select prompt context by graph query (siblings, near-misses, same-failure-family) instead of top-k-by-score + random. |

M1 and M2 are engineering wins I expect to hold. M3 is the actual research claim and is the one most
likely to come out flat — the plan is built so that a null result on M3 still leaves a working,
cheaper system.

**Honest caveat up front:** "graph vs. loop" is partly a false dichotomy. AlphaEvolve's program
database is *already* a graph (MAP-Elites cells + island populations + lineage). The novelty is not
having a graph, it is what the graph is *used for*. The plan should be judged on M1–M3, not on the
topology diagram.

---

## Differentiation vs. OpenEvolve — stated bluntly

OpenEvolve already ships MAP-Elites, island populations with ring migration, cascade evaluation, LLM
ensembles, multi-objective Pareto, artifact side-channels, checkpointing, and determinism seeding.
**Those are parity, not differentiation**, and should not be described as though they were the design.

The difference is one sentence:

> OpenEvolve and AlphaEvolve treat the archive as a **sampling source**. FrontierEvolve treats it as a
> **decision input**.

What actually follows from that, ranked by defensibility:

| | Difference | Verdict |
|---|---|---|
| **A** | **A scheduler exists at all.** OpenEvolve samples a parent → mutates → evaluates. There is no priority queue ranking *heterogeneous* actions — explore / refine / recombine / debug / evaluate-deeper — against each other by expected value per dollar. Structural difference, not a tuning difference. | Strongest |
| **B** | **Credit assignment targets transformations, not programs.** OpenEvolve stores `program → score`. We store `(mode, model, context_recipe, feature_region) → Δscore/$`. This is what makes routing *learned* rather than *configured*. | The research claim |
| **C** | **Cost is in the objective function.** OpenEvolve optimizes score; we optimize score-per-dollar under a hard budget governor. Different objective, not a better implementation of the same one. | Real |
| **D** | **Evaluation memoization** on content hash. Absent from OpenEvolve. | Real, but plumbing |
| **E** | Conditional routing vs. OpenEvolve's *weighted-random* ensemble. | Incremental — same idea, learned weights |

If A–D don't survive testing, the honest characterization is "OpenEvolve with a budget governor."
Better to learn that at M3 than after M5 — the ablation ladder is built to isolate exactly these.

---

## What I'm changing from the ChatGPT plan

Kept, because it's right:
- Cyclic **workflow template**, append-only acyclic **execution log**. Correct resolution of "graphs
  can't express loops."
- Deterministic scheduler instead of an LLM "tech lead." Routing every task through an LLM is
  nondeterministic and expensive for work a priority queue does better.
- Agents communicate through the graph, not conversational handoffs — kills summarization drift and
  is the mechanism that actually shrinks context.
- Postgres before Neo4j.

Changed:

| ChatGPT plan | Problem | This plan |
|---|---|---|
| "Incremental invalidation," build-system-style partial reuse | You cannot do dependency-level invalidation on arbitrary user programs. The evaluator is a black box. | Memoize at `(program_hash, evaluator_version, stage, shard, seed)`. Real reuse comes from exact dedup + cascade-stage reuse, and only when the evaluator is decomposable. Scope it honestly. |
| 7 agent roles | Explorer/Refiner/Recombiner differ only by prompt strategy and model tier. Separate agents = infra with no benefit. | **2 LLM roles** (Generator with mutation *modes*, Debugger) + a non-LLM Gate. Modes are scheduler arms, not processes. |
| Priority formula with `E[Δfitness]`, `E[info gain]` | Unimplementable at t=0 — no data to estimate from. | Explicit cold-start policy + **discounted** bandit (the best arm changes as search matures; vanilla UCB1 is wrong here). |
| Critic checks "plausibility, novelty" | An LLM critic gating on quality homogenizes the population toward the critic's taste — it silently kills the diversity evolution depends on. | Gate checks **hard constraints only** (parses, applies, not a near-dup, declared invariants). Quality judgments come from the evaluator. |
| No security model | We execute LLM-written code. The paper doesn't cover this because it ran inside Google. | Sandbox from M0, plus reward-hacking countermeasures (below). |
| No mention of prompt caching | One of the largest real cost levers, and it interacts with routing in a non-obvious way. | First-class; see routing section. |
| 5 configs × N tasks benchmark | Enormous compute for a first result. | 2 tasks × 3 configs × 5 seeds, fixed token budget. |

---

## Architecture — three planes

```
                     task spec  +  evaluator  +  budget
                                    │
   ┌────────────────────────────────▼─────────────────────────────────┐
   │ CONTROL PLANE  (single asyncio process)                          │
   │   frontier scheduler ─ budget governor ─ [meta-strategist: rare] │
   └───────┬──────────────────────────────────────────┬───────────────┘
           │ claim work                                │ commit results
   ┌───────▼───────────────┐              ┌────────────▼──────────────┐
   │ SAMPLER POOL          │              │ EVALUATOR POOL            │
   │ network-bound, async  │              │ CPU-bound, subprocesses   │
   │ concurrency 8–12      │              │ concurrency = P-cores (4) │
   │ multi-provider LLM    │              │ local | remote (pluggable)│
   └───────┬───────────────┘              └────────────┬──────────────┘
           └──────────────────┬────────────────────────┘
                     ┌────────▼─────────┐
                     │ STATE PLANE      │
                     │ Postgres: nodes, │
                     │ edges, events    │
                     │ CAS: artifacts   │
                     └──────────────────┘
```

**The never-block invariant** is the throughput core: the controller never awaits a *specific*
result. It awaits *any* completion (`asyncio.wait(FIRST_COMPLETED)`) and immediately refills both
pools to their concurrency targets. The two pools have independent limits because they bottleneck on
different resources — this is what lets sampling run ahead of evaluation instead of lock-stepping
with it.

### Roles (deliberately few)

| Role | LLM? | When it runs |
|---|---|---|
| **Generator** | yes | Every proposal. Modes: `explore` (structural rewrite), `refine` (local edit), `recombine` (merge two lineages). Mode + model tier are what the bandit selects over. |
| **Debugger** | yes | Only on interpretable failure (compile error, traceback, assertion). Gets the exact error + patch + last 2 attempts. Hard cap 3 attempts, then abandon. |
| **Gate** | **no** | Every proposal, pre-evaluation. Parse, patch-applies, near-dup, declared-invariant check. Pure code — deterministic and ~free. |
| **Meta-strategist** | yes | Rare (stagnation detection, every N generations). Reads a graph summary, adjusts weights. Its own cost counts against budget. |

---

## Data model

Six node types, one edge table. Postgres now; the schema is deliberately relational so multi-hop
queries are SQL, and Neo4j is only justified if a profiled query becomes the bottleneck.

**Nodes:** `run`, `candidate`, `action`, `evaluation`, `artifact`, `strategy`.

- `candidate` — stores `base_ref` + patch chain (not a full copy), MAP-Elites feature coords, status,
  `generation`. Re-snapshot every 20 patches so materialization stays O(1) amortized.
- `action` — the append-only execution record. Subsumes ChatGPT's separate `Proposal` and
  `AgentAction`; one row per unit of scheduled work.
- `evaluation` — the memoized unit. Failure is a *typed field* + `failure_signature` here, not its
  own node type.
- `artifact` — content-addressed blob (source, stdout, stderr, patch, **prompt**, **response**).
  Storing prompts/responses is what makes the run reproducible and the ablation auditable.
- `strategy` — materialized view of `(mode, model, context_recipe, feature_region) → outcome stats`.
  This is the credit-assignment table the scheduler reads.

**Edges** (`kind` column, one table): `derived_from`, `inspired_by`, `produced_by`, `evaluated_by`,
`combines`, `near_duplicate_of`, `dominates`, `same_failure_as`.

> `inspired_by` is the underrated one. It records *which programs were shown in the prompt* that
> produced a candidate. It is the only thing that makes context selection learnable — you can ask
> "which context recipes actually produced improvements?" No loop-based system can answer that.

DAG-ness is enforced by construction: child `generation` > all parent `generation`s. Recombination
cannot create a cycle.

---

## Throughput design

Ordered by expected impact. Most of this is systems engineering, not graph theory — worth being
clear-eyed that the graph's contribution to throughput is dedup, not the topology.

1. **Async everything, never block.** Above.
2. **Cascade evaluation with early kill.** Stage 0: parse + import (ms). Stage 1: tiny instance
   (~1s). Stage 2: full benchmark. Stage 3: held-out verification (frontier only). Kill on first
   stage failure. Most candidates die in stage 0–1 for near-zero cost.
3. **Dedup before spend.** Normalized-AST hash lookup before *any* evaluation. This is M1 and it is
   free.
4. **Speculative sampling.** Keep the sampler pool saturated while evaluations are in flight; queue
   depth caps provide backpressure so we don't generate 10k unevaluated candidates.
5. **Admission control.** Per-cost-class queues with reserved worker shares, so a 30-minute
   evaluation can't be starved by a stream of 1-second ones, and can't head-of-line-block them either.

**Primary metric:** verified improvement per dollar. **Secondary:** evaluated candidates/hour,
duplicate rate, worker idle fraction.

> **Design precondition:** the graph only pays for itself when evaluation is expensive. ~200ms of
> bookkeeping per candidate is <1% overhead on a 30s evaluation and >400% on a 50ms one. Benchmark
> tasks must have non-trivial evaluation cost, and we should measure and report graph overhead rather
> than assume it away.

### The system is evaluator-bound — size everything around that

Target machine is an **Apple M4: 4 performance cores + 6 efficiency cores, 24 GB, no CUDA.**

Sampler at ~10 concurrency with ~5 s latency ≈ 2 samples/sec. Evaluator at 4 usable cores with a 5 s
evaluation ≈ 0.8 evals/sec. Even at modest sampler concurrency the generator outruns the evaluator by
several times; at 64 it outruns it by ~16×. **Sampler concurrency should be tuned to keep the eval
queue just full (8–12), not maximized** — excess concurrency buys nothing but token spend and a
backlog of stale candidates evaluated against an archive that has since moved on.

This is also why M1 (dedup) and cheap-stage kill dominate every other optimization: they remove work
from the scarce resource. Faster sampling optimizes the resource that was never the constraint.

**Process model:**
- **Subprocesses, not threads.** The GIL makes threads useless for CPU-bound work, and process
  isolation is what the sandbox needs anyway. Both requirements point the same way.
- **Kill thread oversubscription.** If candidates use numpy, each of N evaluation processes spawns
  its own BLAS pool → N² threads thrashing. Every eval subprocess gets `OMP_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`.
- **Heterogeneous cores corrupt wall-clock metrics.** Identical code timed on an E-core looks ~2–3×
  worse than on a P-core. macOS has no true affinity API (`sched_setaffinity` doesn't exist) — only
  QoS hints, which *bias* toward P-cores without guaranteeing placement.

**Two evaluation modes, selected by metric type:**

| Mode | Concurrency | Used for |
|---|---|---|
| **Throughput** | = P-cores (4) | Correctness, counts, quality scores — contention doesn't corrupt the number |
| **Measurement** | **1**, `QOS_CLASS_USER_INITIATED`, best-of-N with variance reported | Any wall-clock metric. Reject the sample if variance exceeds a threshold rather than recording a number we don't believe |

Math/combinatorial is the right first domain precisely because its metrics are counts and qualities,
so throughput mode applies and we get full parallelism. Timing-metric domains pay a hard serialization
cost — which is a large part of why they belong on remote hardware (below).

---

## Cost & routing design

### Tiers

| Node type / mode | Model | Rationale |
|---|---|---|
| `refine` on a strong candidate | Haiku 4.5 ($1/$5) | Small local diff, mechanical. High volume. |
| `debug` attempts 1–2 | Haiku 4.5 | Exact traceback given; mechanical fix. |
| `debug` attempt 3, `recombine` | Sonnet 5 ($3/$15) | Needs more reasoning, still cost-sensitive. |
| `explore` (structural rewrite) | Opus 5 ($5/$25) | Where capability actually converts to score. Low volume. |
| stagnation review | Opus 5, rare | Reads whole-graph summary. |
| gate, dedup, hashing, constraint checks | **no LLM** | Deterministic code. |

Also route on `output_config.effort` *within* a tier — a cheaper knob than switching models, and it
doesn't cross a cache boundary.

### Worked economics

10,000 samples, ~8k input / ~1.5k output tokens each, 6k of input a stable cacheable prefix:

| Config | Cost |
|---|---|
| All Opus 5, no caching | ~$775 |
| All Opus 5, with prompt caching | ~$505 |
| 80% Haiku / 20% Opus, with caching | **~$182** |

≈4× on sampling. **Output tokens dominate** ($25/MTok vs $5/MTok in). This yields a design
consequence that stands on its own merits: **use SEARCH/REPLACE diffs, never full rewrites** — diffs
keep output tokens small, which is precisely what makes cheap-tier routing pay. Full-file rewrites
would destroy the economics regardless of which model you pick.

### Two non-obvious caching facts that shape the design

- **Caches are model-scoped.** Routing across N tiers means N separate cache entries for the same
  stable prefix, each paying its own write premium (1.25× at 5-min TTL, 2× at 1-hour). *Route at
  coarse granularity* — a few high-volume tiers, not fine-grained per-node-type routing. This
  directly contradicts the ChatGPT plan's "routing conditional on the exact work node."
- **Minimum cacheable prefix differs per model, non-monotonically:** 512 tokens on Opus 5, 1024 on
  Sonnet 5, **4096 on Haiku 4.5**. Our highest-volume tier has the *strictest* minimum. If the
  refiner's stable prefix is under 4096 tokens it silently won't cache — no error, just
  `cache_creation_input_tokens: 0`. Assert cache hit rate in tests.

Prompt layout: `[task spec | evaluator description | system instructions] ← cache_control` then
`[parent programs | eval feedback | mode instruction]`. Stable prefix first, volatile suffix after.

### Batch API — worth an experiment, not the default

The Batch API is 50% off and this workload is throughput-shaped rather than latency-shaped, which
makes it a tempting fit. But batches take up to 24h, and evolutionary search needs results to feed
the next generation. Proposed experiment (M5, not on the critical path): route *exploration waves*
— which don't need immediate feedback — through Batch while the frontier runs synchronously. If it
works it's another ~2× on a large fraction of spend.

### Multi-provider

All calls behind a narrow adapter: `propose(prompt_parts, mode, tier) -> (diff, usage, cost)`.
Providers differ in caching semantics and token accounting, so **cost must be recorded from actual
API usage fields, never estimated**. The cache-fragmentation argument applies across providers too —
adding a provider adds a cache domain.

---

## Remote evaluation — build the seam at M0, implement at M4+

The target machine has **no CUDA**, so any GPU/kernel domain is remote-only. Retrofitting a remote
runner onto a subprocess-shaped evaluator is painful, so the *seam* goes in from the start even though
the implementation lands later.

Two things already in this plan were chosen with this in mind and must be preserved:
- The evaluator contract is `evaluate(program, stage, shard, seed) -> result`. Local subprocess and
  remote GPU runner become two implementations of one interface — the scheduler doesn't know which.
- `machine_class` is already in the cache key, so an H100 timing and an A100 timing are correctly
  distinct entries rather than silently colliding.

### The cascade maps onto hardware tiers, and that's where the savings are

| Stage | Where | Checks |
|---|---|---|
| 0–1 | **Local (M4)** | Parses; `nvcc -arch=sm_90` compiles; numerics against a CPU reference |
| 2 | Cheap cloud GPU | Runs correctly on real hardware |
| 3 | **Target architecture** | Timing — the only stage that genuinely requires the specific GPU |

You do not need an H100 to know a kernel is wrong. Cross-compilation means most candidates die at
stages 0–1 on the laptop for free, and only survivors touch paid silicon. This is the same cascade
principle already in the design, extended one axis.

**Provider:** Modal is the best default fit — Python-native, per-second billing, GPU type selected
per-function, container images. SkyPilot if provider-agnosticism matters more than ergonomics.

### What remote forces us to add

- **A second budget currency.** The governor tracks USD-tokens *and* GPU-seconds. On kernel work GPU
  cost can exceed LLM cost, which **inverts the routing calculus** — when evaluation is the expensive
  resource, spending more on a stronger model to raise the pass rate is correct, the opposite of the
  math/combinatorial conclusion. The routing table is domain-dependent, not fixed.
- **Batched dispatch.** Remote round-trips are seconds-to-minutes. Evaluations must be shipped in
  batches, and lease/heartbeat semantics (already specified for worker crashes) become load-bearing
  rather than defensive.
- **Profiler counters as feedback.** For kernels, feeding `ncu` output — occupancy, memory
  throughput, warp stall reasons — into the next prompt is far richer signal than a scalar time. This
  is the artifact side-channel applied where it pays most, and it's likely the single highest-value
  addition for the kernel domain.
- **Timing methodology on rented hardware.** Noisy neighbours, thermal state, and clock throttling
  all corrupt measurements. Same discipline as measurement mode: repeated runs, report variance,
  reject unstable samples.

---

## Edge cases

The part worth the most attention. Grouped; each has a stated handling.

### Reward hacking / evaluator gaming
The evaluator is the fitness function, so the search will find any hole in it. Expect all of these:
- Special-casing known test inputs; reading the expected-output file off disk.
- Monkeypatching the evaluator, the timer, or the scoring function.
- Catching the timeout signal; forking background work that outlives the measurement.
- Network calls to fetch answers.
- Mutating global/module state so *later* evaluations are contaminated.
- `sys.exit(0)` early to look like success.

**Handling:** fresh process per evaluation, no network, read-only FS except a scratch dir, CPU/memory
/wall limits (`RLIMIT_*` + subprocess timeout, container later), evaluator source not readable from
the candidate's working dir, **held-out test shard never shown in any prompt**, and a stage-3
re-verification on unseen shards before anything counts as a discovery.

### Scoring & evaluation
- **Nondeterministic evaluator** → a lucky run enters the archive and is never dethroned. Store
  scores as `(mean, var, n)`; require `n ≥ k` before top-of-archive status; declare
  `deterministic: bool` per task and disable memoization (or key on seed) when false.
- **Cross-stage comparability** — a stage-1 score is not a stage-3 score. Never rank them in one
  pool; store per-stage.
- **Failure taxonomy** with defined handling each: `NO_PARSE`, `NO_COMPILE`, `TIMEOUT`, `CRASH`,
  `WRONG_ANSWER`, `CONSTRAINT_VIOLATION`, `OOM`, `INFRA_ERROR`. A timeout is not necessarily score 0.
- **Infra failure vs candidate failure** must be distinguishable — infra errors retry and do *not*
  score, or flaky workers silently penalize good candidates.
- **Metric direction** (`minimize`/`maximize`) declared per metric; NaN/inf rejected explicitly.
- **Evaluator edited mid-run** → all cached scores invalid. Version-hash the evaluator; changing it
  starts a new comparability epoch.
- **Timing metrics** are hardware-bound — a cached timing from a different machine class is invalid.
  Pin machine class into the cache key and re-measure.

### Cache correctness
Key = `hash(normalized_program, evaluator_version, stage, shard_id, seed, runtime_image, machine_class)`.
Missing any component gives silent wrong results — the worst failure mode in the system, because it
looks like progress.

### Scheduler pathologies
- **Cold start** — no stats at t=0. Fixed exploration policy for the first N actions (round-robin
  over modes), then hand over to the bandit.
- **Nonstationarity** — the best mode early (explore) is not the best late (refine). Use a
  discounted / sliding-window bandit, not UCB1.
- **Greedy collapse** — reward-per-dollar structurally favors cheap micro-refinements forever.
  Hard floor: ≥25% of the sampling budget reserved for `explore` and for under-filled MAP-Elites
  cells. The scheduler *cannot* spend this elsewhere.
- **Diversity starvation** — low-value archive cells never get filled. Reserved quota per cell band.
- **Rich-get-richer across islands** — per-island budget floors + periodic migration.
- **Thundering herd** — N workers all claim the top-priority action. `SELECT ... FOR UPDATE SKIP
  LOCKED` on a partial index over `status='ready'`.
- **Selection bias in the stats** — the scheduler's own data comes from actions it chose. Log
  propensity scores so off-policy evaluation is possible later.
- **Stagnation** needs a *defined response*, not just detection: raise temperature → force explore →
  reseed an island from archive elites → escalate to the strong model. In that order.

### LLM & patch failures
- SEARCH text not found (the most common failure by far), ambiguous match (appears twice), whitespace
  mismatch, malformed block, truncated mid-diff at `max_tokens`.
- **No-op diff** — model returns the input unchanged. Must be detected and not counted as a candidate.
- Rate limits / 429 / 503 / provider outage → exponential backoff **with jitter**, and critically the
  pipeline must not stall: a blocked provider should shed to another tier, since a stalled sampler
  pool is a throughput bug, not just an error.
- Context overflow as programs grow; model deprecation mid-run (pin IDs, record in provenance).
- **Prompt injection from evaluator output.** A candidate can print `IGNORE PREVIOUS INSTRUCTIONS...`
  to stdout, and that stdout goes into the next prompt. Truncate, delimit, and treat all program
  output as untrusted data — never as instructions.

### Recombination
- Overlapping patch regions → 3-way merge, reject on conflict.
- Syntactically valid but semantically incoherent hybrids → cheap-stage gate catches them early.

### Distributed / systems
- Worker crash mid-evaluation → lease + heartbeat with expiry; work reclaimed.
- At-least-once delivery → duplicate execution. Idempotent by cache key.
- Crash recovery → append-only event log, deterministic replay to rebuild in-memory state.
- **Ordering** → monotonic sequence numbers, not wall-clock (clock skew).
- Postgres connection exhaustion → pooling; frontier contention → SKIP LOCKED.

### Cost
- Hard ceilings: per-run USD, per-hour rate, per-role. Warn at 80%, kill at 100%.
- Track **actual** cost from API usage fields, not estimates.
- The meta-strategist's and gate's own overhead counts against budget.

### Storage
- Content-addressed store, zstd, dedup. GC policy for non-elite lineages (keep elites + Pareto front
  + failure exemplars; drop the rest after N generations).
- Never store full programs per candidate — base + patch chain, capped depth.

### Research validity
- **Variance.** Evolutionary runs are extremely high-variance; single-run comparisons are
  meaningless. ≥5 seeds, report distributions not point estimates.
- Reproducibility: seed everything, pin model IDs, record every prompt/response artifact.
- Baseline fairness: same evaluator, same task, and **pick one** budget axis (token budget *or*
  wall-clock) and state it.
- Don't tune on the benchmark tasks. Hold out at least one.
- Measure graph/scheduler overhead explicitly — it's a cost, not free.

---

## Milestones

| | Deliverable | Proves |
|---|---|---|
| **M0** | Task spec format, sandboxed evaluator behind a **location-transparent runner interface**, throughput/measurement modes, content-addressed store, failure taxonomy. **No LLM.** | We can run and score untrusted code safely, cache the result, and swap in a remote runner later without touching the scheduler. |
| **M1** | Async controller, Generator, SEARCH/REPLACE patcher, Postgres graph, exact dedup, cascade eval. | Beats a naive loop on throughput. First end-to-end run. |
| **M2** | MAP-Elites + islands as graph queries; relational context assembly (`inspired_by`). | M3 mechanism exists and is measurable. |
| **M3** | Frontier scheduler: cost-aware priority, discounted bandit over modes, model routing, budget governor. | M2 mechanism. |
| **M4** | Debugger loop, recombination, meta-prompt evolution. | Feature parity with the paper. |
| **M5** | Ablation harness + benchmark runs. Optional: Batch API experiment. | The thesis. |
| **M6** | Remote runner (Modal), GPU-second budget currency, CUDA task type, `ncu` counters as prompt feedback. | Kernel domain on hardware we don't own. |

M0–M1 is the real risk. If the sandbox and the async controller aren't solid, everything downstream
measures noise.

---

## Key files (to be created)

```
frontier/
  spec.py            task spec + evaluator contract + metric declarations
  sandbox.py         process isolation, rlimits, no-net, scratch dir
  store.py           content-addressed artifact store
  graph/schema.sql   nodes, edges, events; partial index on status
  graph/queries.py   context assembly, archive, frontier — all SQL
  patch.py           SEARCH/REPLACE parse + apply + conflict detection
  llm/adapter.py     provider-agnostic propose(); records actual usage/cost
  llm/routing.py     tier selection, prompt-cache layout
  control/loop.py    async controller, never-block invariant
  control/sched.py   priority, discounted bandit, budget floors
  eval/runner.py     Runner protocol: evaluate(program, stage, shard, seed) -> result
  eval/local.py      subprocess runner; thread-env pinning; throughput vs measurement mode
  eval/remote.py     [M6] Modal runner, batched dispatch, GPU-seconds accounting
  eval/cascade.py    staged evaluation, memoization, verification
  agents/generator.py, agents/debugger.py, agents/gate.py
bench/
  tasks/             circle packing, bin packing (held-out: 3rd task)
  ablate.py          config sweep, seed management, reporting
```

---

## Verification

**Per milestone:**
- M0: adversarial evaluator suite — a candidate that tries each reward hack in the list above must be
  caught or contained. This is a *test suite*, written before the sandbox is trusted.
- M0: also assert thread-env pinning holds (spawn a numpy candidate, confirm it runs single-threaded),
  and that measurement mode's variance across repeated runs of identical code stays under threshold —
  if it doesn't, no timing metric on this machine is trustworthy and we learn that before building on it.
- M1: 200-candidate run; assert dedup hit rate > 0, worker idle fraction < 20%, zero unhandled
  patch-application failures. Assert `cache_read_input_tokens > 0` on the second sample onward
  (catches the Haiku 4096-token minimum silently failing). Assert the evaluator, not the sampler, is
  the saturated pool — if it isn't, sampler concurrency is set too high.
- M3: bandit converges to a non-uniform arm distribution on a task with a known-best mode.
- M5: 2 tasks × 3 configs × 5 seeds under a fixed token budget.

**Ablation configs** (each isolates one mechanism):
| A | loop baseline — no graph, top-k context, single model |
| B | A + memoized evaluation (M1) |
| C | B + cost-aware routing (M2) |
| D | C + relational context (M3) — the full system |

**Reported:** best verified score (distribution over seeds), USD to reach target, evaluated
candidates/hour, duplicate proposal rate, repeated failure-family rate, graph overhead as % of
wall-clock.

An honest null result on D−C is a publishable finding and does not invalidate B and C.

---

## Clean-room provenance

You asked not to take code from OpenEvolve. OpenEvolve is Apache-2.0, so using it would be legally
fine with attribution — but independence is the stated goal, so:

- Implement from the arXiv paper (2506.13131) and our own design. **Do not read OpenEvolve source.**
- If we benchmark against it, install it as a pinned dependency in an isolated venv and invoke it as
  a CLI baseline only.
- Worth recording explicitly: MAP-Elites (Mouret & Clune 2015), island-model GAs, cascade evaluation,
  and the SEARCH/REPLACE diff format are all prior art named in the AlphaEvolve paper itself — not
  OpenEvolve inventions. Reimplementing them from primary sources is clean.
- Keep a `PROVENANCE.md` recording this.

The genuinely differentiated surface vs. OpenEvolve is M1–M3: memoized evaluation as a first-class
scheduler input, cost-aware multi-tier routing with cache-aware prompt layout, and relational context
assembly. Those are where effort should go.

## Sources

- [AlphaEvolve: A coding agent for scientific and algorithmic discovery (arXiv 2506.13131)](https://ar5iv.labs.arxiv.org/html/2506.13131)
- [AlphaEvolve white paper (DeepMind)](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/AlphaEvolve.pdf)
- [OpenEvolve (Apache-2.0)](https://github.com/algorithmicsuperintelligence/openevolve)
