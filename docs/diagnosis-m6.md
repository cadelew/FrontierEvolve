# Why the search stalls at 2.62, and what would make it evolutionary

Written after two 100-candidate DeepSeek runs (`7b65ba08`, `145a3647`) at
$0.89 and $0.96. Every claim below is measured; the queries are reproducible
against the graph.

> **Historical diagnosis.** This document records the system observed before
> the M5 follow-up changes. The branch now implements the time-budget fix,
> import-only screening, hint-free environment prompts, repeated promotion
> checks, persistent approach campaigns, transformation credit, capability
> reporting, and approach-aware plateau escapes described below. Statements
> such as “not implemented” describe the measured runs, not the current code.

## The headline

The task is winnable inside our own constraints, and we are not losing for
any of the reasons previously assumed.

A hand-written program reaches **2.635983** in 28 seconds of the 30-second
budget — past AlphaEvolve's 2.635863 and OpenEvolve's 2.635977. Recipe:
vectorized constraints, analytic jacobian, 106 random SLSQP restarts, then
451 perturb-and-resolve hops.

```
phase 1 (106 vectorized random restarts):  2.623442
phase 2 (451 perturb-and-resolve hops):    2.635983
```

So there is no ceiling imposed by the sandbox, the timeout, or the library
set. Everything left is search.

## What is actually wrong, part 1: the cascade kills its own discoveries

The contract instructs candidates to spend a 30-second budget: "continuing to
improve a solution until the time is nearly gone", "many random restarts",
"iterating until the total stops improving". Candidates obey. Then the
screening stages kill them.

`s0_import` and `s1_smoke` both have **5-second** timeouts and both call
`candidate.pack(n)` for real. A program that budgets its work on a wall clock
— `while time.monotonic() - t0 < 25:` — runs for 25 seconds at stage 0 and is
killed before it is ever scored.

Timeouts by stage across both runs:

| stage | limit | evals | ok | timeouts |
|---|---|---|---|---|
| s0_import | 5s | 244 | 180 | **41 (17%)** |
| s1_smoke | 5s | 164 | 145 | 11 (7%) |
| s2_full | 30s | 142 | 130 | 0 |
| s3_holdout | 30s | 89 | 88 | 0 |

Of the 41 candidates killed at `s0_import`, **41 used a wall-clock budget**.
Not one exception.

The demonstration is the hand-written 2.635983 program run through our own
cascade:

```
s0_import   limit=  5s   TIMEOUT   <- killed
s1_smoke    limit=  5s   TIMEOUT   <- killed
s2_full     limit= 30s   ok   score=2.635983
```

The program that beats AlphaEvolve cannot survive our screening. This is a
selection effect, which is exactly why it is invisible in the score data: the
good programs were never scored. The 1.254s single-solve winner did not win
because fast programs are better. It won because fast programs are the only
shape the cascade permits.

### Root cause: the candidate cannot know its time budget

`pack(n)` receives no information about how long it may run. The contract
states 30s for n=26 and 5s for n=10, so a candidate must infer its budget from
`n` — and that inference breaks on `s3_holdout`, whose shard sizes are opaque
by design. Wall-clock budgeting is the *correct* engineering instinct here and
we punish it.

**Fix: expose the stage's time budget to the candidate at runtime.** The
driver already knows it. Passing it in (an env var read from inside the
sandbox, documented in the contract) lets a program self-scale to 4.5s at
screening and 27s at scoring with no guessing. This is a fact about the
execution environment, in the same category as the "Available to import"
listing — not a hint, and task-agnostic.

## What is actually wrong, part 2: the pieces were never combined

Across both runs, of the candidates that used scipy:

| implementation | n | best score |
|---|---|---|
| scalar lambda constraints | 89 | 2.617322 |
| vectorized constraints | 28 | 2.500000 |
| scalar + analytic jacobian | 4 | 2.438966 |
| vectorized + jacobian | 1 | 0.000000 (crashed) |

Vectorization was tried 28 times. Jacobians 5 times. The winning combination
was attempted once and failed. Nothing ever crossed the best scalar program
(2.617322) with the vectorized ones (2.500000) — and that cross is precisely
what my probe shows produces 2.62+.

### Why the cross never happened

The archive cannot see the difference. Descriptors are `radius_cv` and
`wall_contact`, both computed from the **packing the program outputs**. A
vectorized SLSQP and a scalar-lambda SLSQP converge to near-identical
packings, so they land in the *same* MAP-Elites cell and compete head-to-head
on score alone. The `cell_neighbours` recipe then never shows them to each
other as neighbours, because they are not neighbours — they are the same cell.

Every diversity mechanism we have operates on program *output*. All the
remaining headroom lives in program *implementation*. The machinery is blind
along the only axis that still matters.

### Three consequences, all measured

**The population never converges on its own discovery.** Method mix stays
flat across a whole run — ~53% scipy, ~21% numpy, ~26% pure Python — and the
pure-Python quarter caps at 2.44. A quarter of the budget keeps funding a
branch that cannot win. `NOVELTY_CREDIT = 0.25` pays full price for occupying
an empty cell regardless of how uncompetitive that cell is, so a hopeless
program still earns reward.

**Refinement never breaks through.** By operator, across both runs:

| mode | calls | best | avg |
|---|---|---|---|
| explore | 105 | 2.617322 | 1.9749 |
| recombine | 41 | 2.527263 | 2.4284 |
| refine | 61 | 2.523312 | 2.2533 |

EXPLORE produced every global best and has the worst average — it is the only
operator doing real work, and it works by luck. REFINE and RECOMBINE together
made 102 calls and produced **zero** new global bests. They polish; they never
assemble.

**Escalation points the wrong way.** On a stall it says "propose a
structurally different method." Here the method was correct from candidate ~35
onward; the deficiency was implementation speed. Our only anti-stagnation
mechanism assumes stagnation means wrong-method, and actively pushed away from
the fix. It fired 9 times in run 1 and produced nothing.

## Two things that turned out not to be the problem

Recorded because I asserted both and both were wrong.

**Compute budget.** I claimed candidates were not spending their 30 seconds,
generalizing from the winner's 1.254s. The population median is **27.52s of
30s**, 63% use more than 15s. I never checked the distribution.

**Spending more time.** It buys nothing at current implementation speed:
programs finishing under 5s and programs using over 15s have the *same* best
(2.617322), and the slow group's median is worse (2.29 vs 2.44). At ~1 solve
per second, 27 seconds buys 27 attempts; the probe needed ~550.

The timing-feedback change in `c5741bc` therefore addressed a non-problem.
Its commit message states a diagnosis the data does not support.

## How does it discover anything? An honest account

It does not discover scipy. We tell it scipy exists. `describe_environment()`
reads installed distribution metadata and puts `numpy (2.5.1), scipy (1.18.0)`
into every prompt. That is a menu, and the menu bounds the search: across 200
candidates, **zero** ever requested a module we do not have, so the space of
tools considered is exactly the space we happened to install.

It is worth separating three things that the scipy story runs together:

- **Facts about the environment** — what is installed, how much time you have,
  what your last attempt did. These the system should simply *state*. Stating
  them is cheap, general, and gives nothing away, because a fact is not a
  design. We do this for libraries. We do not do it for the time budget, and
  that omission is what part 1 above is about.
- **Domain knowledge** — that SLSQP solves constrained optimization. This came
  from the model's parametric knowledge, unprompted, once we listed scipy. We
  are not going to improve on this and do not need to.
- **Designs** — vectorize the constraints, supply an analytic jacobian, run
  two phases. These cannot be stated without handing over the answer. They
  have to be *discovered*, and discovery means generating variants, measuring
  them, and accumulating which kinds of change pay.

The third is where the system is genuinely weak, and it is weak in a specific
way: it generates the variants (28 vectorized, 5 with jacobians) and then
throws the information away at the end of the run. Nothing accumulates. The
next run starts at `grid.py` and rediscovers scipy from nothing.

**Crediting transformations rather than programs** is the project's own stated
differentiator (see PROVENANCE.md) and it is not implemented. It is also the
mechanism that would fix this: if each diff carried a short label of what it
changed, and labels accumulated score deltas across runs, then "replace the
Python loop with array operations" would acquire measured value and be
proposed preferentially — on this task and on the next one. The generator
already writes the diff; asking it to name its own change costs about twenty
tokens.

A cheap adjacent win: failed imports currently die as `candidate_import_error`
and the requested module name is discarded. Aggregating those into a wishlist
("candidates asked for `nlopt` seven times") turns a wasted call into the one
signal that can grow the menu beyond what we already installed.

## Result of the time-budget fix, three seeds each

| | s0 timeout | scored | best |
|---|---|---|---|
| run1 (before) | 20% | 59 | 2.617322 |
| run2 (before) | 13% | 75 | 2.550996 |
| run3 (before) | 26% | 61 | 2.619944 |
| **mean before** | **20%** | **65.0** | **2.596087** (sd 0.0391) |
| seed0 (after) | 1% | 100 | 2.628315 |
| seed1 (after) | 0% | 101 | 2.531674 |
| seed2 (after) | 1% | 86 | 2.582385 |
| **mean after** | **1%** | **95.7** | **2.580792** (sd 0.0483) |

**The infrastructure effect is unambiguous and holds on every seed.** Screening
timeouts 20% -> 1%, scored candidates 65 -> 96. The same 100 candidates and the
same money now buy roughly 47% more usable evaluations.

**The score effect is nil.** The mean went *down* slightly, and the standard
deviation (~0.04-0.05) is three times the difference between the groups. Seed
0's 2.628315 is a new single-run best, but reporting it as the result would be
cherry-picking one of three.

This is the outcome the three seeds existed to produce, and it contradicts the
enthusiasm the first seed invited.

### Why the score did not move: the bottleneck relocated

Each seed committed to a different solver family, and that choice explains
essentially the whole spread:

| seed | approach found | best |
|---|---|---|
| 0 | scipy SLSQP, vectorized constraints | 2.628315 |
| 2 | numpy only, hand-rolled iteration | 2.582385 |
| 1 | scipy `linprog` / HiGHS — a *linear* solver | 2.531674 |

Circle packing with pairwise distance constraints is nonconvex and nonlinear;
an LP formulation cannot represent it. Seed 1 committed to that branch and
spent **78 candidates polishing a dead end** with no mechanism to discover
that a better formulation existed. Seed 0 had already discovered SLSQP works.
Seed 1 could not inherit it.

So the limiting factor is no longer "candidates die before being scored". It
is "which approach does a run happen to commit to, and can that discovery
outlive the run". That is precisely the gap the next section addresses, and
the three seeds are the evidence for it.

### One contract violation worth fixing

Seed 2's winner seeds its RNG from `os.getpid()` and the wall clock, making
its score irreproducible — the contract explicitly warns against exactly this
("a solution that scores well only sometimes is not a solution"), and the task
declares `deterministic=True`. Nothing currently enforces it, so a candidate
can bank a lucky draw. Worth a check in the evaluator.

## Should there be an ideation phase? Yes, and the data says why

The genome is source code and the environment is fixed. Two consequences,
both visible in the runs:

**A good idea inside a weak program dies with it.** 28 candidates vectorized
their constraints. Their best scored 2.500000, below the scalar-lambda best of
2.617322, so all 28 were out-competed and discarded. The *idea* — "express the
pairwise constraints as one array operation" — was never named, never stored,
never credited, and never applied to the program that would have benefited.
Because idea and implementation are fused into a single artifact, the only
unit of selection is the whole program, and selection at the program level
cannot preserve one good idea carried by an otherwise poor candidate.

This is the strongest argument for splitting them, and it is not theoretical:
we can point at the 28.

**An unavailable tool is not merely unreachable, it is unthinkable.** If scipy
were not installed, nothing in the system could represent the thought "this
problem needs a constrained nonlinear optimizer." Across 200 candidates, zero
requested a module we lack — the search never reaches past the menu, so the
menu is the ceiling.

### Shape

Two populations in one graph rather than one:

- **approaches** — short text: a structural method, stated as a *capability*
  first and a tool second ("solve for all 3n variables simultaneously under
  explicit constraints; needs a constrained nonlinear optimizer — scipy
  `minimize`, `nlopt`, or similar").
- **programs** — code, as now, with an `implements` edge to the approach it
  realizes.

Stating the capability before the tool is what makes an approach survive the
absence of any particular library. "Constrained nonlinear optimizer" is the
durable idea; scipy is one binding of it.

Credit flows to approaches from the *improvement their implementations
produce over the parent they were applied to*, not from raw score. That is
transformation credit — PROVENANCE.md's stated differentiator — and it is what
lets "vectorize the constraints" accumulate value across the 28 candidates
that tried it, instead of dying 28 separate deaths.

Approaches persist across runs. That is the accumulation the system currently
lacks entirely.

### What it buys on the scipy-is-missing question

An approach whose required capability cannot be bound becomes a recorded
wishlist entry rather than a wasted call. Instead of silence you get "14
approaches blocked on: constrained nonlinear optimizer (suggested: scipy,
nlopt, cvxpy)". That is the only signal that can grow the toolset past what
was installed by hand.

**Do not auto-install from it.** A model-named package is an unreviewed
dependency and typosquatting is a real supply-chain risk. The wishlist should
surface to a human, who installs a pinned version deliberately. The value is
in making the need *visible*; automating the install adds risk and saves
almost nothing.

### Risks, and what keeps them in check

- **Credit ambiguity** — a bad score may be the approach's fault or the
  implementation's. Require at least two implementations before an approach's
  credit is trusted, and credit deltas against the parent rather than absolute
  score.
- **Waffle** — "try a better algorithm" is not an approach. Require that it
  name a concrete structural change, and let measurement do the rest: a vague
  approach produces no improvement and loses credit on its own.
- **Reinventing the hint** — if the top-credited approach is handed to every
  call, this becomes the `scipy.optimize` escalation with extra machinery.
  Always sample several competing approaches and let score decide. The system
  must measure which ideas work, never be told.

### Cost

An IDEATE call is a few hundred output tokens against ~9,700 for a program, so
on DeepSeek this is rounding error. The expensive part is engineering time,
not inference.

## What to change

Ordered by expected value. Each is testable independently.

### 0. Expose the stage time budget to the candidate

Highest value by a wide margin, and the smallest change. See part 1: we
instruct candidates to spend a budget they cannot measure, then kill 17% of
them in screening for trying. Everything below is downstream of this, because
until it is fixed the population is selected for programs that ignore the
contract.

### 1. Descriptors must describe the computation, not only the output

Add a MAP-Elites axis derived from measured work rate — solver iterations
per second, or restarts completed. This is the change that makes vectorized
and scalar implementations occupy different cells, which is what lets both be
preserved and, critically, what makes them visible to `cell_neighbours` as
candidates for crossing.

A useful property worth exploiting: **descriptors tolerate self-report in a
way objectives never could.** Lying about your iteration count does not raise
your score — it relocates you to a cell where you are then out-competed by
programs that genuinely belong there. So a candidate-reported counter on
stdout is acceptable here, where the same mechanism would be a reward hack if
it fed the objective.

Alternative considered: static AST features (array ops vs explicit loops).
Cheaper and fully general, but a weaker proxy for the quantity that actually
matters, which is solves per second.

### 2. Make novelty credit relative to the frontier

`NOVELTY_CREDIT = 0.25` is paid flat for any new cell. Scale it by how
competitive that cell is against the global best, so occupying a cell whose
ceiling is 2.44 stops paying the same as occupying one at 2.61. This is what
lets the population converge instead of funding a dead branch to the end of
the run.

### 3. Escalation should report evidence, not prescribe a conclusion

Replace the scripted "propose a structurally different method" with the
archive's actual spread: several elites, their scores, and their measured
behaviour. State the facts and let the model infer. This is graph-native — we
already store all of it — and it avoids the failure where our one anti-stall
mechanism confidently points the wrong way.

### 4. Cross-run accumulation — the one that makes it evolutionary

Every run starts from `grid.py` at 2.1667 and spends roughly 35 candidates
re-deriving scipy + SLSQP. We rediscover the same thing every time and throw
it away at the end. Seed new runs from the *previous run's archive* — the
whole archive, not just its best, so diversity carries forward too. Everything
needed is already durable in the graph and CAS.

This is the difference between an episodic search and an evolutionary one.

Caveat: it makes runs non-independent and breaks the M5 ablation methodology,
which needs cold independent seeds. It must be opt-in, and ablation runs must
keep starting from scratch.

### 5. Methodology: no more n=1 claims

Run 1 scored 2.617322, run 2 scored 2.550996, and I cannot attribute the
difference to the change between them — one nondeterministic run against
another. At $0.90 a run, three seeds costs $2.70. Any future claim that a
mechanism helped needs at least that.

## Guardrails

Two tempting shortcuts that would invalidate the result:

- **Do not put "vectorize your constraints" in the contract.** That is the
  scipy mistake again — it fixes one task, teaches the system nothing, and
  makes the outcome unattributable.
- **Do not seed from the hand-written 2.635983 probe.** That is not evolution,
  that is me solving the benchmark and letting the search take credit. The
  probe exists to prove the target is reachable and to locate the bottleneck.
  Nothing from it goes into the loop.
