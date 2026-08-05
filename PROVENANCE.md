# Provenance

FrontierEvolve is implemented clean-room from the published AlphaEvolve
paper (arXiv 2506.13131) and DeepMind's accompanying white paper, plus
first-party design work recorded in this repo's planning history. OpenEvolve
source was **not** read during implementation, despite its Apache-2.0
license permitting that — independence from it is a deliberate project goal,
not a legal requirement.

Where this project's design overlaps with OpenEvolve (MAP-Elites, island
populations, cascade evaluation, the SEARCH/REPLACE diff format), that
overlap is because both projects independently implement techniques the
AlphaEvolve paper itself names as prior art:

- MAP-Elites: Mouret & Clune, 2015.
- Island-model genetic algorithms: standard evolutionary-computation
  technique, decades old.
- Cascade (staged) evaluation and the SEARCH/REPLACE diff format: both
  described directly in the AlphaEvolve paper's own methodology section.

If OpenEvolve is ever used as a benchmark baseline, it will be installed as
a pinned dependency in an isolated environment and invoked as an external
CLI, never imported into or copied from into this codebase.

See `docs/plan.md` (or the session in which this repo was scaffolded) for
the full design rationale, including where FrontierEvolve's approach
differs from and where it converges with OpenEvolve's — stated bluntly
rather than overstated, since the honest differentiation is narrower than
the topology diagram suggests: it's in credit assignment (crediting
transformations, not just programs), cost-aware scheduling, and evaluation
memoization, not in re-deriving techniques both projects got from the same
paper.
