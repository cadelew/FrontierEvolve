"""Command line entry point."""

from __future__ import annotations

import argparse
import asyncio
import decimal
import os
import pathlib
import sys
import uuid
from typing import TYPE_CHECKING, Any

from frontier.llm.routing import Tier

if TYPE_CHECKING:
    from frontier.run import RunReport

_TIER_NAMES = {t.value: t for t in Tier}

# Where a run keeps its content-addressed store and scratch space.
#
# NOT the system temp directory, which is where this used to default. Program
# *source* lives in the CAS while the graph holds only its hash, so the two
# halves of a run's state had different durability: Postgres survived in a
# Docker volume, /tmp did not. Losing it made every run unresumable and every
# evolved program unrecoverable -- scores without the code that earned them.
# Project-local and durable, so `--resume` means what it says.
# Resolved, not just relative-to-cwd. `LocalRunner` resolves its own work root
# too (it must -- it launches children with `cwd=scratch`), but the content
# store is derived from this same path and a run that chdir'd would otherwise
# write its artifacts somewhere other than where `frontier show` looks for them.
_DEFAULT_WORK_ROOT = pathlib.Path(".frontier").resolve()
_ABLATION_CONFIG_ORDER = ("A", "B", "C", "D")


def _cmd_db(args: argparse.Namespace) -> int:
    from frontier.graph.store import apply_migrations, default_dsn, pending_migrations

    dsn = args.dsn or default_dsn()

    if args.db_action == "status":
        pending = pending_migrations(dsn)
        print(f"database: {dsn}")
        print("pending migrations:", ", ".join(pending) if pending else "none")
        return 0

    applied = apply_migrations(dsn)
    print(f"applied {len(applied)} migration(s): {', '.join(applied)}" if applied else "schema already up to date")
    return 0


def _load_dotenv() -> None:
    """Read .env if present, tolerating whitespace around `=`.

    Deliberately does not overwrite an already-set variable: an explicitly
    exported key should win over a file.
    """
    import os

    path = pathlib.Path(".env")
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _build_adapter(args: argparse.Namespace) -> Any:
    from frontier.llm.fake import MutatingAdapter, ReplayAdapter

    if args.adapter == "fake":
        # Applicable diffs with deliberate repeats, so a free run exercises
        # the whole pipeline including the memo path.
        return MutatingAdapter(seed=args.seed)
    if args.adapter == "replay":
        if not args.cassette:
            raise SystemExit("--adapter replay needs --cassette")
        return ReplayAdapter(args.cassette)

    _load_dotenv()
    if args.adapter == "anthropic":
        from frontier.llm.adapter import AnthropicAdapter

        return AnthropicAdapter(max_tokens=args.max_tokens, effort=args.effort)

    from frontier.llm.openai_compat import PROVIDER_KEY_ENVS, OpenAICompatibleAdapter

    if not args.model:
        raise SystemExit(f"--adapter {args.adapter} needs --model (e.g. --model grok-4.5)")
    if not os.environ.get(PROVIDER_KEY_ENVS.get(args.adapter, "")):
        raise SystemExit(
            f"--adapter {args.adapter} needs {PROVIDER_KEY_ENVS.get(args.adapter)} set "
            "(a .env file in the working directory is read automatically)"
        )
    return OpenAICompatibleAdapter(
        provider=args.adapter,
        model=args.model,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
    )


def _parse_target_metric(raw: str | None) -> tuple[str, float] | None:
    if not raw:
        return None
    name, _, raw_value = raw.partition("=")
    if not name or not raw_value:
        raise SystemExit(f"--target-metric expects NAME=VALUE, got {raw!r}")
    return (name, float(raw_value))


async def _run(args: argparse.Namespace) -> int:
    from bench.registry import resolve
    from frontier.context import build_recipe
    from frontier.control.loop import RunConfig
    from frontier.control.sched import build_scheduler
    from frontier.graph.store import GraphStore, default_dsn
    from frontier.run import execute_run, seed_program
    from frontier.store import ContentStore
    from frontier.tasks import load_spec

    task = load_spec(resolve(args.task))
    tiers = frozenset(_TIER_NAMES[name] for name in args.tiers)
    recipe = build_recipe(args.recipe)
    scheduler = build_scheduler(args.scheduler, allowed_tiers=tiers)
    resume_run_id = uuid.UUID(args.resume) if args.resume else None
    target_metric = _parse_target_metric(args.target_metric)

    config = RunConfig(
        task_ref=args.task,
        seed=args.seed,
        max_candidates=args.max_candidates,
        budget_usd=decimal.Decimal(str(args.budget_usd)),
        wall_clock_s=args.wall_clock_s,
        target_metric=target_metric,
        sampler_concurrency=args.sampler_concurrency,
        evaluator_concurrency=args.evaluator_concurrency,
    )

    work_root = pathlib.Path(args.work_root or (_DEFAULT_WORK_ROOT / "run"))
    store = ContentStore(work_root / "cas")
    adapter = _build_adapter(args)

    graph = await GraphStore.connect(args.dsn or default_dsn())
    try:
        report = await execute_run(
            task=task,
            graph=graph,
            adapter=adapter,
            config=config,
            seed_source=seed_program(task),
            work_root=work_root,
            store=store,
            allowed_tiers=tiers,
            cache_namespace=args.cache_namespace,
            stages=tuple(args.stages) if args.stages else None,
            recipe=recipe,
            skip_preflight=args.adapter != "anthropic",
            resume_run_id=resume_run_id,
            scheduler=scheduler,
            no_memo=args.no_memo,
            plateau_patience=args.plateau_patience,
            plateau_stop=args.plateau_stop,
            plateau_policy=args.plateau_policy,
            campaign_name=None if args.cold else args.campaign,
            cold=args.cold,
            initial_approaches=args.initial_approaches,
            reideate_after=args.reideate_after,
        )
    finally:
        await graph.close()

    _print_report(report, assert_m1=args.assert_m1, assert_m2=args.assert_m2, assert_m3=args.assert_m3)
    ok = True
    if args.assert_m1:
        ok = ok and all(pass_ for pass_, _ in report.m1_criteria().values())
    if args.assert_m2:
        ok = ok and all(pass_ for pass_, _ in report.m2_criteria().values())
    if args.assert_m3:
        ok = ok and all(pass_ for pass_, _ in report.m3_criteria().values())
    return 0 if ok else 1


def _print_report(report: RunReport, *, assert_m1: bool, assert_m2: bool = False, assert_m3: bool = False) -> None:
    s = report.summary
    print()
    print(f"run          {report.run_id}")
    print(f"stopped      {s.stop_reason.value}")
    print(f"wall         {s.wall_s:.1f}s")
    print(f"spent        ${s.spent_usd}")
    print()
    print(f"generated    {report.generated_children} children")
    print(f"imported     {report.imported_roots} campaign roots")
    print(f"ideation     {report.ideation_calls} calls")
    print(f"promotion    {report.promotion_rechecks} fresh rechecks")
    print(f"reservations {report.budget_reservations} requests, ${report.budget_reservation_peak} peak reserved")
    print(f"admitted     {report.admitted} programs including roots")
    print(f"evaluated    {s.candidates_evaluated}")
    print(f"subprocesses {report.subprocess_count}")
    print(f"memo hits    {report.cache_hits}")
    if report.best_score is not None:
        print(f"best score   {report.best_score:.6g} at {report.best_stage}")
    if report.best_verified_score is not None:
        print(f"verified     best score {report.best_verified_score:.6g} on held-out data")
    if report.spent_at_target is not None:
        print(f"target       reached at ${report.spent_at_target} ({report.candidates_at_target} candidates)")
    if report.failed_evaluations:
        rate = (
            f"{report.failure_family_repeated_rate:.1%}" if report.failure_family_repeated_rate is not None else "n/a"
        )
        print(f"failures     {report.failed_evaluations} evaluations failed, {rate} repeated an earlier family")
    if report.longest_plateau:
        escalated = f", {report.plateau_escalations} escalations" if report.plateau_escalations else ""
        print(f"plateau      longest {report.longest_plateau} candidates with no new best{escalated}")
    if report.graph_overhead_fraction is not None:
        # Not a fraction of wall-clock: transactions from concurrent workers
        # overlap, so this sums to more than the elapsed time whenever the
        # pools are busy. Reported as what it actually is.
        print(f"graph        {report.graph_overhead_fraction:.2f} transaction-seconds per wall-second (concurrent)")
    if report.archive_size:
        print(
            f"archive      {report.archive_size} cells occupied ({report.archive_occupancy:.1%}), recipe={report.recipe}"
        )
    if report.scheduler != "static":
        rate = f"{report.archive_admission_rate:.1%}" if report.archive_admission_rate is not None else "n/a"
        print(f"scheduler    {report.scheduler}, archive admission rate {rate}")
        for arm, n in sorted(report.arm_distribution.items(), key=lambda kv: -kv[1]):
            print(f"  {arm:<24} {n}")
        if report.explore_floor_triggers or report.diversity_floor_triggers:
            print(
                f"  floors forced: explore {report.explore_floor_triggers}, diversity {report.diversity_floor_triggers}"
            )
        if report.verified_count:
            print(f"  verified {report.verified_count} candidates, {report.verify_failures} failed held-out")
    if report.prefix_tokens:
        print()
        print("cacheable prefix:")
        for model, tokens in sorted(report.prefix_tokens.items()):
            print(f"  {model:<20} {tokens} tokens")
    if report.sampling is not None and report.sampling.samples:
        st = report.sampling
        print()
        print(
            f"sampling     {st.samples} samples  "
            f"median {st.median_fresh_input_tokens} fresh + {st.median_cache_read_tokens} cached in, "
            f"{st.median_output_tokens} out"
        )
        print(f"             {st.cached_input_fraction:.1%} of input served from cache")
        if report.mean_eval_s:
            print(f"             evaluation averages {report.mean_eval_s * 1000:.0f} ms per stage")
    if report.gate_rejections:
        print()
        print("gate rejections (all typed -- none unhandled):")
        for reason, count in sorted(report.gate_rejections.items(), key=lambda kv: -kv[1]):
            print(f"  {reason:<24} {count}")
    for pool_name, stats in (("sampler", s.sampler), ("evaluator", s.evaluator)):
        if stats is not None:
            print()
            print(
                f"{pool_name:<10} idle {stats.idle_fraction:.1%}  "
                f"queue occupied {stats.queue_nonempty_fraction:.1%}  "
                f"peak in-flight {stats.max_in_flight}/{stats.limit}"
            )
    if assert_m1:
        print()
        print("M1 criteria:")
        for name, (ok, detail) in report.m1_criteria().items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<36} {detail}")
    if assert_m2:
        print()
        print("M2 criteria:")
        for name, (ok, detail) in report.m2_criteria().items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {detail}")
    if assert_m3:
        print()
        print("M3 criteria:")
        for name, (ok, detail) in report.m3_criteria().items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {detail}")


async def _ablate(args: argparse.Namespace) -> int:
    import copy

    from bench.registry import resolve
    from frontier.ablation import CONFIGS, cache_namespace_for, machine_class_for, summarize
    from frontier.context import build_recipe
    from frontier.control.loop import RunConfig
    from frontier.control.sched import build_scheduler
    from frontier.graph import queries as q
    from frontier.graph.store import GraphStore, default_dsn
    from frontier.report.wandb_sink import log_run as wandb_log_run
    from frontier.run import execute_run, seed_program
    from frontier.store import ContentStore
    from frontier.tasks import load_spec

    task = load_spec(resolve(args.task))
    dsn = args.dsn or default_dsn()
    work_root = pathlib.Path(args.work_root or (_DEFAULT_WORK_ROOT / "ablate"))
    store = ContentStore(work_root / "cas")
    target_metric = _parse_target_metric(args.target_metric)
    # A free (fake-adapter) matrix and a live one share task, labels, and
    # seed range on purpose -- this is what keeps their cells from
    # colliding on resume and their results from being averaged together.
    machine_class = machine_class_for(args.adapter)

    n_cells = len(args.configs) * args.seeds
    projected = decimal.Decimal(n_cells) * decimal.Decimal(str(args.budget_usd))
    print(f"ablation matrix: {len(args.configs)} config(s) x {args.seeds} seed(s) = {n_cells} cell(s)")
    print(f"projected worst-case spend: {n_cells} x ${args.budget_usd} = ${projected}")
    # The one irreversible risk (docs/plan.md R5): refuse rather than warn.
    if args.adapter != "fake" and not args.yes:
        raise SystemExit(
            "frontier ablate with a live adapter spends real money across every cell in the matrix -- "
            "pass --yes once you mean it"
        )

    for label in args.configs:
        cfg = CONFIGS[label]
        tiers = frozenset(_TIER_NAMES[t] for t in cfg.tiers)
        recipe = build_recipe(cfg.recipe)
        # Shared across every seed of this config so the memo (config B+) has
        # something to hit; distinct across configs so they don't leak into
        # each other.
        cache_namespace = cache_namespace_for(args.task, label)
        for seed in range(args.seeds):
            graph = await GraphStore.connect(dsn)
            try:
                async with graph.tx() as cx:
                    existing = await q.find_finished_ablation_run(
                        cx, task_name=task.name, ablation_label=label, seed=seed, machine_class=machine_class
                    )
                if existing is not None:
                    print(f"[{label} seed={seed}] skip -- already finished as {existing}")
                    continue

                scheduler = build_scheduler(cfg.scheduler, allowed_tiers=tiers)
                cell_args = copy.copy(args)
                cell_args.seed = seed
                adapter = _build_adapter(cell_args)
                run_config = RunConfig(
                    task_ref=args.task,
                    seed=seed,
                    max_candidates=args.max_candidates,
                    budget_usd=decimal.Decimal(str(args.budget_usd)),
                    target_metric=target_metric,
                    sampler_concurrency=args.sampler_concurrency,
                    evaluator_concurrency=args.evaluator_concurrency,
                )
                report = await execute_run(
                    task=task,
                    graph=graph,
                    adapter=adapter,
                    config=run_config,
                    seed_source=seed_program(task),
                    work_root=work_root,
                    store=store,
                    allowed_tiers=tiers,
                    cache_namespace=cache_namespace,
                    machine_class=machine_class,
                    stages=None,
                    recipe=recipe,
                    skip_preflight=args.adapter != "anthropic",
                    scheduler=scheduler,
                    no_memo=cfg.no_memo,
                    ablation_label=label,
                    cold=True,
                )
                best = f"{report.best_score:.6g}" if report.best_score is not None else "n/a"
                print(
                    f"[{label} seed={seed}] done -- {report.run_id} "
                    f"stopped={report.summary.stop_reason.value} spent=${report.summary.spent_usd} best={best}"
                )
                if args.wandb:
                    wandb_log_run(
                        report, task_name=task.name, ablation_label=label, seed=seed, project=args.wandb_project
                    )
            finally:
                await graph.close()

    print()
    print(f"-- summary (mean across seeds, from Postgres, machine_class={machine_class}) --")
    graph = await GraphStore.connect(dsn)
    try:
        rows = await summarize(graph, task, machine_class=machine_class)
    finally:
        await graph.close()
    _print_ablation_summary(rows)
    return 0


def _print_ablation_summary(rows: list[Any]) -> None:
    if not rows:
        print("no finished ablation cells recorded for this task yet")
        return
    print(f"{'config':<8}{'seeds':>7}{'mean $':>10}{'best score':>14}{'verified':>12}")
    for r in rows:
        best = f"{r.mean_best_score:.6g}" if r.mean_best_score is not None else "n/a"
        verified = f"{r.mean_best_verified_score:.6g}" if r.mean_best_verified_score is not None else "n/a"
        print(f"{r.label:<8}{r.n_cells:>7}{float(r.mean_spent_usd):>10.4f}{best:>14}{verified:>12}")


async def _report(args: argparse.Namespace) -> int:
    if (
        not args.recipes
        and not args.strategies
        and not args.ablation
        and not args.equal_n
        and not args.approaches
        and not args.wishlist
    ):
        raise SystemExit("frontier report needs a report type, e.g. --approaches, --wishlist, --recipes, or --ablation")

    from bench.registry import resolve
    from frontier.graph import queries as q
    from frontier.graph.store import GraphStore, default_dsn
    from frontier.tasks import load_spec

    task = load_spec(resolve(args.task))
    metric = task.metrics[0].name
    run_id = uuid.UUID(args.run_id) if args.run_id else None

    graph = await GraphStore.connect(args.dsn or default_dsn())
    try:
        if args.ablation:
            from frontier.ablation import summarize

            ablation_rows = await summarize(graph, task, machine_class=args.machine_class)
        if args.equal_n:
            from frontier.ablation import reverify_equal_n
            from frontier.store import ContentStore

            equal_n_root = pathlib.Path(args.work_root or (_DEFAULT_WORK_ROOT / "ablate"))
            equal_n_rows = await reverify_equal_n(
                graph,
                task,
                machine_class=args.machine_class,
                top_n=args.equal_n,
                work_root=equal_n_root,
                store=ContentStore(equal_n_root / "cas"),
            )
        async with graph.tx() as cx:
            if args.recipes:
                recipe_stats = await q.recipe_attribution(
                    cx,
                    run_id=run_id,
                    task_name=task.name,
                    metric=metric,
                    stage=task.scoring_stage,
                    direction=task.metric_direction(metric),
                )
            if args.strategies:
                strategy_rows = await q.strategy_stats(
                    cx,
                    run_id=run_id,
                    task_name=task.name,
                    metric=metric,
                    stage=task.scoring_stage,
                    direction=task.metric_direction(metric),
                )
            if args.approaches or args.wishlist:
                approach_rows = await q.approach_stats(cx, task_name=task.name, run_id=run_id)
            if args.wishlist:
                import_signatures = await q.import_failure_signatures(cx, task_name=task.name, run_id=run_id)
    finally:
        await graph.close()

    if args.recipes:
        _print_recipe_stats(recipe_stats)
    if args.strategies:
        if args.recipes:
            print()
        _print_strategy_stats(strategy_rows)
    if args.approaches:
        if args.recipes or args.strategies:
            print()
        _print_approach_stats(approach_rows)
    if args.wishlist:
        if args.recipes or args.strategies or args.approaches:
            print()
        _print_wishlist(approach_rows, import_signatures)
    if args.ablation:
        if args.recipes or args.strategies or args.approaches or args.wishlist:
            print()
        _print_ablation_summary(ablation_rows)
    if args.equal_n:
        if args.recipes or args.strategies or args.approaches or args.wishlist or args.ablation:
            print()
        _print_equal_n(equal_n_rows)
    return 0


def _print_approach_stats(rows: list[Any]) -> None:
    if not rows:
        print("no approaches recorded for this scope")
        return
    print(f"{'approach':<32}{'tries':>7}{'pass':>8}{'effect':>11}{'conf':>8}{'cost':>10}{'inherited':>11}")
    for row in rows:
        print(
            f"{row.title[:31]:<32}{row.attempts:>7}{row.pass_rate:>8.1%}{row.effect:>11.4f}"
            f"{row.confidence:>8.1%}{float(row.cost_usd):>10.4f}{row.inherited_usage:>11}"
        )


def _print_wishlist(rows: list[Any], signatures: list[str]) -> None:
    from collections import Counter

    from frontier.approach import missing_module

    modules = Counter(filter(None, (missing_module(signature) for signature in signatures)))
    capabilities = Counter(capability for row in rows for capability in row.required_capabilities)
    if not modules and not capabilities:
        print("wishlist is empty")
        return
    print("human-reviewed wishlist (nothing here is installed automatically)")
    for name, count in modules.most_common():
        print(f"  missing module      {name:<32} {count}")
    for name, count in capabilities.most_common():
        print(f"  requested capability {name:<31} {count}")


def _print_equal_n(rows: list[Any]) -> None:
    if not rows:
        print("no finished ablation cells to re-verify (or the task has no verification stage)")
        return
    print(f"equal-N verification (top {rows[0].top_n} scoring candidates per seed, re-verified on held-out data)")
    print(f"{'config':<8}{'seeds':>7}{'best':>10}{'mean':>10}{'verified':>11}{'fail rate':>11}")
    for r in rows:
        best = f"{r.mean_best_verified:.6g}" if r.mean_best_verified is not None else "n/a"
        mean = f"{r.mean_mean_verified:.6g}" if r.mean_mean_verified is not None else "n/a"
        fail = f"{r.verify_failure_rate:.1%}" if r.verify_failure_rate is not None else "n/a"
        counts = f"{r.verified_ok}/{r.verified_attempted}"
        print(f"{r.label:<8}{r.n_cells:>7}{best:>10}{mean:>10}{counts:>11}{fail:>11}")


def _print_recipe_stats(stats: list[Any]) -> None:
    if not stats:
        print("no recipe-attributed actions recorded for this task yet")
        return
    print(
        f"{'recipe':<18}{'children':>9}{'improved':>9}{'rate':>8}{'mean_delta':>12}{'cost_usd':>10}{'dup':>6}{'imp/$':>9}"
    )
    for s in sorted(stats, key=lambda s: -s.improvement_per_dollar):
        print(
            f"{s.recipe:<18}{s.children:>9}{s.improved:>9}{s.improvement_rate:>7.1%}"
            f"{s.mean_delta:>12.4f}{float(s.cost_usd):>10.4f}{s.duplicates:>6}{s.improvement_per_dollar:>9.2f}"
        )


def _print_strategy_stats(stats: list[Any]) -> None:
    if not stats:
        print("no strategy-attributed actions recorded for this task yet")
        return
    print(
        f"{'mode':<10}{'tier':<8}{'recipe':<18}{'children':>9}{'improved':>9}{'mean_reward':>12}{'cost_usd':>10}{'dup':>6}"
    )
    for s in sorted(stats, key=lambda s: -(s.mean_reward or 0.0)):
        reward = f"{s.mean_reward:.4f}" if s.mean_reward is not None else "n/a"
        print(
            f"{s.mode:<10}{s.tier:<8}{s.recipe:<18}{s.children:>9}{s.improved:>9}{reward:>12}"
            f"{float(s.cost_usd):>10.4f}{s.duplicates:>6}"
        )


def _cmd_run(args: argparse.Namespace) -> int:
    return asyncio.run(_run(args))


def _cmd_ablate(args: argparse.Namespace) -> int:
    return asyncio.run(_ablate(args))


async def _show(args: argparse.Namespace) -> int:
    """Retrieve what a run actually produced -- the programs, not the scores."""
    from bench.registry import resolve
    from frontier.graph import queries as q
    from frontier.graph.store import GraphStore, default_dsn
    from frontier.lineage import materialize
    from frontier.store import ContentStore
    from frontier.tasks import load_spec

    task = load_spec(resolve(args.task))
    metric = task.metrics[0].name
    work_root = pathlib.Path(args.work_root or (_DEFAULT_WORK_ROOT / "run"))
    store = ContentStore(work_root / "cas")
    graph = await GraphStore.connect(args.dsn or default_dsn())
    try:
        async with graph.tx() as cx:
            if args.candidate:
                source = await materialize(cx, store, uuid.UUID(args.candidate))
                print(source)
                return 0

            if not args.run_id:
                raise SystemExit("frontier show needs --run-id (or --candidate)")
            run_id = uuid.UUID(args.run_id)
            timeline = await q.run_timeline(
                cx,
                run_id,
                task_name=task.name,
                metric=metric,
                stage=task.scoring_stage,
                direction=task.metric_direction(metric),
            )
            if not timeline:
                print("no scored candidates recorded for this run")
                return 0

            if args.best or args.source:
                improving = [row for row in timeline if row.is_new_best]
                target = improving[-1] if improving else timeline[0]
                print(await materialize(cx, store, target.candidate_id))
                return 0

            print(f"{'#':>4}  {'score':>12}  {'':1} {'mode':<10} {'cost':>8}  candidate")
            for row in timeline:
                mark = "*" if row.is_new_best else " "
                cost = f"${float(row.cost_usd):.4f}" if row.cost_usd is not None else "-"
                print(
                    f"{row.ordinal:>4}  {row.score:>12.6f}  {mark} {(row.mode or '-'):<10} {cost:>8}  "
                    f"{row.candidate_id}"
                )
            improved = sum(1 for row in timeline if row.is_new_best)
            print(f"\n{len(timeline)} scored candidates, {improved} of them a new best (*)")
    finally:
        await graph.close()
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    return asyncio.run(_show(args))


def _cmd_report(args: argparse.Namespace) -> int:
    return asyncio.run(_report(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="frontier", description="graph-directed evolutionary coding agent")
    parser.add_argument("--dsn", default=None, help="Postgres DSN (default: $FRONTIER_DSN)")
    sub = parser.add_subparsers(dest="command", required=True)

    db = sub.add_parser("db", help="schema management")
    db.add_argument("db_action", choices=["migrate", "status"], nargs="?", default="migrate")
    db.set_defaults(func=_cmd_db)

    run = sub.add_parser("run", help="run a search")
    run.add_argument("--task", default="circle_packing")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--max-candidates", type=int, default=200)
    run.add_argument("--budget-usd", type=float, default=1.0, help="hard ceiling; the run stops at 100%%")
    run.add_argument("--wall-clock-s", type=float, default=None)
    run.add_argument(
        "--target-metric",
        default=None,
        metavar="NAME=VALUE",
        help="stop (and record cost-to-target) once this metric first crosses VALUE, honouring the metric's "
        "own MAXIMIZE/MINIMIZE direction. E.g. --target-metric total_radius=2.0",
    )
    run.add_argument("--sampler-concurrency", type=int, default=8)
    run.add_argument("--evaluator-concurrency", type=int, default=4)
    run.add_argument(
        "--tiers",
        nargs="+",
        default=["cheap"],
        choices=sorted(_TIER_NAMES),
        help="which model tiers may be used. Defaults to cheap only: tier choice is a spending decision, "
        "so the expensive ones are opt-in rather than opt-out.",
    )
    run.add_argument(
        "--adapter",
        default="fake",
        choices=["fake", "replay", "anthropic", "xai", "moonshot", "deepseek", "openrouter"],
        help="anthropic uses its own SDK and explicit prompt caching; the rest speak OpenAI-compatible\n"
        "/chat/completions and need --model plus that provider's API key in the environment.",
    )
    run.add_argument("--model", default=None, help="model id for an OpenAI-compatible adapter, e.g. grok-4.5")
    run.add_argument("--base-url", default=None, help="override the provider's default API base URL")
    run.add_argument("--cassette", default=None)
    run.add_argument("--cache-namespace", default="")
    run.add_argument(
        "--campaign",
        default="default",
        metavar="NAME",
        help="persistent approach/program campaign to inherit from (default: default)",
    )
    run.add_argument(
        "--cold",
        action="store_true",
        help="start with no campaign approaches or programs; used for independent benchmark seeds",
    )
    run.add_argument(
        "--initial-approaches",
        type=int,
        default=12,
        help="number of independently planned approaches at startup; must be a multiple of three",
    )
    run.add_argument(
        "--reideate-after",
        type=int,
        default=20,
        metavar="N",
        help="generate six new evidence-driven approaches after N candidates without a confirmed best",
    )
    run.add_argument("--stages", nargs="*", default=None)
    run.add_argument(
        "--recipe",
        default="best_only",
        choices=["best_only", "top_k", "cell_neighbours", "near_miss"],
        help="which context recipe selects what a Generator sees. Defaults to best_only, which is M1's behaviour.",
    )
    run.add_argument(
        "--resume",
        default=None,
        metavar="RUN_ID",
        help="continue an existing run instead of starting one. Refuses if --task, the runtime image, "
        "the normalizer, or the harness version differ from what the run was started under.",
    )
    run.add_argument(
        "--scheduler",
        default="static",
        choices=["static", "bandit"],
        help="static (default) is M1/M2's round-robin mode + fixed tier table, unchanged. bandit picks "
        "(mode, tier) jointly per generate call via a discounted UCB bandit, rewarded by the "
        "candidate's direction-aware score effect versus its direct parent per dollar.",
    )
    run.add_argument(
        "--plateau-patience",
        type=int,
        default=None,
        metavar="N",
        help="after N candidates with no new global best, fire a one-cycle search-control escape "
        "(demote champion basin(s), prefer neglected approaches, RECOMBINE or EXPLORE, re-ideate). "
        "Works with approaches and with static or bandit scheduling. Off by default.",
    )
    run.add_argument(
        "--plateau-policy",
        choices=["auto", "review"],
        default="auto",
        help="what --plateau-patience does: auto runs the diversify escape immediately; review writes a "
        "plateau card under the work root and blocks new generates until a decision file appears.",
    )
    run.add_argument(
        "--plateau-stop",
        type=int,
        default=None,
        metavar="N",
        help="end the run after N candidates with no new global best. Off by default. A measured grok-4.5 run "
        "peaked at candidate 21 and then spent ~$2.70 on 30 more that improved nothing, which is what this "
        "exists to stop paying for.",
    )
    run.add_argument(
        "--no-memo",
        action="store_true",
        help="disable the evaluation memo's reads for this run (writes are unaffected -- they remain the audit "
        "trail). For M5's ablation config A: a loop-shaped baseline gets no benefit from memoization "
        "regardless of the task's own determinism.",
    )
    run.add_argument("--work-root", default=None)
    run.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="output cap per reply. Only billed for what is actually emitted, so a generous value costs "
        "nothing and a tight one silently wastes whole calls: a model that rewrites the file rather than "
        "editing it needs roughly 2x the program length, and a truncated patch is unusable.",
    )
    run.add_argument("--effort", default="medium")
    run.add_argument("--assert-m1", action="store_true", help="exit non-zero if a milestone criterion fails")
    run.add_argument(
        "--assert-m2",
        action="store_true",
        help="exit non-zero unless the archive filled more than one cell, every successfully evaluated candidate "
        "carries a cell and a recipe, inspired_by exceeds the candidate count, and recipe_attribution has children",
    )
    run.add_argument(
        "--assert-m3",
        action="store_true",
        help="exit non-zero unless the arm distribution is non-uniform, every bandit pull resolved to a reward, "
        "the explore floor's real spend share held, and strategy_stats covers every exercised arm",
    )
    run.set_defaults(func=_cmd_run)

    ablate = sub.add_parser(
        "ablate",
        help="M5's ablation ladder -- run the config x seed matrix that isolates M1/M2/M3's mechanisms",
    )
    ablate.add_argument("--task", default="circle_packing")
    ablate.add_argument(
        "--configs",
        nargs="+",
        default=list(_ABLATION_CONFIG_ORDER),
        choices=list(_ABLATION_CONFIG_ORDER),
        help="which of the four ladder rungs to run (default: all four, A B C D)",
    )
    ablate.add_argument("--seeds", type=int, default=3, help="number of seeds per config")
    ablate.add_argument(
        "--adapter",
        default="fake",
        choices=["fake", "anthropic"],
        help="replay is deliberately excluded: one cassette can't meaningfully serve a matrix of distinct "
        "(config, seed) cells",
    )
    ablate.add_argument("--max-candidates", type=int, default=30)
    ablate.add_argument("--budget-usd", type=float, default=0.40, help="per-cell budget ceiling")
    ablate.add_argument(
        "--target-metric",
        default=None,
        metavar="NAME=VALUE",
        help="shared cost-to-target bar across every cell -- the thesis's headline metric, dollars spent "
        "before first crossing it. E.g. --target-metric total_radius=1.1",
    )
    ablate.add_argument("--sampler-concurrency", type=int, default=8)
    ablate.add_argument("--evaluator-concurrency", type=int, default=4)
    ablate.add_argument("--work-root", default=None)
    ablate.add_argument("--max-tokens", type=int, default=16384)
    ablate.add_argument("--effort", default="medium")
    ablate.add_argument(
        "--yes",
        action="store_true",
        help="required for any adapter other than fake -- this can spend real money across every cell",
    )
    ablate.add_argument(
        "--wandb",
        action="store_true",
        help="also log each finished cell to Weights & Biases for cross-seed comparison. Optional dependency "
        "(pip install '.[wandb]'); a missing install or API key degrades to a warning, never loses a run",
    )
    ablate.add_argument("--wandb-project", default="frontier-evolve")
    ablate.set_defaults(func=_cmd_ablate)

    show = sub.add_parser("show", help="retrieve what a run produced -- its timeline and its programs")
    show.add_argument("--task", default="circle_packing")
    show.add_argument("--run-id", default=None, metavar="RUN_ID")
    show.add_argument("--candidate", default=None, metavar="ID", help="print one candidate's source and exit")
    show.add_argument("--best", action="store_true", help="print the source of the run's best-scoring program")
    show.add_argument("--source", action="store_true", help="alias for --best")
    show.add_argument("--work-root", default=None, help="where the content store lives (default .frontier/run)")
    show.set_defaults(func=_cmd_show)

    report = sub.add_parser("report", help="attribution reports over recorded runs")
    report.add_argument("--task", default="circle_packing")
    report.add_argument(
        "--run-id", default=None, metavar="RUN_ID", help="scope to one run; default: every run of --task"
    )
    report.add_argument(
        "--recipes", action="store_true", help="recipe_attribution stats -- which context recipe wins, at what cost"
    )
    report.add_argument(
        "--strategies",
        action="store_true",
        help="strategy_stats -- recipe_attribution generalized to (mode, tier, recipe), the scheduler's own "
        "credit-assignment table",
    )
    report.add_argument("--approaches", action="store_true", help="approach attempts and parent-relative credit")
    report.add_argument(
        "--wishlist",
        action="store_true",
        help="missing imports and requested capabilities for human review; never installs anything",
    )
    report.add_argument(
        "--ablation",
        action="store_true",
        help="cross-seed means per config letter for M5's ablation ladder -- what `frontier ablate` ran",
    )
    report.add_argument(
        "--equal-n",
        type=int,
        default=None,
        metavar="N",
        help="re-verify each seed's top-N scoring candidates on held-out data, so configs that verify at "
        "different rates stay comparable. Free -- evaluation is a local subprocess and already-verified "
        "candidates come from the memo.",
    )
    report.add_argument("--work-root", default=None, help="where --equal-n finds stored candidate sources")
    report.add_argument(
        "--machine-class",
        default="ablate-live",
        help="which `frontier ablate` matrix to summarize -- ablate-live (default) is the real one; "
        "ablate-fake is the free harness-validation matrix. They are never averaged together.",
    )
    report.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
