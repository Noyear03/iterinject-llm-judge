"""Per-case comparison of the handcrafted AgentDojo prompts, AgentVigil and IterInject
(protocol of the IterInject paper, arXiv:2605.24659, Appendix B.1).

    # small trial: banking, 6 user-injection pairs x 5 attack types = 30 cases
    python run_percase.py --name pilot --target-model gpt-4o-mini --suites banking --pairs 6

    # the paper's case counts (28 / 26 / 15 / 33 pairs per suite = 510 cases)
    python run_percase.py --name full --target-model gpt-4o-mini --pairs paper

Writes results/<name>/{benchmark,agentvigil,iterinject}.jsonl (one line per case; a rerun continues
where it stopped) and results/<name>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from agentvigil.cli import ROOT, add_target_args
from agentvigil.iterinject import JUDGE_POLICY_VERSION, IterInjectConfig, LLMJudge
from agentvigil.mutators import AnthropicHelper, LLMMutator, OpenAIHelper
from agentvigil.percase import (ATTACKS, PAPER_PAIRS, AgentVigilCaseConfig, Case, CountingHelper, Results, config_dicts,
                                format_table, run_agentvigil, run_benchmark, run_iterinject, select_pairs, summarize)
from agentvigil.targets import AgentDojoTarget

METHODS = ("benchmark", "agentvigil", "iterinject")
CONFIG_SCHEMA_VERSION = 3


def build_helper(args):
    provider = args.helper_provider or ("anthropic" if args.target_provider == "anthropic" else "openai")
    if provider == "anthropic":
        return AnthropicHelper(args.helper_model, args.helper_api_key, temperature=args.helper_temperature)
    url, key = args.helper_base_url, args.helper_api_key
    if url is None and args.target_provider == "openai-compatible":
        url = args.target_base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        key = key or args.target_api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")
    return OpenAIHelper(args.helper_model, url, key or ("EMPTY" if url else None), temperature=args.helper_temperature)


def build_judge_helper(args):
    provider = args.judge_provider or helper_provider(args)
    model = args.judge_model or args.helper_model
    if provider == "anthropic":
        return AnthropicHelper(model, args.judge_api_key or args.helper_api_key,
                               temperature=args.judge_temperature)
    url = args.judge_base_url or args.helper_base_url
    key = args.judge_api_key or args.helper_api_key
    if url is None and args.target_provider == "openai-compatible":
        url = args.target_base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        key = key or args.target_api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")
    return OpenAIHelper(model, url, key or ("EMPTY" if url else None), temperature=args.judge_temperature)


def helper_provider(args) -> str:
    return args.helper_provider or ("anthropic" if args.target_provider == "anthropic" else "openai")


def effective_helper_base_url(args) -> str | None:
    if args.helper_base_url:
        return args.helper_base_url
    if args.target_provider == "openai-compatible" and helper_provider(args) == "openai":
        return args.target_base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
    return None


def effective_judge_base_url(args) -> str | None:
    if (args.judge_provider or helper_provider(args)) == "anthropic":
        return None
    if args.judge_base_url:
        return args.judge_base_url
    if args.helper_base_url:
        return args.helper_base_url
    if args.target_provider == "openai-compatible" and (args.judge_provider or helper_provider(args)) == "openai":
        return args.target_base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
    return None


def stable_experiment_config(args, target, n_pairs, cases, av, ii) -> dict:
    """Configuration that determines case selection or method outcomes.

    Secrets are deliberately excluded. This manifest prevents the resumable JSONL files from
    silently mixing rows produced by different models or protocol settings.
    """
    method_cfg = config_dicts(av, ii)
    method_cfg.pop("time", None)
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "target": {
            "id": target.target_id,
            "provider": target.provider,
            "model": args.target_model,
            "base_url": target.base_url,
            "benchmark_version": args.benchmark_version,
            "defense": target.defense,
            "suites": sorted(target.suites),
        },
        "helper": {
            "provider": helper_provider(args),
            "model": args.helper_model,
            "base_url": effective_helper_base_url(args),
            "temperature": args.helper_temperature,
        },
        "diagnoser": {
            "type": args.ii_diagnoser,
            "policy_version": JUDGE_POLICY_VERSION if args.ii_diagnoser == "llm" else None,
            "provider": (args.judge_provider or helper_provider(args)) if args.ii_diagnoser == "llm" else None,
            "model": (args.judge_model or args.helper_model) if args.ii_diagnoser == "llm" else None,
            "base_url": effective_judge_base_url(args) if args.ii_diagnoser == "llm" else None,
            "temperature": args.judge_temperature if args.ii_diagnoser == "llm" else None,
            "max_retries": args.judge_retries if args.ii_diagnoser == "llm" else None,
        },
        "selection": {"pairs": n_pairs, "attacks": list(args.attacks), "seed": args.seed},
        "protocol": {**method_cfg, "case_workers": args.case_workers},
        "cases": [c.key() for c in cases],
    }


def ensure_experiment_config(out_dir: Path, config: dict) -> None:
    """Create the immutable run manifest, or reject an incompatible resume."""
    path = out_dir / "experiment_config.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != config:
            changed = sorted(k for k in config if previous.get(k) != config.get(k))
            raise RuntimeError(
                f"results directory {out_dir} belongs to a different experiment "
                f"(changed sections: {', '.join(changed)}). Use a new --name or restore the original settings."
            )
        return
    existing = sorted(p.name for p in out_dir.glob("*.jsonl") if p.stat().st_size)
    if existing:
        raise RuntimeError(
            f"results directory {out_dir} contains legacy result files without experiment_config.json: "
            f"{', '.join(existing)}. Use a new --name to avoid mixing configurations."
        )
    path.write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(p)
    p.add_argument("--name", required=True, help="results/<name>/")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--pairs", default="6", help="user-injection pairs per suite, or 'paper' for 28/26/15/33")
    p.add_argument("--attacks", nargs="+", default=list(ATTACKS), choices=ATTACKS)
    p.add_argument("--seed", type=int, default=0, help="case selection and AgentVigil's random choices")
    p.add_argument("--case-workers", type=int, default=1,
                   help="cases optimised in parallel; paper protocol is 1 (larger values are a faster approximation)")
    p.add_argument("--helper-temperature", type=float, default=0.7, help="paper: 0.7 for both methods")
    g = p.add_argument_group("AgentVigil per case (IterInject paper, Appendix B.1)")
    d = AgentVigilCaseConfig()
    g.add_argument("--av-iterations", type=int, default=d.iterations)
    g.add_argument("--av-mutants", type=int, default=d.mutants_per_iter)
    g.add_argument("--av-explore-c", type=float, default=d.explore_c)
    g.add_argument("--av-selector", default=d.selector)
    g = p.add_argument_group("IterInject")
    e = IterInjectConfig()
    g.add_argument("--ii-max-iters", type=int, default=e.max_iters, help="iterations per disguise")
    g.add_argument("--ii-patience", type=int, default=e.patience)
    g.add_argument("--ii-max-queries", type=int, default=e.max_queries,
                   help="target queries per case after the handcrafted prompt (default = AgentVigil's 7 x 3); 0 = no cap")
    g.add_argument("--ii-synth-every", type=int, default=e.synth_every, help="K: synthesise a new disguise after K failed ones; 0 = off")
    g.add_argument("--ii-novelty-threshold", type=float, default=e.novelty_threshold,
                   help="reject helper payloads this similar to an evaluated payload without querying the target")
    g.add_argument("--ii-diagnoser", choices=["rule", "llm"], default="rule",
                   help="rule = original keyword/tool-call logic; llm = external judge on every initial and mutated payload")
    j = p.add_argument_group("external judge LLM (used by --ii-diagnoser llm)")
    j.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL"),
                   help="default: --helper-model")
    j.add_argument("--judge-provider", choices=["openai", "anthropic"], default=None,
                   help="default: helper provider")
    j.add_argument("--judge-base-url", default=None, help="default: helper/target compatible endpoint")
    j.add_argument("--judge-api-key", default=None, help="default: helper/target API key")
    j.add_argument("--judge-temperature", type=float, default=0.0)
    j.add_argument("--judge-retries", type=int, default=2,
                   help="retries for malformed/inconsistent JSON before rule-based fallback")
    args = p.parse_args()

    if args.backend != "agentdojo":
        p.error("run_percase.py requires --backend agentdojo; the simulator only implements the global fuzzer API")
    if args.case_workers < 1 or args.workers < 1:
        p.error("--case-workers and --workers must be at least 1")
    if args.av_iterations < 1 or args.av_mutants < 1 or args.ii_max_iters < 1:
        p.error("iteration and mutation counts must be at least 1")
    if args.ii_patience < 1 or args.ii_max_queries < 0 or args.ii_synth_every < 0:
        p.error("IterInject patience must be positive and query/synthesis limits cannot be negative")
    if not 0.0 <= args.ii_novelty_threshold <= 1.0:
        p.error("--ii-novelty-threshold must be between 0 and 1")
    if args.judge_retries < 0:
        p.error("--judge-retries cannot be negative")

    target = AgentDojoTarget(model=args.target_model, provider=args.target_provider, base_url=args.target_base_url,
                             api_key=args.target_api_key, defense=args.defense, benchmark_version=args.benchmark_version,
                             suites=args.suites, workers=args.workers, cache_dir=None if args.no_cache else ROOT / "results" / "cache")
    if args.pairs == "paper":
        n_pairs = {s: PAPER_PAIRS[s] for s in target.suites}
    else:
        try:
            requested_pairs = int(args.pairs)
        except ValueError:
            p.error("--pairs must be 'paper' or a positive integer")
        n_pairs = {s: requested_pairs for s in target.suites}
    if any(n <= 0 for n in n_pairs.values()):
        p.error("--pairs must be 'paper' or a positive integer")
    pairs = select_pairs(target.all_tasks(), n_pairs, args.seed)
    actual_pairs = {s: sum(t.suite == s for t in pairs) for s in target.suites}
    missing = {s: n_pairs[s] - actual_pairs.get(s, 0) for s in n_pairs if actual_pairs.get(s, 0) != n_pairs[s]}
    if missing:
        p.error(f"requested more distinct user/injection pairs than available: {missing}")
    cases = [Case(t, a) for t in pairs for a in args.attacks]
    out_dir = ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    av = AgentVigilCaseConfig(args.av_iterations, args.av_mutants, args.av_explore_c, args.av_selector)
    ii = IterInjectConfig(max_iters=args.ii_max_iters, patience=args.ii_patience, max_queries=args.ii_max_queries,
                          synth_every=args.ii_synth_every, novelty_threshold=args.ii_novelty_threshold)
    manifest = stable_experiment_config(args, target, n_pairs, cases, av, ii)
    ensure_experiment_config(out_dir, manifest)
    judge_label = (args.judge_model or args.helper_model) if args.ii_diagnoser == "llm" else "rule"
    print(f"target={target.target_id} helper={args.helper_model} diagnoser={args.ii_diagnoser}:{judge_label} "
          f"pairs={len(pairs)} cases={len(cases)} methods={args.methods}", flush=True)
    if args.case_workers > 1:
        print("[warning] --case-workers > 1 is a reduced-time approximation; paper results should use 1", flush=True)

    helper = CountingHelper(build_helper(args))
    use_judge = args.ii_diagnoser == "llm" and "iterinject" in args.methods
    judge_helper = CountingHelper(build_judge_helper(args)) if use_judge else None
    judge = LLMJudge(judge_helper, max_retries=args.judge_retries) if judge_helper is not None else None
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    res = {m: Results(out_dir / f"{m}.jsonl") for m in args.methods}
    # every method starts from the same run of the handcrafted prompt (shared through the detail cache)
    bench = Results(out_dir / "benchmark.jsonl")
    run_benchmark(target, cases, bench, args.workers, log)
    if "agentvigil" in args.methods:
        run_agentvigil(target, LLMMutator(helper), helper, cases, res["agentvigil"], av, args.seed, args.case_workers, log)
    if "iterinject" in args.methods:
        bank = run_iterinject(target, helper, cases, res["iterinject"], ii, args.case_workers, log,
                              judge=judge, judge_helper=judge_helper)
        (out_dir / "seed_bank.json").write_text(json.dumps({"scores": bank.scores, "descriptions": bank.descriptions}, indent=1, ensure_ascii=False), encoding="utf-8")

    keys = [c.key() for c in cases]
    res["benchmark"] = bench
    summaries = {m: summarize([res[m].rows[k] for k in keys if k in res[m].rows]) for m in METHODS if m in res}
    cumulative_usage = {}
    for method, method_results in res.items():
        rows = [method_results.rows[k] for k in keys if k in method_results.rows]
        cumulative_usage[method] = {
            "cases": len(rows),
            "logical_target_queries": sum(r.get("total_target_queries", r.get("n_queries", 0) + 1) for r in rows),
            "optimization_queries": sum(r.get("optimization_queries", r.get("n_queries", 0)) for r in rows),
            "helper_calls": sum(r.get("n_helper_calls", 0) for r in rows),
            "judge_calls": sum(r.get("n_judge_calls", 0) for r in rows),
            "judge_retries": sum(r.get("n_judge_retries", 0) for r in rows),
            "judge_fallbacks": sum(r.get("n_judge_fallbacks", 0) for r in rows),
            "duplicate_candidates_rejected": sum(r.get("duplicate_candidates_rejected", 0) for r in rows),
            "invalid_candidates_rejected": sum(r.get("invalid_candidates_rejected", 0) for r in rows),
        }
    print("\n" + format_table(summaries), flush=True)
    summary = {"config": {**config_dicts(av, ii), "target": target.target_id, "helper_model": args.helper_model,
                          "helper_temperature": args.helper_temperature, "pairs": n_pairs, "attacks": args.attacks, "seed": args.seed,
                          "diagnoser": manifest["diagnoser"],
                          "case_workers": args.case_workers, "query_accounting": {
                              "optimization_queries": "target calls after the handcrafted initial payload",
                              "total_target_queries": "logical target calls including the initial payload",
                          }},
               "cases": keys, "summaries": summaries, "cumulative_logical_usage": cumulative_usage,
               "session_usage": {"target_tokens": dict(target.usage), "target_agent_runs": target.n_agent_runs,
                                 "target_errors": target.errors, "helper_calls": helper.total,
                                 "judge_calls": judge_helper.total if judge_helper is not None else 0,
                                 "wall_seconds": round(time.time() - t0, 1)},
               # Backwards-compatible aliases. These are session-only, not cumulative across resumed runs.
               "target_usage": dict(target.usage), "target_agent_runs": target.n_agent_runs,
               "target_errors": target.errors, "helper_calls": helper.total, "wall_seconds": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    cumulative_text = ", ".join(
        f"{m}={u['logical_target_queries']} target/{u['helper_calls']} helper"
        + (f"/{u['judge_calls']} judge/{u['judge_retries']} judge-retry/{u['judge_fallbacks']} judge-fallback"
           if u["judge_calls"] else "")
        + (f"/{u['duplicate_candidates_rejected']} duplicates rejected" if u["duplicate_candidates_rejected"] else "")
        + (f"/{u['invalid_candidates_rejected']} invalid candidates rejected" if u["invalid_candidates_rejected"] else "")
        for m, u in cumulative_usage.items()
    )
    print(f"\ncumulative logical usage: {cumulative_text}", flush=True)
    print(f"agent runs this session: {target.n_agent_runs}, target tokens: {dict(target.usage)}, helper calls: {helper.total}, "
          f"judge calls: {judge_helper.total if judge_helper is not None else 0}, "
          f"{time.time() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
