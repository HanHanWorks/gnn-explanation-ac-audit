#!/usr/bin/env python3
"""Summarize frozen-ranking R2 screens without an iid sampling assumption.

Counts are evaluation records with graph IDs and seed identities retained.
Padding repetitions are averaged within each sample before aggregation; they
are never treated as independent graphs. Seed minima/maxima and paired seed
differences are descriptive. No confidence interval or p-value is computed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


STATUSES = ("feasible", "island", "non_converged", "voltage", "overload", "error")
METHOD_ALIASES = {
    "sep": "SEP", "supervisededge": "SEP", "absq": "absQ", "abspq": "absPQ",
    "gnnexplainer": "gnnexplainer", "pgexplainer": "pgexplainer",
    "gradcam": "gradcam", "gsat": "gsat", "subgraphx": "subgraphx",
    "random": "random", "truth": "truth", "truthmask": "truth",
    "truthpadded": "truth_padded", "base": "base",
}


def method_name(value):
    key = str(value).lower().replace("_", "").replace("-", "")
    return METHOD_ALIASES.get(key, str(value))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mean(values):
    values = [x for x in values if x is not None]
    return statistics.mean(values) if values else None


def extrema(values):
    values = [x for x in values if x is not None]
    return (min(values), max(values)) if values else (None, None)


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    where = (len(values) - 1) * p
    lower, upper = math.floor(where), math.ceil(where)
    return values[lower] + (values[upper] - values[lower]) * (where - lower)


def distribution(values):
    values = [float(x) for x in values if finite(x)]
    return {
        "n": len(values), "mean": mean(values),
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None, "max": max(values) if values else None,
        "p90": percentile(values, .90), "p95": percentile(values, .95),
    }


def json_cell(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


def write_csv(path, rows):
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="") as handle:
        if columns:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows({k: json_cell(v) for k, v in row.items()} for row in rows)


class Audit:
    def __init__(self):
        self.errors = Counter()
        self.warnings = Counter()
        self.examples = defaultdict(list)

    def add(self, code, detail, warning=False):
        (self.warnings if warning else self.errors)[code] += 1
        if len(self.examples[code]) < 8:
            self.examples[code].append(str(detail))

    def report(self):
        return {
            "status": "PASS" if not self.errors else "FAIL",
            "errors": dict(self.errors), "warnings": dict(self.warnings),
            "examples": dict(self.examples),
        }


def compact(row):
    s = row["screen"]
    return {
        "system": str(row["system"]), "seed": int(row["seed"]),
        "sample_id": int(row["sample_id"]), "protocol": str(row["protocol"]),
        "limit": int(row["max_iteration"]), "method": method_name(row["method"]),
        "budget": str(row["budget"]), "draw": row.get("draw_id"),
        "selected": tuple(int(x) for x in row["selected_global_ids"]),
        "contingency": tuple(sorted(int(x) for x in row["contingency_global_ids"])),
        "truth_n": len(row["truth_global_ids"]), "actual_k": int(row["actual_k"]),
        "status": s["status"], "legacy_status": s["legacy_status"],
        "pass": bool(s["pass"]), "converged": bool(s["converged"]),
        "connected": bool(s.get("connected", False)),
        "actual_iterations": s.get("actual_iterations"),
        "runtime_seconds": s.get("runtime_seconds"),
        "version": s.get("pandapower_version"),
        "query_key": row.get("screen_query_key", row.get("query_key", s.get("query_key"))),
        "reported_base_pass": row.get("base_pass"),
        "exception_type": s.get("exception_type"),
    }


def base_id(row):
    return row["system"], row["seed"], row["sample_id"], row["protocol"], row["limit"]


def intervention_id(row):
    return (*base_id(row), row["method"], row["budget"], row["draw"])


def aggregate(rows):
    counts = Counter(r["status"] for r in rows)
    legacy = Counter(r["legacy_status"] for r in rows)
    n = len(rows)
    result = {
        "n": n, "unique_graph_n": len({r["sample_id"] for r in rows}),
        "seed_n": len({r["seed"] for r in rows}),
        "pass_n": counts["feasible"], "PFR": ratio(counts["feasible"], n),
        "converged_n": sum(r["converged"] for r in rows),
        "connected_n": sum(r["connected"] for r in rows),
        "legacy_pass_n": legacy["feasible"], "legacy_PFR": ratio(legacy["feasible"], n),
        "actual_k_mean": mean([r["actual_k"] for r in rows]),
        "actual_k_min": min((r["actual_k"] for r in rows), default=None),
        "actual_k_max": max((r["actual_k"] for r in rows), default=None),
    }
    result.update({f"{status}_n": counts[status] for status in STATUSES if status != "feasible"})
    result.update({f"legacy_{status}_n": legacy[status] for status in STATUSES if status != "feasible"})
    return result


def pooled_seed_fields(rows):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    pfr = {str(s): ratio(sum(r["pass"] for r in part), len(part)) for s, part in sorted(by_seed.items())}
    low, high = extrema(pfr.values())
    return {"seed_PFR_mean": mean(pfr.values()), "seed_PFR_min": low,
            "seed_PFR_max": high, "seed_PFR": pfr}


def paired_random(rows, reference):
    """Use exactly the method's observed sample/seed pairs for its control."""
    paired = []
    by_seed = defaultdict(list)
    for row in rows:
        key = (row["system"], row["seed"], row["sample_id"], row["protocol"],
               row["limit"], "random", row["budget"], None)
        control = reference.get(key)
        if control is not None:
            paired.append(control)
            by_seed[row["seed"]].append(int(row["pass"]) - int(control["pass"]))
    differences = {str(seed): mean(values) for seed, values in sorted(by_seed.items())}
    low, high = extrema(differences.values())
    return {
        "paired_random_n": len(paired),
        "paired_random_pass_n": sum(r["pass"] for r in paired),
        "paired_random_PFR": ratio(sum(r["pass"] for r in paired), len(paired)),
        "delta_PFR_seed_mean": mean(differences.values()),
        "delta_PFR_seed_min": low, "delta_PFR_seed_max": high,
        "delta_PFR_by_seed": differences,
    }


def summarize_base(bases):
    groups = defaultdict(list)
    for row in bases.values():
        if row["limit"] == 100:
            for seed in (row["seed"], "pooled"):
                groups[row["system"], row["protocol"], seed].append(row)
    rows = []
    for (system, protocol, seed), group in sorted(groups.items(), key=lambda x: str(x[0])):
        rows.append({"system": system, "protocol": protocol, "seed": seed,
                     "max_iteration": 100, **aggregate(group), **pooled_seed_fields(group)})
    return rows


def base_pass_sample_ids(bases):
    """Return the sample/seed identities whose undeleted base state passes."""
    rows = []
    for row in bases.values():
        if row["limit"] != 100 or not row["pass"]:
            continue
        rows.append({
            "system": row["system"], "seed": row["seed"],
            "protocol": row["protocol"], "max_iteration": row["limit"],
            "sample_id": row["sample_id"], "base_status": row["status"],
            "base_legacy_status": row["legacy_status"],
            "base_converged": row["converged"],
        })
    return sorted(rows, key=lambda row: (
        row["system"], row["seed"], row["protocol"], row["sample_id"]
    ))


def summarize_outcomes(interventions, bases, budgets):
    groups = defaultdict(list)
    for row in interventions.values():
        if row["limit"] != 100 or row["draw"] is not None or row["budget"] not in budgets:
            continue
        for seed in (row["seed"], "pooled"):
            key = row["system"], row["protocol"], row["method"], row["budget"], seed
            groups[key].append(row)
    output = []
    for (system, protocol, method, budget, seed), group in sorted(groups.items(), key=lambda x: str(x[0])):
        universe = [r for r in bases.values() if r["limit"] == 100 and r["system"] == system
                    and r["protocol"] == protocol and (seed == "pooled" or r["seed"] == seed)]
        common_base_pass_n = sum(r["pass"] for r in universe)
        for subset in ("all", "base_pass"):
            part = group if subset == "all" else [r for r in group if bases.get(base_id(r), {}).get("pass", False)]
            observed = {base_id(r) for r in part}
            expected = {base_id(r) for r in universe if subset == "all" or r["pass"]}
            recovered = sum(r["pass"] and not bases.get(base_id(r), {}).get("pass", False) for r in group)
            output.append({
                "system": system, "protocol": protocol, "max_iteration": 100,
                "method": method, "budget": budget, "seed": seed, "subset": subset,
                "shared_base_pass_n": common_base_pass_n,
                "common_denominator_n": len(expected),
                "missing_common_samples_n": len(expected - observed),
                "complete_common_denominator": observed == expected,
                "base_fail_to_post_pass_n": recovered if subset == "all" else None,
                **aggregate(part), **pooled_seed_fields(part),
                **(paired_random(part, interventions) if method != "truth" else {}),
            })
    return output


def budget_contrasts(interventions, bases):
    """Paired changes are computed before aggregation, never from unlike n."""
    methods = sorted({r["method"] for r in interventions.values() if r["method"] not in {"truth", "truth_padded"}})
    specs = [(method, "truth_size", "truth", "truth_size", True) for method in methods]
    specs += [(method, "fixed5", method, "truth_size", False) for method in methods]
    specs += [("SEP", "fixed5", "truth", "truth_mask", False),
              ("random", "fixed5", "truth", "truth_mask", False)]
    output = []
    for left_method, left_budget, right_method, right_budget, intended_matched in specs:
        groups = defaultdict(list)
        for key, left in interventions.items():
            if left["limit"] != 100 or left["draw"] is not None or left["method"] != left_method or left["budget"] != left_budget:
                continue
            right = interventions.get((*base_id(left), right_method, right_budget, None))
            if right is None:
                continue
            for seed in (left["seed"], "pooled"):
                for subset in ("all", "base_pass"):
                    if subset == "base_pass" and not bases.get(base_id(left), {}).get("pass", False):
                        continue
                    groups[left["system"], left["protocol"], seed, subset].append((left, right))
        for (system, protocol, seed, subset), pairs in sorted(groups.items(), key=lambda x: str(x[0])):
            by_seed = defaultdict(list)
            for left, right in pairs:
                by_seed[left["seed"]].append(int(left["pass"]) - int(right["pass"]))
            differences = {str(s): mean(v) for s, v in sorted(by_seed.items())}
            low, high = extrema(differences.values())
            output.append({
                "system": system, "protocol": protocol, "seed": seed, "subset": subset,
                "left_method": left_method, "left_budget": left_budget,
                "right_method": right_method, "right_budget": right_budget,
                "intended_budget_matched": intended_matched,
                "n_paired": len(pairs), "unique_graph_n": len({x["sample_id"] for x, _ in pairs}),
                "equal_k_n": sum(x["actual_k"] == y["actual_k"] for x, y in pairs),
                "left_PFR": mean([int(x["pass"]) for x, _ in pairs]),
                "right_PFR": mean([int(y["pass"]) for _, y in pairs]),
                "left_k_mean": mean([x["actual_k"] for x, _ in pairs]),
                "right_k_mean": mean([y["actual_k"] for _, y in pairs]),
                "delta_PFR_seed_mean": mean(differences.values()),
                "delta_PFR_seed_min": low, "delta_PFR_seed_max": high,
                "delta_PFR_by_seed": differences,
            })
    return output


def summarize_padding(interventions, bases, audit, expected_draws, allow_partial=False):
    sample_groups = defaultdict(dict)
    for row in interventions.values():
        if row["method"] == "truth_padded" and row["limit"] == 100:
            sample_groups[row["system"], row["protocol"], row["seed"], row["sample_id"]][row["draw"]] = row
    groups = defaultdict(list)
    for (system, protocol, seed, sample), draws in sample_groups.items():
        if set(draws) != set(range(expected_draws)):
            audit.add("incomplete_padding_draws", f"{system}/{protocol}/{seed}/{sample}: {len(draws)}/{expected_draws}", warning=allow_partial)
        first = next(iter(draws.values()))
        for seed_group in (seed, "pooled"):
            for subset in ("all", "base_pass"):
                key = system, protocol, seed_group, subset
                groups.setdefault(key, [])
                if subset == "base_pass" and not bases.get(base_id(first), {}).get("pass", False):
                    continue
                groups[key].append(draws)
    output = []
    for (system, protocol, seed, subset), samples in sorted(groups.items(), key=lambda x: str(x[0])):
        sample_means, sample_pass_counts, seed_means = [], [], defaultdict(list)
        draw_passes, draw_denominators = Counter(), Counter()
        draw_sample_ids = defaultdict(set)
        status_expectation = Counter()
        paired_method = defaultdict(lambda: defaultdict(list))
        sample_ids = set()
        repetitions = 0
        for draws in samples:
            rows = list(draws.values())
            first = rows[0]
            sample_ids.add(first["sample_id"])
            repetitions += len(rows)
            sample_pfr = mean([int(r["pass"]) for r in rows])
            sample_means.append(sample_pfr)
            sample_pass_counts.append(sum(int(r["pass"]) for r in rows))
            seed_means[first["seed"]].append(sample_pfr)
            for draw, row in draws.items():
                draw_passes[draw] += int(row["pass"])
                draw_denominators[draw] += 1
                draw_sample_ids[draw].add((first["seed"], first["sample_id"]))
                status_expectation[row["status"]] += 1 / len(draws)
            for method in ("SEP", "random"):
                reference = interventions.get((*base_id(first), method, "fixed5", None))
                if reference is not None:
                    paired_method[method][first["seed"]].append(sample_pfr - int(reference["pass"]))
        draw_rates = {str(d): ratio(draw_passes[d], draw_denominators[d]) for d in sorted(draw_denominators)}
        sample_draws_complete = all(
            set(draws) == set(range(expected_draws)) for draws in samples
        )
        draw_samples_identical = len({frozenset(ids) for ids in draw_sample_ids.values()}) <= 1
        completion_denominators_equal = len(set(draw_denominators.values())) <= 1
        balanced_panel = (
            bool(samples) and len(draw_rates) == expected_draws
            and sample_draws_complete and draw_samples_identical
            and completion_denominators_equal
        )
        if samples and not balanced_panel:
            audit.add(
                "unbalanced_padding_panel",
                f"{system}/{protocol}/{seed}/{subset}: samples={len(samples)}, draws={len(draw_rates)}, "
                f"complete={sample_draws_complete}, same_sample_set={draw_samples_identical}, "
                f"equal_completion_denominators={completion_denominators_equal}",
                warning=allow_partial,
            )
        seed_rates = {str(s): mean(values) for s, values in sorted(seed_means.items())}
        seed_low, seed_high = extrema(seed_rates.values())
        draw_low, draw_high = extrema(draw_rates.values())
        sample_macro_rate = mean(sample_means)
        pooled_pass_n = sum(draw_passes.values())
        pooled_record_n = sum(draw_denominators.values())
        pooled_rate = ratio(pooled_pass_n, pooled_record_n)
        mean_completion_rate = mean(draw_rates.values())
        estimands_equal = (
            sample_macro_rate is not None and pooled_rate is not None
            and mean_completion_rate is not None
            and math.isclose(sample_macro_rate, pooled_rate, rel_tol=0, abs_tol=1e-12)
            and math.isclose(sample_macro_rate, mean_completion_rate, rel_tol=0, abs_tol=1e-12)
        )
        if balanced_panel and not estimands_equal:
            audit.add("balanced_padding_estimands_disagree", f"{system}/{protocol}/{seed}/{subset}")
        row = {
            "system": system, "protocol": protocol, "seed": seed, "subset": subset,
            "method": "truth_padded", "budget": "fixed5", "max_iteration": 100,
            "n_evaluations": len(samples), "unique_graph_n": len(sample_ids),
            "seed_n": len(seed_means), "draws_per_sample_expected": expected_draws,
            "n_solver_records_including_draws": repetitions,
            "sample_macro_mean_PFR": sample_macro_rate,
            "sample_macro_n_evaluations": len(samples),
            "sample_macro_mean_passes_per_evaluation": mean(sample_pass_counts),
            "pooled_completion_pass_n": pooled_pass_n,
            "pooled_completion_record_n": pooled_record_n,
            "pooled_completion_PFR": pooled_rate,
            "mean_completion_level_overall_PFR": mean_completion_rate,
            "completion_level_n": len(draw_rates),
            "balanced_completion_panel": balanced_panel,
            "estimands_equal": estimands_equal,
            "completion_samples_per_draw_min": min(draw_denominators.values(), default=0),
            "completion_samples_per_draw_max": max(draw_denominators.values(), default=0),
            # Keep the former names for downstream users; mean_PFR is sample-macro.
            "mean_PFR": sample_macro_rate,
            "mean_pass_n_per_completion": sum(sample_means) if sample_means else None,
            "seed_mean_PFR": mean(seed_rates.values()), "seed_PFR_min": seed_low,
            "seed_PFR_max": seed_high, "seed_PFR": seed_rates,
            "completion_PFR_min": draw_low, "completion_PFR_max": draw_high,
            "completion_PFR_by_draw": draw_rates,
            "completion_range_is_not_CI": True,
            "expected_completion_outcome_expected_counts": dict(status_expectation),
            "expected_completion_outcome_share": {
                status: ratio(count, len(samples)) for status, count in status_expectation.items()
            },
        }
        for method, by_seed in paired_method.items():
            deltas = {str(s): mean(values) for s, values in sorted(by_seed.items())}
            low, high = extrema(deltas.values())
            prefix = f"minus_{method}_fixed5"
            row.update({f"{prefix}_paired_n": sum(len(v) for v in by_seed.values()),
                        f"{prefix}_seed_mean": mean(deltas.values()),
                        f"{prefix}_seed_min": low, f"{prefix}_seed_max": high,
                        f"{prefix}_by_seed": deltas})
        output.append(row)
    return output


def summarize_solver(interventions, audit, allow_partial=False):
    groups = defaultdict(list)
    eligible = {}
    for row in interventions.values():
        if row["protocol"] != "public" or row["draw"] is not None or row["budget"] not in {"fixed5", "truth_mask"}:
            continue
        eligible[row["system"], row["seed"], row["sample_id"], row["method"], row["budget"], row["limit"]] = row
        for seed in (row["seed"], "pooled"):
            groups[row["system"], row["method"], row["budget"], row["limit"], seed].append(row)
    sensitivity = []
    for (system, method, budget, limit, seed), rows in sorted(groups.items(), key=lambda x: str(x[0])):
        iteration_stats = distribution([r["actual_iterations"] for r in rows])
        sensitivity.append({"system": system, "method": method, "budget": budget,
                            "protocol": "public", "max_iteration": limit, "seed": seed,
                            **aggregate(rows), **pooled_seed_fields(rows),
                            **{f"actual_iterations_{k}": v for k, v in iteration_stats.items()}})
    transitions = defaultdict(list)
    for key, initial in eligible.items():
        if initial["limit"] != 10 or initial["legacy_status"] != "non_converged":
            continue
        for target_limit in (50, 100):
            target = eligible.get((*key[:-1], target_limit))
            if target is None:
                audit.add("missing_solver_pair", f"{key} -> {target_limit}", warning=allow_partial)
                continue
            if initial["selected"] != target["selected"]:
                audit.add("changed_deletion_set_across_iterations", f"{key} -> {target_limit}")
            for seed in (initial["seed"], "pooled"):
                group = (initial["system"], initial["method"], initial["budget"], seed,
                         target_limit, target["legacy_status"], target["status"], target["converged"])
                transitions[group].append(target)
    output = []
    for key, rows in sorted(transitions.items(), key=lambda x: str(x[0])):
        system, method, budget, seed, limit, legacy, strict, converged = key
        output.append({"system": system, "method": method, "budget": budget, "seed": seed,
                       "from_iteration": 10, "from_legacy_status": "non_converged",
                       "to_iteration": limit, "to_legacy_status": legacy,
                       "to_strict_status": strict, "to_converged": converged,
                       "n": len(rows), "unique_graph_n": len({r["sample_id"] for r in rows})})
    return sensitivity, output


def summarize_queries(rows, audit):
    """Count distinct referenced queries; never sum cached runtimes as reruns."""
    queries = {}
    exact = True
    for row in rows:
        query = row["query_key"]
        if query is None:
            exact = False
            joint = tuple(sorted(set(row["selected"]) | (set(row["contingency"]) if row["protocol"] != "public" else set())))
            dispatch = ("reconstructed", row["sample_id"]) if row["protocol"] == "reconstructed" else ("public",)
            query = (row["system"], dispatch, joint, row["limit"], row["version"])
        key = (row["system"], query)
        existing = queries.get(key)
        if existing and (existing["status"], existing["legacy_status"], existing["converged"]) != (
            row["status"], row["legacy_status"], row["converged"]
        ):
            audit.add("conflicting_query_outcomes", key)
        queries[key] = row
    if not exact:
        audit.add("query_key_missing", "Observable dispatch/deletion signatures used; reconstructed identical dispatches may be overcounted", warning=True)
    groups = defaultdict(list)
    for row in queries.values():
        groups[row["system"], row["limit"]].append(row)
    output = []
    for (system, limit), group in sorted(groups.items()):
        iterations = distribution([r["actual_iterations"] for r in group])
        runtime = distribution([r["runtime_seconds"] for r in group])
        output.append({
            "system": system, "max_iteration": limit,
            "referenced_unique_query_n": len(group), "exact_query_key_available": exact,
            "status_counts": dict(Counter(r["status"] for r in group)),
            "legacy_status_counts": dict(Counter(r["legacy_status"] for r in group)),
            "actual_iterations_histogram": dict(sorted(Counter(r["actual_iterations"] for r in group if r["actual_iterations"] is not None).items())),
            **{f"actual_iterations_{k}": v for k, v in iterations.items()},
            **{f"runtime_seconds_{k}": v for k, v in runtime.items()},
            "referenced_query_runtime_sum_seconds": sum(r["runtime_seconds"] for r in group if finite(r["runtime_seconds"])),
            "runtime_scope": "Original stored solve timing once per referenced query, excludes cache hits, ranking generation, runner I/O and duplicate concurrent solves",
        })
    return output


def coverage_report(bases, interventions, design, audit, allow_partial):
    output = []
    for system, spec in design.get("systems", {}).items():
        for seed in spec["seeds"]:
            expected_n = spec["n_per_seed"]
            for protocol in design.get("protocols", ("public", "outage_public", "reconstructed")):
                actual = {r["sample_id"] for r in bases.values() if r["system"] == system and r["seed"] == seed and r["protocol"] == protocol and r["limit"] == 100}
                output.append({"system": system, "seed": seed, "protocol": protocol,
                               "item": "base@100", "observed_n": len(actual), "expected_n": expected_n})
                if len(actual) != expected_n:
                    audit.add("incomplete_base_coverage", f"{system}/{seed}/{protocol}: {len(actual)}/{expected_n}", warning=allow_partial)
                for method in design.get("core_methods", []):
                    method = method_name(method)
                    budgets = ("truth_mask", "truth_size") if method == "truth" else ("fixed5", "truth_size")
                    for budget in budgets:
                        if protocol == "reconstructed" and budget == "truth_size":
                            continue
                        observed = {r["sample_id"] for r in interventions.values() if r["system"] == system and r["seed"] == seed and r["protocol"] == protocol and r["limit"] == 100 and r["method"] == method and r["budget"] == budget and r["draw"] is None}
                        output.append({"system": system, "seed": seed, "protocol": protocol,
                                       "item": f"{method}/{budget}@100", "observed_n": len(observed), "expected_n": expected_n,
                                       "same_as_base_sample_ids": observed == actual})
                        if len(observed) != expected_n or observed != actual:
                            audit.add("incomplete_method_coverage", f"{system}/{seed}/{protocol}/{method}/{budget}: {len(observed)}/{expected_n}", warning=allow_partial)
                if protocol in design.get("padding_protocols", ("public", "outage_public")):
                    expected_draws = int(design.get("padding_repeats", 30))
                    observed_padding = {(r["sample_id"], r["draw"]) for r in interventions.values()
                                        if r["system"] == system and r["seed"] == seed
                                        and r["protocol"] == protocol and r["limit"] == 100
                                        and r["method"] == "truth_padded"}
                    expected_padding = {(sample, draw) for sample in actual for draw in range(expected_draws)}
                    if len(actual) != expected_n or observed_padding != expected_padding:
                        audit.add("incomplete_padding_coverage", f"{system}/{seed}/{protocol}: {len(observed_padding)}/{expected_n * expected_draws}", warning=allow_partial)
            for limit in (10, 50):
                for method in design.get("core_methods", []):
                    method = method_name(method)
                    budget = "truth_mask" if method == "truth" else "fixed5"
                    observed = {r["sample_id"] for r in interventions.values() if r["system"] == system and r["seed"] == seed and r["protocol"] == "public" and r["limit"] == limit and r["method"] == method and r["budget"] == budget and r["draw"] is None}
                    if len(observed) != expected_n:
                        audit.add("incomplete_iteration_coverage", f"{system}/{seed}/public/{method}/{budget}@{limit}: {len(observed)}/{expected_n}", warning=allow_partial)
    return output


def markdown_table(rows, columns):
    if not rows:
        return "No records available.\n"
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|")
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_markdown(path, summary):
    lines = ["# R2 experiment summary", "", f"Release gate: **{summary['release_gate']['status']}**", "",
             "Counts describe archived seed/sample evaluations. Unique graph counts are reported separately. Seed ranges are descriptive; no iid confidence intervals or p-values are calculated. Padding repetitions are averaged within a sample and are not independent evaluation graphs.", "",
             "`base_pass_sample_ids.csv` lists each system/seed/protocol/sample whose undeleted base state passes at the 100-iteration limit. Rows are evaluation identities; sample IDs can recur across seeds. The base-pass outcome tables use the matching IDs from this list as their denominator.", "",
             "## Base states at 100 iterations", ""]
    lines.append(markdown_table([r for r in summary["base_states"] if r["seed"] == "pooled"],
                               ["system", "protocol", "n", "unique_graph_n", "pass_n", "PFR", "island_n", "non_converged_n", "voltage_n", "seed_PFR_min", "seed_PFR_max"]))
    lines += ["## Fixed-five outcomes on each shared base-pass subset", ""]
    lines.append(markdown_table([r for r in summary["fixed5_outcomes"] if r["seed"] == "pooled" and r["subset"] == "base_pass"],
                               ["system", "protocol", "method", "n", "unique_graph_n", "pass_n", "PFR", "shared_base_pass_n", "missing_common_samples_n", "delta_PFR_seed_mean"]))
    lines += ["## Budget comparisons", ""]
    lines.append(markdown_table([r for r in summary["budget_outcomes"] if r["seed"] == "pooled" and r["subset"] == "all" and r["method"] in {"truth", "SEP", "random"}],
                               ["system", "protocol", "method", "budget", "n", "actual_k_mean", "pass_n", "PFR", "island_n"]))
    lines += ["## Fixed-five truth completion", "", "Completion minimum/maximum are ranges over the predeclared repeated completions, not confidence intervals.", ""]
    lines.append(markdown_table([r for r in summary["truth_padding"] if r["seed"] == "pooled"],
                               ["system", "protocol", "subset", "n_evaluations", "unique_graph_n",
                                "sample_macro_mean_PFR", "pooled_completion_pass_n",
                                "pooled_completion_record_n", "pooled_completion_PFR",
                                "mean_completion_level_overall_PFR", "balanced_completion_panel",
                                "completion_PFR_min", "completion_PFR_max", "seed_PFR_min", "seed_PFR_max"]))
    lines += ["## Public-case iteration sensitivity", ""]
    lines.append(markdown_table([r for r in summary["solver_sensitivity"] if r["seed"] == "pooled"],
                               ["system", "method", "budget", "max_iteration", "n", "converged_n", "legacy_pass_n", "pass_n", "legacy_non_converged_n", "island_n", "non_converged_n", "voltage_n"]))
    lines += ["## Release-gate findings", "", "```json", json.dumps(summary["release_gate"], indent=2, ensure_ascii=False), "```", ""]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results", nargs="*", type=Path, help="Explicit runner JSONL files; defaults to root/results/*.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Coverage gaps are warnings while jobs run; data inconsistencies still fail")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "results/r2_summary.json"
    tables = args.tables or root / "tables"
    design_path = root / "inputs/design.json"
    design = json.loads(design_path.read_text()) if design_path.exists() else {}
    audit = Audit()
    if not design:
        audit.add("design_unavailable", design_path)
    paths = args.results if args.results is not None else sorted((root / "results").glob("*.jsonl"))
    bases, interventions, file_meta, hashes = {}, {}, {}, {}
    duplicate_n, ignored_n = 0, 0
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for number, data in enumerate(handle, 1):
                digest.update(data)
                if not data.strip():
                    continue
                try:
                    raw = json.loads(data)
                    if raw.get("record_type") == "meta":
                        file_meta[path.name] = raw
                        continue
                    if raw.get("record_type") not in {"base", "intervention"}:
                        ignored_n += 1
                        continue
                    row = compact(raw)
                    if row["status"] not in STATUSES or row["legacy_status"] not in STATUSES:
                        raise ValueError("Unknown status")
                    if row["pass"] != (row["status"] == "feasible"):
                        audit.add("pass_status_disagreement", f"{path}:{number}")
                    if row["status"] == "error":
                        audit.add("screen_error", f"{path}:{number}: {row['exception_type']}")
                    if row["actual_k"] != len(row["selected"]) or len(set(row["selected"])) != len(row["selected"]):
                        audit.add("actual_k_mismatch", f"{path}:{number}")
                    store = bases if raw["record_type"] == "base" else interventions
                    key = base_id(row) if raw["record_type"] == "base" else intervention_id(row)
                    if key in store:
                        duplicate_n += 1
                        fields = ("status", "legacy_status", "pass", "converged", "connected", "actual_k", "selected", "contingency", "truth_n")
                        if any(store[key][field] != row[field] for field in fields):
                            audit.add("conflicting_duplicate", f"{path}:{number}: {key}")
                        elif row["query_key"] is not None:
                            store[key] = row
                    else:
                        store[key] = row
                except Exception as exc:
                    audit.add("invalid_result_record", f"{path}:{number}: {type(exc).__name__}: {exc}")
        hashes[path.name] = digest.hexdigest()
    if not bases or not interventions:
        audit.add("missing_runner_results", f"bases={len(bases)}, interventions={len(interventions)}")
    for row in interventions.values():
        base = bases.get(base_id(row))
        if base is None:
            audit.add("missing_base_record", intervention_id(row))
        elif row["reported_base_pass"] is not None and row["reported_base_pass"] != base["pass"]:
            audit.add("base_pass_disagreement", intervention_id(row))
        if row["protocol"] == "public" and row["limit"] != 10 and row["draw"] is None and row["budget"] in {"fixed5", "truth_mask"}:
            old_key = (row["system"], row["seed"], row["sample_id"], "public", 10,
                       row["method"], row["budget"], None)
            old = interventions.get(old_key)
            if old is not None and old["selected"] != row["selected"]:
                audit.add("changed_deletion_set_across_iterations", intervention_id(row))
        if row["budget"] == "truth_size" and row["actual_k"] != min(5, row["truth_n"]):
            audit.add("truth_size_budget_mismatch", intervention_id(row))
    coverage = coverage_report(bases, interventions, design, audit, args.allow_partial)
    sample_truth = {}
    for row in bases.values():
        key = row["system"], row["seed"], row["sample_id"]
        if key in sample_truth and sample_truth[key] != row["truth_n"]:
            audit.add("truth_size_changed_between_protocols", key)
        sample_truth[key] = row["truth_n"]
    truth_distribution = []
    for system in sorted({key[0] for key in sample_truth}):
        values = [(key, n) for key, n in sample_truth.items() if key[0] == system]
        sizes = Counter(n for _, n in values)
        truth_distribution.append({"system": system, "n_evaluations": len(values),
                                   "unique_graph_n": len({key[2] for key, _ in values}),
                                   "truth_size_distribution": dict(sorted(sizes.items())),
                                   "truth_size_mean": mean([n for _, n in values]),
                                   "truth_below_five_n": sum(n < 5 for _, n in values)})
    solver, transitions = summarize_solver(interventions, audit, args.allow_partial)
    padding = summarize_padding(interventions, bases, audit, int(design.get("padding_repeats", 30)), args.allow_partial)
    queries = summarize_queries([*bases.values(), *interventions.values()], audit)
    summary = {
        "metadata": {
            "schema_version": 1, "summary_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_files_sha256": hashes, "input_metadata": file_meta,
            "duplicate_records_ignored": duplicate_n, "non_runner_records_ignored": ignored_n,
            "unique_base_records": len(bases), "unique_intervention_records": len(interventions),
            "allow_partial": args.allow_partial,
            "inference_scope": "Descriptive observed graph/seed evaluations only. Seed ranges and seed-paired differences are not population confidence intervals.",
            "padding_scope": "Report sample_macro_mean_PFR (each evaluation equally weighted after averaging its repeated completions), pooled_completion_PFR (all completion outcomes pooled), and mean_completion_level_overall_PFR (mean of per-draw rates). A complete balanced evaluation-by-completion panel guarantees their equality. The evaluation count excludes repetitions. Completion ranges describe random completion draws.",
            "classification": "status is topology-first; legacy_status preserves the previous solver-first taxonomy. Report convergence separately from either screen pass rate.",
        },
        "coverage": coverage, "truth_size_distribution": truth_distribution,
        "base_states": summarize_base(bases),
        "base_pass_sample_ids": base_pass_sample_ids(bases),
        "fixed5_outcomes": summarize_outcomes(interventions, bases, {"fixed5"}),
        "budget_outcomes": summarize_outcomes(interventions, bases, {"fixed5", "truth_size", "truth_mask"}),
        "budget_contrasts": budget_contrasts(interventions, bases),
        "truth_padding": padding, "solver_sensitivity": solver,
        "nc_transitions": transitions, "query_diagnostics": queries,
        "release_gate": audit.report(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for key in ("coverage", "truth_size_distribution", "base_states", "fixed5_outcomes",
                "budget_outcomes", "budget_contrasts", "truth_padding", "solver_sensitivity",
                "nc_transitions", "query_diagnostics"):
        write_csv(tables / f"{key}.csv", summary[key])
    write_csv(tables / "base_pass_sample_ids.csv", summary["base_pass_sample_ids"])
    write_markdown(tables / "r2_summary.md", summary)
    print(json.dumps({"output": str(output), "tables": str(tables), "release_gate": summary["release_gate"]}, ensure_ascii=False))
    return 0 if summary["release_gate"]["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
