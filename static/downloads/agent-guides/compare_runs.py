"""Paired task-cluster bootstrap for matching evaluation runs."""
import argparse
from collections import defaultdict
import json
import random
from statistics import mean


def group(rows):
    tasks = defaultdict(dict)
    for row in rows:
        task, trial = row["task"], row["trial"]
        if trial in tasks[task]:
            raise ValueError(f"Duplicate task/trial: {task}/{trial}")
        if type(row["passed"]) is not bool:
            raise ValueError("passed must be a boolean")
        tasks[task][trial] = row["passed"]
    if not tasks:
        raise ValueError("No runs to compare")
    return dict(tasks)


def compare(baseline, candidate, samples=10000, seed=7):
    if type(samples) is not int or samples < 100:
        raise ValueError("Use at least 100 bootstrap samples")
    before, after = group(baseline), group(candidate)
    if before.keys() != after.keys():
        raise ValueError("Task sets differ")
    changes = []
    for task in sorted(before):
        if before[task].keys() != after[task].keys():
            raise ValueError(f"Trial sets differ for {task}")
        changes.append(mean(after[task].values()) - mean(before[task].values()))
    rng = random.Random(seed)
    boot = sorted(mean(rng.choices(changes, k=len(changes))) for _ in range(samples))
    return {
        "distinct_tasks": len(changes),
        "task_weighted_delta_pp": round(100 * mean(changes), 1),
        "bootstrap_95_interval_pp": [round(100 * boot[int((samples - 1) * p)], 1)
                                     for p in (0.025, 0.975)],
        "task_regressions": sum(delta < 0 for delta in changes),
        "interpretation": "Descriptive only; assess task coverage and critical failures separately",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    with open(args.baseline) as f:
        baseline = json.load(f)
    with open(args.candidate) as f:
        candidate = json.load(f)
    print(json.dumps(compare(baseline, candidate), indent=2))
