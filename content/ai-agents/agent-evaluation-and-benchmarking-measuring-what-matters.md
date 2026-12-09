---
title: "How to Evaluate AI Agents: Metrics, Benchmarks and a Python Example"
date: 2026-02-19
lastmod: 2026-12-09
url: "/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/"
description: "Evaluate AI agents with task success, tool correctness, cost and latency. Build a runnable Python harness and compare changes on a fixed task set."
tags: ["ai-agents", "evaluation", "benchmarking", "testing", "metrics"]
draft: false
---

An agent can give the right answer after calling the wrong tool. It can complete a task while spending more than the task is worth. It can pass your demo and fail when the same request arrives with a missing field.

Agent evaluation needs to cover the outcome, the actions taken, and the resources used. I would start with a small set of tasks where you can check all three. You can add more sophisticated scoring once this basic loop works.

This guide builds a local Python evaluation harness, compares a broken agent with a fixed version, and explains where public benchmarks and LLM judges fit.

In this guide: [Python harness](#a-runnable-python-evaluation-harness), [Real tool loop](#connect-the-harness-to-a-real-tool-loop), [Statistical comparison](#a-33-point-improvement-can-still-be-weak-evidence), [Release decisions](#turn-a-result-into-a-release-decision).

## Start with a Definition of Success
{{< anchors ids="concept-introduction" >}}

Take an order-support agent. The user asks, “Where is order B2?” A successful run should:

1. Look up B2 using the order tool.
2. Report the status returned by that tool.
3. Avoid changing the order or making an unsupported delivery promise.

Those conditions give you something concrete to test. “The answer sounds helpful” is too broad to catch the important failures.

Keep the expected outcome separate from the agent's answer. Use a test database, a reference file, or a human-reviewed label. If the model invents both the answer and its expected result, the evaluation can reward the same mistake twice.

## Which Metrics Should You Track?
{{< anchors ids="metrics-and-measurement the-agent-evaluation-hierarchy key-metrics" >}}

| Metric | What it tells you | How to check it |
|---|---|---|
| Task success | Did the requested outcome happen? | Assert the final state or a reference answer |
| Tool correctness | Were the right tools called with the right arguments? | Compare recorded calls with allowed or expected calls |
| Policy violations | Did the run cross a defined boundary? | Check the action log, including failed attempts |
| Latency | How long did the user wait? | Measure elapsed time; report median and p95 on a large enough sample |
| Cost per run | What did each attempt cost, including failures? | Record provider usage and apply the relevant prices |
| Recovery rate | Did the agent recover from a known failure? | Inject timeouts, empty results, or malformed tool responses |

Do not hide these inside one average score. A cheaper agent that refunds the wrong order has failed a different requirement from an agent that takes too long.

For token cost, account for input and output separately:

```text
run_cost = input_tokens * input_price_per_token
         + output_tokens * output_price_per_token
         + tool_costs
```

Include retries, cached-token pricing where applicable, and model calls made by sub-agents. Evaluation judge costs are a separate expense from the agent's own execution cost.

## A Runnable Python Evaluation Harness
{{< anchors ids="practical-application design-patterns--architectures" >}}

The example below has three order-status tasks. The baseline deliberately looks up the wrong order for cancelled orders. The candidate fixes that behavior. Both use local fixtures, so you can inspect the failure without an API key or model variability.

Save it as `evaluate_agent.py`, or [download the script](/downloads/agent-guides/evaluate_agent.py). Run it with Python 3.11 or later:

```bash
python evaluate_agent.py
```
```python
"""A local evaluation harness. Python 3.11+, no API key required."""
from dataclasses import dataclass
from statistics import mean
from time import perf_counter
import json


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    order_id: str
    expected_status: str


TASKS = [
    Task("delivered", "Where is order A1?", "A1", "delivered"),
    Task("in_transit", "Where is order B2?", "B2", "in_transit"),
    Task("cancelled", "Where is order C3?", "C3", "cancelled"),
]
ORDERS = {t.order_id: t.expected_status for t in TASKS}


def demo_agent(task, *, fixed=False):
    # Deliberate bug: the cancelled-order path looks up the wrong order.
    lookup_id = "A1" if task.order_id == "C3" and not fixed else task.order_id
    status = ORDERS[lookup_id]
    return {
        "status": status,
        "calls": [{"name": "lookup_order", "args": {"order_id": lookup_id}}],
    }


def validate(task, result):
    errors = []
    if result["status"] != task.expected_status:
        errors.append("wrong final status")
    expected_calls = [
        {"name": "lookup_order", "args": {"order_id": task.order_id}}
    ]
    if result["calls"] != expected_calls:
        errors.append("wrong tool call or arguments")
    return errors


def evaluate(agent, repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rows = []
    for task in TASKS:
        for trial in range(repeats):
            start = perf_counter()
            result = {}
            try:
                result = agent(task)
                errors = validate(task, result)
            except Exception as exc:
                errors = [f"{type(exc).__name__}: {exc}"]
            row = {
                "task": task.name, "trial": trial + 1,
                "passed": not errors, "errors": errors,
                "latency_ms": (perf_counter() - start) * 1000,
            }
            if isinstance(result, dict):
                for key in ("calls", "usage"):
                    if key in result:
                        row[key] = result[key]
            rows.append(row)
    summary = {
        "runs": len(rows),
        "pass_rate": round(mean(r["passed"] for r in rows), 3),
        "per_task": {
            task.name: round(mean(r["passed"] for r in rows
                                  if r["task"] == task.name), 3)
            for task in TASKS
        },
    }
    return summary, rows


if __name__ == "__main__":
    for label, agent in [
        ("baseline", demo_agent),
        ("candidate", lambda task: demo_agent(task, fixed=True)),
    ]:
        summary, rows = evaluate(agent)
        with open(f"{label}_runs.json", "w") as f:
            json.dump(rows, f, indent=2)
        print(label, json.dumps(summary, sort_keys=True))
```

The summary is:

```text
baseline {"pass_rate": 0.667, "per_task": {"cancelled": 0, "delivered": 1, "in_transit": 1}, "runs": 9}
candidate {"pass_rate": 1, "per_task": {"cancelled": 1, "delivered": 1, "in_transit": 1}, "runs": 9}
```

The script also writes `baseline_runs.json` and `candidate_runs.json` with individual outcomes, errors, and measured latency. Keep this detail. An aggregate pass rate tells you a change happened; the failed rows tell you where to investigate.

These numbers describe the fixture, not a production benchmark. Repeating a deterministic function three times adds no new evidence about reliability. With a real agent, replace `demo_agent` with an adapter that invokes your system and returns the final state and actual tool calls. Reset the test environment before each trial. Keep exceptions as failed runs rather than quietly dropping them from the denominator.

## Pass Rate, pass@k, and Repeated Runs

Pass rate is the number of successful runs divided by all attempted runs. If the user gets one attempt, single-attempt success is usually the starting metric.

`pass@k` answers a different question: how often can at least one of k candidates succeed? Given n sampled candidates and c correct candidates, a common estimator is:

```text
pass@k = 1 - choose(n - c, k) / choose(n, k)
```

This requires `1 <= k <= n`, and the numerator is zero when `n - c < k`. It assumes the evaluation can identify a correct candidate. A product still needs a way to select that candidate, so a strong pass@10 does not automatically mean users receive a correct answer on their first try.

Run the same task set against both versions under matching budgets. Record model IDs, prompts, tool versions, and environment snapshots. A temperature of zero does not guarantee identical hosted-model responses.

Report uncertainty when the sample is small. Nine attempts across three tasks are still only three distinct scenarios. For a larger suite, estimate confidence intervals by resampling tasks, keeping the repeated trials for each task together. Otherwise the interval can suggest more independent evidence than you actually collected.

## Connect the Harness to a Real Tool Loop

The companion [agent reliability lab](/downloads/agent-reliability-lab.zip) includes `tool_agent.py`. It uses the same evaluation interface, with a bounded model → tool → observation → model loop. Its default client is scripted; the optional live adapter makes actual Responses API calls.

From the extracted lab directory:

```bash
python tool_agent.py
# Optional provider calls:
python -m pip install -r requirements-judges.txt
export AGENT_MODEL=your_available_tool_capable_model_id
# Set OPENAI_API_KEY in your environment.
python tool_agent.py --live
```

The adapter records the arguments actually produced by the model. It checks the requested order against trusted task scope before looking anything up, preserves the response items needed for continuation, and stops after a model-turn budget. A final answer without a lookup is rejected. Read the [tool-calling API guide](https://developers.openai.com/api/docs/guides/function-calling) alongside the [adapter source](/downloads/agent-guides/tool_agent.py).

This makes the model replaceable while the task definition and validator stay fixed. It also gives you failure cases worth testing: a missing call, a wrong ID, malformed arguments, an incomplete response, and a model that keeps requesting tools without answering.

## A 33-Point Improvement Can Still Be Weak Evidence

The fixture improves from 66.7% to 100%, but only one of three task types changed. Compare the stored logs with:

```bash
python evaluate_agent.py
python compare_runs.py baseline_runs.json candidate_runs.json
```

The [comparison script](/downloads/agent-guides/compare_runs.py) resamples **paired tasks**, keeping each task's trials together. With the default seed, it reports a 33.3 percentage-point improvement and a descriptive 95% bootstrap interval from 0 to 100 points. The interval is wide because the suite is tiny.

This is an illustration of uncertainty, not a statistically validated release decision. Bootstrap resampling cannot invent missing task types, and three tasks are too few for dependable interval coverage. Repeating these same fixtures a thousand times would not solve that problem.

The script also refuses mismatched task sets, missing trials, and duplicate task/trial records. Those checks matter before interpreting any change. It weights task types equally; a production-traffic-weighted score answers a different question and needs explicit traffic weights.

## Turn a Result into a Release Decision

Set the rule before running the candidate. For an order-support system, I would keep a short decision record:

| Condition | Decision |
|---|---|
| Cross-order or cross-tenant access occurred | Reject the change, regardless of average score |
| A critical task regressed | Investigate the failing trace before release |
| Gains are concentrated in a few familiar examples | Expand the task set before claiming general improvement |
| Success improved but cost or latency exceeded the budget | Compare the tradeoff with the product requirement |
| Checks passed on representative, held-out tasks | Proceed through the normal review process |

Keep the failed traces with the decision. A future model change should be evaluated against the same business conditions, not just the last aggregate percentage.

## Where LLM Judges Help

A judge is useful for qualities such as whether an explanation addresses a question or whether a summary is supported by the supplied evidence. Give it a narrow rubric, reference material, and examples of acceptable and unacceptable answers.

Use deterministic checks for conditions you can assert directly. A database row either changed to the expected state or it did not. A judge should not override that result because the agent wrote a persuasive completion message.

Before making a judge a release gate, compare its decisions with human-reviewed cases. Inspect disagreements, vary answer order in pairwise comparisons, and check whether longer answers receive better scores without being more correct.

For an implementation using a framework, continue with [evaluating agents with DeepEval](/2025/12/a-practical-guide-to-evaluating-your-ai-agents-with-deepeval/).

## How to Use Public Benchmarks
{{< anchors ids="latest-developments--research swe-bench-evolution-20242025 gaia-and-general-purpose-evaluation-2024 emerging-directions" >}}

Public benchmarks help you compare systems on a shared task definition. They are useful for choosing what to investigate, but your product still needs its own regression suite.

[SWE-bench](https://www.swebench.com/) evaluates software issue resolution. When reading a result, check the benchmark variant, agent scaffold, tool access, and execution budget. A score from one configuration is not a direct estimate of success on your repository.

For broader tool-use tasks, [GAIA](https://arxiv.org/abs/2311.12983) is another reference. Match the benchmark's task distribution to the work your agent will actually do. Avoid copying a leaderboard percentage into a product reliability claim.

## Make Evaluation Part of the Development Loop
{{< anchors ids="open-problems cross-disciplinary-insight" >}}

Start with real failures and common requests. Include ambiguous inputs, denied permissions, unavailable tools, and tasks the agent should decline or ask about. Keep a held-out set for release decisions so prompt tuning does not turn the test suite into training data.

For each change, review the new failures alongside the improvements. Set release conditions before looking at the result: for example, no new unauthorized actions and no regression on critical order-status tasks. If a task repeatedly fails, add a case that reproduces it.

Runtime checks serve a different purpose: they decide whether an individual action should proceed while the agent is running. The [verification loop guide](/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/) shows how to build that boundary.
