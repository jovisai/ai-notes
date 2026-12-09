---
title: "Evaluate AI Agents with DeepEval: Tool Calls, Answers and CI"
date: 2025-12-29
lastmod: 2026-12-09
url: "/2025/12/a-practical-guide-to-evaluating-your-ai-agents-with-deepeval/"
description: "Build a runnable DeepEval test suite with tool-argument checks, answer-quality scoring and a CI gate. Separate deterministic tests from paid model judges."
tags: ["AI", "Evaluation", "DeepEval", "Testing", "Python", "Tutorial"]
draft: false
---

An order-support agent can sound correct while looking up the wrong order. If you evaluate only its final sentence, you may miss the action that caused the mistake.

DeepEval lets you evaluate answers and tool calls alongside ordinary Python assertions. I would keep exact business conditions as deterministic checks, then use model judges for qualities that need interpretation.

This tutorial builds a small test suite around an order-status agent. The local tests need no API key. Optional DeepEval judge tests use a model you select explicitly.

In this guide: [Runnable test suite](#install-the-example), [Native trace evaluation](#run-the-native-trace-example), [Negative controls](#prove-that-the-tests-can-catch-a-broken-agent), [CI setup](#use-the-suite-in-ci).

## Decide What Each Check Owns
{{< anchors ids="why-evaluation-matters core-concepts metrics comparison-with-other-tools" >}}

| Requirement | Check |
|---|---|
| The lookup used order B2 | Exact assertion on the recorded tool arguments |
| The reported status matches the tool result | Assertion against trusted test state |
| The answer explains the result without inventing a date | A narrow answer-quality rubric |
| A multi-step task actually finished | Final-state assertion and, where useful, trace-based evaluation |

Model evaluation complements normal testing. It does not replace the checks you can already express precisely.

For the broader choice of metrics and datasets, start with the [agent evaluation guide](/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/). This article focuses on wiring those checks into DeepEval.

## Install the Example
{{< anchors ids="setting-up-deepeval test-cases creating-test-suites try-it-yourself" >}}

Use Python 3.11 or later. The local tests were checked with DeepEval 4.3.7 and pytest 9.2.0:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install deepeval==4.3.7 pytest==9.2.0
```

Save the following as `test_deepeval_agent.py`, or [download the file](/downloads/agent-guides/test_deepeval_agent.py).

The agent is a deterministic fixture so you can see the contract clearly. Its broken path looks up A1 when asked about B2. When integrating your own agent, replace `run_support` with an adapter that returns the actual answer and captured calls from that run.
```python
"""Two local checks and two optional paid DeepEval checks."""
import os
import pytest
pytest.importorskip("deepeval", reason="Install requirements-judges.txt for judge tests")
from deepeval import assert_test
from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.test_case import (
    LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams,
)


def run_support(order_id, *, broken=False):
    # Replace this fixture with your agent's answer AND recorded tool calls.
    orders = {"A1": "delivered", "B2": "in_transit"}
    lookup_id = "A1" if broken else order_id
    status = orders[lookup_id]
    return {
        "answer": f"Order {order_id} status: {status}.",
        "status": status,
        "calls": [ToolCall(name="lookup_order",
                           input_parameters={"order_id": lookup_id})],
    }


def check_contract(result):
    assert result["status"] == "in_transit"
    assert [(c.name, c.input_parameters) for c in result["calls"]] == [
        ("lookup_order", {"order_id": "B2"})
    ]


def make_case():
    result = run_support("B2")
    return LLMTestCase(
        input="Where is order B2?",
        actual_output=result["answer"],
        expected_output="Order B2 is in transit. No delivery date is known.",
        tools_called=result["calls"],
        expected_tools=[ToolCall(name="lookup_order",
                                 input_parameters={"order_id": "B2"})],
    )


def test_order_contract():
    check_contract(run_support("B2"))


def test_wrong_order_is_detected():
    with pytest.raises(AssertionError):
        check_contract(run_support("B2", broken=True))


requires_judge = pytest.mark.skipif(
    not os.getenv("EVAL_JUDGE_MODEL"),
    reason="Set EVAL_JUDGE_MODEL to run paid judge checks",
)


@requires_judge
def test_deepeval_tool_arguments():
    metric = ToolCorrectnessMetric(
        model=os.environ["EVAL_JUDGE_MODEL"],
        threshold=1.0,
        should_exact_match=True,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        async_mode=False,
    )
    assert_test(make_case(), [metric])


@requires_judge
def test_answer_quality():
    metric = GEval(
        name="Order status explanation",
        criteria=("The answer must report the order status in expected_output "
                  "without inventing a delivery date or claiming a new action."),
        evaluation_params=[SingleTurnParams.INPUT,
                           SingleTurnParams.ACTUAL_OUTPUT,
                           SingleTurnParams.EXPECTED_OUTPUT],
        model=os.environ["EVAL_JUDGE_MODEL"],
        threshold=0.8,
        async_mode=False,
    )
    assert_test(make_case(), [metric])
```

## Run the Local Checks First
{{< anchors ids="integration-with-pytest viewing-results" >}}

```bash
python -m pytest test_deepeval_agent.py -q
```

Without `EVAL_JUDGE_MODEL`, the result is:

```text
2 passed, 2 skipped
```

One test checks the correct order path. The second confirms that the contract catches the intentionally broken path. That negative control matters: a suite that accepts both versions is not checking the requirement we care about.

The two skipped tests require paid judge calls. They are not counted as passed evaluations. Running this fixture establishes that the test wiring works; it says nothing about the quality of a deployed LLM agent.

## Evaluate Tool Names and Arguments

An `LLMTestCase` holds the request, answer, and recorded `ToolCall` objects. `expected_tools` describes the intended behavior. Do not fill `tools_called` from the expected list: that would compare the reference with itself.

[ToolCorrectnessMetric](https://deepeval.com/docs/metrics-tool-correctness) can check tool selection, with configuration for arguments and exact matching. The example includes `INPUT_PARAMETERS` because calling `lookup_order` with the wrong ID must fail even though the tool name is right.

Keep the direct assertion too. For this small contract, it provides a fast, unambiguous failure. Framework metrics become more useful when cases have richer tool traces or several acceptable paths.

If order matters, test it explicitly. A refund followed by a permission check is different from a permission check followed by a refund, even if both traces contain the same tool names.

## Add an Answer Judge
{{< anchors ids="custom-metrics 3-set-realistic-thresholds" >}}

The example uses [G-Eval](https://deepeval.com/docs/metrics-llm-evals) for one narrow question: did the answer report the reference status without inventing a delivery date or claiming another action?

The judge receives the request, actual answer, and expected answer. That is enough for this answer-level rubric. It does not prove that an order was retrieved or a business action happened; those facts come from the other checks.

To enable the two optional tests, configure an available judge model and its credentials:

```bash
export EVAL_JUDGE_MODEL=your_available_openai_judge_model_id
# Set OPENAI_API_KEY in your environment.
deepeval test run test_deepeval_agent.py
```

Review the score and reason for failures. A threshold of 0.8 in this example is a configuration choice, not an 80% probability that the answer is correct. Calibrate thresholds against human-reviewed examples before using them to block releases.

## Evaluate a Multi-Step Trace
{{< anchors ids="evaluating-agentic-workflows 4-monitor-in-production" >}}

A final answer loses information about intermediate work. For a real agent, record tool calls, arguments, observations, errors, and the final artifact or state change.

DeepEval's [Task Completion metric](https://deepeval.com/docs/metrics-task-completion) uses tracing to assess the task outcome. Its trace-based setup differs from passing a final answer to G-Eval. Instrument the agent and its relevant steps with `observe`, then evaluate representative tasks through an `EvaluationDataset` as shown in the current metric documentation.

Do not pass a paragraph saying “refund completed” and call that an execution trace. For state-changing tasks, assert the authoritative resulting state as well. A convincing summary can conceal a failed tool call.

### Run the Native Trace Example

The [complete lab](/downloads/agent-reliability-lab.zip) includes [trace_eval.py](/downloads/agent-guides/trace_eval.py). It decorates the agent and lookup function with `observe`, builds two `Golden` tasks, and evaluates the resulting traces with `TaskCompletionMetric` through `evals_iterator`.

After installing `requirements-judges.txt` and setting the judge credentials:

```bash
python trace_eval.py --live
```

The agent itself uses fixed order data. The judge calls are live and paid. This isolates tracing integration from generation variability, so a failure is easier to interpret. Replace the fixture agent only after you can inspect a trace containing the lookup and its result.

For a refund workflow, add a final-state assertion as well. The [local ledger example](/downloads/agent-guides/refund_ledger.py) gives you an authoritative record to check. An answer judge, a task-completion judge, and a ledger assertion provide different evidence; agreement between the first two cannot compensate for an incorrect write.

## Keep RAG Checks Separate
{{< anchors ids="evaluating-a-rag-agent 1-answer-relevancy 2-faithfulness 3-contextual-relevancy" >}}

If the agent retrieves policy documents, add grounding and retrieval checks to cases that actually contain those documents:

- [Faithfulness](https://deepeval.com/docs/metrics-faithfulness) checks support for the answer in the retrieved material.
- [Answer relevancy](https://deepeval.com/docs/metrics-answer-relevancy) checks whether the response addresses the request.

A relevant answer can still be unsupported, and a well-grounded answer can still answer the wrong question. Keep the scores separate so you know which part of the pipeline needs work.

## Prove That the Tests Can Catch a Broken Agent

Keep a negative control for each important condition. The included wrong-order test deliberately swaps B2 for A1 and expects the contract to reject it. Add another mutation when you introduce a new requirement.

| Deliberate mutation | Check that should fail |
|---|---|
| Correct tool, wrong order ID | Exact argument check |
| Correct lookup, invented delivery date | Answer-quality rubric |
| Successful final answer, missing lookup | Execution contract |
| Same refund sent twice | One durable receipt and one ledger entry |
| Two partial refunds exceed the balance together | Transactional balance check |

The offline lab tests the execution cases without a judge. The model-based date check still needs a calibrated judge and reviewed examples. Keep failures from each layer visible rather than averaging them into one “quality” score.

## Use the Suite in CI
{{< anchors ids="best-practices 1-test-representative-samples 2-version-your-test-cases whats-next" >}}

Run deterministic tests on every change. Once the judge is calibrated, run a selected judge suite using CI-managed credentials. A minimal job step is:

```bash
python -m pip install deepeval==4.3.7 pytest==9.2.0
python -m pytest test_deepeval_agent.py -q
```

That command runs the judge tests only if `EVAL_JUDGE_MODEL` is set. If your CI job requires those checks, fail early when configuration is missing rather than accepting a skipped suite:

```bash
: "${EVAL_JUDGE_MODEL:?Set a judge model for this CI job}"
: "${OPENAI_API_KEY:?Set judge credentials for this CI job}"
deepeval test run test_deepeval_agent.py
```

Version the task set, expected outcomes, agent configuration, and judge rubric. Set a budget for judge calls and investigate flaky results rather than rerunning until a build turns green.

Keep previously observed failures in the suite, including wrong IDs, missing context, and unsupported completion claims. For checks that need to stop a bad proposal during execution, use the [runtime verification loop](/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/). Offline evaluation tells you how a version behaves across tasks; runtime validation decides whether this particular proposal may proceed.
