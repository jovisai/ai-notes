---
title: "AI Agent Verification Loops: Validate, Retry and Recover"
date: 2025-11-14
lastmod: 2026-12-09
url: "/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/"
description: "Build a bounded generate-validate-retry loop in Python. Check schemas and business rules, return useful feedback, and stop before invalid actions execute."
tags: ["ai-agents", "verification", "validation", "reliability", "quality-assurance", "self-correction"]
draft: false
---

An agent proposing a refund needs more than valid JSON. The order must exist, the amount must fit the amount paid, and the refund must be allowed. Asking the model to “double-check” does not enforce any of those rules.

A verification loop puts explicit checks between generation and execution. When a check fails, the agent receives useful feedback and gets a limited chance to correct its proposal. When the failure cannot be corrected, the workflow stops or asks for help.

This guide builds that loop in Python using a refund proposal. It runs without a model API so you can see exactly which checks reject the first attempt and accept the second.

In this guide: [Proposal validator](#a-runnable-refund-proposal-validator), [Transactional execution](#close-the-gap-between-a-valid-proposal-and-a-correct-write), [Generated code](#validating-generated-code).

## What Should the Loop Check?
{{< anchors ids="concept-introduction hierarchical-vv from-software-engineering-design-by-contract" >}}

I find it useful to separate structural verification from task validation, while keeping both in the execution path.

| Layer | Example question | Check |
|---|---|---|
| Structure | Is this a JSON object with the required fields? | Parser and schema validation |
| Types and bounds | Is the amount a positive integer in cents? | Deterministic constraints |
| Task consistency | Does the order ID match the requested order? | Compare with trusted task state |
| Business policy | Is this order eligible for a refund? | Policy service or application rule |
| Execution result | Did the intended refund actually happen once? | Read back authoritative state |

Run cheap checks first. A malformed object does not need an expensive semantic judge. A model's explanation should not override a failed amount or eligibility check.

## Generate, Validate, Retry
{{< anchors ids="algorithms--math basic-vv-loop-algorithm design-patterns--architectures generate-verify-correct-gvc integration-with-agent-architecture integration-with-langgraph from-control-theory-closed-loop-control" >}}

```mermaid
flowchart LR
    A[Task and trusted state] --> B[Generate proposal]
    B --> C{Checks pass?}
    C -->|Yes| D[Authorized execution]
    C -->|No| E{Correctable and within budget?}
    E -->|Yes| F[Return specific feedback]
    F --> B
    E -->|No| G[Stop or escalate]
    D --> H[Check resulting state]
```

Keep the original task and trusted state stable across attempts. Feedback can explain a failed constraint; it should not let the model rewrite that constraint until its answer passes.

## A Runnable Refund Proposal Validator
{{< anchors ids="practical-application" >}}

Save this as `validate_agent.py`, or [download it](/downloads/agent-guides/validate_agent.py). It needs Python 3.11 or later and no extra packages.

The order was paid for with 4,900 cents. The first proposal asks for 9,000 cents and fails. The second asks for 4,900 cents and passes. No money moves in this example.

```bash
python validate_agent.py
```
```python
"""Validate a proposed refund before executing anything. No dependencies."""
import json


class ValidationFailure(Exception):
    pass


def validate(raw, order):
    try:
        action = json.loads(raw)
    except json.JSONDecodeError:
        return None, ["Return valid JSON without markdown fences"]
    if not isinstance(action, dict):
        return None, ["Return a JSON object"]
    if set(action) != {"order_id", "amount_cents"}:
        return None, ["Provide only order_id and amount_cents"]
    errors = []
    if action["order_id"] != order["id"]:
        errors.append("order_id must match the requested order")
    amount = action["amount_cents"]
    if type(amount) is not int or not 0 < amount <= order["paid_cents"]:
        errors.append("amount_cents must be an integer from 1 to the paid amount")
    if not order["eligible"]:
        errors.append("order is not eligible for a refund")
    return action, errors


def propose_refund(generate, order, max_attempts=3):
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    feedback, trace = [], []
    for attempt in range(1, max_attempts + 1):
        raw = generate(order, feedback)
        action, errors = validate(raw, order)
        trace.append({"attempt": attempt, "output": raw, "errors": errors})
        if not errors:
            return action, trace
        # This condition cannot be fixed by asking the model again.
        if not order["eligible"]:
            raise ValidationFailure("Policy rejected this refund")
        feedback = errors
    raise ValidationFailure(f"No valid proposal after {max_attempts} attempts")


if __name__ == "__main__":
    responses = iter([
        '{"order_id": "A1", "amount_cents": 9000}',
        '{"order_id": "A1", "amount_cents": 4900}',
    ])
    order = {"id": "A1", "paid_cents": 4900, "eligible": True}
    action, trace = propose_refund(lambda order, feedback: next(responses), order)
    for row in trace:
        print(f"attempt={row['attempt']} errors={row['errors']}")
    print("validated_proposal=" + json.dumps(action, sort_keys=True))
```

The output is:

```text
attempt=1 errors=['amount_cents must be an integer from 1 to the paid amount']
attempt=2 errors=[]
validated_proposal={"amount_cents": 4900, "order_id": "A1"}
```

The integer check deliberately rejects booleans as amounts. In Python, `bool` is a subclass of `int`, so a broad integer check can accidentally accept `true` as one cent. This is the kind of small implementation detail that a prompt cannot reliably enforce.

To connect a real model, replace the fixture callback with `generate(order, feedback)`. Return the model's raw response string and let the same validator decide whether it passes. Use request timeouts in that adapter, and keep the number of attempts bounded.

## What to Retry and What to Stop

Malformed output or an amount outside the allowed range may be correctable. An ineligible order will not become eligible because the model tries again. The example stops immediately on that policy failure.

Other conditions need their own handling:

- **Missing information:** ask the user or retrieve the required state.
- **Denied permission:** stop or use the application's approval path.
- **Temporary tool failure:** retry within a time and attempt budget.
- **Ambiguous execution outcome:** check authoritative state before retrying a write.

Do not put every failure into one generic retry branch. A model retry, a network retry, and a retry of a business action have different consequences.

If you execute an accepted refund, use a stable idempotency key for the intended business operation. Recheck current eligibility and remaining refundable amount in the execution service, ideally within the same transaction or concurrency control boundary. Another process may have changed the order after the proposal was validated.

## Close the Gap Between a Valid Proposal and a Correct Write

Two proposals can each pass the 4,900-cent limit and still over-refund the order if they execute together. Validation against a snapshot does not protect the final write.

The companion [refund ledger](/downloads/agent-guides/refund_ledger.py) uses SQLite to demonstrate that boundary. It checks eligibility and the remaining refundable balance inside the same transaction that records the refund. It also stores a receipt against an idempotency key scoped to the tenant.

```mermaid
sequenceDiagram
    accTitle: Record a refund once and replay its receipt on retry
    accDescr: The refund service commits a refund in the database. Its response is lost. The agent retries with the same operation key and receives the stored receipt without another refund.
    autonumber
    participant A as Agent
    participant L as Refund service
    participant D as Database

    rect rgb(246, 249, 247)
        Note over A,D: Record the refund once
        A->>+L: Refund A1<br/>3,000 cents, key K
        L->>+D: Check balance and store refund<br/>Commit receipt K atomically
        D-->>-L: Committed receipt K
        L--x-A: Response lost
    end

    rect rgb(250, 248, 243)
        Note over A,D: Replay the receipt on retry
        A->>+L: Retry with the same payload<br/>and the same key K
        L->>+D: Read existing receipt K
        D-->>-L: Original receipt K
        L-->>-A: Return receipt<br/>No second refund
    end
```

From the extracted [lab](/downloads/agent-reliability-lab.zip), run:

```bash
python refund_ledger.py
python -m pytest test_lab.py -q
```

The ledger demonstration prints:

```text
first_request: 3000 cents
retry_same_receipt: True
second_refund: amount exceeds remaining refundable balance
total_refunded: 3000 cents
```

The tests also send two distinct 3,000-cent requests concurrently. One succeeds and one is rejected. Reusing a key with a different amount is rejected too. A key identifies an intended operation; it is not permission to change that operation's meaning.

This is a local ledger, not an external payment integration. A database transaction cannot make a remote provider call atomic. For a real payment system, you need a provider idempotency contract and a recovery design, such as an outbox and reconciliation of uncertain outcomes. The [Python SQLite documentation](https://docs.python.org/3/library/sqlite3.html) explains the transaction API used by this example.

## Validating Generated Code
{{< anchors ids="code-validation-example" >}}

The same pattern applies to coding agents, but the checks change. Parse the code, run format and type checks where useful, and execute task-specific tests in a suitable isolated environment.

Running `python -c generated_code` in a child process is not a security sandbox. A timeout bounds runtime; it does not remove file or network access. Choose an execution environment with the permissions, resource limits, and reset behavior your application requires.

A test suite can check behavior more directly than asking a judge whether the code looks correct. A judge can still help identify missing cases or explain failures, but its approval does not substitute for execution evidence.

## Why a Second Agent Is Not Enough
{{< anchors ids="probabilistic-formulation multi-validator-ensemble dual-agent-validator open-problems" >}}

A separate validator agent can review open-ended qualities, such as whether a response addresses the user's request. It can also repeat the generator's assumptions or miss the same error.

Use a narrow rubric and supply the evidence needed to apply it. Keep deterministic policy checks as hard gates. A majority vote among validators should not authorize an action that fails a business rule.

Retries are also correlated. If the task is ambiguous or the underlying tool result is wrong, repeated generation may reproduce the same failure. The familiar formula `1 - (1 - p)^n` assumes independent attempts with the same success probability. Do not use it to promise reliability for a feedback-driven agent loop without evidence that those assumptions fit.

## Measure the Loop Itself
{{< anchors ids="latest-developments--research recent-research-2023-2025 cross-disciplinary-insight from-biology-immune-system" >}}

Record the task ID, proposal, failed checks, feedback, attempt count, and final outcome. Redact sensitive fields before retaining traces. Inspect whether the agent corrects the reported problem or just changes wording.

Track first-attempt success, success after correction, exhausted retries, latency, and cost. Include cases where a valid-looking proposal should be rejected. If a loop reduces visible errors by silently abandoning difficult tasks, the evaluation needs to show that too.

The [agent evaluation guide](/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/) explains how to compare these outcomes across versions. The [DeepEval tutorial](/2025/12/a-practical-guide-to-evaluating-your-ai-agents-with-deepeval/) adds framework-based checks for tool calls and answer quality.
