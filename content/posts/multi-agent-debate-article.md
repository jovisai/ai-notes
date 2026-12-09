---
title: "Build a Multi-Agent Debate System with LangGraph and Python"
date: 2025-10-22
lastmod: 2026-12-09
url: "/2025/10/building-a-multi-agent-debate-system-with-langgraph/"
description: "Build a runnable LangGraph debate with shared state, two debaters, a judge and bounded rounds. Test locally, then connect a model API."
tags: ["ai", "multi-agent-systems", "langgraph", "python"]
draft: false
---

A multi-agent debate gives different agents a chance to challenge a proposed answer before a judge makes a recommendation. It can help expose missing assumptions, but agreement between agents is not proof that the answer is correct.

The useful part is the workflow: each participant sees the evidence, responds to the previous arguments, and stops after a defined number of rounds. LangGraph gives us an explicit way to represent that state and control flow.

Here is a complete Python example with two debaters and one judge. It runs locally with fixture responses, then uses the same graph for optional model calls.

In this guide: [Complete implementation](#install-and-run), [Model connection](#connect-a-model), [Evidence sensitivity](#make-the-judge-respond-to-evidence-not-agreement).

## The Debate We Will Build
{{< anchors ids="introduction project-overview system-architecture" >}}

The question is whether to add an index on `orders.customer_id`. We know the endpoint filters by that column, but we do not have an execution plan. One agent argues for the change, another challenges it, and the judge identifies what the evidence supports.

```mermaid
flowchart LR
    A[Start] --> B[Pro: propose and respond]
    B --> C[Con: challenge assumptions]
    C --> D{More rounds?}
    D -->|Yes| B
    D -->|No| E[Judge]
    E --> F[End]
```

This is sequential deliberation. The second debater sees the first response, and later rounds see the full transcript. Two rounds mean four debater calls and one judge call.

## State and Node Responsibilities
{{< anchors ids="input-and-output input" >}}

| State field | Purpose |
|---|---|
| `question` | The decision being discussed |
| `evidence` | Facts supplied to every participant |
| `history` | Public arguments accumulated in order |
| `round` | Completed pro turns |
| `max_rounds` | The configured stopping point |
| `verdict` | The judge's final recommendation |

The history uses an append reducer. Each node returns only the new entry, and LangGraph combines it with the existing list. Returning the entire history from a node with this reducer would duplicate earlier messages.

The [LangGraph Graph API documentation](https://docs.langchain.com/oss/python/langgraph/graph-api) explains state updates, reducers, and conditional edges. Our graph uses those pieces to keep the loop visible rather than hiding it inside a prompt.

## Install and Run
{{< anchors ids="implementation-with-langgraph how-to-run-the-system output" >}}

Use Python 3.11 or later. The example was checked with LangGraph 1.2.25:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install langgraph==1.2.25
```

Save this as `debate.py`, or [download the complete script](/downloads/agent-guides/debate.py).
```python
"""A bounded LangGraph debate. Recorded fixture responses unless --live."""
from typing import Annotated, TypedDict
import argparse
import operator
import os
from langgraph.graph import StateGraph, START, END


class DebateState(TypedDict):
    question: str
    evidence: str
    history: Annotated[list[str], operator.add]
    round: int
    max_rounds: int
    verdict: str


FIXTURES = {
    "pro": "An index can reduce reads for the frequent customer_id filter.",
    "con": "We lack an execution plan. An index also adds write overhead.",
    "judge": "Inspect EXPLAIN ANALYZE on representative data before deciding.",
}


def build_graph(complete):
    def speak(state, role):
        prompt = (
            f"Question: {state['question']}\nEvidence: {state['evidence']}\n"
            f"Prior discussion:\n" + "\n".join(state["history"])
        )
        return complete(role, prompt)

    def pro(state):
        return {"history": ["pro: " + speak(state, "pro")],
                "round": state["round"] + 1}

    def con(state):
        return {"history": ["con: " + speak(state, "con")]}

    def judge(state):
        return {"verdict": speak(state, "judge")}

    def next_step(state):
        return "pro" if state["round"] < state["max_rounds"] else "judge"

    graph = StateGraph(DebateState)
    graph.add_node("pro", pro)
    graph.add_node("con", con)
    graph.add_node("judge", judge)
    graph.add_edge(START, "pro")
    graph.add_edge("pro", "con")
    graph.add_conditional_edges("con", next_step, {"pro": "pro", "judge": "judge"})
    graph.add_edge("judge", END)
    return graph.compile()


def live_completion():
    from openai import OpenAI
    client = OpenAI(timeout=30, max_retries=1)
    model = os.environ["DEBATE_MODEL"]
    roles = {
        "pro": "Propose the strongest case for the change. Address objections.",
        "con": "Challenge the change. Identify missing evidence and alternatives.",
        "judge": "Compare the claims with the supplied evidence. State uncertainty "
                 "and recommend a next step. Agreement does not prove correctness.",
    }

    def complete(role, prompt):
        response = client.responses.create(
            model=model,
            instructions=roles[role] + " Use at most 100 words. Do not invent evidence.",
            input=prompt,
            max_output_tokens=500,
        )
        if response.status != "completed" or not response.output_text.strip():
            raise RuntimeError("Model did not return a complete response")
        return response.output_text
    return complete


DEFAULT_QUESTION = "Should we add an index on orders.customer_id?"
DEFAULT_EVIDENCE = "The endpoint filters by customer_id. No query plan is available."


def run_debate(complete, rounds=2, question=DEFAULT_QUESTION, evidence=DEFAULT_EVIDENCE):
    if not 1 <= rounds <= 5:
        raise ValueError("rounds must be between 1 and 5")
    return build_graph(complete).invoke({
        "question": question,
        "evidence": evidence,
        "history": [], "round": 0, "max_rounds": rounds, "verdict": "",
    }, config={"recursion_limit": 20})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--evidence", default=DEFAULT_EVIDENCE)
    args = parser.parse_args()
    complete = live_completion() if args.live else lambda role, prompt: FIXTURES[role]
    result = run_debate(complete, args.rounds, args.question, args.evidence)
    print("mode=" + ("live" if args.live else "fixture"))
    print("\n".join(result["history"]))
    print("judge: " + result["verdict"])
```

Run the local fixture:

```bash
python debate.py
```

It prints this transcript:

```text
mode=fixture
pro: An index can reduce reads for the frequent customer_id filter.
con: We lack an execution plan. An index also adds write overhead.
pro: An index can reduce reads for the frequent customer_id filter.
con: We lack an execution plan. An index also adds write overhead.
judge: Inspect EXPLAIN ANALYZE on representative data before deciding.
```

These are fixed responses for checking the graph. The repeated arguments are expected because the fixture ignores its prompt. This output demonstrates state accumulation and stopping behavior, not a measured improvement from debate.

## Connect a Model
{{< anchors ids="agent-prompts debater-1-analytical debater-2-philosophical judge" >}}

The `complete(role, prompt)` boundary separates orchestration from generation. The graph does not need to know which provider produces the text.

The included live adapter uses the [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses/create). Install the client, choose a model available to your account, and run:

```bash
python -m pip install openai==3.66.0
export DEBATE_MODEL=your_available_model_id
# Set OPENAI_API_KEY in your environment.
python debate.py --live
```

Live output will vary and incurs API costs. The adapter limits output tokens, sets a request timeout, and rejects incomplete responses. It asks the debaters to address the supplied evidence rather than invent facts to defend a persona.

The program stops if a model call fails. For a production service, record that failed run and return a clear incomplete result. Repeating the entire debate after a transient error may duplicate work and cost; add retries deliberately at the appropriate boundary.

## Why Bound the Rounds?

More discussion does not necessarily create more information. Agents can repeat themselves, become more confident, or converge on the same mistake. Here `max_rounds` is checked before execution, and the graph has a recursion limit as a second guard against an unintended loop.

If you change the graph, keep its recursion limit consistent with the maximum path length. Also set a total deadline and cost budget around the full request. A per-call timeout alone does not bound an arbitrarily long workflow.

For larger transcripts, decide what context each participant actually needs. A summary can reduce input cost, but it can also remove the evidence behind an objection. Preserve the original transcript for inspection even if later rounds use a shorter working context.

## Make the Judge Respond to Evidence, Not Agreement

The same question can require different recommendations as evidence changes. Use this as a small evaluation design:

| Supplied evidence | A defensible recommendation |
|---|---|
| No execution plan or representative timings | Request measurement before deciding |
| Selective reads, measured latency reduction, acceptable write overhead | Consider the index, subject to the deployment constraints |
| Mostly writes, low selectivity, no measured read benefit | Question the index and investigate alternatives |

These are expected reasoning conditions, not results from a model benchmark. Test whether the verdict changes for the right reason. A judge that recommends the index in all three cases may be following the pro agent rather than the evidence.

The script accepts a custom question, evidence, and round count:

```bash
python debate.py --rounds 1 \
  --question "Should we add an index on orders.customer_id?" \
  --evidence "No query plan or representative timing is available."
```

The fixture mode still returns its recorded text. Add `--live` after configuring the model to test evidence sensitivity. Compare one round with two rounds using the same tasks and evaluator. Record whether the extra discussion improved the decision enough to justify its cost.

The [lab's tests](/downloads/agent-guides/test_lab.py) check the mechanical requirements separately: later speakers receive earlier arguments, the transcript is appended once, and the judge runs after the configured number of rounds. Those tests can pass even when the reasoning is poor. Keeping the two evaluations separate makes failures easier to diagnose.

## How to Evaluate Whether Debate Helps

Compare debate with a single-agent baseline on a held-out set of decisions. Give both versions the same evidence and report their execution budgets. A five-call workflow should not get credit for an unexplained advantage over a one-call baseline.

Measure answer correctness where it is checkable, unsupported claims, missed constraints, latency, and total cost. Have a separate evaluator review the result. The debate judge is part of the system being tested, so its own confidence should not become the ground-truth label.

For coding decisions, run relevant tests or measurements after the discussion. In this index example, an actual execution plan and representative timings are more useful than a third agent expressing agreement.

Use the [agent evaluation harness](/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/) to organize that comparison. If a verdict proposes an action, pass it through a [validation loop](/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/) before execution. The graph produces a recommendation; the application still owns the decision to act.
