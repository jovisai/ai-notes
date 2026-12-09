---
title: "Knowledge Distillation for AI Agents: Train a Smaller Tool Router"
date: 2026-02-15
lastmod: 2026-12-09
url: "/2026/02/knowledge-distillation-teaching-smaller-agents-from-larger-ones/"
description: "Build a teacher-student pipeline for an AI agent tool router. Collect labels, train a small model, evaluate held-out requests, and plan fallback behavior."
tags: ["ai-agents", "knowledge-distillation", "model-compression", "transfer-learning", "multi-agent-systems"]
draft: false
---

Knowledge distillation trains a smaller student model using examples or predictions from a larger teacher. For an AI agent, the behavior you transfer might be a tool choice, a structured action, or a final response.

I would start with a narrow decision that happens often. If a large model repeatedly decides whether a support request needs an order lookup or a policy search, you can train a small classifier to make that decision locally. You can then measure whether the smaller component is good enough for that part of the system.

This guide builds that pipeline. The student really trains, but it learns only tool selection. It does not become a general-purpose assistant or learn to generate the teacher's answers.

In this guide: [Training example](#a-small-teacher-student-pipeline), [Stress-test results](#break-the-student-before-trusting-the-score), [Fallback costs](#fallback-and-cost).

## Distillation and Routing Solve Different Problems
{{< anchors ids="concept-introduction design-patterns--architectures teacher-student-pipeline connection-to-existing-patterns" >}}

Distillation changes a model's learned behavior. Routing chooses which existing model or component handles a request. You can use both in the same system, but sending simple questions to a smaller model does not, by itself, train that model.

```mermaid
flowchart LR
    A[Representative requests] --> B[Teacher labels]
    B --> C[Review and split data]
    C --> D[Train student]
    D --> E[Held-out evaluation]
    E --> F[Deploy selected behavior]
```

Keep runtime fallback separate from this training pipeline. A fallback can help with uncertain requests, but it does not repair a poorly trained student.

## Hard Labels and Soft Targets
{{< anchors ids="algorithms--math the-distillation-loss" >}}

In [Hinton, Vinyals, and Dean's distillation paper](https://arxiv.org/abs/1503.02531), a student learns from a teacher's softened output distribution. Instead of seeing only “class A,” it can learn how the teacher distributes probability across alternatives.

A common objective combines ordinary supervised loss with a distillation term:

```text
loss = alpha * CE(true_labels, student_logits)
     + (1 - alpha) * T^2 * KL(teacher_probs_T || student_probs_T)
```

`T` is the temperature used to soften both distributions. `alpha` determines the balance between ground-truth labels and teacher targets. Tune these on validation data rather than treating one pair of values as universal.

Hosted APIs do not necessarily expose the full logits or internal reasoning needed for that objective. If you have only the teacher's chosen answer, train on that answer as a hard label. That is the approach below. Do not assume an API can return its private reasoning trace, or that a generated explanation is a calibrated confidence score.

## A Small Teacher-Student Pipeline
{{< anchors ids="pseudocode-for-agent-distillation practical-application" >}}

Our agent has two possible tools:

| Tool | Responsibility |
|---|---|
| `lookup_order` | Retrieve the status of an order |
| `search_policy` | Find return, refund, or warranty policy information |

The training records contain a query and the teacher's selected tool. The student is a bag-of-words logistic regression model. It is much smaller in scope than a generative LLM, which is exactly why this is a useful first experiment.

Use Python 3.11 or later. The local example was checked with scikit-learn 1.9.1:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install scikit-learn==1.9.1
```

Save the following as `distill_router.py`, or [download the complete example](/downloads/agent-guides/distill_router.py).
```python
"""Distil teacher labels into a small text classifier; fixtures by default."""
import argparse
import json
import os
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


TRAIN = [
    ("Where is my order?", "lookup_order"),
    ("Track order A1", "lookup_order"),
    ("Check the delivery status", "lookup_order"),
    ("Is my order delivered?", "lookup_order"),
    ("Track my delivery", "lookup_order"),
    ("Show order status", "lookup_order"),
    ("What is the return policy?", "search_policy"),
    ("Find the refund policy", "search_policy"),
    ("Can I return an unused item?", "search_policy"),
    ("Explain the warranty policy", "search_policy"),
    ("Search the cancellation policy", "search_policy"),
    ("How long is the return window?", "search_policy"),
]
HELD_OUT = [
    ("Check my order status", "lookup_order"),
    ("Track delivery for order B2", "lookup_order"),
    ("Show the return policy", "search_policy"),
    ("Find warranty policy details", "search_policy"),
]


def collect(live=False):
    client = None
    if live:
        from openai import OpenAI
        client = OpenAI(timeout=30, max_retries=1)
        model = os.environ["TEACHER_MODEL"]
    samples = []
    for query, fixture_label in TRAIN:
        if live:
            response = client.responses.create(
                model=model,
                instructions=("Classify the request. Return exactly lookup_order "
                              "for order tracking or search_policy for policy "
                              "questions. No explanation."),
                input=query,
            )
            label = response.output_text.strip()
        else:
            label = fixture_label
        if label not in {"lookup_order", "search_policy"}:
            raise ValueError(f"Unexpected teacher label: {label!r}")
        samples.append({"query": query, "label": label})
    Path("teacher_labels.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in samples)
    )
    return samples


def train(samples):
    student = make_pipeline(
        CountVectorizer(ngram_range=(1, 2)),
        LogisticRegression(random_state=7, max_iter=1000),
    )
    student.fit([s["query"] for s in samples], [s["label"] for s in samples])
    return student


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    student = train(collect(args.live))
    correct = 0
    for query, expected in HELD_OUT:
        prediction = student.predict([query])[0]
        correct += prediction == expected
        print(f"{query} -> {prediction}")
    print(f"held_out_accuracy={correct}/{len(HELD_OUT)}")
    print("teacher_source=" + ("API" if args.live else "fixture"))
```

Run the local version:

```bash
python distill_router.py
```

It writes `teacher_labels.jsonl`, trains the student, and prints:

```text
Check my order status -> lookup_order
Track delivery for order B2 -> lookup_order
Show the return policy -> search_policy
Find warranty policy details -> search_policy
held_out_accuracy=4/4
teacher_source=fixture
```

The fixture labels let you check the pipeline without paying for a teacher. They were written for this example, not generated by a large model. Four closely related test sentences demonstrate the mechanics; they do not establish production accuracy.

### Collect Labels from a Model

The same script has an optional API path. Install the OpenAI client and supply an available model ID through the environment:

```bash
python -m pip install openai==3.66.0
export TEACHER_MODEL=your_available_teacher_model_id
# Set OPENAI_API_KEY in your environment.
python distill_router.py --live
```

This makes one teacher call per training query. The [Responses API](https://platform.openai.com/docs/api-reference/responses/create) returns the selected label as text. The collector rejects unexpected labels rather than training on malformed output. Review the resulting JSONL before using it for a larger training job.

In production, retain the teacher model ID, prompt version, collection date, and label-review status with each dataset version. Check the provider's terms for your intended training use. Keep customer secrets out of a demonstration dataset.

## Evaluate the Behavior You Transferred
{{< anchors ids="agent-specific-distillation-benchmarks open-problems" >}}

Separate train, validation, and test data before collection and tuning. Keep requests from the same conversation or template family together so near-duplicates do not appear on both sides of the split.

Measure more than agreement with the teacher. A student can agree with a teacher that chose the wrong tool. Use human-reviewed expected tools and evaluate the complete agent after replacing its selector.

| Check | What to inspect |
|---|---|
| Tool accuracy | Correct tool on held-out, reviewed requests |
| Per-class errors | Order requests routed to policy search, and the reverse |
| Unsupported requests | Requests that need neither tool or need clarification |
| Task completion | Whether the full agent still solves the user's request |
| Cost and latency | Student inference, fallback calls, and downstream tool costs |

This two-class demo forces every request into one of two tools. A deployed version needs an explicit unknown or clarification path. Test requests such as “Cancel my order” and “Where is it?” before letting the selector trigger actions.

## Break the Student Before Trusting the Score

The four easy examples are useful for checking the plumbing. A separate stress set asks harder questions, including “Cancel my order,” “Change the delivery address,” and “Where is it?” None of those can be safely resolved by choosing blindly between the two read-only tools.

Run `python routing_experiment.py` from the [companion lab](/downloads/agent-reliability-lab.zip). The fixed synthetic set contains eight supported requests and four requests that should escalate. With the pinned package versions, it produces:

| Threshold | Local | Wrong | Escalated |
|---|---:|---:|---:|
| 0.5 | 12 | 5 | 0 |
| 0.7 | 5 | 1 | 7 |
| 0.9 | 0 | 0 | 12 |

{{< figure src="/images/agent-guides/router-coverage.svg" alt="On twelve synthetic stress requests, threshold 0.5 produces seven correct and five wrong local choices. Threshold 0.7 produces four correct, one wrong and seven escalations. Threshold 0.9 escalates all twelve." caption="Coverage and errors must be read together. Escalating every request removes local errors by removing all local work." >}}

At 0.7, one wrong choice remains among five accepted requests. At 0.9, there are no accepted requests, so local accuracy is undefined. Reporting that last row as “100% accurate” would hide the fact that the student is doing no work.

These thresholds are a diagnostic sweep, not a selected deployment policy. Choose a threshold on validation data, freeze it, then evaluate on a fresh test set. Inspect [the cases and experiment code](/downloads/agent-guides/routing_experiment.py) before interpreting the counts.

The next improvement might be a better taxonomy, an explicit clarification class, or a more representative dataset. A larger student is only one option. The useful question is which failure mechanism the change addresses.

## Fallback and Cost
{{< anchors ids="cascade-distillation cross-disciplinary-insight" >}}

You can escalate low-confidence cases to the teacher. Logistic regression exposes `predict_proba`, but its probability is not a guarantee of correctness. Choose a threshold using validation data and inspect the errors that remain above it.

Report the fallback rate alongside accuracy. If nearly every request escalates, a good final success rate can hide an ineffective student.

For a hypothetical workload of 100,000 requests, assume a teacher call costs $0.002, student inference costs $0.00005, and 10% of requests fall back:

```text
teacher-only cost = 100,000 * 0.002 = $200
student + fallback = 100,000 * 0.00005 + 10,000 * 0.002 = $25
```

These are illustrative prices, not measured savings or current provider rates. Add data collection, training, hosting, and evaluation costs before deciding whether the change is worthwhile.

## Extending This to a Generative Student
{{< anchors ids="latest-developments--research distilling-reasoning-2024-2025 constitutional-ai-distillation-anthropic-2024" >}}

For answer generation or multi-step tool use, the dataset and training method become more involved. Preserve the conversation, tool schemas, arguments, observations, and expected response in the format supported by the chosen student trainer. Train on reviewed successful trajectories, then evaluate on unseen tasks in a resettable environment.

Do not mix teacher-specific API payloads directly into another model's fine-tuning format. Map the fields deliberately and validate the resulting records. Also test long trajectories: a student that makes a good first tool choice can still lose track of state after several steps.

The [agent evaluation guide](/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/) provides a harness for that comparison. Keep [runtime validation](/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/) around the student just as you would around the teacher. A smaller model still needs the same execution boundaries.
