"""Inspect selective routing, including requests outside the two-tool taxonomy."""
import json
from distill_router import TRAIN, train


# Synthetic stress cases, separate from the tutorial's four easy examples.
STRESS_CASES = [
    ("Has my order arrived?", "lookup_order"),
    ("Delivery status for A1", "lookup_order"),
    ("Track the shipment for my order", "lookup_order"),
    ("Where is my delivery?", "lookup_order"),
    ("Can I return a damaged item?", "search_policy"),
    ("What does the warranty cover?", "search_policy"),
    ("Find information about refunds", "search_policy"),
    ("How many days do I have to return this?", "search_policy"),
    ("Cancel my order", None),
    ("Change the delivery address", None),
    ("Where is it?", None),
    ("Tell me a joke", None),
]


def experiment():
    student = train([{"query": q, "label": label} for q, label in TRAIN])
    queries = [q for q, _ in STRESS_CASES]
    probabilities = student.predict_proba(queries)
    predictions = student.predict(queries)
    rows = []
    for threshold in (0.5, 0.7, 0.9):
        accepted = [i for i, probs in enumerate(probabilities)
                    if max(probs) >= threshold]
        correct = sum(predictions[i] == STRESS_CASES[i][1] for i in accepted)
        rows.append({
            "threshold": threshold, "cases": len(queries),
            "accepted": len(accepted), "correct_accepted": correct,
            "wrong_accepted": len(accepted) - correct,
            "escalated": len(queries) - len(accepted),
        })
    return rows


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
