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
