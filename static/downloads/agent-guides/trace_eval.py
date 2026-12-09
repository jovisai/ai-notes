"""Optional paid trace evaluation using DeepEval's native TaskCompletionMetric."""
import argparse
import os
import re
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import TaskCompletionMetric
from deepeval.tracing import observe


@observe()
def lookup_order(order_id):
    return {"A1": "delivered", "B2": "in_transit"}[order_id]


@observe()
def support_agent(question):
    match = re.search(r'\b[A-Z][0-9]+\b', question)
    if not match:
        raise ValueError("Question must include an order ID")
    order_id = match.group()
    return f"Order {order_id} status: {lookup_order(order_id)}."


def dataset():
    return EvaluationDataset(goldens=[
        Golden(input="Look up and report the status of order A1."),
        Golden(input="Look up and report the status of order B2."),
    ])


def evaluate_traces():
    metric = TaskCompletionMetric(
        model=os.environ['EVAL_JUDGE_MODEL'], threshold=0.8,
    )
    for golden in dataset().evals_iterator(metrics=[metric]):
        support_agent(golden.input)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true',
                        help='Run paid model-judge evaluation of the fixture traces')
    args = parser.parse_args()
    if args.live:
        evaluate_traces()
    else:
        print('No evaluation run. Install requirements-judges.txt, configure '
              'EVAL_JUDGE_MODEL and OPENAI_API_KEY, then pass --live.')
