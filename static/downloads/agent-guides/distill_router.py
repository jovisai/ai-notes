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
