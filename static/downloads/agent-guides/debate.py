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
