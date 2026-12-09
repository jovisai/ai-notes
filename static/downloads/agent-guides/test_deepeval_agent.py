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
