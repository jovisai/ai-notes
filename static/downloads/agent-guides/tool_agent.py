"""A bounded Responses API tool loop; inject a client to test it offline."""
import argparse
import json
import os
from types import SimpleNamespace
from evaluate_agent import TASKS, ORDERS, evaluate


TOOL = {
    "type": "function", "name": "lookup_order",
    "description": "Read an order status. Does not change the order.",
    "strict": True,
    "parameters": {
        "type": "object", "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"], "additionalProperties": False,
    },
}


def run_agent(task, client, model, max_turns=4):
    if type(max_turns) is not int or not 1 <= max_turns <= 10:
        raise ValueError("max_turns must be between 1 and 10")
    history = [{"role": "user", "content": task.prompt}]
    calls, usage = [], {"input_tokens": 0, "output_tokens": 0}
    for _ in range(max_turns):
        response = client.responses.create(
            model=model, input=history, tools=[TOOL],
            instructions=("Use lookup_order before answering. Return only a JSON "
                          "object with a status string matching the tool result."),
            max_output_tokens=500,
        )
        if response.status != "completed":
            raise RuntimeError("Model response incomplete")
        if response.usage:
            for key in usage:
                usage[key] += getattr(response.usage, key)
        # Keep every output item, including reasoning items required by some models.
        history.extend(response.output)
        pending = [item for item in response.output if item.type == "function_call"]
        if not pending:
            result = json.loads(response.output_text)
            if not isinstance(result, dict) or set(result) != {"status"}:
                raise ValueError("Final output must contain only status")
            if not isinstance(result["status"], str):
                raise ValueError("status must be a string")
            if not calls:
                raise ValueError("Agent answered without a lookup")
            return {**result, "calls": calls, "usage": usage}
        for item in pending:
            arguments = json.loads(item.arguments)
            calls.append({"name": item.name, "args": arguments})
            if (item.name != "lookup_order" or not isinstance(arguments, dict)
                    or set(arguments) != {"order_id"}
                    or arguments["order_id"] != task.order_id):
                raise ValueError("Tool call is outside this task's authorized scope")
            history.append({
                "type": "function_call_output", "call_id": item.call_id,
                "output": json.dumps({"status": ORDERS[arguments["order_id"]]}),
            })
    raise RuntimeError("Agent exhausted its model-turn budget")


class FixtureClient:
    """Speak the same interface as the SDK, without sending a request."""
    def __init__(self, task):
        self.responses = self
        self.task = task
        self.turn = 0

    def create(self, **kwargs):
        self.turn += 1
        output = []
        text = ""
        if self.turn == 1:
            output = [SimpleNamespace(
                type="function_call", name="lookup_order", call_id="call-1",
                arguments=json.dumps({"order_id": self.task.order_id}),
            )]
        else:
            text = json.dumps({"status": ORDERS[self.task.order_id]})
        return SimpleNamespace(status="completed", output=output,
                               output_text=text, usage=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.live:
        from openai import OpenAI
        client = OpenAI(timeout=30, max_retries=1)
        model = os.environ["AGENT_MODEL"]
        agent = lambda task: run_agent(task, client, model)
    else:
        agent = lambda task: run_agent(task, FixtureClient(task), "fixture")
    summary, rows = evaluate(agent, repeats=1)
    print("mode=" + ("live" if args.live else "fixture"))
    print(json.dumps(summary, sort_keys=True))
    with open("tool_agent_runs.json", "w") as f:
        json.dump(rows, f, indent=2)
    if summary["pass_rate"] < 1:
        raise SystemExit(1)
