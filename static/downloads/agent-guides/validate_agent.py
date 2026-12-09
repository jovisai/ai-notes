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
