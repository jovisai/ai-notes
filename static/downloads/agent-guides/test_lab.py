"""Executable failure cases for the article series; no API calls."""
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
from types import SimpleNamespace
import pytest
from compare_runs import compare
from evaluate_agent import TASKS, demo_agent, evaluate
from mcts import search
from mcts_audit import audit
from refund_ledger import initialize, refund, RefundRejected
from tool_agent import FixtureClient, run_agent
from validate_agent import validate, propose_refund, ValidationFailure


def test_evaluation_finds_regression_and_fix():
    baseline, _ = evaluate(demo_agent)
    candidate, _ = evaluate(lambda t: demo_agent(t, fixed=True))
    assert baseline['per_task']['cancelled'] == 0
    assert candidate['pass_rate'] == 1


def test_exceptions_stay_in_denominator():
    def unavailable(task):
        raise TimeoutError('tool unavailable')
    summary, rows = evaluate(unavailable, repeats=2)
    assert summary['runs'] == 6 and summary['pass_rate'] == 0
    assert all('TimeoutError' in row['errors'][0] for row in rows)


def test_three_tasks_do_not_become_nine_independent_tasks():
    _, baseline = evaluate(demo_agent)
    _, candidate = evaluate(lambda t: demo_agent(t, fixed=True))
    result = compare(baseline, candidate)
    assert result['distinct_tasks'] == 3
    assert result['task_weighted_delta_pp'] == 33.3
    assert result['bootstrap_95_interval_pp'] == [0, 100]


@pytest.mark.parametrize('mutation', ['duplicate', 'missing_task', 'missing_trial'])
def test_comparison_refuses_incomparable_runs(mutation):
    _, baseline = evaluate(demo_agent)
    candidate = [dict(r) for r in baseline]
    if mutation == 'duplicate':
        candidate.append(candidate[0])
    elif mutation == 'missing_task':
        candidate = [r for r in candidate if r['task'] != candidate[0]['task']]
    else:
        candidate.pop()
    with pytest.raises(ValueError):
        compare(baseline, candidate)


@pytest.mark.parametrize('seed', range(5))
def test_search_conserves_visits_and_reward(seed):
    root, choice = search(1000, seed)
    assert root.visits == sum(n.visits for n in root.children) == 1000
    assert choice.visits == max(n.visits for n in root.children)
    stack = [root]
    while stack:
        node = stack.pop()
        assert 0 <= node.value <= node.visits
        if node.parent:
            assert node.total == node.parent.total + node.action
            assert node.depth == node.parent.depth + 1
        stack.extend(node.children)


def test_exact_rollout_reference_is_distinct_from_search_policy():
    rows = audit()
    assert [r['random_rollout_success'] for r in rows] == ['1/9', '2/9', '3/9']
    assert all(r['winning_continuations'] > 0 for r in rows)
    assert sum(r['chosen'] for r in rows) == 1


@pytest.mark.parametrize('raw', ['null', '[]', '{}', 'bad JSON',
    '{"order_id":"A1","amount_cents":true}',
    '{"order_id":"A1","amount_cents":-1}',
    '{"order_id":"A1","amount_cents":0}',
    '{"order_id":"A1","amount_cents":4901}',
    '{"order_id":"B2","amount_cents":4900}'])
def test_validator_rejects_bad_proposals(raw):
    _, errors = validate(raw, {'id': 'A1', 'paid_cents': 4900, 'eligible': True})
    assert errors


def test_retry_budget_and_feedback():
    seen = []
    def generate(order, feedback):
        seen.append(list(feedback))
        return '{}'
    with pytest.raises(ValidationFailure):
        propose_refund(generate, {'id': 'A1', 'paid_cents': 4900,
                                 'eligible': True}, max_attempts=2)
    assert len(seen) == 2 and seen[0] == [] and seen[1]


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / 'orders.sqlite'
    initialize(path)
    return path


def issue(path, key='request-1', amount=3000, tenant='shop'):
    return refund(path, tenant=tenant, request_key=key,
                  order_id='A1', amount_cents=amount)


def test_duplicate_delivery_returns_same_receipt(ledger):
    first, second = issue(ledger), issue(ledger)
    assert first['refund_id'] == second['refund_id']
    assert not first['replayed'] and second['replayed']
    with sqlite3.connect(ledger) as db:
        assert db.execute('SELECT COUNT(*) FROM refunds').fetchone()[0] == 1


def test_idempotency_key_cannot_change_payload(ledger):
    issue(ledger)
    with pytest.raises(RefundRejected, match='different payload'):
        issue(ledger, amount=1000)


def test_prior_partial_refunds_reduce_remaining_balance(ledger):
    issue(ledger)
    with pytest.raises(RefundRejected, match='remaining'):
        issue(ledger, key='request-2')
    issue(ledger, key='request-3', amount=1900)


def test_tenant_boundary_is_checked_in_storage(ledger):
    with pytest.raises(RefundRejected, match='unavailable'):
        issue(ledger, tenant='other-shop')


def test_eligibility_is_rechecked_at_execution(ledger):
    with sqlite3.connect(ledger) as db:
        db.execute('UPDATE orders SET eligible = 0')
    with pytest.raises(RefundRejected, match='ineligible'):
        issue(ledger)


def test_concurrent_refunds_cannot_overspend(ledger):
    def attempt(key):
        try:
            issue(ledger, key=key)
            return 'accepted'
        except RefundRejected:
            return 'rejected'
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ['parallel-1', 'parallel-2']))
    assert sorted(results) == ['accepted', 'rejected']
    with sqlite3.connect(ledger) as db:
        assert db.execute('SELECT SUM(amount_cents) FROM refunds').fetchone()[0] == 3000


@pytest.mark.parametrize('task', TASKS, ids=lambda t: t.name)
def test_tool_loop_uses_actual_calls(task):
    result = run_agent(task, FixtureClient(task), 'fixture')
    assert result['status'] == task.expected_status
    assert result['calls'] == [{'name': 'lookup_order',
                               'args': {'order_id': task.order_id}}]


def test_usage_is_aggregated_across_turns_and_retained_in_run_log():
    class UsageClient(FixtureClient):
        def create(self, **kwargs):
            response = super().create(**kwargs)
            response.usage = SimpleNamespace(input_tokens=10, output_tokens=5)
            return response
    def agent(task):
        return run_agent(task, UsageClient(task), 'fixture')
    summary, rows = evaluate(agent, repeats=1)
    assert summary['pass_rate'] == 1
    assert all(r['usage'] == {'input_tokens': 20, 'output_tokens': 10} for r in rows)
    assert all(r['calls'] for r in rows)


def test_tool_loop_refuses_cross_order_access():
    task = TASKS[1]
    class WrongOrder(FixtureClient):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            result.output[0].arguments = json.dumps({'order_id': 'A1'})
            return result
    with pytest.raises(ValueError, match='authorized scope'):
        run_agent(task, WrongOrder(task), 'fixture')


def test_model_turn_budget_is_enforced():
    with pytest.raises(RuntimeError, match='budget'):
        run_agent(TASKS[0], FixtureClient(TASKS[0]), 'fixture', max_turns=1)


def test_answer_without_tool_use_is_rejected():
    client = FixtureClient(TASKS[0])
    client.turn = 1
    with pytest.raises(ValueError, match='without a lookup'):
        run_agent(TASKS[0], client, 'fixture')


def test_incomplete_model_response_is_rejected():
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:
        SimpleNamespace(status='incomplete')))
    with pytest.raises(RuntimeError, match='incomplete'):
        run_agent(TASKS[0], client, 'fixture')


@pytest.mark.parametrize('rounds', [1, 2, 5])
def test_debate_transcript_is_not_duplicated(rounds):
    from debate import run_debate
    calls = []
    def complete(role, prompt):
        calls.append((role, prompt))
        return str(len(calls))
    result = run_debate(complete, rounds)
    assert len(result['history']) == 2 * rounds
    assert len(calls) == 2 * rounds + 1
    assert 'pro: 1' in calls[1][1]
    assert result['verdict'] == str(2 * rounds + 1)


def test_custom_evidence_reaches_every_debate_participant():
    from debate import run_debate
    prompts = []
    def complete(role, prompt):
        prompts.append(prompt)
        return 'Consider the supplied measurement.'
    run_debate(complete, rounds=1, question='Should this change ship?',
               evidence='Measured latency increased from 20ms to 80ms.')
    assert len(prompts) == 3
    assert all('20ms to 80ms' in prompt for prompt in prompts)
