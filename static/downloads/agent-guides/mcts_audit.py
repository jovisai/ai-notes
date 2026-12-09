"""Enumerate the toy environment so search values have a checkable reference."""
from itertools import product
import json
from mcts import ACTIONS, HORIZON, TARGET, search


def audit():
    root, chosen = search()
    children = {child.action: child for child in root.children}
    rows = []
    for action in ACTIONS:
        continuations = list(product(ACTIONS, repeat=HORIZON - 1))
        wins = sum(action + sum(plan) == TARGET for plan in continuations)
        child = children[action]
        rows.append({
            'action': action,
            'random_rollout_success': f'{wins}/{len(continuations)}',
            'winning_continuations': wins,
            'search_visits': child.visits,
            'search_mean_reward': round(child.value / child.visits, 3),
            'chosen': chosen.action == action,
        })
    return rows


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
