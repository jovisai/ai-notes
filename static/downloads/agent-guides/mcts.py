"""Search a small single-player planning problem using UCT."""
from dataclasses import dataclass, field
import math
import random


TARGET = 7
HORIZON = 3
ACTIONS = (1, 2, 3)


@dataclass
class Node:
    total: int = 0
    depth: int = 0
    action: int | None = None
    parent: "Node | None" = field(default=None, repr=False)
    children: list = field(default_factory=list)
    untried: list = field(default_factory=lambda: list(ACTIONS))
    visits: int = 0
    value: float = 0.0

    def terminal(self):
        return self.depth == HORIZON


def uct(child, parent_visits, exploration=math.sqrt(2)):
    if child.visits == 0:
        return math.inf
    return (child.value / child.visits
            + exploration * math.sqrt(math.log(parent_visits) / child.visits))


def search(iterations=1000, seed=7):
    if iterations < len(ACTIONS):
        raise ValueError("Give every root action at least one visit")
    rng = random.Random(seed)
    root = Node()
    for _ in range(iterations):
        node = root
        # Selection: descend through fully expanded nodes.
        while not node.terminal() and not node.untried:
            node = max(node.children, key=lambda c: uct(c, node.visits))
        # Expansion: try one action that has not been sampled here.
        if not node.terminal():
            action = node.untried.pop(rng.randrange(len(node.untried)))
            child = Node(node.total + action, node.depth + 1, action, node)
            node.children.append(child)
            node = child
        # Simulation: finish this plan with random actions.
        total, depth = node.total, node.depth
        while depth < HORIZON:
            total += rng.choice(ACTIONS)
            depth += 1
        reward = float(total == TARGET)
        # Backpropagation: every ancestor receives the same reward.
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent
    return root, max(root.children, key=lambda c: c.visits)


if __name__ == "__main__":
    root, best = search()
    for child in sorted(root.children, key=lambda c: c.action):
        print(f"action={child.action} visits={child.visits} "
              f"mean_reward={child.value / child.visits:.3f}")
    print(f"chosen_next_action={best.action}")
