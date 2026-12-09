---
title: "Monte Carlo Tree Search Explained: UCT, Python and LLM Planning"
date: 2025-10-07
lastmod: 2026-12-09
url: "/2025/10/monte-carlo-tree-search-from-games-to-llms/"
description: "Understand the four MCTS steps, work through a UCT calculation, and run a complete Python example before applying tree search to LLM agents."
tags: ["AI Agents", "Algorithms", "MCTS", "Planning"]
draft: false
---

Monte Carlo Tree Search (MCTS) is a way to choose an action when exploring every possible future is too expensive. It builds a search tree gradually, tries possible continuations, and spends more of its search budget on paths that look promising.

For an AI agent, a node might represent a partial plan and an edge might represent the next tool call. Before connecting it to an LLM, it helps to understand the search loop in an environment where you can calculate the reward yourself.

In this guide: [UCT calculation](#uct-with-actual-numbers), [Python example](#a-complete-python-example), [Exact reference](#check-the-search-against-an-exact-reference), [LLM planning](#applying-mcts-to-llm-agents).

## The Four Steps of MCTS
{{< anchors ids="concept-introduction" >}}

Each iteration does four things:

1. **Selection:** Follow existing branches using a rule that balances observed reward with exploration.
2. **Expansion:** Add an action that has not been tried at the selected node.
3. **Simulation:** Continue from that action until a terminal state or evaluation limit.
4. **Backpropagation:** Update visit counts and accumulated reward along the path back to the root.

```mermaid
flowchart LR
    A[Select a path] --> B[Expand one action]
    B --> C[Simulate a continuation]
    C --> D[Update ancestors]
    D --> A
```

After the search budget is exhausted, a common choice is the root action with the most visits. Selection during search and final action selection serve different purposes: the exploration bonus helps gather evidence, but you do not need to keep rewarding uncertainty when choosing the final move.

## UCT with Actual Numbers
{{< anchors ids="algorithms--math" >}}

UCT, or Upper Confidence bounds applied to Trees, gives a child node this score:

```text
UCT(child) = W / N + C * sqrt(ln(parent_visits) / N)
```

`W` is the child's accumulated reward, `N` is its visit count, and `C` controls exploration. `parent_visits` is the visit count of that child's parent. It is only the total root count when you are comparing the root's children.

Suppose the parent has 100 visits and `C = sqrt(2)`:

| Quantity | Child A | Child B |
|---|---:|---:|
| Accumulated reward W | 30 | 12 |
| Visits N | 50 | 20 |
| Mean reward | 0.600 | 0.600 |
| Exploration bonus | 0.429 | 0.679 |
| UCT score | 1.029 | 1.279 |

Both children have the same observed mean reward. B receives the next visit because it has been explored less. An unvisited child gets priority rather than dividing by zero. Keep the reward scale consistent when tuning `C`.

## A Complete Python Example
{{< anchors ids="practical-application" >}}

Our task is to reach a total of 7 in exactly three moves. Each move adds 1, 2, or 3. A finished plan earns 1 if its total is 7, otherwise 0.

This is intentionally small. You could enumerate every plan. That makes it easier to see whether MCTS is updating the right state before using it on a problem where exhaustive search is impractical.

Save this as `mcts.py`, or [download it](/downloads/agent-guides/mcts.py). It needs Python 3.11 or later and no additional packages.

```bash
python mcts.py
```
```python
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
```

With the default seed and budget, the output is:

```text
action=1 visits=48 mean_reward=0.542
action=2 visits=532 mean_reward=0.917
action=3 visits=420 mean_reward=0.895
chosen_next_action=2
```

The means describe rollouts collected while the search policy was changing. They are not the probability that an arbitrary random plan will succeed. All three first moves can lead to 7 with suitable later moves; the search is allocating a finite budget, not proving that 2 is the unique best move.

Reduce the budget to 30 and try several seeds. Then increase it to 1,000. Inspect the visit counts and decisions. This is a useful way to see why a single successful run is weak evidence about a search algorithm.

The example uses one shared reward for a single-player task. In a two-player zero-sum game, the value perspective needs to account for whose turn it is. Reusing this backpropagation rule unchanged can make an opponent appear to cooperate with you.

## Check the Search Against an Exact Reference

There are only 27 complete plans in this example. We can enumerate them and ask a precise question: if the first action is fixed and the remaining actions are uniformly random, how often do we reach 7?

After adding 1, only (3, 3) succeeds. After adding 2, (2, 3) and (3, 2) succeed. After adding 3, (1, 3), (2, 2), and (3, 1) succeed. Each first move has nine possible random continuations.

| First move | Random success | MCTS mean |
|---|---:|---:|
| Add 1 | 1/9 = 11.1% | 54.2% |
| Add 2 | 2/9 = 22.2% | 91.7% |
| Add 3 | 3/9 = 33.3% | 89.5% |

{{< figure src="/images/agent-guides/mcts-policies.svg" alt="For first actions 1, 2 and 3, exact random continuation success is 11.1, 22.2 and 33.3 percent. Observed adaptive MCTS reward is 54.2, 91.7 and 89.5 percent. The values describe different continuation policies." caption="Exact random continuations and observed adaptive search measure different policies. Synthetic three-move environment; seed 7 and 1,000 search iterations." >}}

The numbers differ because MCTS learns which later moves to take. The tree increasingly replaces random continuations with selected actions. Its accumulated rewards mix the policies used at different times during search.

This distinction matters when debugging an agent planner. A value estimate is always a value under some continuation policy. Comparing it with a random baseline without naming that policy can make a correct implementation look broken, or a broken implementation look better than it is.

Run `python mcts_audit.py` from the [downloadable lab](/downloads/agent-reliability-lab.zip) to reproduce the exact counts and search statistics. The [audit source](/downloads/agent-guides/mcts_audit.py) uses exhaustive enumeration, independently of the UCT selection rule.

### Two Useful Experiments

First, change the reward to give partial credit for getting close to 7. Keep the reward scale between 0 and 1, and compare visit allocation across several seeds. You have changed the objective, so check whether the resulting behavior still matches the task you intended.

Then add a cost to one action. Include the accumulated cost in the state and the terminal reward, and compare the selected plan with exhaustive enumeration. This catches a common mistake in agent search: rewarding a successful outcome while forgetting the resources used to reach it.

## Applying MCTS to LLM Agents
{{< anchors ids="design-patterns--architectures" >}}

The search algorithm can stay similar, but you need explicit definitions for four parts:

| Search component | LLM-agent equivalent |
|---|---|
| State | Task, observations, remaining budget, and partial plan |
| Action | A candidate next step or allowed tool invocation |
| Transition | The observation after simulating or executing that action |
| Reward | A checkable outcome, test result, or calibrated evaluator score |

An LLM can propose candidate actions in `expand`. A rollout can continue the task with a cheaper policy. A validator can score the resulting artifact. Store the actual observations in each state so two paths with different tool results do not accidentally become the same node.

The difficult part is often the environment. Searching over database writes, purchases, or messages can create real side effects. Use a resettable test environment or a simulator for speculative actions. Execute the selected plan through the normal authorization and validation path.

Also budget the search explicitly. If every expansion makes two model calls and every rollout makes three, 100 iterations can become expensive quickly. Record total calls, tokens, tool executions, and elapsed time. Compare the result with a simpler baseline using a similar budget.

## MCTS, Tree of Thoughts, and LATS
{{< anchors ids="latest-developments--research" >}}

[Tree of Thoughts](https://arxiv.org/abs/2305.10601) explores intermediate text states and evaluates alternative reasoning paths. Tree search alone does not make a method MCTS: the search policy and value-update rules matter.

[Language Agent Tree Search](https://arxiv.org/abs/2310.04406) explicitly combines MCTS with language-model reasoning, actions, and environment feedback. It is a useful reference for seeing how the search loop changes when states include observations from tools.

Use the papers to understand the method and experimental setup. Results on their tasks do not tell you whether adding search will improve your own agent.

## When I Would Use It
{{< anchors ids="cross-disciplinary-insight" >}}

MCTS is worth trying when early choices matter, there are several plausible next actions, and you have a useful way to evaluate continuations. It is less attractive when each branch is expensive, the environment cannot be reset, or the reward is mostly another model agreeing with itself.

For a known weighted graph, a shortest-path algorithm may solve the problem more directly. For a simple request with one obvious tool call, a bounded workflow is easier to operate.

Evaluate the extra search against task success and cost using the [agent evaluation harness](/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/). If the reward depends on checking generated artifacts, the [verification loop guide](/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/) covers the validation side.
