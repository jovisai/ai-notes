---
title: "How Long Can AI Agents Work Without Human Intervention?"
date: 2026-12-10
lastmod: 2026-12-10
draft: false
description: "What AI task horizons actually measure, why reliability compounds across a project, and how to decide which engineering work an agent can own."
tags: [AI, Autonomous Agents, Software Engineering, Reliability, Evaluation]
---

Imagine giving a coding agent a module refactor before leaving for the evening. By morning, it has changed the implementation, updated the tests and opened a pull request. Everything passes.

Then you discover that it changed a public interface the refactor was supposed to preserve.

How much independent work did it accomplish? Several hours of implementation, perhaps. But someone still has to find the mistake, understand its consequences and repair the change. The agent's uninterrupted runtime tells you little about how much useful work you can safely delegate.

That distinction sits at the center of the debate about autonomous AI agents. Their capabilities are advancing quickly. Turning those capabilities into dependable engineering work requires a more demanding measure of progress.

**The question is how much verified work an agent can complete before a human needs to intervene.**

METR's research gives us an important part of that answer. Understanding its limits gives us the rest.

METR, an independent AI evaluation organization, measures a *task completion time horizon*: the length of a task, expressed in human expert working time, at which an agent is predicted to succeed with a specified probability.

A five-hour horizon at 50% success means the fitted model predicts that the agent will succeed on about half the benchmark tasks of that human-equivalent length. It does not mean the agent runs unattended for five hours, or that every shorter task is safe to delegate. The measure describes performance across a task distribution. [METR's methodology](https://evals.alignment.org/time-horizons/).

Three quantities are easy to confuse:

| Quantity | What it tells you |
|---|---|
| Human-equivalent task duration | How long the work takes a human expert; a useful proxy for task difficulty |
| Agent execution time | How much elapsed time the agent spends attempting it |
| Human supervision effort | How much time people spend specifying, checking, redirecting and repairing the work |

An agent can improve on one dimension while disappointing on another. A fast implementation can create a slow review. A long uninterrupted run can end with an unusable result.

This is why the headline number needs a reliability level attached.

METR's report covering February–March 2026 estimated the public frontier at approximately **12 hours at 50% success**, compared with approximately **1.5 hours at 80% success**. The uncertainty was substantial: the reported interval around the 12-hour estimate stretched from roughly five to 61 hours. Those are dated research estimates, not a claim about whichever model leads today. [METR's Frontier Risk Report, Appendix E](https://metr.org/frontier-risk-report).

The gap is the practical story. A team planning around the larger number would be granting considerably more autonomy than the higher-reliability estimate supports. Even 80% can be inadequate when a mistake is costly or hard to detect.

There is no fixed multiplier that converts a 50% horizon into a reliable operating limit. The relationship depends on the agent, tasks and statistical assumptions. METR also cautions that its higher-reliability horizons are derived from the same fitted curve, rather than independently measured guarantees. [METR's limitations note](https://metr.org/notes/2026-01-22-time-horizon-limitations/).

The capability growth remains consequential. In its January 2026 analysis, METR reported a long-run doubling time of roughly seven months, and approximately 131 days when fitting its updated task suite to models released since 2023. The shorter window suggests faster recent improvement, while changes in task composition affect the estimated rate. [Time Horizon 1.1](https://metr.org/blog/2026-01-29-time-horizon-1-1/).

Starting from an illustrative five-hour horizon, the arithmetic looks like this:

| Time after starting point | Seven-month doubling | Four-month doubling |
|---|---:|---:|
| 12 months | 16.4 hours | 40 hours |
| 18 months | 29.7 hours | 113.1 hours |
| 24 months | 53.8 hours | 320 hours |

These are scenarios calculated as `5 × 2^(months / doubling time)`. They assume the same reliability threshold and uninterrupted exponential growth. They are not forecasts of production readiness.

{{< agent-autonomy "horizon" >}}

A 40-hour benchmark horizon would be an extraordinary capability milestone. Owning a working week in a real organization adds requirements that a self-contained benchmark may not exercise: resolving uncertain requirements, coordinating changes, respecting undocumented dependencies and escalating decisions that belong to other people.

There is a measurement limit here, too. METR's March 2026 analysis explains that frontier estimates become more sensitive to modeling choices as the task suite saturates. Its suite had no tasks longer than 30 hours, and the choice of task distribution was a major source of uncertainty. Drawing a curve beyond the measured range does not supply the missing evidence. [METR's analysis of modeling assumptions](https://metr.org/notes/2026-03-20-impact-of-modelling-assumptions-on-time-horizon-results/).

For engineers, the useful next step is to look inside a long task.

Return to the refactor. The agent must preserve the public interface, understand existing behavior, change the implementation, update tests and demonstrate that consumers still work. A failure in any one of those obligations can invalidate the result.

{{< agent-autonomy "checkpoints" >}}

Breaking the assignment into smaller tasks can help, but the probabilities deserve attention. Suppose five stages each have an independent 80% chance of success. The probability that all five succeed is:

`0.8^5 = 32.8%`

A sequence of plausible steps can produce a poor end-to-end success rate. Decomposition helps only if the boundaries make mistakes easier to detect and correct.

Consider an explicitly simplified model. Each stage initially succeeds 80% of the time. A checkpoint catches a fraction of failures, and every detected failure is perfectly corrected before the next stage begins. Under those assumptions:

| Checkpoint detects | Effective success per stage | All five stages succeed |
|---|---:|---:|
| No failures | 80% | 32.8% |
| 90% of failures | 98% | 90.4% |
| 95% of failures | 99% | 95.1% |

The per-stage calculation is `0.8 + 0.2 × detection rate`. The final column raises that result to the fifth power.

Real workflows violate these assumptions. Corrections can fail, checks can share the agent's blind spots, and one misunderstood requirement can contaminate every stage. The table illustrates the value of effective verification; it does not predict the reliability of a particular system.

For the refactor, a meaningful checkpoint would verify the public contract before implementation proceeds. Capture representative inputs and outputs. Check downstream callers. Then review the implementation against those requirements. Tests written after the interface has already changed may simply confirm the new behavior.

**Verification becomes more useful when the acceptance criteria exist before the agent starts changing the system.**

Context management supports that process. Long work requires the agent to retain requirements, decisions, failed approaches and evidence of completion. A larger context window gives it more space, but space alone does not ensure the right information survives or receives attention.

Watch for repeated file exploration, retries of already rejected approaches, changes that contradict earlier decisions and summaries that omit unresolved failures. These are reasons to inspect the agent's state and redirect the work. They do not prove that context loss caused every failure; reasoning errors, inadequate tools and ambiguous requirements can produce similar symptoms.

{{< agent-autonomy "context" >}}

The practical response is to keep the important state explicit. A handoff for the refactor could look like this:

```text
Outcome: replace the internal parser while preserving public behavior.
Constraints: keep exported signatures and existing error semantics.
Completed: baseline contract tests; inventory of downstream callers.
Evidence: baseline tests pass on the original implementation.
Open issue: malformed-input behavior differs across two callers.
Rejected approach: strict validation would break an existing consumer.
Next action: resolve that behavior before replacing the parser.
Escalate if: preserving compatibility requires changing the public API.
```

This is a suggested working format, not a research result. Its purpose is to make the next decision possible without reconstructing the entire conversation. It should point to test output, commits or other durable evidence, and be updated when the underlying facts change.

The same principle changes where humans should intervene. Checkpoints are most valuable at consequential boundaries: when an interpretation becomes a specification, when a contract changes, when code starts handling real data, or when a deployment becomes difficult to reverse. An arbitrary two-hour timer may miss all four.

This also explains why task duration alone is an incomplete delegation rule. A broad rename with strong automated checks can be easier to delegate than a short authorization change whose correctness depends on subtle business rules.

A useful assessment considers several dimensions together:

| Ask before delegating | Evidence to look for |
|---|---|
| Is the outcome clear? | Explicit acceptance criteria and examples |
| Can mistakes be detected? | Checks tied to the required behavior |
| Can the agent recover? | Reproducible failures and a bounded repair path |
| Can changes be reversed? | Isolated commits, rollback or a disposable environment |
| Does the work require a human decision? | Named escalation conditions |

These are engineering judgments. A frontier benchmark cannot make them for your codebase.

To find your team's operating limit, start with a small evaluation drawn from real work. Include tasks of different lengths and kinds: a contained bug fix, a refactor, a feature with dependencies and an investigation with incomplete information. Keep a separate human working-time estimate, and record the agent version, tools, permissions and context it receives.

Write the acceptance criteria before each run. Define what counts as human intervention, then record every clarification, redirection and manual repair. Count incomplete attempts as failures. Include the time spent reviewing apparently successful work and correcting defects found afterward.

The resulting record should answer two questions: how often did the agent finish without intervention, and how much human effort did the workflow consume overall?

For example, suppose a task normally takes ten human hours. With an agent, a person spends one hour specifying it, one hour reviewing it and two hours repairing defects. That workflow saves six human hours under those assumptions. Its elapsed completion time, model cost and residual defect risk remain separate considerations.

An apparently successful run that consumes ten hours of human verification has a different value. A failed run that is cheaply detected and quickly repaired may still be useful. Recording only whether the final pull request merged hides both distinctions.

Treat a small pilot as an estimate, especially when failures are rare or tasks are highly similar. Expand the sample before making strong reliability claims, and re-evaluate when the model, tools or task mix changes.

As agents improve, the boundary will move. Some implementation check-ins may disappear. More work may be handed over as a complete outcome. Requirements, cross-team commitments and consequential tradeoffs will still need clear ownership.

{{< agent-autonomy "workflow" >}}

The valuable engineering skill is knowing how to grant autonomy in proportion to the available evidence, and how to build checks that let you grant more of it.

Before leaving an agent with a substantial assignment, ask what evidence will demonstrate that it preserved the requirements, how you will detect a misleading success and where it should stop to ask for a decision.

Those answers determine how long it can usefully work without you.
