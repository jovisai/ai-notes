# Agent reliability lab

A small, inspectable companion to Muthu Krishnan's AI Agent Engineering Notes.
The default experiments use synthetic fixtures and make no provider calls.
They test implementation behavior, not production model quality.

## Run everything locally

Use Python 3.11 or later. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_lab.py --output lab-results
```

On Windows, activate with `.venv\Scripts\activate` instead.

The run writes an inspectable `report.txt`, a machine-readable `report.json`,
JUnit test results, baseline and candidate run logs, and teacher labels in the
output directory. A failed experiment or test makes the runner exit nonzero.
Latency varies by machine. The bootstrap uses a fixed random seed.

## Experiments

| Script | What to inspect |
|---|---|
| `evaluate_agent.py` | A wrong-order bug, its fix, and per-task failures |
| `tool_agent.py` | A bounded tool loop using actual recorded calls |
| `compare_runs.py` | Paired task-cluster bootstrap; three tasks stay three tasks |
| `mcts.py` | UCT search, visit allocation, and reward backpropagation |
| `mcts_audit.py` | Exact random-rollout values versus an adaptive search policy |
| `distill_router.py` | Collect labels and train a small text classifier |
| `routing_experiment.py` | Coverage versus errors, including unsupported requests |
| `validate_agent.py` | Reject a bad proposal and stop within a retry budget |
| `refund_ledger.py` | Duplicate requests, current balance, and durable receipts |
| `debate.py` | Bounded LangGraph rounds and transcript accumulation |
| `test_lab.py` | Failure cases, state invariants, and concurrent refund requests |
| `test_deepeval_agent.py` | Exact assertions and optional paid judge checks |
| `trace_eval.py` | Optional paid native TaskCompletionMetric trace evaluation |

## Optional live model calls

Install `requirements-judges.txt` and configure `OPENAI_API_KEY` in your
environment. Use model IDs available to your account that support the selected
API features. These commands incur provider costs:

```bash
export AGENT_MODEL=your_available_tool_capable_model_id
python tool_agent.py --live

export TEACHER_MODEL=your_available_teacher_model_id
python distill_router.py --live

export DEBATE_MODEL=your_available_model_id
python debate.py --live

export EVAL_JUDGE_MODEL=your_available_openai_judge_model_id
deepeval test run test_deepeval_agent.py
python trace_eval.py --live
```

`run_lab.py` always uses the offline paths. It does not enable live calls when
these variables happen to exist. Live provider behavior has not been validated
by running the fixture tests. The tool adapter is exercised with a scripted
client implementing the SDK's response interface.

## Follow the articles

- [Agent evaluation](https://notes.muthu.co/2026/02/agent-evaluation-and-benchmarking-for-measuring-what-matters/)
- [MCTS](https://notes.muthu.co/2025/10/monte-carlo-tree-search-from-games-to-llms/)
- [Distillation](https://notes.muthu.co/2026/02/knowledge-distillation-teaching-smaller-agents-from-larger-ones/)
- [Verification loops](https://notes.muthu.co/2025/11/verification-and-validation-loops-for-agent-reliability-through-runtime-checks/)
- [LangGraph debate](https://notes.muthu.co/2025/10/building-a-multi-agent-debate-system-with-langgraph/)
- [DeepEval](https://notes.muthu.co/2025/12/a-practical-guide-to-evaluating-your-ai-agents-with-deepeval/)
- [Communication protocols](https://notes.muthu.co/2025/07/ai-agent-communication-protocols-mcp-acp-a2a-and-anp/)
- [Claude Code worktrees](https://notes.muthu.co/2026/02/the-complete-guide-to-git-worktrees-with-claude-code/)

## Deliberate limits

The local order store is a fixture. The refund ledger records a local financial
operation and does not call a payment provider. Its transaction cannot make a
remote provider call atomic; that requires an appropriate provider idempotency
contract and recovery design. The router's labels are synthetic unless you run
its live collector. The MCTS task is single-player and small enough to enumerate.
The debate fixture repeats recorded arguments so that graph behavior is clear.

The tests check these boundaries. They do not turn a tutorial into a production
payment system or establish an LLM success rate.

`REFERENCE_RESULTS.json` records the deterministic comparison and stress-test
outputs captured for the articles. Re-run the lab to produce your own logs.
The archive includes a SHA-256 manifest so its files can be checked against the
packaged source. Maintainers can rebuild the archive with `python build_agent_lab.py`
from the blog repository; add `--results PATH/TO/report.json --figures` to update
the reference results and charts from a successful run (requires matplotlib).
