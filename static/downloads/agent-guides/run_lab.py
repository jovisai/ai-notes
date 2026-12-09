"""Run the article experiments offline and save inspectable results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


SCRIPTS = [
    'evaluate_agent.py', 'tool_agent.py', 'compare_runs.py', 'mcts.py', 'mcts_audit.py',
    'distill_router.py', 'routing_experiment.py', 'validate_agent.py', 'refund_ledger.py',
    'debate.py',
]


def run(output):
    source = Path(__file__).resolve().parent
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1',
                   'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'}
    results = []
    for name in SCRIPTS:
        command = [sys.executable, str(source / name)]
        if name == 'compare_runs.py':
            command.extend(['baseline_runs.json', 'candidate_runs.json'])
        completed = subprocess.run(command, cwd=output, env=environment,
                                   capture_output=True, text=True, timeout=60)
        results.append({'experiment': name, 'exit_code': completed.returncode,
                        'stdout': completed.stdout, 'stderr': completed.stderr})
        print(f"{'PASS' if completed.returncode == 0 else 'FAIL'} {name}")
    completed = subprocess.run([
        sys.executable, '-m', 'pytest', str(source / 'test_lab.py'), '-q',
        '--junitxml=' + str(output / 'tests.xml'),
        '-o', 'cache_dir=' + str(output / '.pytest_cache'),
    ], cwd=output, env=environment, capture_output=True, text=True, timeout=60)
    results.append({'experiment': 'test_lab.py', 'exit_code': completed.returncode,
                    'stdout': completed.stdout, 'stderr': completed.stderr})
    counts = {}
    if (output / 'tests.xml').exists():
        suite = ET.parse(output / 'tests.xml').getroot().find('testsuite')
        if suite is not None:
            counts = {k: int(suite.get(k, '0')) for k in
                      ('tests', 'failures', 'errors', 'skipped')}
    report = {'mode': 'offline fixtures; no provider calls', 'tests': counts,
              'experiments': results}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['Agent reliability lab', '=====================', '',
             report['mode'], '', 'Tests: ' + json.dumps(counts), '']
    for result in results:
        lines.extend([result['experiment'], '-' * len(result['experiment']),
                      'exit_code=' + str(result['exit_code']),
                      result['stdout'].strip(), result['stderr'].strip(), ''])
    (output / 'report.txt').write_text('\n'.join(lines))
    print('Tests:', json.dumps(counts))
    print('Report:', output / 'report.txt')
    return 1 if any(r['exit_code'] != 0 for r in results) else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('lab-results'))
    args = parser.parse_args()
    raise SystemExit(run(args.output))
