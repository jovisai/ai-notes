#!/usr/bin/env python3
"""Package the article examples; optionally render figures from a real lab run."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'static/downloads/agent-guides'
ARCHIVE = ROOT / 'static/downloads/agent-reliability-lab.zip'


def capture_results(report_path):
    report = json.loads(report_path.read_text())
    if any(row['exit_code'] != 0 for row in report['experiments']):
        raise ValueError('Refusing to publish results from a failed lab run')
    selected = {}
    for name in ['compare_runs.py', 'mcts_audit.py', 'routing_experiment.py']:
        row = next(row for row in report['experiments'] if row['experiment'] == name)
        selected[name] = json.loads(row['stdout'])
    snapshot = {'mode': report['mode'], 'tests': report['tests'], 'results': selected}
    (SOURCE / 'REFERENCE_RESULTS.json').write_text(json.dumps(snapshot, indent=2) + '\n')
    return selected


def figures(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 12,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.spines.bottom': False,
        'text.color': '#26323b', 'axes.labelcolor': '#26323b',
        'xtick.color': '#26323b', 'ytick.color': '#26323b',
        'svg.fonttype': 'none', 'svg.hashsalt': 'agent-reliability-lab',
    })
    directory = ROOT / 'static/images/agent-guides'
    directory.mkdir(parents=True, exist_ok=True)
    rows = results['routing_experiment.py']
    fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
    positions = list(range(len(rows)))
    correct = [r['correct_accepted'] for r in rows]
    wrong = [r['wrong_accepted'] for r in rows]
    escalated = [r['escalated'] for r in rows]
    for values, bottoms, color, label in [
        (correct, [0]*3, '#3e7567', 'Correct local choice'),
        (wrong, correct, '#ad6045', 'Wrong local choice'),
        (escalated, [a+b for a,b in zip(correct, wrong)], '#d6dce0', 'Escalated'),
    ]:
        ax.bar(positions, values, bottom=bottoms, width=.52, color=color, label=label)
        for x, value, bottom in zip(positions, values, bottoms):
            if value:
                ax.text(x, bottom + value/2, str(value), ha='center', va='center',
                        color='#26323b' if label == 'Escalated' else 'white',
                        fontweight='bold')
    ax.set_xticks(positions, [str(r['threshold']) for r in rows])
    ax.set_xlabel('Acceptance threshold')
    ax.set_ylabel('Requests out of 12')
    ax.set_ylim(0, 13)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis='y', color='#e8ebed', zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.19), ncol=2, frameon=False)
    fig.savefig(directory / 'router-coverage.svg', metadata={'Date': None})
    fig.savefig('/tmp/agent-router-coverage.png', dpi=160)
    plt.close(fig)

    rows = results['mcts_audit.py']
    exact = [int(r['random_rollout_success'].split('/')[0]) / 9 for r in rows]
    observed = [r['search_mean_reward'] for r in rows]
    fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
    for offset, values, color, label in [
        (-.18, exact, '#9baab4', 'Uniform random (exact)'),
        (.18, observed, '#3e7567', 'Adaptive MCTS (observed)'),
    ]:
        x = [i + offset for i in range(3)]
        ax.bar(x, values, width=.32, color=color, label=label)
        for pos, value in zip(x, values):
            ax.text(pos, value + .025, f'{value:.1%}', ha='center', va='bottom', fontsize=11)
    ax.set_xticks(range(3), ['Add 1', 'Add 2', 'Add 3'])
    ax.set_xlabel('First action')
    ax.set_ylabel('Mean reward')
    ax.set_ylim(0, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', color='#e8ebed')
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.2), frameon=False)
    fig.savefig(directory / 'mcts-policies.svg', metadata={'Date': None})
    fig.savefig('/tmp/agent-mcts-policies.png', dpi=160)
    plt.close(fig)


def package():
    files = sorted(p for p in SOURCE.iterdir() if p.is_file()
                   and (p.suffix in {'.py', '.txt', '.md', '.json'} or p.name == '.gitignore'))
    manifest = {'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    with zipfile.ZipFile(ARCHIVE, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in [(p.name, p.read_bytes()) for p in files] + [
            ('manifest.json', (json.dumps(manifest, indent=2) + '\n').encode())
        ]:
            info = zipfile.ZipInfo('agent-reliability-lab/' + name, date_time=(2026, 12, 9, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    print(f'{ARCHIVE}: {len(files) + 1} files, {ARCHIVE.stat().st_size:,} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, help='A successful run_lab.py report.json')
    parser.add_argument('--figures', action='store_true', help='Requires matplotlib and --results')
    args = parser.parse_args()
    if args.figures and not args.results:
        parser.error('--figures requires --results')
    if args.results:
        results = capture_results(args.results)
        if args.figures:
            figures(results)
    package()
