"""Plot measured V397 points, preserving the experiment populations and budgets."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'docs/v397_root_cause'
SOURCES = {}


def read(case):
    matches = list((HERE / 'evidence').rglob(case + '.json'))
    assert len(matches) == 1, case
    path = matches[0]
    SOURCES[case] = {'path': path.relative_to(HERE.parents[1]).as_posix(),
                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    data = json.loads(path.read_text())
    assert data['strict_fp32'] and data['args']['seed'] == 44
    return data['trajectory']


def curve(ax, case, label, field='tanh099_pct_active', **style):
    rows = read(case)
    ax.plot([r['update'] for r in rows], [r[field] for r in rows],
            marker='o', markersize=3, linewidth=1.7, label=label, **style)


def finish(fig, name):
    for ax in fig.axes:
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
        ax.set_xlabel('Critic updates')
    fig.savefig(OUT / (name + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    ax = axes[0, 0]
    for case, label in [
        ('CPU_OFFLINE_BASELINE_1000', 'Baseline'),
        ('CPU_OFFLINE_HIDDEN_BATCHNORM_1000', 'Actor hidden BatchNorm'),
        ('CPU_CAUSAL_TORCHRL_SAFETANH_1000', 'TorchRL SafeTanh'),
        ('CPU_OFFLINE_L2_100_CONTROL_1000', 'Pre-tanh L2 = 100')]:
        curve(ax, case, label)
    ax.set_title('CPU: same 512-transition replay, 1,000 updates')
    ax = axes[0, 1]
    for case, label in [
        ('CPU_OFFLINE_FEATURE_NORM_STRESS_10000', 'Feature norm'),
        ('CPU_OFFLINE_NORM_L2_01_STRESS_10000', 'Feature norm + L2 = 0.1'),
        ('CPU_OFFLINE_NORM_L2_20_STRESS_10000', 'Feature norm + L2 = 20'),
        ('CPU_OFFLINE_HIDDEN_BATCHNORM_L2_20_STRESS_10000', 'Hidden BN + L2 = 20')]:
        curve(ax, case, label)
    ax.set_title('CPU: normalization needs a longer stress test')
    ax = axes[1, 0]
    curve(ax, 'GPU_OFFLINE_BASELINE_1000', 'Baseline')
    curve(ax, 'GPU_OFFLINE_HIDDEN_BATCHNORM_1000', 'Actor hidden BatchNorm')
    ax.set_title('RTX 3060 learner: same replay, 1,000 updates')
    ax = axes[1, 1]
    curve(ax, 'GPU_OFFLINE_L2_100_CONTROL_STRESS_10000', 'L2 = 100; no BN', 'abs_z_max')
    curve(ax, 'GPU_OFFLINE_HIDDEN_BATCHNORM_L2_100_STRESS_10000',
          'Hidden BN + L2 = 100', 'abs_z_max')
    ax.axhline(2.6466524123622457, color='#a02020', linestyle='--',
               linewidth=1.2, label='abs(tanh(z)) = 0.99 threshold')
    ax.set_title('RTX 3060: 10,000 updates, maximum raw logit')
    ax.set_ylabel('Maximum |z|')
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.set_ylabel('Active learned values with |tanh(z)| > 0.99 (%)')
        ax.set_ylim(-2, 102)
    fig.suptitle('V397 measured ablations — seed 44, FP32, batch 128', fontsize=15)
    fig.supxlabel('Markers are recorded checkpoints, not every training update. '
                  'These runs do not establish convergence or multi-seed superiority.', fontsize=9)
    finish(fig, 'V397_SATURATION_ABLATIONS')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for case, label in [('CPU_CAUSAL_BASELINE_GRADIENT_1000', 'Baseline'),
                        ('CPU_CAUSAL_L2_100_GRADIENT_1000', 'Pre-tanh L2 = 100')]:
        rows = read(case)
        axes[0].plot([r['update'] for r in rows],
                     [r['penultimate_feature_norm']['mean'] for r in rows],
                     marker='o', markersize=3, label=label)
        axes[1].plot([r['update'] for r in rows], [r['abs_z_max'] for r in rows],
                     marker='o', markersize=3, label=label)
    axes[0].set_title('Penultimate feature growth')
    axes[0].set_ylabel('Mean L2 norm across the fixed replay')
    axes[1].set_title('Raw actor logits before tanh')
    axes[1].set_ylabel('Maximum |z| across the fixed replay')
    axes[1].axhline(2.6466524123622457, color='#a02020', linestyle='--',
                    label='0.99 saturation threshold')
    fig.suptitle('CPU mechanism check — same replay and seed; diagnostic hooks preserve all previous values', fontsize=12)
    finish(fig, 'V397_FEATURE_AND_LOGIT_GROWTH')
    (OUT / 'PLOT_INPUTS_V397.json').write_text(json.dumps({
        'schema': 'V397_PLOT_SOURCE_PROVENANCE', 'sources': SOURCES,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'interpretation': 'Lines join measured checkpoints only. No interpolation is an additional experiment.'
    }, indent=2) + '\n')
    print(json.dumps({'plots': 4, 'source_experiments': len(SOURCES), 'output': str(OUT)}))


if __name__ == '__main__':
    main()
