"""Render all 60 saved K-Means SSE traces without reading data or fitting."""
from ml.cluster_snapshot import validate_cluster_snapshot


def plot_cluster_grid(report, output):
    analysis = validate_cluster_snapshot(report)
    # Optional dependency: never imported by training or server entry points.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9}):
        figure, axes = plt.subplots(3, 4, figsize=(15, 10.5), layout='constrained')
        try:
            for axis, group in zip(axes.flat, analysis['groups']):
                for row in analysis['results']:
                    if row['group_id'] != group['group_id']:
                        continue
                    history = row['diagnostics']['history']
                    axis.plot([point['iteration'] for point in history],
                              [point['inertia'] for point in history],
                              label=f"seed {row['seed']}", linewidth=1.6, marker='.', markersize=3)
                axis.set(title=f"{group['group_id']} | {group['init']} | k={group['k']}",
                         xlabel='Completed updates', ylabel='SSE (linear scale)')
                axis.set_ylim(bottom=0)
                axis.xaxis.set_major_locator(MaxNLocator(integer=True))
                axis.grid(alpha=.2)
                axis.spines[['top', 'right']].set_visible(False)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            figure.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False)
            figure.suptitle('K-Means | all 60 saved traces | initialization at update 0\n'
                            'All-interaction descriptive fit; independent axis limits; no new training', fontsize=13)
            figure.savefig(output, dpi=160)
        finally:
            plt.close(figure)
