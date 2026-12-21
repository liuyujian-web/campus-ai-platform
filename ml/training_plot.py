"""Plot already recorded training states; never load datasets or train models."""
import math


def history_from_report(report):
    """Reject failed, incomplete or nonfinite traces before plotting."""
    try:
        analysis = report['analysis']
        epochs = analysis['completed_updates']
        history = analysis['history']
        if (report['ok'] is not True or analysis['scope'] != 'training rows only'
                or type(epochs) is not int or epochs < 1
                or not isinstance(history, list) or len(history) != epochs + 1):
            raise ValueError
        for epoch, row in enumerate(history):
            if type(row['epoch']) is not int or row['epoch'] != epoch:
                raise ValueError
            for field in ('objective', 'weight_gradient_l2', 'bias_gradient_l2'):
                value = row[field]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError
        return history
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Expected a successful, complete training-only history with finite nonnegative values.') from error


def plot_training_report(report, output):
    history = history_from_report(report)
    # Optional import keeps Matplotlib out of core training/server dependencies.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    epochs = [row['epoch'] for row in history]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10}):
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
        try:
            axes[0].plot(epochs, [row['objective'] for row in history], color='#2563eb', linewidth=2)
            axes[0].set(title='Training objective', xlabel='Completed updates',
                        ylabel='Mean cross-entropy + L2 penalty')
            for field, label, color in (('weight_gradient_l2', 'Weights', '#2563eb'),
                                        ('bias_gradient_l2', 'Bias', '#d97706')):
                axes[1].plot(epochs, [row[field] for row in history], label=label, color=color, linewidth=1.8)
            axes[1].set(title='Training gradient norms', xlabel='Completed updates', ylabel='L2 norm (linear scale)')
            axes[1].set_ylim(bottom=0)
            axes[1].legend(frameon=False)
            for axis in axes:
                axis.grid(alpha=0.2)
                axis.spines[['top', 'right']].set_visible(False)
            config = report['analysis']['config']
            figure.suptitle(f"Logistic regression | train only | lr={config['lr']}, L2={config['l2']}")
            figure.savefig(output, dpi=160)
        finally:
            plt.close(figure)
