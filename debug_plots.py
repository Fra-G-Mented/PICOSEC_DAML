import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SPLITS = ('train', 'val', 'test')
SPLIT_COLORS = {'train': 'steelblue', 'val': 'darkorange', 'test': 'green'}



def plot_waveform_examples(splits, output_dir, n=5):
    """
    Produce n plot per train-val-test dataset delle waveform con le rispettive feature
    """
    debug_dir = os.path.join(output_dir, 'debug')
    os.makedirs(debug_dir, exist_ok=True)
    names = [str(x) for x in splits['feature_names']]

    for split in SPLITS:
        X   = splits[f'X_{split}_n']
        eid = splits[f'eid_{split}']
        feat = splits[f'feat_{split}_raw']
        for i in range(n):  #codice adattato
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(X[i], marker='o', ms=2.5, lw=0.6, color='steelblue')

            txt = f"eventID = {int(eid[i])}\n" + "\n".join(
                f"{nm:>10s} = {feat[i, j]:.4g}" for j, nm in enumerate(names))
            ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha='right', va='top',
                    fontsize=8, family='monospace',
                    bbox=dict(boxstyle='round', fc='white', alpha=0.8))

            ax.set_xlabel('Sample')
            ax.set_ylabel('Normalized amplitude')
            ax.set_title(f'{split} example {i}  (eventID {int(eid[i])})')
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(debug_dir, f'debug_wf_{split}_{i}.png'), dpi=150)
            plt.close(fig)

    print("Waveform debug plots saved")


def plot_feature_distributions(splits, output_dir):
    """Istogrammi normalizzati delle feature per train/val/test"""
    debug_dir = os.path.join(output_dir, 'debug')
    os.makedirs(debug_dir, exist_ok=True)
    names = [str(x) for x in splits['feature_names']]
    nf = len(names)
    ncols = 4
    nrows = int(np.ceil(nf / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for j, nm in enumerate(names):
        ax = axes[j]
        allv = np.concatenate([splits[f'feat_{s}_raw'][:, j] for s in SPLITS])
        lo, hi = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
        if lo == hi:
            lo, hi = allv.min(), allv.max() + 1e-9
        bins = np.linspace(lo, hi, 60)
        for s in SPLITS:
            ax.hist(splits[f'feat_{s}_raw'][:, j], bins=bins, density=True,
                    histtype='step', color=SPLIT_COLORS[s], label=s)
        ax.set_title(nm)
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(fontsize=8)

    for k in range(nf, len(axes)):
        axes[k].axis('off')

    fig.tight_layout()
    fig.savefig(os.path.join(debug_dir, 'debug_feature_distributions.png'), dpi=150)
    plt.close(fig)
    print("Feature distribution plot saved.")


def plot_feature_correlations(splits, output_dir):
    """
    Correlazioni di charge/rise_time/slew_rate vs amplitude
    e target vs rise_time.
    """
    debug_dir = os.path.join(output_dir, 'debug')
    os.makedirs(debug_dir, exist_ok=True)
    names = [str(x) for x in splits['feature_names']]
    idx = {nm: i for i, nm in enumerate(names)}
    feat = np.concatenate([splits[f'feat_{s}_raw'] for s in SPLITS], axis=0)
    y    = np.concatenate([splits[f'y_{s}'] for s in SPLITS], axis=0)

    #codice adattato
    # (x_name, y_name, x_values, y_values, y_label) — None x_name means use the target on y
    panels = []
    for xa, yb in [('amplitude', 'charge'), ('amplitude', 'rise_time'), ('amplitude', 'slew_rate')]:
        if xa in idx and yb in idx:
            panels.append((xa, yb, feat[:, idx[xa]], feat[:, idx[yb]]))
    if 'rise_time' in idx:
        panels.append(('rise_time', 'target (y)', feat[:, idx['rise_time']], y))

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5))
    axes = np.atleast_1d(axes)
    for ax, (xlabel, ylabel, xv, yv) in zip(axes, panels):
        hb = ax.hexbin(xv, yv, gridsize=60, bins='log', cmap='viridis')
        fig.colorbar(hb, ax=ax, label='log10(count)')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} vs {xlabel}')
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(debug_dir, 'debug_feature_correlations.png'), dpi=150)
    plt.close(fig)
    print("Feature correlation plot saved.")


def make_debug_plots(splits, output_dir, n_waveforms=5):
    """Produce debug plot per vedere la consistenza dei dati"""
    plot_waveform_examples(splits, output_dir, n=n_waveforms)
    plot_feature_distributions(splits, output_dir)
    plot_feature_correlations(splits, output_dir)


def std_in_bins(x, res, edges, min_count=10): #analogo a binned mean (codice adattato)
    centres, std = [], []
    idx = np.digitize(x, edges)
    for b in range(1, len(edges)):
        m = idx == b
        if int(m.sum()) >= min_count:
            centres.append(0.5 * (edges[b - 1] + edges[b]))
            std.append(float(np.std(res[m])))
    return np.array(centres), np.array(std)


def plot_resolution_vs_features(res_cfd_ps, res_ml_ps, feat_raw, feature_names, output_dir, nbins=15):
    """
    RMS_SAT in funzione di carica e ampiezza sia per CFD che per ML
    """
    names = [str(x) for x in feature_names]
    idx = {nm: i for i, nm in enumerate(names)}
    panels = [p for p in ('amplitude', 'charge') if p in idx]

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5))
    axes = np.atleast_1d(axes)
    for ax, nm in zip(axes, panels):
        x = feat_raw[:, idx[nm]]
        edges = np.unique(np.percentile(x, np.linspace(0, 100, nbins + 1)))
        cx_c, std_c = std_in_bins(x, res_cfd_ps, edges)
        cx_m, std_m = std_in_bins(x, res_ml_ps, edges)
        ax.plot(cx_c, std_c, 'o-', color='steelblue', label='CFD')
        ax.plot(cx_m, std_m, 's-', color='tomato', label='ML')
        ax.set_xlabel(nm)
        ax.set_ylabel('Time resolution std (ps)')
        ax.set_title(f'Resolution vs {nm}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'resolution_vs_features.png'), dpi=150)
    plt.close(fig)
    print("Resolution-vs-features plot saved.")
