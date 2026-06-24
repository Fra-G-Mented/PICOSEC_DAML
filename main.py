import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

import config
from data_utils import load_mat_file, load_h5_files, prepare_splits, save_splits, load_splits
from model import build_model as build_cnn
from model2 import build_model as build_mlp
from debug_plots import make_debug_plots, plot_resolution_vs_features


def save_results_mat(res_ml_ps, event_ids, output_dir, filename='ml_results2.mat'):
    """Salva SAT_ML e eventIDs in un file .mat"""
    out_path = os.path.join(output_dir, filename)
    scipy.io.savemat(out_path, {
        'res_ML_ps':  res_ml_ps.astype(np.float64),
        'event_ids': event_ids.astype(np.int64),
    })
    print("ML results saved")


def train_model(model, splits, cfg):
    callbacks = [
        EarlyStopping(
            monitor='val_loss', patience=cfg.ES_PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=cfg.LR_FACTOR,
            patience=cfg.LR_PATIENCE, min_lr=1e-7, verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(cfg.OUTPUT_DIR, 'best_model.keras'),
            monitor='val_loss', save_best_only=True, verbose=1
        ),
    ]

    if cfg.MODEL_TYPE == 'mlp':
        x_train = splits['feat_train_n']
        x_val = splits['feat_val_n']
    else:
        x_train = {
        'waveform_input': splits['X_train_n'][..., np.newaxis], # nuova dimensione per i filtri
        'amp_input':      splits['amp_train_n'],
        }
        x_val = {
        'waveform_input': splits['X_val_n'][..., np.newaxis], 
        'amp_input':      splits['amp_val_n'],
        }

    y_train = splits['y_train']
    y_val = splits['y_val']

    history = model.fit(
        x=x_train,
        y=y_train,
        validation_data=(
            x_val,
            y_val,
        ),
        batch_size=cfg.BATCH_SIZE,
        epochs=cfg.MAX_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    return history


def evaluate(model, splits, history, cfg):

    if cfg.MODEL_TYPE == 'mlp':
        x_test = splits['feat_test_n']
    else:
        x_test = {
        'waveform_input': splits['X_test_n'][..., np.newaxis], 
        'amp_input':      splits['amp_test_n'],
        }
    
    r_pred = model.predict(
        x_test,
        batch_size=cfg.BATCH_SIZE,
    ).flatten()

    y_test = splits['y_test']

    # CHECK VELOCE
    
    n = 10 
    y_true = y_test[:n]

    print(f"First {n} predictions and respective targets")

    for i in range(n):
        print(f"i={i} | pred={r_pred[i]:.6e} | true={y_true[i]:.6e}")
    
    # Calcolo dei SAT
    res_ML_ps  = y_test - r_pred
    res_CFD_ps = y_test

    # RMS_SAT vs amplitude e charge sia per CFD che per ML
    plot_resolution_vs_features(res_CFD_ps, res_ML_ps, splits['feat_test_raw'],splits['feature_names'], cfg.OUTPUT_DIR)

    # RMS_SAT globali
    sigma_cfd_std   = float(np.std(res_CFD_ps))
    sigma_ml_std    = float(np.std(res_ML_ps))

    # IL FIT CON DOPPIA GAUSSIANA LO FACCIO DIRETTAMENTE IN MATLAB PERCHE' QUI NON E' AFFIDABILE

    imp_std   = (sigma_cfd_std   - sigma_ml_std)   / sigma_cfd_std   * 100

    header = f"{'':>12}{'CFD':>12}{'ML':>12}{'Improvement':>16}"
    print(header)
    print(f"{'sigma_std  (ps)':<12}{sigma_cfd_std:>12.1f}{sigma_ml_std:>12.1f}{imp_std:>15.1f}%")

    # Training history 
    if history is None:
        print("Loaded model")
    else:
        epochs_trained = len(history.history['loss'])
        best_epoch = int(np.argmin(history.history['val_loss'])) + 1  # 1-based

        loss_vals     = history.history['loss']
        val_loss_vals = history.history['val_loss']
        mae_vals      = history.history['mae']
        val_mae_vals  = history.history['val_mae']
        epoch_range   = range(1, epochs_trained + 1)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        for ax, train_vals, val_vals, ylabel in [
            (axes[0], loss_vals, val_loss_vals, 'MSE Loss'),
            (axes[1], mae_vals,  val_mae_vals,  'MAE (s)'),
        ]:
            ax.plot(epoch_range, train_vals, label='train')
            ax.plot(epoch_range, val_vals,   label='val')
            ax.axvline(best_epoch, color='gray', linestyle='--', label=f'best epoch {best_epoch}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(cfg.OUTPUT_DIR, 'training_history.png'), dpi=150)
        plt.close(fig)


    # Scatter plot per vedere la qualità della regressione (codice adattato)
    true_corr_ps = y_test   
    pred_corr_ps = r_pred   

    from scipy.stats import pearsonr
    r_val, _ = pearsonr(true_corr_ps, pred_corr_ps)
    r2 = r_val ** 2

    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(true_corr_ps, pred_corr_ps, gridsize=80, bins='log', cmap='viridis')
    fig.colorbar(hb, ax=ax, label='log10(count)')

    lim = max(abs(true_corr_ps).max(), abs(pred_corr_ps).max())
    ax.plot([-lim, lim], [-lim, lim], 'r--', lw=1.5, label=f'y=x  (R²={r2:.3f})')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('True correction (ps)')
    ax.set_ylabel('Predicted correction (ps)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.OUTPUT_DIR, 'residuals_scatter.png'), dpi=150)
    plt.close(fig)

    # Timewalk plots
    feat_raw   = splits['feat_test_raw']
    feat_names = list(splits['feature_names'])
    name_to_col = {str(n): i for i, n in enumerate(feat_names)}

    def binned_mean(xv, yv, nbins=40): # codice adattato
        edges = np.linspace(np.percentile(xv, 1), np.percentile(xv, 99), nbins + 1)
        idx = np.digitize(xv, edges)
        centres, means = [], []
        for b in range(1, nbins + 1):
            m = idx == b
            if m.sum() > 5: #almeno 5 elementi per fare una media sensata
                centres.append(0.5 * (edges[b - 1] + edges[b]))
                means.append(yv[m].mean())
        return np.array(centres), np.array(means)
    
    xv = feat_raw[:, name_to_col['charge']]
    fig, ax = plt.subplots(figsize=(6, 5))

    hb = ax.hexbin(xv, y_test, gridsize=60, bins='log', cmap='Blues')

    # Binned mean del target
    cx, cy = binned_mean(xv, y_test)

    # Binned mean della predizione
    px, py = binned_mean(xv, r_pred)

    ax.plot(cx, cy, 'k-', lw=2, label='true (binned mean)')
    ax.plot(px, py, 'r--', lw=2, label='pred (binned mean)')

    ax.set_xlabel('charge')
    ax.set_ylabel('Correction (ps)')
    ax.set_title('Correction vs charge')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(cfg.OUTPUT_DIR, 'charge_correlation.png'),dpi=150)
    plt.close(fig)

    # Salva SAT_ML e eventIDs in un file MATLAB
    save_results_mat(res_ML_ps, splits['eid_test'], cfg.OUTPUT_DIR)


def main():

    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True) 

    #uso "os" così vede lui se lo sto lanciando da Linux o da Windows e adatta gli slash
    model_path  = os.path.join(config.OUTPUT_DIR, 'best_model.keras') 

    # Preprocessamento dei dati e splitting
    if config.LOAD_SPLITS:
        splits = load_splits(config.OUTPUT_DIR)
    else:
        mat_dict = load_mat_file(config.MAT_FILE)
        X_crop, features, t_dut_arr, t_mcp_arr, event_ids = load_h5_files(config.H5_DIR, config.H5_PREFIX, config.N_PARTS, mat_dict, config)
        splits = prepare_splits(X_crop, features, t_dut_arr, t_mcp_arr, event_ids, config)
        del X_crop
        save_splits(splits, config.OUTPUT_DIR)

    # Studio dei dati splittati
    if config.MAKE_DEBUG_PLOTS:
        make_debug_plots(splits, config.OUTPUT_DIR)


    # Costruzione modello
    if not config.LOAD_MODEL:
        if config.MODEL_TYPE == 'mlp':
            n_features = splits['feat_train_n'].shape[1]
            model = build_mlp(n_features, config.L2_REG, config.DROPOUT_1, config.DROPOUT_2)
        else:
            model = build_cnn(config.N_CROP, config.L2_REG, config.DROPOUT_1, config.DROPOUT_2, config.GAUSS_NOISE, config.DROPOUT_S)

        model.compile(
            optimizer=Adam(learning_rate=config.LR_INITIAL),
            loss= 'mse',
            metrics=['mae'],
        )

    # Allenamento
    if config.LOAD_MODEL:
        print("Loading existing model")
        model = tf.keras.models.load_model(model_path)
        history = None
    else:
        history = train_model(model, splits, config)

    # Risultati
    evaluate(model, splits, history, config) 


if __name__ == '__main__':
    main()

