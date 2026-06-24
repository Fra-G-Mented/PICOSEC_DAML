import os
import numpy as np
import h5py
import scipy.io
from sklearn.model_selection import train_test_split


CFD_FRACTIONS = (0.2, 0.3, 0.5, 0.7, 0.9) #frazioni estratte con CFD

# feature estratte per MLP
FEATURE_NAMES = ['amplitude', 'charge', 'rise_time', 'slew_rate','cfd_d1', 'cfd_d2', 'cfd_d3', 'cfd_d4']


def cfd_extractor(crop, level, peak_idx):
    """
    Algoritmo di CFD con interpolazione lineare
    """
    for k in range(peak_idx, 0, -1):
        if crop[k - 1] < level <= crop[k]:
            denom = crop[k] - crop[k - 1]
            frac = (level - crop[k - 1]) / denom if denom != 0 else 0.0
            return (k - 1) + frac
    return 0.0


def extract_features(crop, dt_ps):
    """
    Estrae features dalle waveform croppate, si prende ampiezza, carica (integrale della wf),
    rise-time, slew rate e differenze tra tempi CFD
    """
    amp = float(np.max(crop))
    peak_idx = int(np.argmax(crop))
    charge = float(np.sum(crop)) * dt_ps

    # Rise time tra il 10% e il 90%
    c10 = cfd_extractor(crop, 0.10 * amp, peak_idx)
    c90 = cfd_extractor(crop, 0.90 * amp, peak_idx)
    rise_time = (c90 - c10) * dt_ps

    # Slew rate definito come il massimo della derivata del leading edge
    slew_rate = float(np.max(np.diff(crop[:peak_idx + 1]))) / dt_ps

    # Estrazione di frazioni multiple di CFD 
    crossings = [cfd_extractor(crop, fr * amp, peak_idx) for fr in CFD_FRACTIONS]
    diffs = [(crossings[i + 1] - crossings[i]) * dt_ps for i in range(len(crossings) - 1)] #le differenze codificano la forma

    return np.array([amp, charge, rise_time, slew_rate, *diffs], dtype=np.float32)


def load_mat_file(mat_path: str) -> dict:
    """
    Dal file matlab ritorna un dict così: {event_id: t_dut, t_mcp}
    """
    mat = scipy.io.loadmat(mat_path)
    event_ids = mat['eventIDs'].flatten().astype(np.int64)
    t_dut = mat['time_dut'].flatten().astype(np.float64) * 1e-9  # ns --> s
    t_mcp = mat['time_mcp'].flatten().astype(np.float64) * 1e-9  # ns --> s

    dd = {eid: (td, tm) for eid, td, tm in zip(event_ids, t_dut, t_mcp)}
    return dd


def load_h5_files(h5_dir: str, prefix: str, n_parts: int, mat_dict: dict, config):
    """
    Prende i file h5 contenenti le waveform, matcha gli eventID con quelli del file matlab.
    Dopo processa le waveform, le croppa, estrae le feature e ritorna una matrice con le
    wf croppate (X_crop), la matrice delle feature (features), gli eventId matchati e i
    rispettivi t_dut e t_mcp
    """
    crops_list = []
    feats_list = []
    t_dut_list = []
    t_mcp_list = []
    event_ids_list = []
    time_vector = None
    n_removed_total = 0
    mat_ids = np.array(list(mat_dict.keys()), dtype=np.int64)

    for i in range(1, n_parts + 1):
        filename = f"{prefix}{i:02d}.h5"
        filepath = os.path.join(h5_dir, filename)


        with h5py.File(filepath, 'r') as f:
            event_ids_file = f['eventID'][()].flatten().astype(np.int64)
            file_time_vector = f['time_vector'][()].flatten().astype(np.float64)

            #prende il time_vector solo dal primo file, tanto gli altri sono uguali
            if time_vector is None:
                time_vector = file_time_vector

            matched_indices = np.where(np.isin(event_ids_file, mat_ids))[0]

            if len(matched_indices) == 0:
                continue

            #dalla matrice estrae le waveform con eventID matchato a quello di matlab
            voltages_matched = f['voltages'][matched_indices, :].astype(np.float32)

        matched_eids = event_ids_file[matched_indices]
        t_dut_file = np.array([mat_dict[eid][0] for eid in matched_eids], dtype=np.float64)
        t_mcp_file = np.array([mat_dict[eid][1] for eid in matched_eids], dtype=np.float64)

        #le waveform sono processate, croppate e si vede quelle da escludere eventualmente + estrazione feature
        crops, feats, keep = crop_and_process(voltages_matched, t_dut_file, time_vector, config)
        del voltages_matched  # svuota la RAM

        n_removed_total += int((~keep).sum())
        crops_list.append(crops)
        feats_list.append(feats)
        t_dut_list.append(t_dut_file[keep])
        t_mcp_list.append(t_mcp_file[keep])
        event_ids_list.append(matched_eids[keep])

    X_crop        = np.concatenate(crops_list,      axis=0)
    features      = np.concatenate(feats_list,      axis=0)
    t_dut_arr     = np.concatenate(t_dut_list).astype(np.float64)
    t_mcp_arr     = np.concatenate(t_mcp_list).astype(np.float64)
    event_ids_out = np.concatenate(event_ids_list).astype(np.int64)

    n_mat      = len(mat_dict)
    n_matched  = len(event_ids_out)
    match_rate = 100.0 * n_matched / n_mat if n_mat > 0 else 0.0
    print(f"Total events in MAT file            : {n_mat}")
    print(f"Total matched events                : {n_matched}")
    print(f"Match rate                          : {match_rate:.1f}%")
    print(f"Events removed (boundary violation) : {n_removed_total}")

    return X_crop, features, t_dut_arr, t_mcp_arr, event_ids_out


def process_wf(raw, t_dut, t0, dt, config):
    """
    Inverte, sottrae la baseline, croppa le singole waveform e poi estrae le features.
    Restituisce l'array della waveform croppata e l'array di feature
    """
    wf = -np.asarray(raw, dtype=np.float64)
    wf -= np.median(wf[:config.N_BASELINE])

    cfd_idx = int(round((t_dut - t0) / dt))

    if cfd_idx - config.N_PRE < 0 or cfd_idx + config.N_POST > config.N_SAMPLES: #se è fuori è probabilmente noise
        return None

    crop = wf[cfd_idx - config.N_PRE: cfd_idx + config.N_POST].astype(np.float32)
    features = extract_features(crop, dt * 1e12)  # dt in ps così le feature sono già in ps

    if features[2] > 950 or features[2] < 600: #se il rise time è fuori da questo range è probabilmente segnale spurio
        return None
    
    return crop, features


def crop_and_process(voltages, t_dut_file, time_vector, config):
    """
    Inverte, sottrae la baseline, croppa e estrae le features per le waveform matchate
    di un file. Ritorna una matrice con waveform croppate, feature e un array che indica 
    gli eventi spuri da escludere
    """
    t0 = time_vector[0]
    dt = time_vector[1] - time_vector[0]
    keep = np.ones(len(t_dut_file), dtype=bool)
    crops = []
    feats = []

    for j in range(len(t_dut_file)):
        result = process_wf(voltages[j], t_dut_file[j], t0, dt, config)
        
        if (result is None) or (t_dut_file[j] > 4e-7): #se una waveform ha doppio segnale o se è noise 
            keep[j] = False
        else:
            crop, feat = result
            crops.append(crop)
            feats.append(feat)

    n_feat = len(FEATURE_NAMES)
    crops_arr = np.stack(crops, axis=0) if crops else np.empty((0, config.N_CROP), dtype=np.float32)
    feats_arr = np.stack(feats, axis=0) if feats else np.empty((0, n_feat), dtype=np.float32)
    return crops_arr, feats_arr, keep



def prepare_splits(X_crop, features, t_dut_arr, t_mcp_arr, event_ids, config):
    """
    Ritorna un dizionario con waveform, feature, ampiezza, eventID e target 
    già scalati e splittati in train,val e test e i parametri di normalizzazione per un check.
    """
    delta_t_raw = (t_mcp_arr - t_dut_arr) * 1e12  # s --> ps

    # Estraggo prima il 70% del train e 30% (val+test)
    (X_train, X_temp, y_raw_train, y_raw_temp, 
     feat_train, feat_temp, eid_train, eid_temp) = train_test_split(
        X_crop, delta_t_raw, features, event_ids,
        test_size=0.30, random_state=config.RANDOM_SEED, shuffle=True
    )
    # Divido val e test (15% e 15%)
    (X_val, X_test, y_raw_val, y_raw_test,
     feat_val, feat_test, eid_val, eid_test) = train_test_split(
        X_temp, y_raw_temp, feat_temp, eid_temp,
        test_size=0.50, random_state=config.RANDOM_SEED, shuffle=True
    )

    # le normalizzazioni sono fatte tutte usando il train dataset come reference
    wf_std    = float(X_train.std())
    mu_offset = float(y_raw_train.mean())  # per togliere l'offset dei cavi

    # Normalizza waveform
    X_train_n = (X_train / wf_std).astype(np.float32)
    X_val_n   = (X_val   / wf_std).astype(np.float32)
    X_test_n  = (X_test  / wf_std).astype(np.float32)

    # Calcola l'ampiezza e la normalizza tra 0 e 1 usando il massimo
    amp_train = np.max(X_train, axis=1).reshape(-1, 1).astype(np.float32)
    amp_val   = np.max(X_val,   axis=1).reshape(-1, 1).astype(np.float32)
    amp_test  = np.max(X_test,  axis=1).reshape(-1, 1).astype(np.float32)
    amp_max_global = float(amp_train.max())
    amp_train_n = (amp_train / amp_max_global).astype(np.float32)
    amp_val_n   = (amp_val   / amp_max_global).astype(np.float32)
    amp_test_n  = (amp_test  / amp_max_global).astype(np.float32)

    # Standard scaling sulle feature estratte
    feat_mean = feat_train.mean(axis=0)
    feat_std  = feat_train.std(axis=0)
    feat_std[feat_std == 0] = 1.0  # per evitare problemi 
    feat_train_n = ((feat_train - feat_mean) / feat_std).astype(np.float32)
    feat_val_n   = ((feat_val   - feat_mean) / feat_std).astype(np.float32)
    feat_test_n  = ((feat_test  - feat_mean) / feat_std).astype(np.float32)

    # Tolgo offset dai target
    y_train = (y_raw_train - mu_offset).astype(np.float32)
    y_val   = (y_raw_val   - mu_offset).astype(np.float32)
    y_test  = (y_raw_test  - mu_offset).astype(np.float32)

    feature_names = np.array(FEATURE_NAMES)

    return {
        #input della CNN
        'X_train_n':     X_train_n,
        'X_val_n':       X_val_n,
        'X_test_n':      X_test_n,
        'amp_train_n':   amp_train_n,
        'amp_val_n':     amp_val_n,
        'amp_test_n':    amp_test_n,
        # input della MLP
        'feat_train_n':  feat_train_n,
        'feat_val_n':    feat_val_n,
        'feat_test_n':   feat_test_n,
        # feature non normalizzate per fare i plot di debug
        'feat_train_raw': feat_train.astype(np.float32),
        'feat_val_raw':   feat_val.astype(np.float32),
        'feat_test_raw':  feat_test.astype(np.float32),
        'feature_names': feature_names,
        'feat_mean':     feat_mean.astype(np.float32),
        'feat_std':      feat_std.astype(np.float32),
        # eventIDs per debug
        'eid_train':     eid_train.astype(np.int64),
        'eid_val':       eid_val.astype(np.int64),
        'eid_test':      eid_test.astype(np.int64),
        #target
        'y_train':       y_train,
        'y_val':         y_val,
        'y_test':        y_test,
        # target raw per debug
        'y_raw_train':   y_raw_train,
        'y_raw_val':     y_raw_val,
        'y_raw_test':    y_raw_test,
        # parametri di normalizzazione
        'mu_offset':     mu_offset,
        'wf_std':        wf_std,
        'amp_max_global': amp_max_global,
    }


def save_splits(splits: dict, output_dir: str) -> None:
    """Salva il dizionario splits come splits.npz in output"""
    path = os.path.join(output_dir, 'splits.npz')
    np.savez(path, **splits)
    print("Splits saved")


def load_splits(output_dir: str) -> dict:
    """
    Carica splits da splits.npz and ritorna il corrispettivo dizionario
    """
    path = os.path.join(output_dir, 'splits.npz')
    data = np.load(path, allow_pickle=True)
    splits = {key: data[key] for key in data.files}

    # np.load usa arrays anche per gli scalari e vanno riconvertiti in float
    for key in ('mu_offset', 'wf_mean', 'wf_std', 'amp_max_global'):
        if key in splits:
            splits[key] = float(splits[key])
    print("Splits loaded")
    return splits
