import os

# Cartelle e file
H5_DIR     = "./DATI" #cartella con file h5
MAT_FILE   = "./DATI/Run123-pad24-t-mcp-t-dut.mat" #file matlab con dati preprocessati
OUTPUT_DIR = "output"
H5_PREFIX = "Run123-pad24-multipad-metallic-MM_part" #nome file h5
N_PARTS   = 26  # numeri da 01 a 26

# Parametri Waveform 
N_SAMPLES  = 10002  # sample per waveform
N_BASELINE = 1000   # samples da usare per la baseline (circa 100 ns)
N_PRE  = 15 #sample prima di t_CFD
N_POST = 100-N_PRE #sample dopo t_CFD
N_CROP = N_PRE + N_POST #numero totale sample della finestra di cropping

# Percentuali split 
TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.15
TEST_FRAC   = 0.15
RANDOM_SEED = 42

# Parametri modello
BATCH_SIZE  = 256
MAX_EPOCHS  = 200
LR_INITIAL  = 5e-4
LR_FACTOR   = 0.5   # reduction factor per aggiornare LR
LR_PATIENCE = 5    # epoche da aspettare prima di ridurre LR
ES_PATIENCE = 20    # epoche da aspettare prima di early stopping
L2_REG      = 1e-3  # regularization sui Dense layers
DROPOUT_S   = 0.05  # Dropout per convolutional layers
DROPOUT_1   = 0.2   # Dropout per Dense layer
DROPOUT_2   = 0.2   # Dropout per Dense layer o per Flatten
GAUSS_NOISE = 0.01  # Noise gaussiano sulle waveform (0.01 è 1% della std globale: 55 mV --> noise: 5 mV)

LOAD_SPLITS = True #mettere a True se si vogliono usare i dati già croppati e processati
LOAD_MODEL  = False #mettere a True se si vuole caricare il modello da best_model.keras
MAKE_DEBUG_PLOTS = False #mettere True per avere i plot sui dati di splits

# Modello
MODEL_TYPE = 'mlp' # 'cnn' --> model.py ,  'mlp' --> model2.py