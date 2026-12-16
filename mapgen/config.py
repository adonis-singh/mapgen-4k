import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded .osz + metadata json
CACHE = DATA / "cache"      # per-mapset mel .npy + per-chart notes .npz
MODEL_ROOT = Path(os.environ.get("AI_MODELS_ROOT", Path.home() / "models")).expanduser()
RUNS = MODEL_ROOT / "mapgen" / "runs"

# audio / features
SR = 44100
HOP = 441                   # exactly 100 frames per second
FPS = SR // HOP
N_MELS = 80
N_FFTS = (1024, 2048, 4096)
FMIN = 27.5
FMAX = 16000.0

# placement model
P_DIM = 512
P_LAYERS = 8
P_HEADS = 8
P_CHUNK = 1024              # frames per training example (~10.2s)

# pattern model
T_DIM = 512
T_LAYERS = 8
T_HEADS = 8
T_CHUNK = 256               # events per training example
AUDIO_CTX = 8               # mel frames each side of an event

# dt bucketing (ms), log-spaced
DT_BUCKETS = 32
DT_MIN_MS = 15.0
DT_MAX_MS = 2000.0

MAX_STARS = 10.0
