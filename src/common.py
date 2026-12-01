from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

# Order follows the ISIC 2018 Task 3 ground-truth columns.
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
MALIGNANT = [CLASSES.index(c) for c in ("MEL", "BCC", "AKIEC")]

SPLIT_SEED = 2026
CACHE_SIZE = 256
IMG_SIZE = 224
