"""Proje genelindeki yollar ve sabitler. Tüm scriptler veri yolunu buradan okur."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "amazon_delivery_dataset"
TRAIN_INPUTS = DATA_DIR / "almrrc2021-data-training" / "model_build_inputs"
SEED = 42
