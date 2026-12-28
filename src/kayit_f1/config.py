"""5 saniyelik kayıtlarda korna tanıma deneyinin ayarları."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ESC = DATA / "ESC-50"
OUT = ROOT / "results_5sn"
MODEL = ROOT / "models" / "korna_5sn_modeli.joblib"
FS = 16_000
