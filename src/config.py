"""Projenin ortak ayarları. Yolları ve parametreleri buradan değiştirin."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# ESC-50 veri setinin yolu (README'deki indirme adımına bakın)
ESC50_DIR = ROOT / "data" / "ESC-50"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = ROOT / "models"

SEED = 42
FS = 16_000            # tüm işlemler 16 kHz örnekleme frekansında
SOUND_SPEED = 343.0    # m/s

# --- Korna tanıma (öznitelik + CNN) ---
WIN_SEC = 1.0          # analiz penceresi (1 sn)
HOP_SEC = 0.5          # pencere kaydırma
N_FFT = 512
HOP_LENGTH = 160       # 10 ms
N_MELS = 64
FMIN, FMAX = 50, 8000

# Trafikte kornayla karışabilecek "zor negatif" sınıflar
HARD_NEGATIVES = ["siren", "engine", "train", "airplane", "church_bells",
                  "car_horn", "chainsaw", "hand_saw", "vacuum_cleaner", "crying_baby"]
# Arka plan gürültüsü olarak kullanılan sınıflar
NOISE_CLASSES = ["engine", "train", "airplane", "wind", "rain", "helicopter"]

# --- Yön tahmini ---
DOA_FREQ_RANGE = (200.0, 4000.0)  # korna enerjisinin yoğun olduğu bant
AZ_STEP_DEG = 1.0

# Renkler (renk körlüğü testinden geçmiş sabit sıra)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
C_TEXT, C_GRID = "#191919", "#dddddd"
