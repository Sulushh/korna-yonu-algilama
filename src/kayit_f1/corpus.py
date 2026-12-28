"""ESC-50'nin yüklenmesi ve küçük ses işlevleri."""
import functools
import numpy as np, pandas as pd, soundfile as sf, soxr
from . import config as C

ROAD = ["engine", "train", "airplane", "helicopter", "washing_machine", "vacuum_cleaner"]
WIND = ["wind", "rain"]


@functools.lru_cache(None)
def esc():
    m = pd.read_csv(C.ESC / "meta" / "esc50.csv"); p = C.DATA / "cache" / "esc16.npy"
    if not p.exists():
        X = np.zeros((len(m), 5 * C.FS), np.float32)
        for i, f in enumerate(m.filename):
            x, fs = sf.read(C.ESC / "audio" / f, dtype="float32"); y = soxr.resample(x, fs, C.FS); X[i, :len(y)] = y[:5 * C.FS]
        p.parent.mkdir(exist_ok=True); np.save(p, X)
    return m, np.load(p, mmap_mode="r")


def crop(x, n, rng):
    if len(x) < n + 1: x = np.tile(x, n // max(len(x), 1) + 2)
    a = rng.integers(0, len(x) - n); return np.array(x[a:a + n])


def active_parts(x, gap=0.35, rel=-20):
    n = int(0.02 * C.FS); e = np.sqrt(np.mean(x[:len(x) // n * n].reshape(-1, n) ** 2, 1)); on = e > e.max() * 10 ** (rel / 20)
    idx = np.where(on)[0]; parts = []; s = p = idx[0]
    for i in idx[1:]:
        if (i - p) * 0.02 > gap: parts.append((s, p + 1)); s = i
        p = i
    parts.append((s, p + 1)); return [(a * n, b * n) for a, b in parts if (b - a) * 0.02 >= 0.12]
