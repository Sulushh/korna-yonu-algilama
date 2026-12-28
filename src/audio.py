"""Ses yükleme, yeniden örnekleme, pencereleme ve SNR'ye göre karıştırma."""
import numpy as np
import pandas as pd
import soundfile as sf
import soxr

from . import config as C


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(C.ESC50_DIR / "meta" / "esc50.csv")
    return meta


def load_all_audio(meta: pd.DataFrame) -> np.ndarray:
    """ESC-50'nin tüm kliplerini 16 kHz'e indirip (N, 80000) dizi döndürür. Önbelleğe yazar."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = C.CACHE_DIR / f"esc50_{C.FS}.npy"
    if cache.exists():
        return np.load(cache)
    out = np.zeros((len(meta), 5 * C.FS), dtype=np.float32)
    for i, fn in enumerate(meta.filename):
        x, fs = sf.read(C.ESC50_DIR / "audio" / fn, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        y = soxr.resample(x, fs, C.FS)
        n = min(len(y), out.shape[1])
        out[i, :n] = y[:n]
    np.save(cache, out)
    return out


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x), axis=axis) + 1e-12)


def frame(x: np.ndarray, win=C.WIN_SEC, hop=C.HOP_SEC, fs=C.FS) -> np.ndarray:
    """1-B sinyali (K, win*fs) pencerelere böler."""
    W, H = int(win * fs), int(hop * fs)
    n = 1 + max(0, (len(x) - W) // H)
    return np.stack([x[i * H:i * H + W] for i in range(n)])


def active_windows(x: np.ndarray, rel_db=-15.0, abs_floor=1e-3):
    """Klibin en güçlü penceresine göre rel_db içinde kalan (sessiz olmayan) pencereler."""
    w = frame(x)
    r = rms(w)
    keep = (20 * np.log10(r / (r.max() + 1e-12)) > rel_db) & (r > abs_floor)
    return w[keep]


def loudest_segment(x: np.ndarray, sec=C.WIN_SEC, fs=C.FS) -> np.ndarray:
    w = frame(x, sec, 0.1, fs)
    return w[np.argmax(rms(w))]


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """noise'u, signal/noise güç oranı snr_db olacak biçimde ölçekleyip ekler."""
    ps, pn = np.mean(signal ** 2), np.mean(noise ** 2) + 1e-12
    k = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return signal + k * noise
