"""Sentetik korna üretici.

Araç kornaları fiziksel olarak basittir: titreşen bir diyafram, temel frekansı ~250-600 Hz olan, harmonikçe zengin
(\"vızıltılı\") bir ton üretir; çoğu araçta iki farklı perdede iki korna birlikte çalar (ör. 420 + 510 Hz).
ESC-50'de yalnızca 40 gerçek korna olduğundan, eğitim setini bu fiziksel modelden üretilen binlerce çeşitli
kornayla zenginleştiriyoruz. Değerlendirme HER ZAMAN yalnızca gerçek kayıtlarla yapılır.
"""
import numpy as np
from scipy.signal import butter, sosfilt

from . import config as C


def _tone(rng, f0, n, fs):
    t = np.arange(n) / fs
    # yavaş perde kayması (Doppler / gerilim) + küçük titreşim
    drift = 1 + rng.uniform(-0.04, 0.04) * t / max(t[-1], 1e-3)
    vib = 1 + rng.uniform(0, 0.004) * np.sin(2 * np.pi * rng.uniform(4, 9) * t)
    phase = 2 * np.pi * np.cumsum(f0 * drift * vib) / fs
    K = int(min(7000, fs / 2 - 200) // f0)
    a = rng.uniform(0.4, 1.4)
    y = sum((1 / k ** a) * np.sin(k * phase + rng.uniform(0, 2 * np.pi)) for k in range(1, K + 1))
    return y


def _envelope(rng, n, fs):
    env = np.zeros(n)
    pattern = rng.choice(["uzun", "kisa", "kesik"], p=[0.45, 0.3, 0.25])
    if pattern == "uzun":
        segs = [(rng.uniform(0, 0.3), rng.uniform(0.4, 1.0))]
    elif pattern == "kisa":
        segs = [(rng.uniform(0, 0.5), rng.uniform(0.12, 0.35))]
    else:
        segs, t = [], rng.uniform(0, 0.15)
        while t < 0.9:
            d = rng.uniform(0.08, 0.22); segs.append((t, d)); t += d + rng.uniform(0.06, 0.18)
    for s, d in segs:
        i0, i1 = int(s * fs), min(n, int((s + d) * fs))
        if i1 <= i0:
            continue
        L = i1 - i0
        att, rel = int(rng.uniform(0.005, 0.03) * fs), int(rng.uniform(0.02, 0.08) * fs)
        e = np.ones(L)
        e[:min(att, L)] = np.linspace(0, 1, min(att, L))
        e[-min(rel, L):] *= np.linspace(1, 0, min(rel, L))
        env[i0:i1] = np.maximum(env[i0:i1], e)
    return env


def synth_horn(rng, sec=C.WIN_SEC, fs=C.FS):
    n = int(sec * fs)
    f0 = rng.uniform(250, 620)
    y = _tone(rng, f0, n, fs)
    if rng.random() < 0.6:          # çift tonlu korna
        y = y + rng.uniform(0.5, 1.0) * _tone(rng, f0 * rng.uniform(1.12, 1.33), n, fs)
    # kornanın borusu/gövdesi: rastgele bir rezonans bandını vurgula
    fc = rng.uniform(1200, 3500)
    sos = butter(2, [fc / 1.6, min(fc * 1.6, fs / 2 - 100)], btype="band", fs=fs, output="sos")
    y = y + rng.uniform(0.5, 2.0) * sosfilt(sos, y)
    y = np.tanh(rng.uniform(0.5, 3.0) * y / (np.abs(y).max() + 1e-9))   # diyafram doygunluğu
    # uzaklık / araç içi: alçak geçiren süzgeç
    if rng.random() < 0.5:
        sos = butter(2, rng.uniform(2500, 7000), fs=fs, output="sos"); y = sosfilt(sos, y)
    y = y * _envelope(rng, n, fs)
    return (y / (np.abs(y).max() + 1e-9) * 0.5).astype(np.float32)
