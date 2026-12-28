"""Uçtan uca işlem hattı:
4 kanallı ses (32 kHz) -> yön tahmini (SRP-PHAT + gürültü çıkarma) -> o yöne yönlendirilmiş hüzme (delay-and-sum)
-> EfficientAT gömmesi -> lojistik regresyon (korna olasılığı) -> titreşim motorları.

Demoda kullanılan sınıflandırıcı, iç içe çapraz doğrulamanın 5. test katı modelidir: yalnızca 1-4. katlarla
(ve o katların sentetik kornalarıyla) eğitildi; demodaki kornalar ve arka plan sesleri 5. kattan gelir, yani
model bunları hiç görmedi. Eşik de o katın iç doğrulamasında seçilen değerdir (0,958).
Model, sklearn sürümünden bağımsız olsun diye düz numpy dizileri olarak saklanır (models/horn_v2_fold5_lr.npz).
"""
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import acoustics as A, audio, config as C, doa, haptic

SR = 32_000


class EfficientATDetector:
    def __init__(self, lr_path=None):
        from .pretrained_embed import Embedder
        self.emb = Embedder("mn10_as")
        d = np.load(lr_path or C.MODEL_DIR / "horn_v2_fold5_lr.npz")
        self.mean, self.scale, self.coef, self.b = d["mean"], d["scale"], d["coef"], float(d["intercept"])
        self.threshold = float(d["threshold"]); self.features = str(d["features"])
        assert self.features == "concat"

    def prob(self, W):
        W = np.atleast_2d(W).astype(np.float32)
        z = np.hstack([self.emb(W, tile=5)[0], self.emb(W, tile=1)[0]])
        z = (z - self.mean) / self.scale
        return 1 / (1 + np.exp(-(z @ self.coef + self.b)))


def delay_and_sum(x, mics, az_deg, fs=SR):
    u = np.array([np.cos(np.radians(az_deg)), np.sin(np.radians(az_deg))])
    tau = -(mics[:2].T - mics[:2].mean(1)) @ u / C.SOUND_SPEED
    X = np.fft.rfft(x, axis=1); f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    return np.fft.irfft((X * np.exp(2j * np.pi * f[None] * tau[:, None])).mean(0), n=x.shape[1])


@dataclass
class Frame:
    t: float
    p_horn: float
    az_est: float
    motors: np.ndarray
    ms_detect: float
    ms_doa: float


class HornPipeline:
    def __init__(self, mics, detector=None, mode="ara", hop_s=0.25, beam=True):
        self.mics, self.det = mics, detector or EfficientATDetector()
        self.ctrl = haptic.HapticController(mode=mode, threshold=self.det.threshold)
        self.hop_s, self.beam, self.noise_ref = hop_s, beam, None

    def process_window(self, t, x4):
        t0 = time.perf_counter()
        est = float(doa.srp_phat(x4, self.mics, fs=SR, near_field=True, noise_ref=self.noise_ref, noise_sub=True))
        t1 = time.perf_counter()
        sig = delay_and_sum(x4, self.mics, est) if self.beam else x4[0]
        p = float(self.det.prob(sig)[0])
        t2 = time.perf_counter()
        hit = p >= self.det.threshold
        if not hit and p < 0.2:
            self.noise_ref = x4.copy()          # korna yokken gürültü referansını tazele
        lvl = haptic.level_from_spl(20 * np.log10(audio.rms(x4.mean(0))))
        motors = self.ctrl.update(t, p, est if hit else 0.0, lvl).copy()
        return Frame(t, p, est if hit else np.nan, motors, (t2 - t1) * 1e3, (t1 - t0) * 1e3)

    def run(self, x4):
        W, H = SR, int(self.hop_s * SR)
        return [self.process_window((s + W) / SR, x4[:, s:s + W]) for s in range(0, x4.shape[1] - W + 1, H)]
