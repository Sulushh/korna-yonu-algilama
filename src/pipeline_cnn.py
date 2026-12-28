"""Başlangıç modeliyle uçtan uca işleme (karşılaştırma için): 4 kanallı ses -> korna tespiti (CNN) -> yön (SRP-PHAT) -> titreşim motorları."""
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import audio, config as C, doa, features, haptic
from .model import HornCNN


def load_model(path=None):
    m = HornCNN()
    m.load_state_dict(torch.load(path or C.MODEL_DIR / "horn_cnn.pt", map_location="cpu"))
    m.eval()
    return m


@dataclass
class Frame:
    t: float
    p_horn: float
    az_est: float
    motors: np.ndarray
    ms_detect: float
    ms_doa: float


class CNNPipeline:
    def __init__(self, mics, model=None, doa_method="SRP-PHAT + gürültü çıkarma", mode="ara", hop_s=0.25):
        self.mics = mics
        self.model = model or load_model()
        self.doa_fn = doa.METHODS[doa_method]
        self.ctrl = haptic.HapticController(mode=mode)
        self.hop_s = hop_s
        self.noise_ref = None   # korna olmayan son pencere: gürültü çapraz spektrumu referansı

    @torch.no_grad()
    def process_window(self, t, x4):
        t0 = time.perf_counter()
        mono = x4.mean(axis=0)
        p = float(torch.sigmoid(self.model(torch.from_numpy(features.logmel(mono)))).item())
        t1 = time.perf_counter()
        if p >= self.ctrl.threshold:
            az = float(self.doa_fn(x4, self.mics, self.noise_ref))
        else:
            az = np.nan
            if p < 0.2:
                self.noise_ref = x4.copy()
        t2 = time.perf_counter()
        lvl = haptic.level_from_spl(20 * np.log10(audio.rms(mono)))
        motors = self.ctrl.update(t, p, az if not np.isnan(az) else 0.0, lvl).copy()
        return Frame(t, p, az, motors, (t1 - t0) * 1e3, (t2 - t1) * 1e3)

    def run(self, x4):
        W, H = int(C.WIN_SEC * C.FS), int(self.hop_s * C.FS)
        return [self.process_window((s + W) / C.FS, x4[:, s:s + W]) for s in range(0, x4.shape[1] - W + 1, H)]
