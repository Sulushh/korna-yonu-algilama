"""Canlı akış işleme ve karar kuralları (uygulama ve doğrulama deneyleri aynı kodu kullanır).

Karar kuralları:
  "tek"   : bir 1 sn pencerenin olasılığı >= eşik
  "ardisik": tek pencere kuralı VEYA art arda iki pencerenin ikisi de >= eşik2.
             Kısa süre eşiğin hemen altında kalan ama süreklilik gösteren kornaları yakalar. Eşikler models/v2_efficientat.json
             dosyasındaki çalışma modundan okunur: dengeli mod "tek" (0,958), hassas mod "ardisik" (0,95 / 0,90).
"""
import time

import numpy as np

from . import doa
from .pipeline import SR, delay_and_sum


def stream(det, mics, x4, noise_ref=None, hop_s=0.25, frontend="beam"):
    """x4 (4, T) 32 kHz -> pencere listesi: dict(t=pencere sonu sn, p, est, ms)."""
    import soxr
    H, out, ref = int(hop_s * SR), [], noise_ref
    for s in range(0, x4.shape[1] - SR + 1, H):
        w = x4[:, s:s + SR]; t0 = time.perf_counter()
        est = float(doa.srp_phat(w, mics, fs=SR, near_field=True, noise_ref=ref, noise_sub=True))
        sig = delay_and_sum(w, mics, est) if frontend == "beam" else w.mean(0)
        if det.sample_rate != SR:
            sig = soxr.resample(sig, SR, det.sample_rate)
        p = float(det.prob(sig[None])[0])
        out.append(dict(t=(s + SR) / SR, p=p, est=est, ms=(time.perf_counter() - t0) * 1e3))
        if p < 0.2:
            ref = w.copy()          # korna yokken gürültü referansını tazele
    return out


def hits(frames, det, rule="ardisik"):
    th, th2 = det.threshold, getattr(det, "threshold2", None)
    h = []
    for i, f in enumerate(frames):
        ok = f["p"] >= th
        if rule == "ardisik" and th2 is not None and i > 0:
            ok = ok or (f["p"] >= th2 and frames[i - 1]["p"] >= th2)
        h.append(bool(ok))
    return h


def circ_mean(a):
    a = np.radians(a); return float(np.degrees(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))) % 360)
