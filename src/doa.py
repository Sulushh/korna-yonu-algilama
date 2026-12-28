"""Yön (geliş açısı) tahmin yöntemleri: GCC-PHAT + en küçük kareler, SRP-PHAT (uzak/yakın alan), MUSIC."""
from itertools import combinations

import numpy as np
import pyroomacoustics as pra

from . import config as C

PAIRS = list(combinations(range(4), 2))


def gcc_phat_all(x: np.ndarray, fs=C.FS, interp=8, freq_range=C.DOA_FREQ_RANGE, max_tau=None):
    """Tüm mikrofon çiftleri için GCC-PHAT. Dönüş: (gecikme ekseni [s], {çift: korelasyon})."""
    n = x.shape[1] * 2
    X = np.fft.rfft(x, n=n)
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f >= freq_range[0]) & (f <= freq_range[1])
    out = {}
    N = n * interp
    max_shift = N // 2 if max_tau is None else min(int(interp * fs * max_tau) + 1, N // 2)
    for i, j in PAIRS:
        R = X[i] * np.conj(X[j])
        R = R / (np.abs(R) + 1e-12) * band
        cc = np.fft.irfft(R, n=N)
        cc = np.concatenate([cc[-max_shift:], cc[:max_shift + 1]])
        out[(i, j)] = cc
    lags = np.arange(-max_shift, max_shift + 1) / (interp * fs)
    return lags, out


def _csd(x, nfft):
    from scipy.signal import stft
    _, _, Z = stft(x, nperseg=nfft, noverlap=nfft // 2, axis=-1)      # (4, F, T)
    return np.einsum("ift,jft->ijf", Z, np.conj(Z)) / Z.shape[-1]


def gcc_phat_noise_sub(x, noise_ref, fs=C.FS, nfft=1024, interp=16, freq_range=(300.0, 4000.0), max_tau=None):
    """Gürültü çıkarmalı GCC-PHAT: Welch çapraz spektrumundan, korna yokken kaydedilen gürültü referansının
    çapraz spektrumu çıkarılır (S_ij = S_ij(korna+gürültü) - S_ij(gürültü)), sonra PHAT ağırlığı uygulanır.
    Sabit konumlu gürültü kaynaklarının (motor, rüzgâr) yön bilgisini büyük ölçüde siler."""
    S = _csd(x, nfft)
    if noise_ref is not None:
        S = S - _csd(noise_ref, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    band = (f >= freq_range[0]) & (f <= freq_range[1])
    N = nfft * interp
    ms = N // 2 if max_tau is None else min(int(interp * fs * max_tau) + 1, N // 2)
    out = {}
    for i, j in PAIRS:
        R = S[i, j] / (np.abs(S[i, j]) + 1e-12) * band
        cc = np.fft.irfft(R, n=N)
        out[(i, j)] = np.concatenate([cc[-ms:], cc[:ms + 1]])
    return np.arange(-ms, ms + 1) / (interp * fs), out


def _max_tau(mics):
    return max(np.linalg.norm(mics[:2, i] - mics[:2, j]) for i, j in PAIRS) / C.SOUND_SPEED * 1.1


def gcc_phat_ls(x, mics, fs=C.FS):
    """Her çiftin TDOA'sını GCC-PHAT tepe noktasından bul, uzak alan yön vektörünü EKK ile çöz.
    t_i - t_j = -(m_i - m_j)·u / c  =>  D u = -c τ"""
    lags, cc = gcc_phat_all(x, fs, max_tau=_max_tau(mics))
    D, tau = [], []
    for (i, j), r in cc.items():
        D.append(mics[:2, i] - mics[:2, j]); tau.append(lags[np.argmax(r)])
    u, *_ = np.linalg.lstsq(np.array(D), -C.SOUND_SPEED * np.array(tau), rcond=None)
    return np.degrees(np.arctan2(u[1], u[0])) % 360


def srp_phat(x, mics, fs=C.FS, near_field=False, return_map=False, noise_ref=None, noise_sub=False):
    """GCC-PHAT çapraz korelasyonlarını aday konumlarda toplayarak (SRP-PHAT) en güçlü yönü arar.
    near_field=True: kutupsal ızgarada (azimut × mesafe) arama; büyük açıklıklı dizilerde gerekli."""
    if noise_sub:
        lags, cc = gcc_phat_noise_sub(x, noise_ref, fs, max_tau=_max_tau(mics))
    else:
        lags, cc = gcc_phat_all(x, fs, max_tau=_max_tau(mics))
    az = np.radians(np.arange(0, 360, C.AZ_STEP_DEG))
    dists = np.array([3, 4, 6, 8, 11, 15, 20, 28, 40, 1e4]) if near_field else np.array([1e4])
    A, Dd = np.meshgrid(az, dists, indexing="ij")
    P = np.stack([np.cos(A) * Dd, np.sin(A) * Dd], -1)              # (naz, nd, 2), dizi merkezine göre
    center = mics[:2].mean(1)
    dist_to_mic = np.linalg.norm(P[..., None, :] - (mics[:2].T - center), axis=-1)   # (naz, nd, 4)
    dl = lags[1] - lags[0]
    power = np.zeros(A.shape)
    for (i, j), r in cc.items():
        tau = (dist_to_mic[..., i] - dist_to_mic[..., j]) / C.SOUND_SPEED
        idx = np.clip(np.round((tau - lags[0]) / dl).astype(int), 0, len(r) - 1)
        power += r[idx]
    k = np.unravel_index(np.argmax(power), power.shape)
    est = np.degrees(az[k[0]]) % 360
    if return_map:
        return est, power.max(axis=1), dists[k[1]]
    return est


def music(x, mics, fs=C.FS, nfft=512):
    X = pra.transform.stft.analysis(x.T, nfft, nfft // 2).transpose([2, 1, 0])
    alg = pra.doa.algorithms["MUSIC"](mics[:2] - mics[:2].mean(1, keepdims=True), fs, nfft, c=C.SOUND_SPEED,
                                      num_src=1, azimuth=np.radians(np.arange(0, 360, C.AZ_STEP_DEG)))
    alg.locate_sources(X, freq_range=list(C.DOA_FREQ_RANGE))
    return np.degrees(alg.azimuth_recon[0]) % 360


# Her yöntem: f(x (4,T), mics (3,4), noise_ref (4,T) veya None) -> azimut (derece)
METHODS = {
    "GCC-PHAT + EKK": lambda x, m, n=None: gcc_phat_ls(x, m),
    "SRP-PHAT (uzak alan)": lambda x, m, n=None: srp_phat(x, m),
    "SRP-PHAT (yakın alan)": lambda x, m, n=None: srp_phat(x, m, near_field=True),
    "MUSIC": lambda x, m, n=None: music(x, m),
    "SRP-PHAT + gürültü çıkarma": lambda x, m, n=None: srp_phat(x, m, near_field=True, noise_ref=n, noise_sub=True),
}


def ang_err(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)
