"""Log-mel spektrogram öznitelikleri."""
import librosa
import numpy as np

from . import config as C

_MEL = librosa.filters.mel(sr=C.FS, n_fft=C.N_FFT, n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)


def logmel(x: np.ndarray) -> np.ndarray:
    """(T,) veya (B, T) sinyal -> (B, 1, n_mels, frames) float32 log-mel."""
    x = np.atleast_2d(x)
    S = np.abs(librosa.stft(x, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH, center=True)) ** 2
    M = np.einsum("mf,bft->bmt", _MEL, S)
    L = np.log(M + 1e-6)
    # pencere bazında normalizasyon: kazançtan (mesafeden) bağımsız
    L = (L - L.mean(axis=(1, 2), keepdims=True)) / (L.std(axis=(1, 2), keepdims=True) + 1e-6)
    return L[:, None].astype(np.float32)
