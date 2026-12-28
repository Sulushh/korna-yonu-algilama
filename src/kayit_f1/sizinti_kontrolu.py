"""Ek kornalar ile ESC-50 kornaları arasında aynı ses var mı? Dalga biçimi çapraz korelasyonu (süzülmüş, normalize)."""
import numpy as np
from scipy.signal import fftconvolve
from . import esc_f1 as F, corpus as K
def main():
    I = F.items(); E = [i for i in I if i[0] == "esc" and i[2]]; X = [i for i in I if i[0] != "esc" and i[2]]
    print("ortak Freesound no:", len({i[4] for i in E} & {i[4] for i in X}))
    ld = lambda p: np.interp(np.arange(0, len(x := F.rd(p)), 4), np.arange(len(x)), x)     # 8 kHz
    ex = [ld(i[3]) for i in X]; R = []
    for e in E:
        x = ld(e[3]); a = K.active_parts(np.repeat(x, 2))[0]; s = x[a[0] // 2: a[0] // 2 + 4000]; s = s - s.mean(); s /= np.linalg.norm(s) + 1e-9
        for j, y in enumerate(ex):
            y = np.pad(y, (0, max(0, len(s) - len(y)))); c = fftconvolve(y, s[::-1], "valid"); n = np.sqrt(np.maximum(np.convolve(y ** 2, np.ones(len(s)), "valid") if len(y) < 40000 else fftconvolve(y ** 2, np.ones(len(s)), "valid"), 1e-6)); R.append((float(np.max(np.abs(c) / n)), e[4], X[j][4], X[j][0]))
    R.sort(reverse=True); print(R[:8]); return R
if __name__ == "__main__": main()
