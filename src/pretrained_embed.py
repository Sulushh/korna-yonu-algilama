"""EfficientAT (AudioSet ön-eğitimli MobileNetV3) ile 1 sn pencere gömmeleri çıkarır ve önbelleğe yazar.

Üç tür pencere:
  real  : ESC-50'nin tüm kliplerinin aktif 1 sn pencereleri (değerlendirme bunlarla yapılır)
  aug   : her gerçek korna penceresinin gürültüyle karıştırılmış / perdesi kaydırılmış kopyaları.
          Arka plan gürültüsü AYNI KATTAKİ kliplerden seçilir, böylece test katının hiçbir sesi eğitime sızmaz.
  synth : sentetik kornalar; her biri bir kata atanır ve yalnızca o katın arka planlarıyla karıştırılır.
  python -m src.pretrained_embed --model mn10_as
"""
import argparse
import time

import numpy as np
import soundfile as sf
import soxr
import torch

from . import audio, config as C
from .efficientat.model import HORN_CLASSES, load_pretrained
from .efficientat.preprocess import AugmentMelSTFT
from .synth_horn import synth_horn

SR = 32_000
KEEP_LOGITS = sorted(HORN_CLASSES)


def load_32k(meta):
    cache = C.CACHE_DIR / "esc50_32k.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    out = np.zeros((len(meta), 5 * SR), np.float32)
    for i, fn in enumerate(meta.filename):
        x, fs = sf.read(C.ESC50_DIR / "audio" / fn, dtype="float32")
        y = soxr.resample(x, fs, SR); out[i, :min(len(y), 5 * SR)] = y[:5 * SR]
    np.save(cache, out)
    return out


def active(x, sr):
    w = audio.frame(x, 1.0, 0.5, sr)
    r = audio.rms(w)
    keep = (20 * np.log10(r / (r.max() + 1e-12)) > -15) & (r > 1e-3)
    if not keep.any():
        keep[np.argmax(r)] = True
    return w[keep]


class Embedder:
    def __init__(self, name):
        self.model = load_pretrained(name)
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).eval()

    @torch.no_grad()
    def __call__(self, W, bs=32, tile=5):
        """Model 10 sn'lik AudioSet klipleriyle eğitildi ve çok kısa girişte çıktıları doyuyor (1 sn'de tüm
        logitler > 20). Bu yüzden 1 sn pencere, model girişine verilmeden önce tile kez art arda eklenir."""
        E, L = [], []
        for b in range(0, len(W), bs):
            x = torch.from_numpy(np.ascontiguousarray(np.tile(W[b:b + bs], (1, tile)), dtype=np.float32))
            logits, emb = self.model(self.mel(x).unsqueeze(1))
            E.append(emb.numpy().astype(np.float32)); L.append(logits[:, KEEP_LOGITS].numpy())
        return np.concatenate(E), np.concatenate(L)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="mn10_as")
    ap.add_argument("--aug", type=int, default=12)
    ap.add_argument("--tile", type=int, default=5, help="5: pencere 5 kez art arda (tile); 1: ham 1 sn (notile)"); ap.add_argument("--synth_per_fold", type=int, default=800)
    a = ap.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(C.SEED)
    meta = audio.load_meta(); X = load_32k(meta)
    emb = Embedder(a.model)
    W, kind, clip, fold, y = [], [], [], [], []
    E_all, L_all = [], []

    def flush(force=False):     # belleği korumak için pencereleri 1024'lük gruplar halinde göm
        if len(W) >= 1024 or (force and W):
            e, l = emb(np.stack(W), tile=a.tile); E_all.append(e); L_all.append(l); W.clear()
    noise_by_fold = {f: np.where((meta.fold == f) & meta.category.isin(C.NOISE_CLASSES))[0] for f in range(1, 6)}
    neg_by_fold = {f: np.where((meta.fold == f) & (meta.category != "car_horn"))[0] for f in range(1, 6)}

    def background(f):
        pool = noise_by_fold[f] if rng.random() < 0.6 else neg_by_fold[f]
        i = rng.choice(pool); s = rng.integers(0, 4 * SR)
        seg = np.asarray(X[i, s:s + SR]); return seg if audio.rms(seg) > 1e-4 else rng.standard_normal(SR) * 1e-3

    for i in range(len(meta)):
        flush()
        ws = active(np.asarray(X[i]), SR)
        f, lab = int(meta.fold[i]), int(meta.category[i] == "car_horn")
        W += list(ws); kind += ["real"] * len(ws); clip += [i] * len(ws); fold += [f] * len(ws); y += [lab] * len(ws)
        if lab:
            for _ in range(a.aug):
                for w in ws:
                    v = w
                    if rng.random() < 0.5:
                        r = 2 ** (rng.uniform(-2, 2) / 12); v = soxr.resample(w, SR, SR / r)
                        v = np.pad(v, (0, max(0, SR - len(v))))[:SR]
                    v = np.roll(v, rng.integers(-SR // 4, SR // 4))
                    if rng.random() < 0.85:
                        v = audio.mix_at_snr(v, background(f), rng.uniform(-5, 20))
                    W.append((v * rng.uniform(0.3, 1.5)).astype(np.float32))
                    kind.append("aug"); clip.append(i); fold.append(f); y.append(1)
        # negatiflerin gürültülü kopyası (modelin "gürültülü = korna" öğrenmemesi için)
        elif rng.random() < 0.5:
            w = ws[rng.integers(len(ws))]
            W.append(audio.mix_at_snr(w, background(f), rng.uniform(-5, 20)).astype(np.float32))
            kind.append("negaug"); clip.append(i); fold.append(f); y.append(0)
    for f in range(1, 6):
        for _ in range(a.synth_per_fold):
            flush()
            s = soxr.resample(synth_horn(rng, fs=C.FS), C.FS, SR)[:SR]
            W.append((audio.mix_at_snr(s, background(f), rng.uniform(-5, 20)) * rng.uniform(0.3, 1.5)).astype(np.float32))
            kind.append("synth"); clip.append(-1); fold.append(f); y.append(1)
    flush(force=True)
    E, L = np.concatenate(E_all), np.concatenate(L_all)
    print("pencere sayısı:", len(E), {k: kind.count(k) for k in set(kind)}, flush=True)
    np.savez_compressed(C.CACHE_DIR / (f"eat_{a.model}.npz" if a.tile > 1 else f"eat_{a.model}_notile.npz"), emb=E, logits=L, kind=np.array(kind), clip=np.array(clip),
                        fold=np.array(fold), y=np.array(y))


if __name__ == "__main__":
    main()
