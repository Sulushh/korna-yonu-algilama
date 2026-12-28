"""Korna tanıma v2: sentetik korna + zengin artırma + test verisine bakmadan seçilen eşik.

Değerlendirme düzeni (eski yöntemle birebir aynı test bölmesi):
  - ESC-50'nin resmi 5 katı. Test katı f için doğrulama katı v = f % 5 + 1, eğitim = kalan 3 kat.
    (ESC-50 aynı kaynak kaydın parçalarını aynı kata koyar; eğitim/test arasında kaynak sızıntısı yok.)
  - Eşik, yalnızca doğrulama katında F1'i en yükselten değer olarak seçilir; test katına hiç bakılmaz.
  - Test sonuçları 5 katın birleştirilmiş tahminlerinden hesaplanır (2000 klip: 40 korna, 1960 değil).

  python -m src.train_v2 --recipe v1     # eski tarif, yeni (iç doğrulamalı eşik) düzeninde
  python -m src.train_v2 --recipe v2     # sentetik korna + perde kaydırma + sahne karıştırma
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soxr
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

from . import audio, config as C, features
from .model import HornCNN
from .synth_horn import synth_horn
from .train_classifier import POS, augment_positive, build_windows, noise_bank, predict, train_model

OUT = C.ROOT / "results_v2"
RULES = {"tek pencere": "p", "ardışık 2 pencere": "p2"}


def pitch_shift(w, rng):
    r = 2 ** (rng.uniform(-2, 2) / 12)                  # ±2 yarım ton
    y = soxr.resample(w, C.FS, C.FS / r)
    n = len(w)
    return np.pad(y, (0, max(0, n - len(y))))[:n] if len(y) < n else y[(len(y) - n) // 2:][:n]


def positives_v2(w_pos, w_neg, bank, rng, factor, n_synth):
    out = []
    backgrounds = lambda: bank[rng.integers(len(bank))] if rng.random() < 0.6 else w_neg[rng.integers(len(w_neg))]
    for _ in range(factor):
        for w in w_pos:
            y = pitch_shift(w, rng) if rng.random() < 0.5 else w
            y = np.roll(y, rng.integers(-C.FS // 4, C.FS // 4))
            if rng.random() < 0.85:
                y = audio.mix_at_snr(y, backgrounds(), rng.uniform(-5, 20))
            out.append(y * rng.uniform(0.3, 1.5))
    for _ in range(n_synth):
        y = audio.mix_at_snr(synth_horn(rng), backgrounds(), rng.uniform(-5, 20))
        out.append(y * rng.uniform(0.3, 1.5))
    return np.stack(out).astype(np.float32)


def clip_scores(p, cid, idx):
    rows = {}
    for i in idx:
        pi = p[cid == i]
        rows[i] = (float(pi.max()), float(np.max(np.minimum(pi[:-1], pi[1:]))) if len(pi) > 1 else float(pi[0]))
    return rows


def best_threshold(y, s):
    grid = np.unique(np.r_[np.linspace(0.05, 0.995, 190), s])
    f = [f1_score(y, s >= t, zero_division=0) for t in grid]
    k = int(np.argmax(f))
    return float(grid[k]), float(f[k])


def run(recipe, epochs, seed=C.SEED):
    rng = np.random.default_rng(seed); np.random.seed(seed)
    meta = audio.load_meta(); X = audio.load_all_audio(meta)
    rows, info = [], []
    for f in range(1, 6):
        t0 = time.time()
        v = f % 5 + 1
        tr = np.where(~meta.fold.isin([f, v]))[0]; va = np.where(meta.fold == v)[0]; te = np.where(meta.fold == f)[0]
        bank = noise_bank(X, meta, tr, rng)
        w, y, cid_tr = build_windows(X, meta, tr)
        w_neg = w[y == 0].copy()
        for k in np.where(rng.random(len(w_neg)) < 0.5)[0]:
            w_neg[k] = audio.mix_at_snr(w_neg[k], bank[rng.integers(len(bank))], rng.uniform(-5, 20))
        if recipe == "v1":
            w_pos = augment_positive(w[y == 1], bank, rng, 12)
        else:
            w_pos = positives_v2(w[y == 1], w[y == 0], bank, rng, 12, n_synth=4000)
        hard = np.isin(meta.category.values[cid_tr[y == 0]], C.NOISE_CLASSES + C.HARD_NEGATIVES)
        Xf = features.logmel(np.concatenate([w_neg, w_pos]))
        yy = np.r_[np.zeros(len(w_neg)), np.ones(len(w_pos))].astype(int)
        model = train_model(Xf, yy, epochs, seed + f, hard_mask=np.r_[hard, np.zeros(len(w_pos), bool)],
                            neg_per_epoch=8000 if recipe == "v1" else 10000)
        scores = {}
        for name, idx in [("val", va), ("test", te)]:
            wt, _, cid = build_windows(X, meta, idx)
            scores[name] = clip_scores(predict(model, features.logmel(wt)), cid, idx)
        th = {}
        for rule, col in RULES.items():
            j = 0 if col == "p" else 1
            yv = np.array([int(meta.category[i] == POS) for i in va]); sv = np.array([scores["val"][i][j] for i in va])
            th[rule], fv = best_threshold(yv, sv)
            info.append(dict(test_fold=f, val_fold=v, rule=rule, threshold=th[rule], val_f1=fv))
        for i in te:
            rows.append(dict(fold=f, clip=i, category=meta.category[i], y=int(meta.category[i] == POS),
                             p=scores["test"][i][0], p2=scores["test"][i][1],
                             th_p=th["tek pencere"], th_p2=th["ardışık 2 pencere"]))
        (OUT / "cnn_v2_modelleri").mkdir(exist_ok=True); torch.save(model.state_dict(), OUT / "cnn_v2_modelleri" / f"model_{recipe}_fold{f}.pt")
        print(f"[{recipe}] kat {f} (doğr. {v}): {time.time() - t0:.0f} sn, eşikler {th}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"clip_predictions_{recipe}.csv", index=False)
    pd.DataFrame(info).to_csv(OUT / f"thresholds_{recipe}.csv", index=False)
    return summarize(df, recipe)


def summarize(df, recipe):
    res = {"recipe": recipe, "n_clips": len(df), "n_horn": int(df.y.sum()),
           "auc": roc_auc_score(df.y, df.p), "ap": average_precision_score(df.y, df.p)}
    for rule, col in RULES.items():
        pred = (df[col] >= df["th_" + col]).astype(int)
        res[rule] = dict(f1=f1_score(df.y, pred), precision=precision_score(df.y, pred, zero_division=0),
                         recall=recall_score(df.y, pred), false_alarm_rate=float(pred[df.y == 0].mean()),
                         tp=int(((pred == 1) & (df.y == 1)).sum()), fp=int(((pred == 1) & (df.y == 0)).sum()))
        res[rule]["f1_per_fold"] = [round(f1_score(g.y, g[col] >= g["th_" + col]), 3) for _, g in df.groupby("fold")]
    (OUT / f"summary_{recipe}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="v2", choices=["v1", "v2"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(exist_ok=True)
    run(a.recipe, a.epochs)
