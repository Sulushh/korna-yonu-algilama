"""Klasik temel model: MFCC (ortalama + std) + Random Forest, CNN ile aynı 5 katlı bölmeyle.
Çalıştırma: python -m src.baseline_mfcc"""
import json

import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from . import audio, config as C
from .train_classifier import POS, build_windows


def mfcc_feat(w):
    M = librosa.feature.mfcc(y=w, sr=C.FS, n_mfcc=20, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)  # (B,20,T)
    return np.concatenate([M.mean(-1), M.std(-1)], axis=1)


def main():
    meta = audio.load_meta(); X = audio.load_all_audio(meta)
    ys, ps = [], []
    for fold in range(1, 6):
        tr = np.where(meta.fold != fold)[0]; te = np.where(meta.fold == fold)[0]
        w, y, _ = build_windows(X, meta, tr)
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=C.SEED)
        clf.fit(mfcc_feat(w), y)
        wt, yt, cid = build_windows(X, meta, te)
        p = clf.predict_proba(mfcc_feat(wt))[:, 1]
        for i in te:
            ys.append(int(meta.category[i] == POS)); ps.append(p[cid == i].max())
    ys, ps = np.array(ys), np.array(ps)
    # CNN ile aynı yanlış alarm oranına (~%5) denk gelen eşikte karşılaştırma
    th = np.quantile(ps[ys == 0], 0.95)
    pr = (ps > th).astype(int)
    out = dict(model="MFCC + Random Forest", clip_auc=roc_auc_score(ys, ps), esik=float(th),
               clip_recall=recall_score(ys, pr), clip_precision=precision_score(ys, pr), clip_f1=f1_score(ys, pr),
               false_alarm_rate=float(pr[ys == 0].mean()))
    (C.RESULTS_DIR / "baseline_mfcc_rf.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
