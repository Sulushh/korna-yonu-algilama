"""Önceden eğitilmiş EfficientAT gömmeleri üzerinde korna sınıflandırıcı (aynı iç doğrulamalı 5 katlı düzen).

  python -m src.train_pretrained --model mn10_as
Varyantlar:
  sifir_atis      : hiç eğitim yok; AudioSet'in "Vehicle horn" çıktısı + iç doğrulamadan eşik
  gomme_LR        : gömme + lojistik regresyon (gerçek + artırılmış kornalar)
  gomme_LR_sentetik: + sentetik kornalar
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import audio, config as C
from .train_v2 import OUT, RULES, best_threshold, summarize


def clip_agg(s, clip, idx):
    out = {}
    for i in idx:
        pi = s[clip == i]
        out[i] = (float(pi.max()), float(np.max(np.minimum(pi[:-1], pi[1:]))) if len(pi) > 1 else float(pi[0]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="mn10_as"); a = ap.parse_args()
    d = np.load(C.CACHE_DIR / f"eat_{a.model}.npz")
    E, L, kind, clip, fold, y = (d[k] for k in ["emb", "logits", "kind", "clip", "fold", "y"])
    meta = audio.load_meta()
    real = kind == "real"
    variants = ["sifir_atis", "gomme_LR", "gomme_LR_sentetik"]
    rows = {v: [] for v in variants}; info = []; fold_models = {}; fold_thr = {}
    for f in range(1, 6):
        v = f % 5 + 1
        trf = ~np.isin(fold, [f, v])
        va_idx = np.where(meta.fold == v)[0]; te_idx = np.where(meta.fold == f)[0]
        for var in variants:
            if var == "sifir_atis":
                score = 1 / (1 + np.exp(-L[:, 1:3].max(1)))   # sütun 1: "Vehicle horn, car horn, honking", 2: "Air horn, truck horn" (0: kaz "Honk")
            else:
                m = trf & (kind != "synth") if var == "gomme_LR" else trf
                best = None
                for Cc in [0.003, 0.01, 0.03, 0.1, 0.3]:   # düzenlileştirme de yalnızca doğrulama katıyla seçilir
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=Cc, class_weight="balanced", max_iter=3000))
                    clf.fit(E[m], y[m])
                    sv = clf.predict_proba(E[real & (fold == v)])[:, 1]
                    cv = clip_agg(sv, clip[real & (fold == v)], va_idx)
                    ap_v = average_precision_score([int(meta.category[i] == "car_horn") for i in va_idx], [cv[i][0] for i in va_idx])
                    if best is None or ap_v > best[0]:
                        best = (ap_v, Cc, clf)
                score = np.zeros(len(E)); score[real] = best[2].predict_proba(E[real])[:, 1]
                fold_models[(var, f)] = best[2]
                info.append(dict(test_fold=f, variant=var, C=best[1], val_ap=best[0]))
            cv = clip_agg(score[real & (fold == v)], clip[real & (fold == v)], va_idx)
            ct = clip_agg(score[real & (fold == f)], clip[real & (fold == f)], te_idx)
            yv = np.array([int(meta.category[i] == "car_horn") for i in va_idx])
            th = {col: best_threshold(yv, np.array([cv[i][j] for i in va_idx]))[0] for j, col in enumerate(["p", "p2"])}
            for i in te_idx:
                fold_thr[(var, f)] = th
                rows[var].append(dict(fold=f, clip=i, category=meta.category[i], y=int(meta.category[i] == "car_horn"),
                                      p=ct[i][0], p2=ct[i][1], th_p=th["p"], th_p2=th["p2"]))
    # gürültü/çok mikrofon deneyleri için katlara özgü modeller ve eşikler
    joblib.dump(dict(models={k: v for k, v in fold_models.items() if k[0] == "gomme_LR_sentetik"},
                     thresholds={k: v for k, v in fold_thr.items() if k[0] == "gomme_LR_sentetik"}),
                OUT / f"fold_models_{a.model}.joblib")
    # cihaza konacak son model: 5 katın tamamı + sentetik; C ve eşik, katlarda seçilenlerin medyanı
    sel = pd.DataFrame(info); sel = sel[sel.variant == "gomme_LR_sentetik"]
    Cf = float(sel.C.median()); thf = float(np.median([v["p"] for k, v in fold_thr.items() if k[0] == "gomme_LR_sentetik"]))
    final = make_pipeline(StandardScaler(), LogisticRegression(C=Cf, class_weight="balanced", max_iter=3000)).fit(E, y)
    joblib.dump(dict(model=final, threshold=thf, C=Cf, backbone=a.model), C.ROOT / "models" / f"horn_{a.model}_lr.joblib")
    pd.DataFrame(info).to_csv(OUT / f"pretrained_{a.model}_selection.csv", index=False)
    for var in variants:
        df = pd.DataFrame(rows[var]); name = f"{a.model}_{var}"
        df.to_csv(OUT / f"clip_predictions_{name}.csv", index=False)
        summarize(df, name)


if __name__ == "__main__":
    main()
