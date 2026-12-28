"""İç içe çapraz doğrulama ile EfficientAT gömme sınıflandırıcısı (önerilen nihai yöntem).

Her test katı f için:
  1. Kalan 4 kat içinde 4 katlı iç çapraz doğrulama: her iç katta 3 katla eğit, 1 katı puanla.
     Böylece 4 katın tamamı (32 korna) için "katı dışı" puanlar elde edilir.
  2. Düzenlileştirme C (ortalama kesinlik/AP ile) ve karar eşiği (F1 ile) bu katı dışı puanlardan seçilir.
  3. Seçilen C ile 4 katın tamamında yeniden eğitilir, test katı f bir kez puanlanır.
Test katı hiçbir seçimde kullanılmaz. Eski yöntemle aynı 5 test katı, aynı 2000 klip.

Öznitelik seçeneği de (tile: 1 sn pencere 5 kez art arda / notile: ham 1 sn / concat: ikisi birlikte /
ens: tile ve notile modellerinin ortalaması) --features auto ile her test katı için yalnızca iç katı dışı
AP'ye göre seçilir. Raporlanan ana sonuç budur.

  python -m src.train_pretrained_nested --features auto|tile|notile|concat [--no-synth]
"""
import argparse

import joblib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import audio, config as C
from .train_pretrained import clip_agg
from .train_v2 import OUT, best_threshold, summarize

CS = [0.001, 0.003, 0.01, 0.03]


def load():
    a = np.load(C.CACHE_DIR / "eat_mn10_as.npz"); b = np.load(C.CACHE_DIR / "eat_mn10_as_notile.npz")
    assert (a["clip"] == b["clip"]).all() and (a["kind"] == b["kind"]).all()
    E = {"tile": a["emb"].astype(np.float32), "notile": b["emb"].astype(np.float32)}
    E["concat"] = np.hstack([E["tile"], E["notile"]])
    return E, a["kind"], a["clip"], a["fold"], a["y"]


class Ens:
    """tile ve notile modellerinin olasılık ortalaması."""
    def __init__(self, mt, mn): self.mt, self.mn = mt, mn
    def predict_proba(self, pair): return (self.mt.predict_proba(pair[0]) + self.mn.predict_proba(pair[1])) / 2


def fit(E, y, m, Cc):
    return make_pipeline(StandardScaler(), LogisticRegression(C=Cc, class_weight="balanced", max_iter=2000)).fit(E[m], y[m])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", default="tile")
    ap.add_argument("--no-synth", action="store_true"); a = ap.parse_args()
    EE, kind, clip, fold, y = load()
    cands = ["tile", "notile", "concat", "ens"] if a.features == "auto" else [a.features]
    feat = lambda c, m: (EE["tile"][m], EE["notile"][m]) if c == "ens" else EE[c][m]

    def fitc(c, m, Cc):
        if c == "ens":
            return Ens(fit(EE["tile"], y, m, Cc), fit(EE["notile"], y, m, Cc))
        return fit(EE[c], y, m, Cc)
    meta = audio.load_meta(); real = kind == "real"
    use = np.ones(len(y), bool) if not a.no_synth else kind != "synth"
    lab = (meta.category == "car_horn").astype(int).values
    rows, sel, fold_models, oof_raw = [], [], {}, {}
    for f in range(1, 6):
        outer = [k for k in range(1, 6) if k != f]
        keys = [(c, Cc) for c in cands for Cc in CS]
        oof = {k: {} for k in keys}
        for v in outer:
            m = use & np.isin(fold, [k for k in outer if k != v])
            vi = np.where(meta.fold == v)[0]; mv = real & (fold == v)
            for c in cands:
                for Cc in CS:
                    if c == "ens":   # ens için tile/notile modelleri yeniden kullanılır
                        s = (oof_raw[("tile", Cc)] + oof_raw[("notile", Cc)]) / 2
                    else:
                        s = fitc(c, m, Cc).predict_proba(feat(c, mv))[:, 1]
                        oof_raw[(c, Cc)] = s
                    oof[(c, Cc)].update(clip_agg(s, clip[mv], vi))
        ids = np.where(meta.fold.isin(outer))[0]
        aps = {k: average_precision_score(lab[ids], [oof[k][i][0] for i in ids]) for k in keys}
        cb, Cb = max(aps, key=aps.get)
        th = {col: best_threshold(lab[ids], np.array([oof[(cb, Cb)][i][j] for i in ids]))[0] for j, col in enumerate(["p", "p2"])}
        model = fitc(cb, use & np.isin(fold, outer), Cb)
        te = np.where(meta.fold == f)[0]; mt = real & (fold == f)
        ct = clip_agg(model.predict_proba(feat(cb, mt))[:, 1], clip[mt], te)
        fold_models[f] = dict(model=model, features=cb, C=Cb, th=th)
        sel.append(dict(test_fold=f, features=cb, C=Cb, oof_ap=aps[(cb, Cb)], th_p=th["p"], th_p2=th["p2"]))
        for i in te:
            rows.append(dict(fold=f, clip=i, category=meta.category[i], y=int(lab[i]), p=ct[i][0], p2=ct[i][1],
                             th_p=th["p"], th_p2=th["p2"]))
        print(sel[-1], flush=True)
    name = f"nested_{a.features}" + ("_nosynth" if a.no_synth else "")
    joblib.dump(fold_models, OUT / f"fold_models_{name}.joblib")
    pd.DataFrame(sel).to_csv(OUT / f"selection_{name}.csv", index=False)
    df = pd.DataFrame(rows); df.to_csv(OUT / f"clip_predictions_{name}.csv", index=False)
    summarize(df, name)


if __name__ == "__main__":
    main()
