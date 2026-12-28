"""Eski ve yeni yöntemlerin aynı 2000 klip üzerindeki karşılaştırma tablosu + %95 bootstrap güven aralıkları."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

from . import config as C
from .train_v2 import OUT

METHODS = [  # (ad, dosya, puan sütunu, eşik sütunu veya sabit eşik, açıklama)
    ("Eski CNN (rapordaki, eşik 0,5)", C.RESULTS_DIR / "classifier_clip_predictions.csv", "p", 0.5),
    ("Kendi CNN + sentetik korna (iç doğrulamalı eşik)", OUT / "clip_predictions_v2.csv", "p", "th_p"),
    ("EfficientAT + LR, sentetik yok (iç içe ÇD)", OUT / "clip_predictions_nested_auto_nosynth.csv", "p", "th_p"),
    ("EfficientAT + LR + sentetik korna (iç içe ÇD) — ÖNERİLEN", OUT / "clip_predictions_nested_auto.csv", "p", "th_p"),
    ("ÖNERİLEN + ardışık 2 pencere onayı", OUT / "clip_predictions_nested_auto.csv", "p2", "th_p2"),
]


def main(B=2000):
    rng = np.random.default_rng(0)
    rows = []
    base = None
    for name, path, col, th in METHODS:
        d = pd.read_csv(path).sort_values("clip").reset_index(drop=True)
        if base is None:
            base = d["clip"].values
        assert (d["clip"].values == base).all(), "aynı 2000 klip değil"
        pred = (d[col] >= (d[th] if isinstance(th, str) else th)).astype(int).values
        y = d.y.values
        f1s = []
        for _ in range(B):     # klipleri yeniden örnekleyerek F1 güven aralığı
            i = rng.integers(0, len(y), len(y)); f1s.append(f1_score(y[i], pred[i], zero_division=0))
        lo, hi = np.percentile(f1s, [2.5, 97.5])
        rows.append({"yontem": name, "F1": f1_score(y, pred), "F1_%95_GA": f"{lo:.2f}-{hi:.2f}",
                     "kesinlik": precision_score(y, pred, zero_division=0), "duyarlilik": recall_score(y, pred),
                     "yanlis_alarm_orani_%": 100 * pred[y == 0].mean(),
                     "dogru_tespit": f"{int(pred[y == 1].sum())}/{int(y.sum())}",
                     "yanlis_alarm": f"{int(pred[y == 0].sum())}/{int((y == 0).sum())}",
                     "AUC": roc_auc_score(y, d.p), "AP": average_precision_score(y, d.p)})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "comparison_table.csv", index=False)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
