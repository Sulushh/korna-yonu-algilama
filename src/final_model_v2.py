"""Cihaza konacak son korna modeli: 5 katın tamamı + sentetik kornalar.
Öznitelik türü, C ve eşik, iç içe çapraz doğrulamada katlar için seçilenlerden (en sık öznitelik, medyan C ve eşik)
alınır. Bu modelin kendisi test edilmedi; başarımının tahmini, iç içe ÇD sonucudur (F1 0,87)."""
import joblib
import numpy as np
import pandas as pd

from . import config as C
from .train_pretrained_nested import Ens, fit, load
from .train_v2 import OUT


def main():
    sel = pd.read_csv(OUT / "selection_nested_auto.csv")
    feat = sel.features.mode()[0]; Cc = float(sel.C.median()); th = float(sel.th_p.median())
    EE, kind, clip, fold, y = load()
    m = np.ones(len(y), bool)
    model = Ens(fit(EE["tile"], y, m, Cc), fit(EE["notile"], y, m, Cc)) if feat == "ens" else fit(EE[feat], y, m, Cc)
    C.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(dict(model=model, features=feat, C=Cc, threshold=th, backbone="mn10_as"), C.MODEL_DIR / "horn_v2_efficientat_lr.joblib")
    print(dict(features=feat, C=Cc, threshold=th))


if __name__ == "__main__":
    main()
