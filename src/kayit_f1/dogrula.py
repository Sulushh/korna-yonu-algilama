"""F1 0,95 sonucunu baştan hesaplar: beş kat modelinin her biri, eğitimde görmediği ESC-50 katını puanlar (~5 dk).

  python -m src.kayit_f1.dogrula        # yalnızca ESC-50 gerekir (python -m src.veri_indir)
"""
import os
import warnings
from multiprocessing import get_context

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

from . import config as C, esc_f1 as F, esc_model as M
from ..efficientat.model import load_pretrained
from ..efficientat.preprocess import AugmentMelSTFT

_ag = None


def gomme(yol):
    global _ag
    warnings.filterwarnings("ignore")
    if _ag is None:
        torch.set_num_threads(1)
        _ag = load_pretrained("mn10_as"), AugmentMelSTFT(n_mels=128, sr=F.SR, win_length=800, hopsize=320).eval()
    V = np.stack(F.forms(F.rd(yol).astype(np.float32), None))
    with torch.no_grad():
        return _ag[0](_ag[1](torch.from_numpy(V)).unsqueeze(1))[1].numpy().reshape(1, -1)


def main():
    meta = pd.read_csv(C.ESC / "meta" / "esc50.csv"); kat = joblib.load(C.MODEL)["kat"]
    with get_context("spawn").Pool(max(1, min(4, os.cpu_count() or 1))) as p:
        E = np.concatenate(list(p.imap(gomme, [str(C.ESC / "audio" / f) for f in meta.filename], chunksize=16)))
    y = (meta.category == "car_horn").astype(int).values; t = np.zeros(len(y), int)
    for f, m in kat.items():
        q = (meta.fold == f).values; t[q] = M.puan(m, E[q]) >= m["esik"]
    kayitli = pd.read_csv(C.OUT / "esc50_f1_tahminler.csv").sort_values("klip").tahmin.values
    print(f"F1 {f1_score(y, t):.3f}  kesinlik {precision_score(y, t):.3f}  duyarlılık {recall_score(y, t):.3f}  "
          f"yakalama {(t & y).sum()}/{y.sum()}  yanlış alarm {(t & (1 - y)).sum()}/{(1 - y).sum()}")
    print("kayıtlı tahminlerden farklı klip sayısı:", int((kayitli != t).sum()))


if __name__ == "__main__":
    main()
