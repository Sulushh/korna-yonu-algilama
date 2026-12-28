"""(1) Raporlanan F1'i üreten 5 kat modelini yeniden kurar ve sayıyı doğrular, (2) tüm verilerle son modeli kaydeder.
  python -m src.kayit_f1.esc_model            → models/korna_5sn_modeli.joblib
  python -m src.kayit_f1.esc_model kayit.wav  → tek bir ses dosyasında korna var mı?"""
import sys, warnings
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold
from . import config as C, esc_f1 as F
P = C.MODEL


def fit(d, X, tr, c):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3
    m = LogisticRegression(C=c, class_weight="balanced", max_iter=400).fit(((X[tr] - mu) / sd).astype(np.float64), d["y"][tr], sample_weight=np.where(d["aug"], .3, 1.)[tr])
    return dict(mu=mu, sd=sd, w=m.coef_[0].astype(np.float32), b=float(m.intercept_[0]))


def puan(m, X): return ((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"]


def main(secim):
    d = {k: v for k, v in np.load(F.OUTF).items()}; pr = pd.read_csv(C.OUT / "esc50_f1_tahminler.csv"); esc = (d["set"] == "esc") & ~d["aug"]; out = {"kat": {}}; y, t, p = [], [], []
    for f, fe, st, c in secim:
        X = d["E"][:, F.cols(fe)]; m = fit(d, X, np.isin(d["set"], F.SETS[st]) & (d["fold"] != f), c); th = float(pr[pr.kat == f].th.iloc[0]); q = esc & (d["fold"] == f); s = puan(m, X[q]); y += d["y"][q].tolist(); t += (s >= th).astype(int).tolist(); p += (s - th).tolist(); out["kat"][f] = dict(m, oznitelik=fe, veri=st, C=c, esik=th)
    y, t, p = map(np.array, (y, t, p)); print(f"doğrulama: F1 {f1_score(y, t):.3f} kesinlik {precision_score(y, t):.3f} duyarlılık {recall_score(y, t):.3f} yakalama {(t & y).sum()}/40 yanlış alarm {(t & (1 - y)).sum()}/1960 AUC {roc_auc_score(y, p):.4f}")
    b = None                                    # son model: 5 katlı çapraz doğrulamayla seçim, sonra tüm verilerle eğitim
    for st in F.SETS:
        X = d["E"][:, F.cols("mn10")]
        for c in F.CS:
            s = np.zeros(len(X))
            for f in range(1, 6): q = esc & (d["fold"] == f); s[q] = puan(fit(d, X, np.isin(d["set"], F.SETS[st]) & (d["fold"] != f), c), X[q])
            z, yy = s[esc], d["y"][esc]; a = AP(yy, z)
            if b is None or a > b[0]: u = np.sort(z)[-120:]; g = [f1_score(yy, z >= v) for v in u]; b = (a, st, c, float(u[int(np.argmax(g))]))
    _, st, c, th = b; X = d["E"][:, F.cols("mn10")]; out["son"] = dict(fit(d, X, np.isin(d["set"], F.SETS[st]), c), oznitelik="mn10", veri=st, C=c, esik=th); P.parent.mkdir(exist_ok=True); joblib.dump(out, P, compress=3); print("son model:", st, c, round(th, 2))


def dosya(w):
    import torch; from ..efficientat.model import load_pretrained; from ..efficientat.preprocess import AugmentMelSTFT
    m = joblib.load(P)["son"]; V = np.stack(F.forms(F.rd(w).astype(np.float32), None))
    with torch.no_grad(): E = load_pretrained("mn10_as")(AugmentMelSTFT(n_mels=128, sr=F.SR, win_length=800, hopsize=320).eval()(torch.from_numpy(V)).unsqueeze(1))[1].numpy().reshape(1, -1)
    s = float(puan(m, E)[0]); print("KORNA" if s >= m["esik"] else "korna yok", f"(puan {s:.2f}, eşik {m['esik']:.2f})")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if len(sys.argv) > 1: dosya(sys.argv[1])
    else: main([(1, "mn10", "hepsi", .003), (2, "mn10", "esc", .003), (3, "mn10", "esc", .001), (4, "mn10", "esc", .003), (5, "mn10", "esc", .003)])
