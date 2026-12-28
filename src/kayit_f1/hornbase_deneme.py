"""Son F1 modelinin gerçek araç içi kayıtlarda (HornBase, 1 sn'lik parçalar, eğitimde hiç kullanılmadı) denenmesi.
  python -m src.kayit_f1.hornbase_deneme <HornBase Dataset klasörü>"""
import sys
from pathlib import Path
import joblib, numpy as np, torch
from sklearn.metrics import roc_auc_score, f1_score
from . import esc_f1 as F, esc_model as M
from ..efficientat.model import load_pretrained
from ..efficientat.preprocess import AugmentMelSTFT

def main():
    m = joblib.load(M.P)["son"]; fs = sorted(Path(sys.argv[1]).glob("*.wav")); net = load_pretrained("mn10_as"); mel = AugmentMelSTFT(n_mels=128, sr=F.SR, win_length=800, hopsize=320).eval(); s = []; torch.set_num_threads(2)
    y = np.array([0 if p.stem.strip("_").split("_")[3].startswith("N") else 1 for p in fs]); g = np.array(["_".join(p.stem.strip("_").split("_")[1:3]) for p in fs])
    for a in range(0, len(fs), 16):
        V = np.concatenate([np.stack(F.forms(F.rd(p).astype(np.float32), None)) for p in fs[a:a + 16]])
        with torch.no_grad(): s.append(M.puan(m, net(mel(torch.from_numpy(V)).unsqueeze(1))[1].numpy().reshape(len(V) // 2, -1)))
    s = np.concatenate(s); t = s >= m["esik"]; r = np.random.default_rng(0); u = np.unique(g); b = []
    for _ in range(1000): i = np.concatenate([np.where(g == k)[0] for k in r.choice(u, len(u))]); b.append(roc_auc_score(y[i], s[i]))
    print(f"HornBase: AUC {roc_auc_score(y, s):.3f} [{np.percentile(b, 2.5):.2f}-{np.percentile(b, 97.5):.2f}] | aynı eşikle yakalama {t[y == 1].sum()}/{y.sum()} yanlış alarm {t[y == 0].sum()}/{(1 - y).sum()} F1 {f1_score(y, t):.3f}")

if __name__ == "__main__": main()
