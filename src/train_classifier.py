"""Korna tanıma: ESC-50 üzerinde 5 katlı çapraz doğrulama ile küçük CNN eğitimi ve değerlendirmesi.

Çalıştırma:  python -m src.train_classifier [--epochs 15]
Çıktılar:   results/classifier_*.csv, results/figures/clf_*.png, models/horn_cnn.pt
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, accuracy_score)

from . import audio, config as C, features
from .model import HornCNN, n_params
from .plotstyle import setup

POS = "car_horn"
TEST_SNRS = [-10, -5, 0, 5, 10, 20]


def build_windows(X, meta, idx):
    wins, labels, clip_ids = [], [], []
    for i in idx:
        w = audio.active_windows(X[i])
        if len(w) == 0:
            w = audio.frame(X[i])[:1]
        wins.append(w)
        labels += [int(meta.category[i] == POS)] * len(w)
        clip_ids += [i] * len(w)
    return np.concatenate(wins), np.array(labels), np.array(clip_ids)


def noise_bank(X, meta, idx, rng, n=400):
    nidx = [i for i in idx if meta.category[i] in C.NOISE_CLASSES]
    bank = []
    W = int(C.WIN_SEC * C.FS)
    for _ in range(n):
        i = rng.choice(nidx)
        s = rng.integers(0, X.shape[1] - W)
        seg = X[i, s:s + W]
        if audio.rms(seg) > 1e-4:
            bank.append(seg)
    return np.stack(bank)


def augment_positive(w_pos, bank, rng, factor):
    out = []
    for _ in range(factor):
        for w in w_pos:
            y = np.roll(w, rng.integers(-C.FS // 4, C.FS // 4))
            if rng.random() < 0.8:
                y = audio.mix_at_snr(y, bank[rng.integers(len(bank))], rng.uniform(-5, 20))
            out.append(y * rng.uniform(0.3, 1.5))
    return np.stack(out)


def train_model(Xf, y, epochs, rng_seed, log=None, neg_per_epoch=8000, hard_mask=None):
    torch.manual_seed(rng_seed)
    model = HornCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor(2.0)   # kaçırılan korna, yanlış alarmdan biraz daha pahalı
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.from_numpy(Xf), torch.from_numpy(y.astype(np.float32))
    g = torch.Generator().manual_seed(rng_seed)
    for ep in range(epochs):
        model.train()
        # her epokta tüm pozitifler + rastgele negatif alt kümesi (CPU'da hızlı eğitim)
        pos_i = torch.where(yt == 1)[0]; neg_i = torch.where(yt == 0)[0]
        if hard_mask is not None:   # trafik benzeri zor negatifler her epokta kullanılır
            hard = torch.from_numpy(hard_mask)
            neg_h, neg_e = neg_i[hard[neg_i]], neg_i[~hard[neg_i]]
            neg_i = torch.cat([neg_h, neg_e[torch.randperm(len(neg_e), generator=g)[:max(0, neg_per_epoch - len(neg_h))]]])
        else:
            neg_i = neg_i[torch.randperm(len(neg_i), generator=g)[:neg_per_epoch]]
        sel = torch.cat([pos_i, neg_i])
        perm = sel[torch.randperm(len(sel), generator=g)]
        tot = 0.0
        for b in range(0, len(perm), 128):
            j = perm[b:b + 128]
            xb = Xt[j]
            # SpecAugment benzeri frekans maskesi
            if np.random.random() < 0.5:
                f0 = np.random.randint(0, C.N_MELS - 8)
                xb = xb.clone(); xb[:, :, f0:f0 + np.random.randint(0, 8)] = 0
            opt.zero_grad()
            loss = lossf(model(xb), yt[j])
            loss.backward(); opt.step()
            tot += loss.item() * len(j)
        sched.step()
        if log is not None:
            log.append(tot / len(perm))
    return model


@torch.no_grad()
def predict(model, Xf):
    model.eval()
    return torch.sigmoid(torch.cat([model(torch.from_numpy(Xf[b:b + 512])) for b in range(0, len(Xf), 512)])).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--aug", type=int, default=12, help="korna penceresi başına artırma sayısı")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    rng = np.random.default_rng(C.SEED)
    np.random.seed(C.SEED)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True); C.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    meta = audio.load_meta()
    X = audio.load_all_audio(meta)
    clip_rows, robust_rows, losses = [], [], {}
    win_true, win_prob = [], []

    for fold in range(1, 6):
        t0 = time.time()
        tr = np.where(meta.fold != fold)[0]; te = np.where(meta.fold == fold)[0]
        bank_tr = noise_bank(X, meta, tr, rng)
        w, y, cid_tr = build_windows(X, meta, tr)
        hard_neg = meta.category.values[cid_tr[y == 0]]
        hard_neg = np.isin(hard_neg, C.NOISE_CLASSES + C.HARD_NEGATIVES)
        w_aug = augment_positive(w[y == 1], bank_tr, rng, args.aug)
        w_neg = w[y == 0].copy()
        # negatiflerin yarısına da aynı gürültüyü ekle: model "gürültülü = korna" öğrenmesin
        for k in np.where(rng.random(len(w_neg)) < 0.5)[0]:
            w_neg[k] = audio.mix_at_snr(w_neg[k], bank_tr[rng.integers(len(bank_tr))], rng.uniform(-5, 20))
        w_all = np.concatenate([w_neg, w_aug])
        y_all = np.concatenate([np.zeros((y == 0).sum()), np.ones(len(w_aug))]).astype(int)
        Xf = features.logmel(w_all)
        log = []
        hard_mask = np.concatenate([hard_neg, np.zeros(len(w_aug), bool)])
        model = train_model(Xf, y_all, args.epochs, C.SEED + fold, log, hard_mask=hard_mask)
        losses[fold] = log

        # --- test: pencere ve klip düzeyi ---
        wt, yt, cid = build_windows(X, meta, te)
        p = predict(model, features.logmel(wt))
        win_true.append(yt); win_prob.append(p)
        for i in te:
            m = cid == i
            pi = p[m]
            p2 = float(np.max(np.minimum(pi[:-1], pi[1:]))) if len(pi) > 1 else float(pi[0])
            clip_rows.append(dict(fold=fold, clip=i, category=meta.category[i],
                                  y=int(meta.category[i] == POS), p=float(pi.max()), p_ardisik2=p2))

        # --- gürültü dayanıklılığı: test kornaları + test katındaki trafik gürültüsü ---
        bank_te = noise_bank(X, meta, te, rng, n=200)
        w_pos = wt[yt == 1]
        for snr in TEST_SNRS:
            mixed = np.stack([audio.mix_at_snr(x, bank_te[rng.integers(len(bank_te))], snr) for x in w_pos])
            pr = predict(model, features.logmel(mixed))
            robust_rows.append(dict(fold=fold, snr_db=snr, n=len(pr), recall=float((pr > 0.5).mean())))
        pn = predict(model, features.logmel(bank_te))
        robust_rows.append(dict(fold=fold, snr_db="yalnız gürültü", n=len(pn), recall=float((pn > 0.5).mean())))

        if fold == 5:   # 1-4. katlarla eğitilen model: uçtan uca demoda 5. kat kornalarıyla kullanılır
            torch.save(model.state_dict(), C.MODEL_DIR / "horn_cnn.pt")
        print(f"kat {fold}: {time.time() - t0:.0f} sn, eğitim penceresi={len(y_all)}")

    clips = pd.DataFrame(clip_rows)
    clips.to_csv(C.RESULTS_DIR / "classifier_clip_predictions.csv", index=False)
    yw, pw = np.concatenate(win_true), np.concatenate(win_prob)
    yc, pc = clips.y.values, clips.p.values
    pred = (pc > 0.5).astype(int)

    per_fold = []
    for fold, g in clips.groupby("fold"):
        pr = (g.p > 0.5).astype(int)
        per_fold.append(dict(fold=fold, accuracy=accuracy_score(g.y, pr), precision=precision_score(g.y, pr, zero_division=0),
                             recall=recall_score(g.y, pr), f1=f1_score(g.y, pr), auc=roc_auc_score(g.y, g.p)))
    pf = pd.DataFrame(per_fold)
    summary = dict(
        n_params=n_params(HornCNN()),
        clip_accuracy=accuracy_score(yc, pred), clip_balanced_accuracy=(recall_score(yc, pred) + recall_score(1 - yc, 1 - pred)) / 2,
        clip_precision=precision_score(yc, pred), clip_recall=recall_score(yc, pred), clip_f1=f1_score(yc, pred),
        clip_auc=roc_auc_score(yc, pc), window_auc=roc_auc_score(yw, pw),
        window_accuracy=accuracy_score(yw, pw > 0.5), window_recall=recall_score(yw, pw > 0.5),
        window_precision=precision_score(yw, pw > 0.5),
        f1_mean_over_folds=pf.f1.mean(), f1_std_over_folds=pf.f1.std(),
    )
    pred2 = (clips.p_ardisik2.values > 0.5).astype(int)
    summary.update(ardisik2_precision=precision_score(yc, pred2), ardisik2_recall=recall_score(yc, pred2),
                   ardisik2_f1=f1_score(yc, pred2), ardisik2_false_alarm_rate=float(pred2[yc == 0].mean()),
                   clip_false_alarm_rate=float(pred[yc == 0].mean()))
    # eşik taraması (klip düzeyi, tek pencere kuralı)
    thr_rows = []
    for th in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
        for col in ["p", "p_ardisik2"]:
            pr = (clips[col].values > th).astype(int)
            thr_rows.append(dict(kural="tek pencere" if col == "p" else "ardışık 2 pencere", esik=th,
                                 dogru_tespit_orani=recall_score(yc, pr), yanlis_alarm_orani=pr[yc == 0].mean(),
                                 kesinlik=precision_score(yc, pr, zero_division=0), f1=f1_score(yc, pr)))
    pd.DataFrame(thr_rows).round(4).to_csv(C.RESULTS_DIR / "classifier_threshold_sweep.csv", index=False)
    pf.to_csv(C.RESULTS_DIR / "classifier_per_fold.csv", index=False)
    (C.RESULTS_DIR / "classifier_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # zor negatifler: sınıf başına yanlış alarm oranı
    fp = clips[clips.y == 0].groupby("category").p.apply(lambda s: (s > 0.5).mean()).sort_values(ascending=False)
    fp.rename("yanlis_alarm_orani").to_csv(C.RESULTS_DIR / "classifier_false_alarm_by_class.csv")
    rob = pd.DataFrame(robust_rows)
    rob.to_csv(C.RESULTS_DIR / "classifier_noise_robustness.csv", index=False)

    # ---------------- grafikler ----------------
    plt = setup()
    cm = confusion_matrix(yc, pred)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    labs = ["Korna değil", "Korna"]
    ax.set_xticks([0, 1], labs); ax.set_yticks([0, 1], labs)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else C.C_TEXT, fontsize=13)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    ax.set_title("Karışıklık matrisi (klip düzeyi, 5 katlı ÇD)")
    fig.savefig(C.FIG_DIR / "clf_confusion_matrix.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for yy, pp, lab, col in [(yc, pc, f"Klip (AUC={summary['clip_auc']:.3f})", C.C_BLUE),
                             (yw, pw, f"1 sn pencere (AUC={summary['window_auc']:.3f})", C.C_ORANGE)]:
        fpr, tpr, _ = roc_curve(yy, pp); ax.plot(fpr, tpr, color=col, label=lab)
    ax.plot([0, 1], [0, 1], color="#aaaaaa", lw=1, ls="--")
    ax.set_xlabel("Yanlış alarm oranı"); ax.set_ylabel("Doğru tespit oranı"); ax.set_title("ROC eğrisi")
    ax.legend(loc="lower right"); fig.savefig(C.FIG_DIR / "clf_roc.png"); plt.close(fig)

    r = rob[rob.snr_db != "yalnız gürültü"].copy(); r["snr_db"] = r.snr_db.astype(float)
    agg = r.groupby("snr_db").recall.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.errorbar(agg.index, agg["mean"] * 100, yerr=agg["std"] * 100, color=C.C_BLUE, marker="o", capsize=3)
    fa = rob[rob.snr_db == "yalnız gürültü"].recall.mean() * 100
    ax.axhline(fa, color=C.C_ORANGE, ls="--", lw=1.5)
    ax.text(agg.index.min(), fa + 2, f"yalnız trafik gürültüsünde yanlış alarm: %{fa:.1f}", fontsize=8.5)
    ax.set_ylim(0, 105); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Korna tespit oranı (%)")
    ax.set_title("Trafik/rüzgâr gürültüsü altında tespit (1 sn pencere)")
    fig.savefig(C.FIG_DIR / "clf_recall_vs_snr.png"); plt.close(fig)

    top = fp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.barh(top.index, top.values * 100, color=C.C_BLUE, height=0.6)
    ax.set_xlabel("Korna sanılan klip oranı (%)"); ax.set_title("En çok yanlış alarm veren sınıflar")
    fig.savefig(C.FIG_DIR / "clf_false_alarms_by_class.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for f, l in losses.items():
        ax.plot(range(1, len(l) + 1), l, lw=1.5, label=f"Kat {f}")
    ax.set_xlabel("Epok"); ax.set_ylabel("Eğitim kaybı"); ax.set_title("Eğitim kaybı"); ax.legend(ncol=2, fontsize=8)
    fig.savefig(C.FIG_DIR / "clf_training_loss.png"); plt.close(fig)

    # örnek log-mel
    hi = np.where(meta.category == POS)[0][0]
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.imshow(features.logmel(audio.loudest_segment(X[hi]))[0, 0], origin="lower", aspect="auto", cmap="magma",
              extent=[0, C.WIN_SEC, 0, C.N_MELS]); ax.grid(False)
    ax.set_xlabel("Zaman (sn)"); ax.set_ylabel("Mel bandı"); ax.set_title("Örnek korna: log-mel spektrogram")
    fig.savefig(C.FIG_DIR / "clf_example_logmel.png"); plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(agg)
    print(fp.head(8))


if __name__ == "__main__":
    main()
