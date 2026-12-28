"""Yeni dedektörün (EfficientAT gömme + LR + sentetik) gürültü dayanıklılığı ve 4 mikrofonun katkısı.

Deney A — tek kanal, SNR taraması: test katının korna pencereleri + aynı test katının trafik/rüzgâr sesleri.
Deney B — araç üstü 4 mikrofonlu tavan modülü (binalı sokak, pyroomacoustics, 32 kHz):
    (1) tek mikrofon, (2) 4 mikrofonun ortalaması, (3) tahmin edilen yöne yönlendirilmiş gecikme-topla
    hüzme oluşturma (delay-and-sum). Her test katı yalnızca kendi modeliyle değerlendirilir.
  python -m src.robustness_v2
"""
import json

import joblib
import numpy as np
import pandas as pd

from . import acoustics as A, audio, config as C, doa
from .plotstyle import setup
from .pretrained_embed import SR, Embedder, active, load_32k
from .train_v2 import OUT

SNRS = [-10, -5, 0, 5, 10, 20]


def make_noise32(scene, mics, rng, X, meta, pool_idx, wind_idx, n):
    srcs = []
    for _ in range(3):
        sig = np.asarray(X[rng.choice(pool_idx)]); sig = np.tile(sig, n // len(sig) + 2)[rng.integers(0, len(sig)):][:n]
        p, _ = A.source_position(scene, rng.uniform(0, 360), rng.uniform(8, 40), height=rng.uniform(0.5, 3))
        srcs.append((p, sig + 1e-4 * rng.standard_normal(n)))
    d = A.simulate(scene, mics, srcs, fs=SR)[:, :n]
    u = np.stack([np.tile(np.asarray(X[rng.choice(wind_idx)]), 2)[rng.integers(0, 5 * SR):][:n] for _ in range(4)])
    u = u + 1e-4 * rng.standard_normal(u.shape)
    return np.sqrt(0.7) * d / audio.rms(d.ravel()) + np.sqrt(0.3) * u / audio.rms(u.ravel())


def delay_and_sum(x, mics, az_deg, fs=SR):
    u = np.array([np.cos(np.radians(az_deg)), np.sin(np.radians(az_deg))])
    tau = -(mics[:2].T - mics[:2].mean(1)) @ u / C.SOUND_SPEED     # mikrofonun kaynağa göre gecikmesi
    X = np.fft.rfft(x, axis=1); f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    return np.fft.irfft((X * np.exp(2j * np.pi * f[None] * tau[:, None])).mean(0), n=x.shape[1])


def single_channel_matched(model_name="mn10_as", old_far=None):
    """Deney A'nın eşit yanlış alarm oranında tekrarı. Önerilen yöntemin eşiği (~0,985) çok tutucu olduğu için
    pencere düzeyinde eski CNN ile doğrudan kıyas yanıltıcı olur. Burada her katta eşik, yalnız gürültü
    pencerelerinde eski CNN'in yanlış alarm oranını (%4,7) verecek biçimde ayarlanır (yalnızca analiz amaçlı)."""
    rng = np.random.default_rng(C.SEED + 1)
    meta = audio.load_meta(); X = load_32k(meta); emb = Embedder(model_name)
    fm = joblib.load(OUT / "fold_models_nested_auto.joblib")
    old = pd.read_csv(C.RESULTS_DIR / "classifier_noise_robustness.csv")
    far = old_far if old_far is not None else float(old[old.snr_db == "yalnız gürültü"].recall.mean())

    def score(f, W):
        c = fm[f]["features"]; t = emb(W, tile=5)[0]; n = emb(W, tile=1)[0]
        X_ = {"tile": t, "notile": n, "concat": np.hstack([t, n]), "ens": (t, n)}[c]
        return fm[f]["model"].predict_proba(X_)[:, 1]
    rows = []
    for f in range(1, 6):
        horn = np.concatenate([active(np.asarray(X[i]), SR) for i in np.where((meta.fold == f) & (meta.category == "car_horn"))[0]])
        nidx = np.where((meta.fold == f) & meta.category.isin(C.NOISE_CLASSES))[0]
        noise = np.stack([np.asarray(X[rng.choice(nidx)])[(s := rng.integers(0, 4 * SR)):s + SR] for _ in range(400)])
        noise = noise[audio.rms(noise) > 1e-4]
        half = len(noise) // 2   # ilk yarı eşiği ayarlamak, ikinci yarı karıştırmak için
        th_m = float(np.quantile(score(f, noise[:half]), 1 - far))
        for snr in SNRS:
            mixed = np.stack([audio.mix_at_snr(h, noise[half + rng.integers(len(noise) - half)], snr) for h in horn])
            sc = score(f, mixed)
            rows.append(dict(fold=f, snr_db=snr, detect_own_th=float((sc >= fm[f]["th"]["p"]).mean()),
                             detect_matched_far=float((sc >= th_m).mean())))
    df = pd.DataFrame(rows); df.to_csv(OUT / "robustness_single_channel_matched.csv", index=False)
    g = df.groupby("snr_db")[["detect_own_th", "detect_matched_far"]].mean() * 100
    print(g.round(1))
    oldg = old[old.snr_db != "yalnız gürültü"].assign(snr_db=lambda d: d.snr_db.astype(float)).groupby("snr_db").recall.mean() * 100
    plt = setup()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(oldg.index, oldg.values, marker="o", color=C.C_ORANGE, label=f"Eski CNN (yanlış alarm %{far * 100:.1f})")
    ax.plot(g.index, g.detect_matched_far, marker="o", color=C.C_BLUE, label=f"Yeni, aynı yanlış alarm (%{far * 100:.1f})")
    ax.plot(g.index, g.detect_own_th, marker="o", color="#9cc4f0", label="Yeni, kendi eşiği (yanlış alarm ~%0,1)")
    ax.set_ylim(0, 102); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("1 sn pencerede tespit oranı (%)")
    ax.set_title("Trafik/rüzgâr gürültüsü altında tespit", fontsize=10); ax.legend(loc="lower right", fontsize=8)
    fig.savefig(OUT / "figures" / "v2_recall_vs_snr.png"); plt.close(fig)
    return g


def main(model_name="mn10_as", trials_per_fold=40):
    rng = np.random.default_rng(C.SEED)
    meta = audio.load_meta(); X = load_32k(meta); emb = Embedder(model_name)
    fm = joblib.load(OUT / "fold_models_nested_auto.joblib")   # önerilen yöntemin katlara özgü modelleri

    def score(f, W):
        W = np.atleast_2d(W); c = fm[f]["features"]
        t = emb(W, tile=5)[0] if c != "notile" else None
        n = emb(W, tile=1)[0] if c in ("notile", "concat", "ens") else None
        X_ = {"tile": t, "notile": n, "concat": None if n is None or t is None else np.hstack([t, n]), "ens": (t, n)}[c]
        return fm[f]["model"].predict_proba(X_)[:, 1]
    thr = lambda f: fm[f]["th"]["p"]
    rowsA, rowsB = [], []
    mics = A.array_geometry("tavan"); scene = A.make_scene("sokak")
    for f in range(1, 6):
        horn = np.concatenate([active(np.asarray(X[i]), SR) for i in np.where((meta.fold == f) & (meta.category == "car_horn"))[0]])
        nidx = np.where((meta.fold == f) & meta.category.isin(C.NOISE_CLASSES))[0]
        noise = np.stack([np.asarray(X[rng.choice(nidx)])[(s := rng.integers(0, 4 * SR)):s + SR] for _ in range(200)])
        noise = noise[audio.rms(noise) > 1e-4]
        for snr in SNRS:
            mixed = np.stack([audio.mix_at_snr(h, noise[rng.integers(len(noise))], snr) for h in horn])
            rowsA.append(dict(fold=f, snr_db=snr, detect=float((score(f, mixed) >= thr(f)).mean())))
        rowsA.append(dict(fold=f, snr_db="yalnız gürültü", detect=float((score(f, noise) >= thr(f)).mean())))

        # ---- Deney B: 4 mikrofon ----
        pool = np.where((meta.fold == f) & meta.category.isin(["engine", "train", "airplane", "helicopter"]))[0]
        wind = np.where((meta.fold == f) & meta.category.isin(["wind", "rain"]))[0]
        n = int(1.2 * SR)
        for t in range(trials_per_fold):
            h = horn[rng.integers(len(horn))]
            az, dist = rng.uniform(0, 360), rng.choice([5, 15, 30])
            p, _ = A.source_position(scene, az, dist)
            true_az = np.degrees(np.arctan2(p[1] - scene.car_center[1], p[0] - scene.car_center[0])) % 360
            clean = A.simulate(scene, mics, [(p, h)], fs=SR)
            cl = np.zeros((4, n)); m = min(n, clean.shape[1]); cl[:, :m] = clean[:, :m]
            nz2 = make_noise32(scene, mics, rng, X, meta, pool, wind, 2 * n)
            ps = np.mean(cl[:, :SR] ** 2)
            for snr in [-10, -5, 0, 5]:
                k = np.sqrt(ps / 10 ** (snr / 10)); y = (cl + nz2[:, n:] * k)[:, :SR]; ref = (nz2[:, :n] * k)[:, :SR]
                est = doa.srp_phat(y, mics, fs=SR, near_field=True, noise_ref=ref, noise_sub=True)
                W = np.stack([y[0], y.mean(0), delay_and_sum(y, mics, est)])
                s = score(f, W)
                for name, v in zip(["tek mikrofon", "4 mikrofon ortalaması", "yöne yönlendirilmiş hüzme (DAS)"], s):
                    rowsB.append(dict(fold=f, snr_db=snr, method=name, detect=int(v >= thr(f)),
                                      doa_err=float(doa.ang_err(est, true_az))))
        print(f"kat {f} bitti", flush=True)
    A_df, B_df = pd.DataFrame(rowsA), pd.DataFrame(rowsB)
    A_df.to_csv(OUT / "robustness_single_channel.csv", index=False); B_df.to_csv(OUT / "robustness_4mic.csv", index=False)
    a = A_df[A_df.snr_db != "yalnız gürültü"].assign(snr_db=lambda d: d.snr_db.astype(float)).groupby("snr_db").detect.agg(["mean", "std"])
    fa = A_df[A_df.snr_db == "yalnız gürültü"].detect.mean()
    b = B_df.pivot_table(index="method", columns="snr_db", values="detect", aggfunc="mean") * 100
    out = dict(tek_kanal_tespit_orani={str(k): round(v * 100, 1) for k, v in a["mean"].items()},
               yalniz_gurultu_yanlis_alarm=round(fa * 100, 2),
               dort_mikrofon_tespit_orani=b.round(1).to_dict(orient="index"))
    (OUT / "robustness_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))

    plt = setup()
    # tek kanal grafiği single_channel_matched() içinde (eşit yanlış alarm oranında) çizilir
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    for (name, r), col in zip(b.iterrows(), [C.C_AQUA, C.C_ORANGE, C.C_BLUE]):
        ax.plot(r.index, r.values, marker="o", color=col, label=name)
    ax.set_ylim(0, 102); ax.set_xlabel("SNR (dB, tek mikrofonda)"); ax.set_ylabel("Korna tespit oranı (%)")
    ax.set_title("Tavan modülü, binalı sokak: 4 mikrofonun katkısı\n(1 sn pencere, önerilen yöntemin kendi eşiği)", fontsize=9.5); ax.legend(loc="upper left", fontsize=8)
    fig.savefig(OUT / "figures" / "v2_4mic_detection.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    import torch
    torch.set_num_threads(3)
    single_channel_matched() if "--matched" in sys.argv else main()
