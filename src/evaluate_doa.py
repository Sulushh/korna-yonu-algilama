"""4 mikrofonlu araç dizisinde yön tahmini deneyleri.

Çalıştırma:  python -m src.evaluate_doa [--reps 2]
Çıktılar:   results/doa_raw.csv, results/doa_summary_table.csv, results/figures/doa_*.png
"""
import argparse
import time

import numpy as np
import pandas as pd

from . import acoustics as A, audio, config as C, doa, haptic
from .plotstyle import setup

ANGLES = np.arange(0, 360, 15)
DISTS = [5, 15, 30]
SNRS = [-10, -5, 0, 5, 10, 20]
SIG_LEN = int(1.2 * C.FS)
BEST = "SRP-PHAT + gürültü çıkarma"


def fit(x, n=SIG_LEN):
    out = np.zeros((x.shape[0], n)); m = min(n, x.shape[1]); out[:, :m] = x[:, :m]; return out


def make_noise(scene, mics, rng, X, meta, n=SIG_LEN):
    """Trafik gürültüsü: rastgele konumlarda 3 noktasal kaynak (motor/tren/uçak) + her mikrofona
    bağımsız rüzgâr gürültüsü. Güç oranı %70 yönlü / %30 bağımsız."""
    pool = np.where(meta.category.isin(["engine", "train", "airplane", "helicopter"]))[0]
    wind = np.where(meta.category.isin(["wind", "rain"]))[0]
    srcs = []
    for _ in range(3):
        sig = X[rng.choice(pool)]
        sig = np.tile(sig, n // len(sig) + 2)[rng.integers(0, len(sig)):][:n]
        p, _ = A.source_position(scene, rng.uniform(0, 360), rng.uniform(8, 40), height=rng.uniform(0.5, 3))
        srcs.append((p, sig + 1e-4 * rng.standard_normal(n)))
    directional = fit(A.simulate(scene, mics, srcs), n)
    unc = np.stack([np.tile(X[rng.choice(wind)], n // X.shape[1] + 2)[rng.integers(0, X.shape[1]):][:n] for _ in range(4)])
    unc = unc + 1e-4 * rng.standard_normal(unc.shape)
    directional /= audio.rms(directional.ravel()); unc /= audio.rms(unc.ravel())
    return np.sqrt(0.7) * directional + np.sqrt(0.3) * unc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--plots-only", action="store_true"); args = ap.parse_args()
    rng = np.random.default_rng(C.SEED)
    meta = audio.load_meta(); X = audio.load_all_audio(meta)
    horns = [audio.loudest_segment(X[i]) for i in np.where(meta.category == "car_horn")[0]]
    rows = []
    t0 = time.time()
    for arr in A.ARRAYS:
        mics = A.array_geometry(arr)
        for sc in A.SCENES:
            scene = A.make_scene(sc)
            for az0 in ANGLES:
                for dist in DISTS:
                    for rep in range(args.reps):
                        az = (az0 + rng.uniform(-7, 7)) % 360
                        p, d_real = A.source_position(scene, az, dist)
                        true_az = np.degrees(np.arctan2(p[1] - scene.car_center[1], p[0] - scene.car_center[0])) % 360
                        h = horns[rng.integers(len(horns))]
                        clean = fit(A.simulate(scene, mics, [(p, h)]))
                        # 2 kat uzun gürültü: ilk yarısı "korna öncesi" referans, ikinci yarısı kornayla karışır
                        noise2 = make_noise(scene, mics, rng, X, meta, n=2 * SIG_LEN)
                        noise_ref, noise = noise2[:, :SIG_LEN], noise2[:, SIG_LEN:]
                        ps = np.mean(clean[:, :C.FS] ** 2)
                        for snr in SNRS:
                            k = np.sqrt(ps / 10 ** (snr / 10))
                            y, yref = clean + noise * k, noise_ref * k
                            for mname, f in doa.METHODS.items():
                                ts = time.perf_counter(); est = f(y, mics, yref); te = time.perf_counter() - ts
                                rows.append(dict(array=arr, scene=sc, true_az=true_az, dist=dist, dist_real=d_real, rep=rep,
                                                 snr_db=snr, method=mname, est_az=est, err=float(doa.ang_err(est, true_az)),
                                                 zone_ok=int(haptic.zone4(est) == haptic.zone4(true_az)),
                                                 zone8_ok=int(haptic.zone8(est) == haptic.zone8(true_az)),
                                                 time_ms=te * 1000))
            print(f"{arr}/{sc} bitti ({time.time() - t0:.0f} sn)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "doa_raw.csv", index=False)
    make_tables_and_figures(df)


def make_tables_and_figures(df):
    g = df.groupby(["array", "scene", "method"])
    tab = pd.DataFrame({
        "ortalama_hata_deg": g.err.mean(), "medyan_hata_deg": g.err.median(),
        "hata_<=15deg_%": g.err.apply(lambda e: (e <= 15).mean() * 100),
        "4_bolge_dogruluk_%": g.zone_ok.mean() * 100, "8_yon_dogruluk_%": g.zone8_ok.mean() * 100,
        "sure_ms": g.time_ms.mean()}).round(2).reset_index()
    tab["array"] = tab.array.map(A.ARRAYS); tab["scene"] = tab.scene.map(A.SCENES)
    tab.to_csv(C.RESULTS_DIR / "doa_summary_table.csv", index=False)
    snr_tab = df.pivot_table(index=["array", "scene", "method"], columns="snr_db", values="zone_ok", aggfunc="mean").mul(100).round(1)
    snr_tab.to_csv(C.RESULTS_DIR / "doa_zone_accuracy_by_snr.csv")
    med_tab = df.pivot_table(index=["array", "scene", "method"], columns="snr_db", values="err", aggfunc="median").round(1)
    med_tab.to_csv(C.RESULTS_DIR / "doa_median_error_by_snr.csv")

    plt = setup()
    colors = [C.C_BLUE, C.C_ORANGE, C.C_AQUA, C.C_YELLOW, "#ee7fac"]
    methods = list(doa.METHODS)
    for metric, ylabel, fname in [("err", "Medyan açı hatası (°)", "doa_error_vs_snr.png"),
                                  ("zone_ok", "4 bölge doğruluğu (%)", "doa_zone_acc_vs_snr.png")]:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
        for r, arr in enumerate(A.ARRAYS):
            for c, sc in enumerate(A.SCENES):
                ax = axes[r, c]
                sub = df[(df.array == arr) & (df.scene == sc)]
                for m, col in zip(methods, colors):
                    s = sub[sub.method == m].groupby("snr_db")[metric]
                    v = s.median() if metric == "err" else s.mean() * 100
                    ax.plot(v.index, v.values, marker="o", color=col, label=m)
                ax.set_title(f"{A.ARRAYS[arr]}\n{A.SCENES[sc]}", fontsize=9.5)
                if c == 0: ax.set_ylabel(ylabel)
                if r == 1: ax.set_xlabel("SNR (dB)")
                if metric == "zone_ok": ax.set_ylim(0, 102)
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(C.FIG_DIR / fname); plt.close(fig)

    # en iyi yöntem: kornanın geldiği bölgeye göre 4 bölge doğruluğu (SNR = 0 dB)
    zones = ["ÖN", "SOL", "ARKA", "SAĞ"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, arr in zip(axes, A.ARRAYS):
        for k, (sc, col) in enumerate(zip(A.SCENES, [C.C_BLUE, C.C_ORANGE])):
            sub = df[(df.array == arr) & (df.scene == sc) & (df.method == BEST) & (df.snr_db == 0)]
            v = sub.groupby(haptic.zone4(sub.true_az)).zone_ok.mean().reindex(range(4)) * 100
            ax.bar(np.arange(4) + (k - 0.5) * 0.36, v.values, width=0.34, color=col, label=A.SCENES[sc])
            for x, y in zip(np.arange(4) + (k - 0.5) * 0.36, v.values):
                ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=8)
        ax.set_xticks(range(4), zones); ax.set_ylim(0, 122); ax.grid(axis="x", visible=False)
        ax.set_title(f"{A.ARRAYS[arr]} — SNR 0 dB", fontsize=9.5)
    axes[0].set_ylabel("4 bölge doğruluğu (%)"); axes[0].legend(fontsize=8, loc="upper left", ncol=2)
    fig.suptitle(f"Kornanın geldiği yöne göre doğruluk ({BEST})", fontsize=10.5)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "doa_zone_acc_by_direction.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for arr, col in zip(A.ARRAYS, [C.C_BLUE, C.C_ORANGE]):
        sub = df[(df.array == arr) & (df.method == BEST)]
        v = sub.groupby("dist").zone_ok.mean() * 100
        ax.plot(v.index, v.values, marker="o", color=col, label=A.ARRAYS[arr])
    ax.set_xlabel("Korna mesafesi (m)"); ax.set_ylabel("4 bölge doğruluğu (%)"); ax.set_ylim(0, 102)
    ax.set_title(f"Mesafeye göre doğruluk ({BEST}, tüm SNR'ler)", fontsize=9.5); ax.legend()
    fig.savefig(C.FIG_DIR / "doa_zone_acc_vs_distance.png"); plt.close(fig)
    print(tab.to_string())
    print(snr_tab.to_string())


if __name__ == "__main__":
    import sys
    if "--plots-only" in sys.argv:   # deneyleri tekrar koşmadan tablo/grafikleri yeniden üret
        sys.argv.remove("--plots-only")
        C.FIG_DIR.mkdir(parents=True, exist_ok=True)
        make_tables_and_figures(pd.read_csv(C.RESULTS_DIR / "doa_raw.csv"))
    else:
        main()
