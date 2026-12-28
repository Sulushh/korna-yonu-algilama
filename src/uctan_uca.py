"""Uçtan uca deney: dört yönden korna gelen 15 sn'lik sabit sahne (binalı sokak, tavan modülü, SNR 10 dB).

  python -m src.uctan_uca      # results_v3/uctan_uca.json, uctan_uca.gif ve figures/demo_frame_*.png

Aynı sinyaller hem önerilen modelle (EfficientAT + LR) hem başlangıç modeliyle (küçük CNN) çözülür. Sinyal 32 kHz'de
simüle edilir, CNN için 16 kHz'e indirilir. Kornalar ve arka plan sesleri yalnızca ESC-50'nin 5. katından alınır;
iki model de 1-4. katlarla eğitildi. Canlı uygulama ve rastgele denemeler de sahne işlevlerini buradan kullanır.
"""
import json
from functools import lru_cache

import numpy as np
import soundfile as sf
import soxr

from . import acoustics as A, audio, config as C, haptic
from .pipeline import SR, HornPipeline

OUT = C.ROOT / "results_v3"
FOLD = 5
DUR = 15.0
EVENTS = [  # (başlangıç sn, azimut°, mesafe m) — 0° ön, 90° sol, 180° arka, 270° sağ
    (1.0, 120, 10), (4.5, 270, 8), (8.0, 20, 20), (11.5, 190, 12)]


@lru_cache(maxsize=None)
def clip32(fn):
    x, fs = sf.read(C.ESC50_DIR / "audio" / fn, dtype="float32")
    return soxr.resample(x if x.ndim == 1 else x.mean(1), fs, SR).astype(np.float32)


def fold5(meta, cats):
    return list(meta[(meta.fold == FOLD) & meta.category.isin(cats)].filename)


def horn_bank(meta):
    return [audio.loudest_segment(clip32(fn), sec=1.2, fs=SR) for fn in fold5(meta, ["car_horn"])]


def loop(x, n, rng):
    return np.tile(x, n // len(x) + 2)[rng.integers(0, len(x)):][:n]


def make_noise(scene, mics, rng, meta, n):
    """Trafik gürültüsü (3 noktasal trafik kaynağı + mikrofon başına rüzgâr/yağmur, %70/%30),
    yalnızca 5. katın sesleriyle ve 32 kHz'de."""
    pool, wind = fold5(meta, ["engine", "train", "airplane", "helicopter"]), fold5(meta, ["wind", "rain"])
    srcs = []
    for _ in range(3):
        sig = loop(clip32(pool[rng.integers(len(pool))]), n, rng)
        p, _ = A.source_position(scene, rng.uniform(0, 360), rng.uniform(8, 40), height=rng.uniform(0.5, 3))
        srcs.append((p, sig + 1e-4 * rng.standard_normal(n)))
    d = A.simulate(scene, mics, srcs, fs=SR)[:, :n]
    u = np.stack([loop(clip32(wind[rng.integers(len(wind))]), n, rng) for _ in range(4)]) + 1e-4 * rng.standard_normal((4, n))
    return np.sqrt(0.7) * d / audio.rms(d.ravel()) + np.sqrt(0.3) * u / audio.rms(u.ravel())


def build_scenario(scene_name="sokak", array_name="tavan", snr_db=10.0, seed=7):
    rng = np.random.default_rng(seed)
    meta = audio.load_meta(); scene, mics = A.make_scene(scene_name), A.array_geometry(array_name)
    horns = horn_bank(meta); n = int(DUR * SR)
    sig = np.zeros((4, n)); truth = []
    for k, (t0, az, d) in enumerate(EVENTS):
        p, _ = A.source_position(scene, az, d)
        h = horns[k % len(horns)]
        y = A.simulate(scene, mics, [(p, h)], fs=SR)
        s = int(t0 * SR); m = min(n - s, y.shape[1]); sig[:, s:s + m] += y[:, :m]
        truth.append(dict(t0=t0, t1=t0 + len(h) / SR, az=float(np.degrees(np.arctan2(p[1] - scene.car_center[1], p[0] - scene.car_center[0])) % 360), dist=float(d)))
    ps = np.mean(sig[:, int(EVENTS[0][0] * SR):int((EVENTS[0][0] + 1) * SR)] ** 2)
    sig += make_noise(scene, mics, rng, meta, n) * np.sqrt(ps / 10 ** (snr_db / 10))
    return sig, mics, truth


def run_cnn(sig32, mics):
    from .pipeline_cnn import CNNPipeline
    return CNNPipeline(mics).run(soxr.resample(sig32.T, SR, C.FS).T)


def event_table(frames, truth):
    res = []
    for tr in truth:
        fs = [f for f in frames if tr["t0"] <= f.t - 0.5 <= tr["t1"] and not np.isnan(f.az_est)]
        if fs:
            a = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians([f.az_est for f in fs]))),
                                            np.mean(np.cos(np.radians([f.az_est for f in fs]))))) % 360)
            res.append(dict(gercek_az=round(tr["az"], 1), tahmin_az=round(a, 1), mesafe_m=tr["dist"], tespit_edildi=True,
                            dogru_bolge=int(haptic.zone4(a)) == int(haptic.zone4(tr["az"])),
                            ilk_titresim_gecikmesi_sn=round(min(f.t for f in fs) - tr["t0"], 2)))
        else:
            res.append(dict(gercek_az=round(tr["az"], 1), tahmin_az=None, mesafe_m=tr["dist"], tespit_edildi=False,
                            dogru_bolge=False, ilk_titresim_gecikmesi_sn=None))
    fa = sum(1 for f in frames if not np.isnan(f.az_est) and not any(tr["t0"] - 0.2 <= f.t - 0.5 <= tr["t1"] + 0.5 for tr in truth))
    return dict(olaylar=res, tespit=f"{sum(r['tespit_edildi'] for r in res)}/{len(res)}",
                dogru_bolge=f"{sum(r['dogru_bolge'] for r in res)}/{len(res)}", yanlis_alarm_pencere=fa, toplam_pencere=len(frames),
                ortalama_ms=dict(tespit=round(float(np.mean([f.ms_detect for f in frames])), 1),
                                 yon=round(float(np.mean([f.ms_doa for f in frames])), 1)))


def draw_pad(ax):
    from matplotlib.patches import Circle, FancyBboxPatch
    ax.add_patch(FancyBboxPatch((-1, -1), 2, 2, boxstyle="round,pad=0.05,rounding_size=0.35", fc="#f2f2f2", ec="#999999"))
    ax.text(0, 0, "oturma\npedi", ha="center", va="center", fontsize=8, color="#777777")
    pos = {"ÖN": (0, 0.72), "SOL": (-0.72, 0), "ARKA": (0, -0.72), "SAĞ": (0.72, 0)}
    circles = []
    for name in haptic.MOTORS:
        c = Circle(pos[name], 0.2, fc="#ffffff", ec="#888888", lw=1.2); ax.add_patch(c); circles.append(c)
        x, y = pos[name]
        ax.text(x * 1.45 if x else 0, y * 1.42 if y else 0, name, ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
    return circles


def motor_color(v):
    # beyaz -> turuncu (titreşim şiddeti)
    base, hot = np.array([1, 1, 1]), np.array([0xf4, 0x72, 0x30]) / 255
    return tuple(base + (hot - base) * float(np.clip(v, 0, 1)))


def render(frames, truth, out_gif, fps=8, threshold=0.5):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from .plotstyle import setup
    plt = setup()
    fig = plt.figure(figsize=(9.6, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.1], width_ratios=[1.6, 1])
    ax_car, ax_pad, ax_p = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    # Üstten görünüş: ekranın yukarısı = aracın önü (0°), solu = aracın solu (90°)
    R = 9
    ax_car.set_xlim(-R, R); ax_car.set_ylim(-R, R); ax_car.set_aspect("equal"); ax_car.grid(False)
    ax_car.set_xticks([]); ax_car.set_yticks([])
    ax_car.set_title("Üstten görünüş (yukarı = aracın önü)")
    to_screen = lambda az, r: (-r * np.sin(np.radians(az)), r * np.cos(np.radians(az)))
    from matplotlib.patches import FancyBboxPatch
    ax_car.add_patch(FancyBboxPatch((-A.CAR_WID / 2, -A.CAR_LEN / 2), A.CAR_WID, A.CAR_LEN,
                                    boxstyle="round,pad=0.05,rounding_size=0.5", fc="#e8e8e8", ec="#888888"))
    ax_car.add_patch(FancyBboxPatch((-0.75, 0.2), 1.5, 1.0, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#cfd8e3", ec="#888888"))
    for a, lab in [(0, "ÖN"), (90, "SOL"), (180, "ARKA"), (270, "SAĞ")]:
        x, y = to_screen(a, R * 0.9); ax_car.text(x, y, lab, ha="center", va="center", fontsize=8, color="#888888")
    for a in [45, 135, 225, 315]:   # 4 bölge sınırları
        x, y = to_screen(a, R * 1.5); ax_car.plot([0, x], [0, y], color=C.C_GRID, lw=1, zorder=0)
    src, = ax_car.plot([], [], marker="*", ms=18, color=C.C_YELLOW, mec="#7a5400", ls="none", label="Gerçek korna")
    arrow = ax_car.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=C.C_BLUE, lw=2.5))
    ax_car.plot([], [], color=C.C_BLUE, lw=2.5, label="Tahmin edilen yön")
    ax_car.legend(loc="lower right", fontsize=8)
    txt = ax_car.text(-R + 0.4, R - 0.6, "", fontsize=8.5, va="top")

    circles = draw_pad(ax_pad); ax_pad.set_title("Titreşimli oturma pedi")

    ts = np.array([f.t for f in frames]); ps = np.array([f.p_horn for f in frames])
    for tr in truth:
        ax_p.axvspan(tr["t0"], tr["t1"], color=C.C_YELLOW, alpha=0.25, lw=0)
    ax_p.plot(ts, ps, color=C.C_GRID, lw=1.5)
    line_p, = ax_p.plot([], [], color=C.C_BLUE)
    ax_p.axhline(threshold, color="#999999", ls="--", lw=1)
    ax_p.text(0.05, threshold + 0.03, f"eşik {threshold:g}", fontsize=8, color="#666666")
    ax_p.set_xlim(0, ts.max()); ax_p.set_ylim(-0.05, 1.05)
    ax_p.set_xlabel("Zaman (sn)  —  sarı alanlar: gerçek korna"); ax_p.set_ylabel("Korna olasılığı")

    def active_truth(t):
        for tr in truth:
            if tr["t0"] <= t - 0.5 <= tr["t1"] + 0.3:   # pencere merkezi
                return tr
        return None

    def update(k):
        f = frames[k]
        tr = active_truth(f.t)
        if tr:
            x, y = to_screen(tr["az"], min(tr["dist"], R * 0.75)); src.set_data([x], [y])
        else:
            src.set_data([], [])
        if not np.isnan(f.az_est):
            x, y = to_screen(f.az_est, 6.5); arrow.xy = (x, y); arrow.set_visible(True)
        else:
            arrow.set_visible(f.motors.max() > 0)
        for c, v in zip(circles, f.motors):
            c.set_facecolor(motor_color(v)); c.set_radius(0.2 + 0.07 * v)
        line_p.set_data(ts[:k + 1], ps[:k + 1])
        s = f"t = {f.t:4.1f} sn\nkorna olasılığı = {f.p_horn:.2f}"
        if not np.isnan(f.az_est):
            s += f"\ntahmin = {f.az_est:.0f}°"
            if tr: s += f"  (gerçek {tr['az']:.0f}°)"
        txt.set_text(s)
        return []

    fig.tight_layout()
    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=fps))
    # her korna için bir kare
    for tr in truth:
        k = int(np.argmin(np.abs(ts - (tr["t0"] + 1.0))))
        update(k); fig.savefig(C.FIG_DIR / f"demo_frame_{int(tr['az']):03d}deg.png")
    plt.close(fig)


def main():
    C.FIG_DIR = OUT / "figures"; C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    sig, mics, truth = build_scenario()
    pipe = HornPipeline(mics); new = pipe.run(sig); base = run_cnn(sig, mics)
    res = {"onerilen (EfficientAT + LR, yönlendirilmiş hüzme, eşik 0,958)": event_table(new, truth),
           "baslangic (küçük CNN, 4 mikrofon ortalaması, eşik 0,5)": event_table(base, truth),
           "ayarlar": dict(sahne="sokak", dizi="tavan", snr_db=10, tohum=7, olaylar=EVENTS, kat=FOLD)}
    (OUT / "uctan_uca.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    render(new, truth, OUT / "uctan_uca.gif", threshold=round(pipe.det.threshold, 3))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    main()
