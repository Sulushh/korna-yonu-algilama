"""1 sn'lik pencere yönteminin (F1 0,87) sınavıyla aynı test düzeni: ESC-50, resmi 5 kat, 40 korna / 1.960 diğer ses, klip düzeyi.
Fark: 5 sn'lik klibin tamamı kullanılır, daha büyük model de adaydır ve eğitime ESC-50 DIŞI gerçek kornalar eklenir.
Seçimlerin hepsi (öznitelik, C, ek veri, eşik) iç çapraz doğrulamayla, test katına bakılmadan yapılır.
  python -m src.kayit_f1.esc_f1 embed | python -m src.kayit_f1.esc_f1 cv"""
import csv, json, re, sys, warnings
from itertools import combinations, product
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, soxr, torch
from . import config as C, corpus as K
SR = 32000; OUTF = C.DATA / "cache" / "esc_f1.npz"; MODELS = ("mn10_as", "mn40_as_ext")
F, U = C.DATA / "FSD50K", C.DATA / "UrbanSound8K"


def rd(p, a=0.0, b=None):
    x, fs = sf.read(p, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x; x = soxr.resample(x, fs, SR)[: 30 * SR]; return x


def items():
    """(küme, kat, y, yol, kaynak no). Kat 0 = ESC-50 dışı ek eğitim kaydı; ESC-50'deki hiçbir Freesound kaydı ek veride yoktur."""
    m, _ = K.esc(); I = [("esc", int(r.fold), int(r.category == "car_horn"), str(C.ESC / "audio" / r.filename), str(r.src_file)) for r in m.itertuples()]
    ids = set(m.src_file.astype(str)); up = {u.lower() for u in re.findall(r"freesound.org/people/([^/]+)/", open(C.ESC / "LICENSE", encoding="utf8").read())}; info = {s: json.load(open(F / f"FSD50K.metadata/{s}_clips_info_FSD50K.json")) for s in ("dev", "eval")}; seen = {}
    for sp, i, cl, lic, lb in csv.reader(open(Path(__file__).parent / "fsd50k" / "sel.csv")):
        p = F / "wav" / f"{i}.wav"; h = cl == "horn"
        if i in ids or not p.exists() or (h and info[sp][i]["uploader"].lower() in up) or sf.info(p).duration < .2: continue
        nc = "by-nc" in lic or "sampling" in lic; I.append(("fsd_nc" if nc else "fsd", 0, int(h), str(p), i)); seen[i] = 1
    n = {}
    for r in csv.DictReader(open(U / "metadata/UrbanSound8K.csv")):
        q = r["fsID"]; n[q] = n.get(q, 0) + 1
        if r["class"] == "car_horn" and q not in ids and q not in seen and n[q] <= 3: I.append(("us8k", 0, 1, str(U / f"audio/fold{r['fold']}/{r['slice_file_name']}"), q))
    return I


def forms(x, rng):
    n = 5 * SR; y = np.zeros(n, np.float32)
    if len(x) > n:                                       # uzun kayıtta en güçlü 5 sn
        e = np.cumsum(np.r_[0, x ** 2]); h = SR // 4; k = np.arange(0, len(x) - n + 1, h); a = k[np.argmax(e[k + n] - e[k])]; x = x[a:a + n]
    y[:len(x)] = x; ne = int(.02 * SR); r = np.sqrt((x[: len(x) // ne * ne].reshape(-1, ne) ** 2).mean(1)); on = np.where(r > r.max() * .05)[0]; t = x[on[0] * ne:(on[-1] + 1) * ne] if len(on) else x
    return y, np.tile(t, n // len(t) + 1)[:n]


_m = None
def job(a):
    global _m; torch.set_num_threads(1)
    from ..efficientat.model import load_pretrained
    from ..efficientat.preprocess import AugmentMelSTFT
    if _m is None: _m = [load_pretrained(k) for k in MODELS], AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).eval()
    j, (s, f, y, p, q), bg = a; rng = np.random.default_rng([7, j]); x = rd(p); c = [x]
    if y:
        for b in bg:
            z = K.crop(x, 5 * SR, rng) if len(x) > 5 * SR else np.pad(x, (0, 5 * SR - len(x))); z = np.interp(np.arange(0, len(z), 2 ** (rng.uniform(-1.5, 1.5) / 12)), np.arange(len(z)), z).astype(np.float32)
            v = K.crop(rd(b), len(z), rng); c.append(z + v * np.sqrt(np.mean(z ** 2) / (np.mean(v ** 2) + 1e-9)) * 10 ** (-rng.uniform(0, 20) / 20))
    V = np.stack([v for q_ in c for v in forms(q_.astype(np.float32), rng)])
    with torch.no_grad(): M = _m[1](torch.from_numpy(V)).unsqueeze(1); E = np.concatenate([m(M)[1].numpy() for m in _m[0]], 1).reshape(len(c), -1)      # (klip, 2 biçim × (mn10+mn40))
    return j, E.astype(np.float32)


def embed():
    I = items(); m, _ = K.esc(); rng = np.random.default_rng(0); print(pd.Series([(i[0], i[2]) for i in I]).value_counts().to_dict(), flush=True)
    pool = {f: [str(C.ESC / "audio" / x) for x in m[(m.fold == f) & m.category.isin(K.ROAD + K.WIND)].filename] for f in range(1, 6)}
    pool[0] = [i[3] for i in I if i[0] == "fsd" and i[2] == 0 and sf.info(i[3]).duration > 3][:400]
    J = [(j, i, list(rng.choice(pool[i[1]], 5)) if i[2] else []) for j, i in enumerate(I)]; o = {}
    with Pool(4) as p:
        for k, (j, e) in enumerate(p.imap_unordered(job, J, chunksize=8)):
            o[j] = e
            if k % 500 == 0: print(k, len(J), flush=True)
    ix = [(j, a) for j in range(len(I)) for a in range(len(o[j]))]
    np.savez(OUTF, E=np.concatenate([o[j] for j in range(len(I))]), clip=[j for j, _ in ix], aug=[a > 0 for _, a in ix], set=[I[j][0] for j, _ in ix], fold=[I[j][1] for j, _ in ix], y=[I[j][2] for j, _ in ix], src=[I[j][4] for j, _ in ix])


# ---- iç içe çapraz doğrulama
FE = {"mn10": [0, 2], "mn40": [1, 3], "mn40-tam klip": [1], "ikisi": [0, 1, 2, 3]}
SETS = {"esc": ("esc",), "esc+fsd": ("esc", "fsd"), "hepsi": ("esc", "fsd", "fsd_nc", "us8k")}
CS = (1e-4, 3e-4, 1e-3, 3e-3)
def cols(k): w = [960, 3840]; o = np.cumsum([0, *w, *w]); return np.concatenate([np.arange(o[i], o[i + 1]) for i in FE[k]])


def fit_job(a):
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(1); ex, fe, st = a; d = {k: v for k, v in np.load(OUTF).items()}; X = d["E"][:, cols(fe)]; tr = np.isin(d["set"], SETS[st]) & ~np.isin(d["fold"], ex); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3; X = ((X - mu) / sd).astype(np.float64); w = np.where(d["aug"], .3, 1.0)[tr]; o = {}
    for c in CS:
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=400).fit(X[tr], d["y"][tr], sample_weight=w)
        for f in ex: q = (d["set"] == "esc") & (d["fold"] == f) & ~d["aug"]; o[c, f] = dict(zip(d["clip"][q].tolist(), m.decision_function(X[q]).tolist()))
    return a, o


def cv():
    from sklearn.metrics import average_precision_score as AP, f1_score as F1, roc_auc_score
    d = np.load(OUTF); q = (d["set"] == "esc") & ~d["aug"]; Y = dict(zip(d["clip"][q].tolist(), d["y"][q].tolist())); fo = range(1, 6)
    J = [(e, fe, st) for e in [*combinations(fo, 2), *[(f,) for f in fo]] for fe in FE for st in SETS]
    with Pool(4) as p: R = {}; [R.__setitem__(a, o) or (len(R) % 20 == 0 and print(len(R), len(J), flush=True)) for a, o in p.imap_unordered(fit_job, J)]
    def run(keys):
        P = []; S = []
        for f in fo:
            best = None
            for fe, st, c in keys:
                s = {}; [s.update(R[(min(f, v), max(f, v)), fe, st][c, v]) for v in fo if v != f]; y = np.array([Y[i] for i in s]); z = np.array(list(s.values())); a = AP(y, z)
                if best is None or a > best[0]: best = (a, fe, st, c, y, z)
            _, fe, st, c, y, z = best; t = np.sort(z[z > np.quantile(z, .9)]); g = [F1(y, z >= u) for u in t]; k = np.where(np.array(g) >= max(g) - 1e-9)[0]; b = t[k[len(k) // 2]]; lo = z[z < b].max(); th = (b + lo) / 2
            te = R[(f,), fe, st][c, f]; P += [dict(kat=f, klip=i, y=Y[i], p=v, tahmin=int(v >= th), th=th) for i, v in te.items()]; S.append((f, fe, st, c, round(best[0], 3), round(th, 2)))
        return pd.DataFrame(P), S
    def rep(n, P, S=None):
        tp, fp = ((P.tahmin == 1) & (P.y == 1)).sum(), ((P.tahmin == 1) & (P.y == 0)).sum(); r = np.random.default_rng(0); y, t = P.y.values, P.tahmin.values; b = [F1(y[i], t[i]) for i in r.integers(0, len(y), (2000, len(y)))]
        print(f"{n}: F1 {F1(y, t):.3f} [{np.percentile(b, 2.5):.2f}-{np.percentile(b, 97.5):.2f}] yakalama {tp}/40 yanlış alarm {fp}/1960 AP {AP(y, P.p.groupby(P.kat).transform(lambda v: v) - P.th):.3f}", S or "", flush=True)
    P, S = run([(a, b, c) for a in FE for b in SETS for c in CS]); rep("ANA SONUÇ (her şey iç doğrulamayla seçildi)", P, S); C.OUT.mkdir(exist_ok=True); P.to_csv(C.OUT / "esc50_f1_tahminler.csv", index=False)
    print("-- çözümleme (seçim için kullanılmadı)")
    for st in SETS: rep(f"  yalnız {st}", *run([(a, st, c) for a in FE for c in CS])[:1])
    for fe in FE: rep(f"  yalnız {fe}", *run([(fe, st, c) for st in SETS for c in CS])[:1])


if __name__ == "__main__": warnings.filterwarnings("ignore"); globals()[sys.argv[1]]()
