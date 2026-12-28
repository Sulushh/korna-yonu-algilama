"""Deneyleri sırayla yeniden çalıştırır:  python run_all.py
5 saniyelik kayıt modeli ek veri istediği için burada yoktur (docs/4_kayit_duzeyinde_tanima.md).
Süre 4 çekirdekli bir işlemcide birkaç saati bulabilir. Tek tek çalıştırmak için README'ye bakın."""
import subprocess
import sys

ADIMLAR = [
    ["src.train_classifier"],                                   # başlangıç modeli (küçük CNN)
    ["src.baseline_mfcc"],                                      # MFCC + Random Forest
    ["src.evaluate_doa"],                                       # yön tahmini
    ["src.train_v2", "--recipe", "v2"],                         # küçük CNN + sentetik korna
    ["src.pretrained_embed", "--model", "mn10_as"],
    ["src.pretrained_embed", "--model", "mn10_as", "--tile", "1"],
    ["src.train_pretrained_nested", "--features", "auto"],      # önerilen model
    ["src.train_pretrained_nested", "--features", "auto", "--no-synth"],
    ["src.compare_v2"],
    ["src.robustness_v2"],
    ["src.uctan_uca"],
    ["src.eval_live_v3", "--n", "150", "--noise_min", "8", "--seed", "2025", "--tag", "_dogrulama"],
]

for adim in ADIMLAR:
    print(f"\n===== {' '.join(adim)} =====", flush=True)
    subprocess.run([sys.executable, "-m", *adim], check=True)
