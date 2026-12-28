# 5 saniyelik kayıtta korna tanıma (F1 0,95)

Bu belge, bir ses kaydında korna olup olmadığını kaydın tamamına bakarak belirleyen modeli anlatır. Canlı demo bu modeli kullanmaz; orada 1 saniyelik pencerelerle karar verilir.

| | 1 sn pencere (canlı demonun yöntemi) | 5 sn kaydın tamamı |
|---|---|---|
| F1 [%95 GA] | 0,872 [0,79-0,94] | **0,950 [0,89-0,99]** |
| Kesinlik | 0,89 | 0,95 [0,88-1,00] |
| Duyarlılık (yakalama) | 34/40 | **38/40** (0,95 [0,87-1,00]) |
| Yanlış alarm | 4/1.960 | **2/1.960** (%0,10) |

F1 farkı 0,078, %95 güven aralığı [0,004-0,166] (aynı klipler üzerinde eşli yeniden örnekleme, 2.000 tekrar). Aralık sıfırın çok az üstünde başlıyor: artış var ama 40 kornayla büyüklüğü kesin değil.

## Yöntem

Tanıma, ESC-50 veri kümesinin 2.000 klibi (40 korna, 1.960 diğer ses) ve resmî beş katı üzerinde, klip düzeyinde sınanmıştır. 1 sn pencere yöntemi ([2_korna_tanima.md](2_korna_tanima.md)) klibi 1 saniyelik pencerelere ayırıp en yüksek puanı kullanır. Bu yöntemde 5 saniyelik klibin tamamı, AudioSet ile önceden eğitilmiş EfficientAT mn10 ağına iki biçimde verilir: olduğu gibi ve sessiz bölümleri atılıp 5 saniyeye tamamlanmış olarak. Elde edilen 2 × 960 boyutlu gösterim standartlaştırılıp L2 düzenlileştirmeli lojistik regresyonla sınıflandırılır. Eğitimdeki her korna kaydının, perdesi ±1,5 yarım ton kaydırılmış ve 0-20 dB SNR'de trafik, rüzgâr veya yağmur sesiyle karıştırılmış beş kopyası eğitime 0,3 ağırlıkla eklenir. Ağın gövdesi yeniden eğitilmemiştir.

Öznitelik, düzenlileştirme katsayısı ve eğitim verisi, her test katı için yalnızca kalan dört katta yapılan iç çapraz doğrulamada ortalama kesinliğe (AP) göre; karar eşiği aynı katlarda F1'e göre seçilmiştir.

**Bu sayı neyi göstermez:** 0,95, 5 saniyelik kısa kayıtlarda tanıma başarısıdır. Araçta 1 saniyelik pencereyle karar veren canlı uyarı sisteminin başarısı değildir.

## Karşılaştırılan ayarlar
- Öznitelik: mn10 (iki biçim), mn40_as_ext (iki biçim), mn40 (yalnız tam klip), mn10 + mn40
- Eğitim verisi: ESC-50 / + FSD50K / + FSD50K (NC dahil) + UrbanSound8K
- C: 0,0001 / 0,0003 / 0,001 / 0,003 (toplam 48 birleşim)

Seçilenler ve kat sonuçları `results_5sn/kat_bazli.csv` dosyasında: beş katta da mn10; 1. katta tüm ek veriler, 2-5. katlarda yalnız ESC-50.

## Keşif ve şeffaflık
- Aday listesi koşudan önce sabitlendi ve tek koşu yapıldı; ana sonuç otomatik seçimin sonucudur.
- Aynı ESC-50 testi projede daha önce birçok kez kullanıldı. "5 saniyenin tamamını kullan" fikri bu geçmiş bilinerek seçildi; test bu anlamda tamamen el değmemiş değildir.
- Seçimden SONRA bakılan çözümleme (ana sonuç olarak kullanılmamalı): yalnız ESC-50 0,962; + FSD50K 0,940; tüm ek veriler 0,938; yalnız mn40 0,961; mn40 tam klip 0,935; ikisi birlikte 0,949. **Ek korna kayıtları bu testte artış sağlamadı.**
- Yanlışlar: kaçan 1-254507-A, 3-146697-A; yanlış alarm 1-76831-E ve 3-51731-B (ikisi de siren).

## Gerçek araç içi kayıtlarda (HornBase)
Eğitimde ve ayarda hiç kullanılmayan, gerçek araç içinde telefonla kaydedilmiş 1.080 parça (540 korna, 1 saniyelik):
- Son model, aynı eşikle: AUC 0,888 [0,82-0,94], yakalama 433/540, **yanlış alarm 116/540 (%21)**, F1 0,795.
- 1 sn pencere yönteminin modeli: AUC 0,897 [0,84-0,94].

Yani ESC-50'deki artış gerçek araç içi kayda henüz taşınmadı. HornBase tek bir araç kornası ve kabin içi kayıt içerir (tavandaki mikrofon değil), parçaları 1 saniyeliktir.

## Sızıntı kontrolü (`src/kayit_f1/sizinti_kontrolu.py`)
- Ek veriden, Freesound numarası ESC-50'de geçen her kayıt çıkarıldı: ortak numara 0. FSD50K kornalarında ESC-50'ye kayıt vermiş kişiler de çıkarıldı; UrbanSound8K yükleyen bilgisini vermediği için orada bu yapılamadı.
- Dalga biçimi çapraz korelasyonunda en yüksek benzerlik 0,63 (aynı ses olsaydı 1'e yakın olurdu); her ESC-50 kornasının ilk etkin yarım saniyesi karşılaştırıldı.
- Gürültülü kopyalarda kullanılan arka plan sesleri de aynı kattan ya da ESC-50 dışından.

## Veri kaynakları ve lisanslar
| Kaynak | Kullanım | Lisans |
|---|---|---|
| ESC-50 | sınav + eğitim | CC BY-NC 3.0 (ticari kullanıma kapalı) |
| FSD50K | ek eğitim: 100 korna (21'i NC/Sampling+), 2.551 diğer ses | kayda göre CC0 / CC BY / CC BY-NC / Sampling+ |
| UrbanSound8K | ek eğitim: 74 kayıttan 119 korna parçası | CC BY-NC (ticari kullanıma kapalı) |
| HornBase | yalnız dış deneme | CC BY 4.0 (Mendeley Data, 10.17632/y5stjsnp8s.2) |
| EfficientAT | hazır model | MIT |

Son model dosyası (`son`) yalnız ESC-50 ile eğitildi. ESC-50'nin lisansı nedeniyle ticari üründe kullanılamaz.

## Çalıştırma
```bash
python -m src.kayit_f1.dogrula                  # 0,95 sonucunu ESC-50 üzerinde yeniden hesaplar (birkaç dakika)
python -m src.kayit_f1.esc_model kayit.wav      # bir kayıtta korna var mı?
```

`models/korna_5sn_modeli.joblib` içinde `kat`, 0,95 sonucunu veren beş kat modelidir; `son`, tüm ESC-50 ile eğitilen kullanım modelidir. Klip tahminleri ve kat sonuçları `results_5sn/` klasöründedir.

Eğitimi baştan yapmak için ESC-50'ye ek olarak `data/FSD50K`, `data/UrbanSound8K` ve `src/efficientat/weights/mn40_as_ext_mAP_487.pt` ([EfficientAT sürüm sayfası](https://github.com/fschmid56/EfficientAT/releases)) gerekir. Bunlar boyut ve lisans nedeniyle depoya konmamıştır.

```bash
python -m src.kayit_f1.fsd50k.indir             # seçilen FSD50K kayıtlarını indirir
python -m src.kayit_f1.esc_f1 embed
python -m src.kayit_f1.esc_f1 cv
python -m src.kayit_f1.esc_model
```
