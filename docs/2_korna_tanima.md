# Korna tanıma v2: F1 0,36'dan 0,87'ye

Bu belge korna tanıma modelinin geliştirilmiş sürümünü anlatır. Yön tahmini ve ped mantığı ilk aşamadakiyle aynıdır ([1_simulasyon_ve_yon_tahmini.md](1_simulasyon_ve_yon_tahmini.md)). `results/` altındaki sonuçlar ilk CNN'e, `results_v2/` altındakiler bu modele aittir.

## Sonuç özeti

Test düzeni eskisiyle aynı: ESC-50'nin resmi 5 katı, 2.000 klip (40 korna, 1.960 başka ses; korna oranı %2).

| Yöntem | F1 [%95 GA] | Kesinlik | Duyarlılık | Yanlış alarm | AUC | AP |
|---|---|---|---|---|---|---|
| Eski CNN (raporda, eşik 0,5) | 0,36 [0,27-0,44] | 0,23 | 0,80 (32/40) | %5,41 (106/1960) | 0,943 | 0,674 |
| Kendi CNN + sentetik korna | 0,54 [0,40-0,66] | 0,52 | 0,55 (22/40) | %1,02 (20/1960) | 0,983 | 0,712 |
| EfficientAT + LR, sentetik yok | 0,83 [0,73-0,91] | 0,80 | 0,88 (35/40) | %0,46 (9/1960) | 0,997 | 0,905 |
| **EfficientAT + LR + sentetik (ÖNERİLEN)** | **0,87 [0,79-0,94]** | **0,89** | **0,85 (34/40)** | **%0,20 (4/1960)** | **0,998** | **0,908** |
| Önerilen + ardışık 2 pencere onayı | 0,825 [0,72-0,91] | 0,825 | 0,825 (33/40) | %0,36 (7/1960) | – | – |

Kaynak dosyalar: `results_v2/comparison_table.csv` ve `results_v2/summary_*.json`. Önerilen yöntemin katlara göre F1 değerleri 0,67 / 1,00 / 0,80 / 0,94 / 0,89. Karışıklık matrisi: 1956 DN, 4 YP, 6 YN, 34 DP. Yanlış alarm veren 4 ses: 2 siren, 1 kilise çanı, 1 çalar saat.

**0,90 hedefine ulaşılamadı. Ulaşılan gerçek değer 0,87.**

### F1 hakkında önemli not
F1 sınıf dengesine çok bağlıdır. Bu sayılar test setinde %2 korna oranı için geçerli. Gerçek trafikte bir pencerede korna bulunma olasılığı çok daha düşük olabilir; yanlış alarm oranı aynı kalsa bile kesinlik ve F1 düşer. Bu yüzden dağılımdan bağımsız ölçütler de raporlanmalı: yanlış alarm oranı %0,20, duyarlılık 0,85, AUC 0,998.

## Gürültü dayanıklılığı ve 4 mikrofon

**Tek kanal, 1 sn pencere** (`robustness_single_channel_matched.csv`, `v2_recall_vs_snr.png`): Her test katının korna pencereleri, aynı katın trafik/rüzgâr sesleriyle karıştırıldı. Önerilen yöntemin eşiği çok tutucu (~0,985, yalnız gürültüde yanlış alarm %0,1). Bu yüzden eski CNN ile adil kıyas için eşik, eski CNN'in yanlış alarm oranına (%4,7) eşitlendi. Bu eşitleme yalnızca analiz amaçlı ve her katta ayrı bir gürültü yarısıyla yapıldı.

| SNR (dB) | −10 | −5 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Eski CNN (yanlış alarm %4,7) | 36 | 45 | 58 | 57 | 62 | 58 |
| **Yeni, aynı yanlış alarm (%4,7)** | **51** | **62** | **76** | **81** | **83** | **88** |
| Yeni, kendi eşiği (yanlış alarm ~%0,1) | 15 | 29 | 40 | 50 | 47 | 50 |

Pencere düzeyindeki tespit oranı klip düzeyinden düşüktür: bir klipte birden fazla pencere olduğu için, klip düzeyinde 34/40 korna yakalanıyor.

**Araç üstü tavan modülü** (`robustness_4mic.csv`, `v2_4mic_detection.png`): pyroomacoustics ile binalı sokak, 32 kHz, test katı kornaları, 5-30 m, rastgele yön, katı başına 40 deneme (SNR başına 200).

| Yöntem (tespit %, kendi eşiği) | −10 dB | −5 dB | 0 dB | 5 dB |
|---|---|---|---|---|
| Tek mikrofon | 20,0 | 30,0 | 42,0 | 47,5 |
| 4 mikrofonun düz ortalaması | 8,5 | 16,5 | 25,5 | 32,0 |
| **Tahmin edilen yöne yönlendirilmiş hüzme (DAS)** | **26,0** | **34,5** | 41,0 | 47,0 |

**Bulgu:** Eski boru hattındaki gibi 4 mikrofonun düz ortalamasını almak tespiti *kötüleştiriyor*. Nedeni şu: 15 cm'lik dizide kornanın yüksek harmonikleri mikrofonlara farklı fazlarda ulaşıyor ve ortalamada birbirini kısmen yok ediyor (tarak süzgeci etkisi). Önce yön bulunup sinyaller o yöne hizalanınca (delay-and-sum) bu sorun ortadan kalkıyor ve düşük SNR'de (−10 / −5 dB) tek mikrofona göre +6 / +4,5 puan kazanç sağlanıyor. 0 dB ve üstünde fark yok. Örnek sayısı küçük, fark ±7 puan civarında belirsiz. Öneri: 2. dönem donanımında tespit, yön tahmininden sonra yönlendirilmiş hüzme üzerinde yapılsın. Aynı denemelerde yön tahmininin medyan hatası 1,5-5,7°.

---

## Yöntem ayrıntıları

### 1. Önceden eğitilmiş model: EfficientAT `mn10_as`
- **Kaynak:** Schmid, Koutini, Widmer (2023), "Efficient Large-Scale Audio Tagging via Transformer-to-CNN Knowledge Distillation", ICASSP. Kod: https://github.com/fschmid56/EfficientAT (MIT lisansı, `src/efficientat/LICENSE_EfficientAT`).
- **Ağırlıklar:** `mn10_as_mAP_471.pt` (AudioSet üzerinde eğitilmiş, mAP 0,471). Depo sürümünden indirildi, `src/efficientat/weights/` altında. Ağırlıklar ESC-50 ile hiç eğitilmedi; AudioSet YouTube kliplerinden, ESC-50 ise Freesound'dan geliyor.
- **Mimari:** MobileNetV3 (genişlik 1,0), 4.876.831 parametre, dosya boyutu 19,7 MB (float32).
- **Giriş:** 32 kHz mono ses, 128 bantlı log-mel (pencere 800 örnek = 25 ms, adım 320 örnek = 10 ms, n_fft 1024).
- **Gömme:** Son 1×1 evrişim katmanının (960 kanal) zaman-frekans üzerinde global ortalama havuzlanmış çıktısı, yani **960 boyut**. Ağın gövdesi dondurulmuş, ince ayar yapılmadı.
- **Pencere:** 1 sn, 0,5 sn kaydırma. Klipte en güçlü pencereye göre −15 dB içinde kalan "aktif" pencereler kullanılıyor; eski yöntemle aynı kural.
- **Giriş uzunluğu düzeltmesi:** Model 10 sn'lik kliplerle eğitildiği için 1 sn'lik girişte çıktıları doyuyor (tüm logitler > 20). Bu nedenle iki gömme çıkarılıyor: (a) 1 sn pencere 5 kez art arda eklenerek oluşturulan 5 sn giriş ("tile"), (b) ham 1 sn giriş ("notile"). Önerilen yöntem çoğu katta ikisinin birleşimini (1.920 boyut, "concat") seçti.

### 2. Sınıflandırıcı ve seçim düzeni
- **Sınıflandırıcı:** Standartlaştırma (StandardScaler) + lojistik regresyon (L2 düzenlileştirme, `class_weight="balanced"`, lbfgs). Pencere başına korna olasılığı üretiyor.
- **Eğitim verisi (her test katı için yalnızca diğer 4 kat):**
  - gerçek pencereler;
  - her gerçek korna penceresinin 12 artırılmış kopyası (yarısında ±2 yarım ton perde kaydırma, ±0,25 sn zaman kaydırma; %85'i −5 ile 20 dB SNR arasında arka planla karıştırılmış; kazanç 0,3-1,5);
  - korna olmayan kliplerin yarısının gürültülü kopyası;
  - katı başına 800 sentetik korna (toplam 4.000).
  Arka plan gürültüleri **her zaman aynı kattaki** kliplerden seçildi; böylece test katının hiçbir sesi eğitime girmiyor.
- **İç içe çapraz doğrulama:** Her test katı *f* için kalan 4 kat üzerinde 4 katlı iç çapraz doğrulama yapıldı (3 katla eğit, 1 katı puanla), böylece 4 katın tamamı (32 korna) için katı dışı puanlar elde edildi. İç döngüde aranan değerler:
  - öznitelik türü: tile / notile / concat / ens (tile ve notile modellerinin ortalaması);
  - C ∈ {0,001; 0,003; 0,01; 0,03}.
  Öznitelik türü ve C, katı dışı **ortalama kesinliğe (AP)** göre seçildi. Karar eşiği aynı katı dışı puanlarda **F1'i en yükselten** değer olarak seçildi. Ardından seçilen ayarlarla 4 katın tamamında yeniden eğitildi ve test katı yalnızca bir kez puanlandı. Seçilenler: kat 1, 2, 4, 5'te concat; kat 3'te ens. C değerleri 0,001-0,03; eşikler 0,95-0,9995 (`results_v2/selection_nested_auto.csv`).
- **Kaynak sızıntısı:** ESC-50 aynı kaynak kaydın parçalarını hep aynı kata koyar, bu yüzden eğitimle test arasında aynı kaynaktan kayıt yok.
- **Şeffaflık notu:** Aday öznitelik kümesini (tile, notile, concat, ens) belirlemeden önce birkaç keşif denemesi yapıldı. Bunlar `results_v2/ara_denemeler/` klasöründe ve test sonuçlarına bakılarak yapıldı. Ana sonuçtaki seçim tamamen iç çapraz doğrulamayla yapıldı, ama aday listesinin kendisi bu keşiflerden etkilendi. Keşif sonuçları: tile 0,853, concat 0,889, tek doğrulama katıyla 0,83-0,86. Yani sonuç tek bir şanslı ayara bağlı değil.

### 3. Sentetik korna üretimi (`src/synth_horn.py`)
- **Fiziksel model:** Diyafram kornası, harmonikçe zengin bir ton üretir.
- **Temel frekans:** f0 ~ U(250, 620) Hz. %60 olasılıkla ikinci bir ton eklenir: f0 × U(1,12; 1,33), çift tonlu araç kornası gibi.
- **Harmonikler:** 7 kHz'e kadar tüm harmonikler (f0'a bağlı olarak 11-28 harmonik), genlikleri 1/k^a, a ~ U(0,4; 1,4). Pencere boyunca ±%4 perde kayması (Doppler/gerilim) ve küçük titreşim (vibrato).
- **Rezonans:** Merkezi U(1,2; 3,5) kHz olan bant geçiren süzgeçle vurgulanır.
- **Doygunluk:** tanh ile yumuşak kırpma. %50 olasılıkla 2,5-7 kHz alçak geçiren süzgeç (uzaklık etkisi).
- **Zarf:** üç desen. Uzun (0,4-1,0 sn), kısa (0,12-0,35 sn) veya kesik kesik (0,08-0,22 sn'lik bipler). Atak 5-30 ms, sönüm 20-80 ms.
- **Karıştırma:** Her sentetik korna, aynı kattan bir arka planla (%60 trafik/rüzgâr sınıfı, %40 herhangi bir korna olmayan ses) −5 ile 20 dB SNR arasında karıştırıldı.
- **Adet:** Katı başına 800, toplam 4.000. Değerlendirme **yalnızca gerçek kayıtlarla** yapıldı.
- **Katkısı:** Aynı düzende sentetik kornalar çıkarılınca F1 0,833'e düşüyor; sentetikle 0,872 (yanlış alarm 9'dan 4'e iniyor). Kendi küçük CNN'imizde etkisi daha büyük: 0,36'dan 0,54'e. Ancak o deneyde 4 yerine 3 katla eğitim yapıldı ve eşik tek doğrulama katından seçildi.

### 4. Kayıt (klip) düzeyinde karar kuralı
Bir klipteki aktif 1 sn pencerelerin **en yüksek korna olasılığı** eşiği geçerse klip "korna" sayılır (tek pencere kuralı, eski yöntemle aynı). Alternatif olarak "ardışık 2 pencere" kuralı da denendi: iki ardışık pencerenin küçüğü eşiği geçmeli, eşik yine iç doğrulamadan seçiliyor. Bu kural bu veride F1'i 0,825'e düşürdü, çünkü ESC-50 kornalarının bir kısmı 1 sn'den kısa.

### 5. İşlem süresi ve boyut
- Bir 1 sn pencere: tile gömmesi 22 ms + notile gömmesi 8 ms + LR < 1 ms, toplam **yaklaşık 30 ms**. Bu, 4 çekirdekli bulut sunucusunda tek iş parçacığıyla ölçüldü. 0,5 sn kaydırmaya göre gerçek zamanlıdan yaklaşık 16 kat hızlı.
- Raspberry Pi 4/5'te birkaç kat yavaş olması beklenir (tahmin, ölçülmedi).
- Model boyutu: gövde 4,88 M parametre / 19,7 MB + LR başı (1.921 ağırlık).

### 6. Güven aralığı
F1'in %95 güven aralığı, 2.000 test klibinden yerine koyarak 2.000 kez yeniden örnekleme (bootstrap, klip düzeyinde) ile hesaplandı; tahminler sabit tutuldu (`src/compare_v2.py`).

---

## Çalıştırma

Kurulum adımları [ana sayfada](../README.md).

```bash
python -m src.pretrained_embed --model mn10_as            # "tile" gömmeleri (~20 dk)
python -m src.pretrained_embed --model mn10_as --tile 1   # ham 1 sn gömmeleri (aynı rastgele tohumla aynı pencereler)
python -m src.train_pretrained_nested --features auto          # ÖNERİLEN yöntem (~20 dk)
python -m src.train_pretrained_nested --features auto --no-synth   # sentetik korna ablasyonu
python -m src.train_v2 --recipe v2                  # kendi CNN + sentetik korna
python -m src.compare_v2                            # karşılaştırma tablosu + güven aralıkları
python -m src.robustness_v2                         # gürültü dayanıklılığı + 4 mikrofon deneyi
python -m src.final_model_v2                        # cihaza konacak son model -> models/horn_v2_efficientat_lr.joblib
```

## Grafikler (`results_v2/figures/`)
| Dosya | İçerik |
|---|---|
| `v2_f1_comparison.png` | Tüm yöntemlerin F1'i ve %95 güven aralıkları |
| `v2_roc.png` | ROC: eski ve yeni yöntem |
| `v2_precision_recall.png` | Kesinlik-duyarlılık eğrisi |
| `v2_confusion_matrix.png` | Önerilen yöntemin karışıklık matrisi |
| `v2_synthetic_horn_examples.png` | Sentetik korna örnekleri |
| `v2_recall_vs_snr.png` | Gürültü altında tespit: eski ve yeni yöntem, eşit yanlış alarm oranında |
| `v2_4mic_detection.png` | Tavan modülünde tek mikrofon, 4 mikrofon ortalaması ve yönlendirilmiş hüzme |

## Sınırlamalar
- Test setinde yalnızca 40 korna var; güven aralığı geniş (0,79-0,94).
- Model gerçek araç mikrofonu kayıtlarıyla doğrulanmadı. 2. dönemde kendi kayıtlarımızla test edilmeli.
- Gövde 19,7 MB. Gömülü bir cihaz için daha küçük `mn04_as` (yaklaşık 1 M parametre) denenmeli. Bu çalışmada değerlendirilmedi.
