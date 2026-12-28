# Simülasyon, yön tahmini ve ilk korna modeli

> Bu belge projenin ilk aşamasını anlatır: akustik simülasyon, yön tahmini, titreşimli ped ve ilk korna modeli (küçük CNN, F1 0,36). Geliştirilmiş korna modelleri [2_korna_tanima.md](2_korna_tanima.md) ve [4_kayit_duzeyinde_tanima.md](4_kayit_duzeyinde_tanima.md) dosyalarındadır. Kurulum adımları [ana sayfada](../README.md).

Kocaeli Üniversitesi araştırma projesi (1. dönem). Bu dönem donanım yok, her şey Python ile simüle ediliyor:

1. **Korna tanıma:** 1 saniyelik ses penceresinde korna var mı? (log-mel spektrogram + küçük CNN)
2. **Yön tahmini:** Araca takılı 4 mikrofonlu dizinin sinyalinden kornanın geldiği açı (GCC-PHAT, SRP-PHAT, MUSIC ve gürültü çıkarmalı SRP-PHAT)
3. **Titreşimli oturma pedi:** Tahmin edilen açıyı 4 motorlu pede (ÖN, SOL, ARKA, SAĞ) eşleyen mantık, ayrıca görsel demo (GIF ve etkileşimli pencere)

Açı kuralı: **0° = aracın önü, 90° = sol, 180° = arka, 270° = sağ** (üstten bakışta saat yönünün tersi).

---

## Çalıştırma

```bash
python -m src.train_classifier        # korna tanıma, 5 katlı çapraz doğrulama (~18 dk)
python -m src.baseline_mfcc           # karşılaştırma: MFCC + Random Forest (~1 dk)
python -m src.evaluate_doa            # 1.728 akustik senaryo × 5 yön yöntemi (~6 dk)
python -m src.evaluate_doa --plots-only   # deneyi tekrarlamadan grafikleri yeniden çizer
```

## Klasör yapısı

```
src/config.py            tüm ayarlar (örnekleme frekansı, pencere, bant, renkler)
src/audio.py             yükleme, 16 kHz'e indirme, pencereleme, SNR ile karıştırma
src/features.py          log-mel spektrogram
src/model.py             HornCNN (4 evrişim bloğu, 46.609 parametre)
src/train_classifier.py  eğitim + değerlendirme + grafikler
src/baseline_mfcc.py     klasik temel model
src/acoustics.py         araç, mikrofon dizileri ve ortamlar (pyroomacoustics)
src/doa.py               yön tahmin yöntemleri
src/evaluate_doa.py      yön deneyleri, tablolar ve grafikler
src/haptic.py            açı → 4 motor şiddeti, zaman içinde kararlılık (tutma, eşik)
src/pipeline_cnn.py      uçtan uca: ses → CNN → yön → motorlar
results/                 CSV/JSON sonuçlar
results/figures/         PNG grafikler (200 dpi)
```

---

## Yöntem özeti

### 1. Korna tanıma
- **Veri:** ESC-50. 40 korna klibine karşılık 1.960 başka ses var (köpek, siren, motor, tren, yağmur, rüzgâr, ...). ESC-50'nin hazır 5 katlı bölmesi kullanıldı, yani aynı kaynak kaydı hem eğitimde hem testte bulunmuyor.
- **Öznitelik:** 16 kHz, 1 sn pencere (0,5 sn kaydırma), 64 bantlı log-mel, pencere başına normalizasyon (mesafeye bağlı ses seviyesinden bağımsız olsun diye).
- **Artırma:** Eğitimdeki her korna penceresi 12 kez kaydırıldı, kazancı değiştirildi ve trafik/rüzgâr gürültüsüyle karıştırıldı (SNR −5 ile 20 dB arası). Negatiflerin yarısına da aynı gürültü eklendi; böylece model "gürültülü ses = korna" diye öğrenmiyor. Frekans maskesi (SpecAugment benzeri) de kullanıldı.
- **Model:** 4 evrişim bloğu (16-32-48-64 kanal) + global ortalama havuzlama, 46,6 bin parametre. Raspberry Pi veya ESP32-S3 sınıfı bir cihaza sığacak boyutta (bu bir tahmin, donanımda ölçülmedi).
- **Karar kuralı:** Klip, içinde olasılığı 0,5'i geçen bir pencere varsa "korna" sayılır. Alternatif kural: ardışık 2 pencere.

### 2. Akustik simülasyon ve yön tahmini
- **Ortamlar (pyroomacoustics, görüntü kaynağı yöntemi):**
  - *Açık yol:* Yalnızca asfalt zemin yansıması var, diğer yüzeyler %99 yutucu.
  - *Binalı sokak:* 24 m genişliğinde, iki yanında bina cepheleri olan bir "kanyon" (cephe yutması 0,15, 6. dereceye kadar yansıma). Araç sağ şeritte.
- **Mikrofon dizileri:**
  - *Tavan modülü:* 15 cm kenarlı kare, 1,5 m yükseklikte, tek parça (tak-çalıştır kit için en pratik seçenek).
  - *Köşe mikrofonları:* Aracın 4 köşesinde, 0,6 m yükseklikte (4,3 × 1,7 m açıklık).
- **Senaryolar:** 24 açı (15°'lik adımlar, ±7° rastgele sapma), 3 mesafe (5, 15, 30 m), 2 tekrar, 6 SNR (−10 ile 20 dB). Korna sesi olarak gerçek ESC-50 kornaları kullanıldı. Gürültü iki kısımdan oluşuyor: rastgele konumlarda 3 noktasal trafik kaynağı (motor, tren, uçak, helikopter) ve her mikrofona ayrı rüzgâr/yağmur gürültüsü. Güç oranı %70 yönlü, %30 bağımsız. Toplam: 2 dizi × 2 ortam × 24 açı × 3 mesafe × 2 tekrar × 6 SNR = 1.728 senaryo, her biri 5 yöntemle.
- **Yöntemler:**
  - *GCC-PHAT + EKK:* 6 mikrofon çiftinin zaman farkından uzak alan yön vektörü, en küçük kareler ile.
  - *SRP-PHAT (uzak alan):* Açı ızgarasında (1°) GCC-PHAT gücünün toplamı.
  - *SRP-PHAT (yakın alan):* Açı × mesafe ızgarası (3-40 m). Köşe dizisi gibi büyük açıklıklarda yakın alan varsayımı gerekiyor.
  - *MUSIC:* pyroomacoustics uygulaması.
  - *SRP-PHAT + gürültü çıkarma (önerilen):* Sistem korna duymadığı anlarda ortam gürültüsünün çapraz spektrumunu kaydeder; korna gelince bu spektrum çıkarılır, sonra PHAT ağırlığı uygulanır. Sabit duran gürültü kaynaklarının (motor, rüzgâr) yön bilgisi böylece büyük ölçüde siliniyor.

### 3. Titreşimli ped eşlemesi (`src/haptic.py`)
- **4 bölge modu:** ±45°'lik sektörler var; o sektördeki tek motor titreşir.
- **Ara geçiş modu (varsayılan):** Komşu iki motor cos/sin oranıyla birlikte titreşir. Deride iki motorun arasında tek bir "hayalet" titreşim hissedilir (literatürde *phantom sensation / funneling* olarak geçer), bu sayede 4 motorla 8 veya daha fazla yön verilebilir. Bunun koltukta gerçekten ne kadar iyi algılandığı 2. dönemde kullanıcı testiyle ölçülmeli.
- **Şiddet:** Mikrofondaki korna seviyesine göre 0,4 ile 1,0 arasında; yakın korna daha güçlü titreşim verir.
- **Kararlılık:** Olasılık eşiği 0,5. Titreşim son tespitten sonra 1,5 sn sürer. Son 3 tahminin dairesel ortalaması alınır (0°/360° geçişinde de doğru çalışır). Yeni bir korna olayı başladığında eski açılar unutulur.

---

## Sonuçlar

### Korna tanıma (5 katlı çapraz doğrulama, klip düzeyi)

| Model | AUC | Doğru tespit (recall) | Yanlış alarm oranı | Kesinlik | F1 |
|---|---|---|---|---|---|
| **CNN, tek pencere kuralı (eşik 0,5)** | **0,943** | %80,0 | %5,4 | %23,2 | 0,36 |
| CNN, ardışık 2 pencere (eşik 0,5) | – | %65,0 | %2,5 | %34,7 | 0,45 |
| CNN, tek pencere, eşik 0,9 | – | %67,5 | %1,1 | %55,1 | 0,61 |
| MFCC + Random Forest (aynı ~%5 yanlış alarmda) | 0,906 | %60,0 | %4,8 | %20,3 | 0,30 |

- Katlara göre F1 0,32 ile 0,44 arasında (ortalama 0,36 ± 0,06), AUC 0,85 ile 0,99 arasında (`classifier_per_fold.csv`).
- Kesinliğin düşük görünmesinin ana nedeni veri dengesizliği: test setinde her korna için 49 korna olmayan klip var. Yanlış alarm oranı %1-5 arasında. Eşik taraması `classifier_threshold_sweep.csv` dosyasında.
- En çok yanlış alarm veren sınıflar böcek, koyun, tren, helikopter, çamaşır makinesi ve uçak (%15-20). Bunların hepsi uzun süren, tonal sesler.
- Trafik gürültüsü altında 1 sn'lik pencerelerde tespit oranı: 0 dB ve üstünde yaklaşık %58-62, −10 dB'de %36 (`clf_recall_vs_snr.png`). Yalnız gürültü olan pencerelerde yanlış alarm %4,7.

### Yön tahmini: genel tablo (tüm SNR'ler, mesafeler ve açılar)

| Dizi | Ortam | Yöntem | Medyan hata | 4 bölge doğruluğu | 8 yön doğruluğu | Süre |
|---|---|---|---|---|---|---|
| Tavan | Açık yol | GCC-PHAT + EKK | 5,2° | %63,7 | %56,7 | 25 ms |
| Tavan | Açık yol | MUSIC | 0,5° | %75,1 | %71,6 | 9 ms |
| Tavan | Açık yol | **SRP-PHAT + gürültü çıkarma** | **0,8°** | **%84,1** | **%80,9** | 6 ms |
| Tavan | Binalı sokak | GCC-PHAT + EKK | 19,6° | %64,1 | %50,9 | 24 ms |
| Tavan | Binalı sokak | MUSIC | 2,7° | %70,0 | %60,5 | 9 ms |
| Tavan | Binalı sokak | **SRP-PHAT + gürültü çıkarma** | **2,0°** | **%80,8** | **%74,0** | 6 ms |
| Köşe | Açık yol | SRP-PHAT (yakın alan) | 1,4° | %68,9 | %60,2 | 25 ms |
| Köşe | Açık yol | **SRP-PHAT + gürültü çıkarma** | **0,4°** | **%84,1** | **%79,8** | 6 ms |
| Köşe | Binalı sokak | SRP-PHAT (yakın alan) | 2,2° | %69,7 | %63,2 | 26 ms |
| Köşe | Binalı sokak | **SRP-PHAT + gürültü çıkarma** | **1,3°** | **%74,9** | **%71,9** | 6 ms |

Tüm satırlar `doa_summary_table.csv` dosyasında. Köşe dizisinde MUSIC ve uzak alan SRP başarısız (4 bölge doğruluğu %44-59), çünkü 4 m'lik açıklıkta hem uzamsal örtüşme oluşuyor hem de uzak alan varsayımı bozuluyor.

### Önerilen yöntemin SNR'ye göre 4 bölge doğruluğu (%)

| Dizi / ortam | −10 dB | −5 dB | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|---|
| Tavan / açık yol | 66,0 | 72,2 | 83,3 | 89,6 | 94,4 | 99,3 |
| Tavan / binalı sokak | 58,3 | 68,8 | 81,2 | 88,9 | 94,4 | 93,1 |
| Köşe / açık yol | 59,0 | 70,8 | 85,4 | 93,1 | 96,5 | 100,0 |
| Köşe / binalı sokak | 45,1 | 62,5 | 73,6 | 84,7 | 90,3 | 93,1 |

Gürültü çıkarma, düşük SNR'de en büyük kazancı sağlıyor: tavan modülünde −10 dB'de 4 bölge doğruluğu %35'ten %66'ya çıkıyor (karşılaştırma: `doa_zone_acc_vs_snr.png`).

**Çıkarım:** Tek parça tavan modülü, köşe mikrofonları kadar iyi, yankılı sokakta ise daha iyi sonuç veriyor. Üstelik tek bir kablo ve tek bir montajla takılabiliyor. Bu, "tak-çalıştır kit" hedefine uygun.

### Grafikler (`results/figures/`)
| Dosya | İçerik |
|---|---|
| `clf_example_logmel.png` | Örnek korna spektrogramı (harmonik çizgiler) |
| `clf_confusion_matrix.png` | Karışıklık matrisi |
| `clf_roc.png` | ROC eğrisi (klip ve pencere düzeyi) |
| `clf_recall_vs_snr.png` | Gürültü altında tespit oranı |
| `clf_false_alarms_by_class.png` | Yanlış alarm veren sınıflar |
| `clf_training_loss.png` | Eğitim kaybı |
| `doa_zone_acc_vs_snr.png` | 4 bölge doğruluğu: SNR × yöntem × dizi × ortam |
| `doa_error_vs_snr.png` | Medyan açı hatası: SNR × yöntem |
| `doa_zone_acc_by_direction.png` | Kornanın geldiği bölgeye göre doğruluk |
| `doa_zone_acc_vs_distance.png` | Mesafeye göre doğruluk |

---

## Sınırlamalar
- **Az korna verisi:** ESC-50'de yalnızca 40 korna var. Tespit modülünün kesinliği bu yüzden sınırlı. UrbanSound8K (429 korna klibi) veya AudioSet'in "Vehicle horn" sınıfı eklenince belirgin iyileşme beklenir. Kod, yeni veri eklemeye uygun.
- **Araç gövdesi modellenmedi:** Simülasyonda araç sesi engellemiyor. Gerçekte aracın gövdesi arka/yan mikrofonlarda gölge ve kırınım yaratır. Tavan modülü bundan daha az etkilenir (bu bir tahmin).
- **Duran kaynaklar:** Kornalı araç ve gürültü kaynakları hareket etmiyor; Doppler etkisi ve hareketli trafik yok. Gürültü çıkarma yöntemi, gürültünün korna öncesi ve sırasında benzer kaldığını varsayıyor. Hızlı değişen trafikte kazanç daha düşük olabilir.
- **Yükseklik açısı hesaba katılmadı:** Yalnızca yatay yön (azimut) tahmin ediliyor. Kaynaklar 0,8 m yükseklikte.
- **SNR tanımı:** Geniş bant, mikrofondaki korna ve gürültü gücünün oranı. Gerçek trafikte kornanın SNR'si (korna yaklaşık 100-110 dB, trafik 65-80 dB) genelde 5 dB'nin üzerinde olur; bu bir tahmin, 2. dönemde ölçülmeli.
- **Titreşim algısı simüle edilemez:** Ara geçiş modunun kaç yönü ayırt ettirdiği ve ne kadar dikkat dağıttığı kullanıcı testiyle ölçülmeli.

## 2. dönem için önerilen donanım (tahmini, araştırılmalı)
- 4 kanallı mikrofon dizisi (ör. ReSpeaker 4-Mic Array) veya ESP32-S3 ile 4 adet I2S MEMS mikrofon; dış ortam için rüzgâr köpüğü ve su geçirmez muhafaza
- Raspberry Pi 4/5 veya ESP32-S3 (CNN'in int8'e dönüştürülmesi gerekir)
- 4 adet ERM veya LRA titreşim motoru + DRV2605L sürücü, bir oturma minderinin içine yerleştirilmiş
- 12 V araç çakmaklığı veya USB ile besleme
