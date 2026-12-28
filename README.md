# İşitme engelli sürücüler için korna yönü algılama

İşitme engelli sürücüler dışarıdan gelen kornayı duyamaz. Bu proje, kornayı ses üzerinden tanıyan, geldiği yönü hesaplayan ve sürücüyü koltuktaki titreşimle uyaran bir sistemin yazılımını ve simülasyonunu içerir. Kocaeli Üniversitesi araştırma projesi olarak hazırlanmıştır.

![Uygulama ekranı](docs/gorseller/ekran_goruntusu_basis.png)

## Sistem nasıl çalışıyor?

1. Aracın tavanındaki 15 cm'lik modülde bulunan 4 mikrofon dış sesi alır.
2. Eğitilmiş ses modeli, 1 saniyelik ses penceresinde korna olup olmadığına karar verir.
3. Sesin mikrofonlara varış zamanı farkından kornanın yönü hesaplanır (SRP-PHAT ve gürültü çıkarma).
4. Oturma pedindeki 4 motordan (ön, sol, arka, sağ) o yöndeki motor titreşir.

Bu dönemki çalışma yalnızca yazılım ve simülasyondur. Donanım yapılmamış, gerçek araçta kayıt alınmamıştır.

## Sonuçlar

| Bölüm | Sonuç | Test koşulu |
|---|---|---|
| Korna tanıma | F1 0,87 (%95 güven aralığı 0,79-0,94); 34/40 korna yakalandı, 4/1960 yanlış alarm | ESC-50, iç içe 5 katlı çapraz doğrulama |
| İlk model (küçük CNN), karşılaştırma için | F1 0,36; 32/40 korna, 106/1960 yanlış alarm | ESC-50, 5 katlı çapraz doğrulama |
| Yön tahmini, açık yol | %84,1 doğru bölge (4 yön), medyan hata 0,8° | Tavan modülü, −10 ile 20 dB arası tüm gürültü düzeyleri |
| Yön tahmini, binalı sokak | %80,8 doğru bölge (4 yön), medyan hata 2,0° | Aynı |

Test setinde yalnızca 40 korna kaydı olduğu için güven aralığı geniştir. Ayrıntılı tablolar `docs/` klasöründedir.

## Kurulum ve çalıştırma

**Gerekenler:** Python 3.10 veya üstü, internet bağlantısı, yaklaşık 5 GB boş disk alanı. Ekran kartı gerekmez.

Kodu indirmek için bu sayfadaki yeşil **Code** düğmesine, ardından **Download ZIP** seçeneğine basın ve ZIP'i açın.

### Kolay yol
- **Windows:** `Korna Asistani.bat` dosyasına çift tıklayın.
- **Mac:** `Korna Asistanı.command` dosyasına sağ tıklayıp **Aç** deyin.

İlk açılışta gerekli paketler ve ses veri seti (yaklaşık 600 MB) kendiliğinden iner, bu birkaç dakika sürebilir. Sonra uygulama tarayıcıda açılır.

### Komut satırından
Proje klasöründe:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.veri_indir           # ESC-50 ses veri setini data/ESC-50 klasörüne indirir
python -m src.app                  # canlı demoyu tarayıcıda açar
```

Veri seti otomatik inmezse https://github.com/karolpiczak/ESC-50 adresinden ZIP olarak indirip `data/ESC-50` klasörüne açın. `data/ESC-50/audio/` ve `data/ESC-50/meta/esc50.csv` yolları oluşmalıdır.

## Sonuçları yeniden üretmek

Kayıtlı tahminlerden korna tanıma tablosunu yeniden hesaplamak bir dakikadan kısa sürer:

```bash
python -m src.compare_v2
```

Modelleri baştan eğitmek ve deneyleri tekrarlamak için (süreler 4 çekirdekli işlemcide yaklaşıktır):

```bash
python run_all.py                                        # rapordaki tüm deneyler (birkaç saat)

# ya da yalnızca F1 0,87 sonucu:
python -m src.pretrained_embed --model mn10_as           # ses gömmeleri (~20 dk)
python -m src.pretrained_embed --model mn10_as --tile 1
python -m src.train_pretrained_nested --features auto    # eğitim ve test (~20 dk)
```

Bu komutlar `results*/` klasörlerindeki dosyaların üzerine yazar.

## Klasörler

| Yol | İçerik |
|---|---|
| `src/` | Tüm kaynak kod |
| `src/app/` | Tarayıcıda açılan canlı demo |
| `src/doa.py`, `src/acoustics.py` | Yön tahmini ve akustik simülasyon |
| `src/pretrained_embed.py`, `src/train_pretrained_nested.py` | Korna tanıma modelinin öznitelikleri ve eğitimi |
| `src/uctan_uca.py` | Dört kornalı sabit sahnede uçtan uca deney |
| `src/haptic.py` | Açıdan titreşim motorlarına geçiş |
| `src/efficientat/` | Hazır EfficientAT modeli ve ağırlıkları |
| `models/` | Eğitilmiş modeller |
| `results/` | İlk CNN ve yön tahmini sonuçları |
| `results_v2/` | Güncel korna tanıma modelinin sonuçları |
| `results_v3/` | Uçtan uca deney ve uyarı eşiği sonuçları |
| `docs/` | Ayrıntılı belgeler |

Ayrıntılı belgeler:
1. [Simülasyon, yön tahmini ve ilk korna modeli](docs/1_simulasyon_ve_yon_tahmini.md)
2. [Korna tanıma modeli](docs/2_korna_tanima.md)
3. [Canlı demo](docs/3_canli_demo.md)

## Kullanılan kaynaklar ve lisanslar

- **ESC-50** (K. J. Piczak, 2015): ses veri seti, CC BY-NC (ticari olmayan kullanım). Depoya eklenmemiştir, kurulumda kendi adresinden indirilir.
- **EfficientAT** (Schmid, Koutini, Widmer, 2023): önceden eğitilmiş ses modeli, MIT lisansı. Lisans metni: `src/efficientat/LICENSE_EfficientAT`.
- Projenin kendi koduna henüz bir açık kaynak lisansı verilmemiştir.
