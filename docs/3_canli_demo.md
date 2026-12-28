# Canlı demo: Korna Yönü Asistanı

Tarayıcıda açılan bir simülasyon uygulamasıdır. Kendi bilgisayarınızda çalışır, ses veya veri dışarı gönderilmez.

![Uygulama ekranı](gorseller/ekran_goruntusu_basis.png)

## Kullanım
- Haritada kornanın geleceği noktaya tıklayın, sonra **Korna çal** düğmesine basın.
- Her basışta 4 mikrofona gelen ses yeniden simüle edilir, model ve yön tahmini gerçekten çalıştırılır. Algılanamayan kornalar da olasılık ve eşik değeriyle gösterilir.
- **15 sn senaryoyu oynat** düğmesi, dört ayrı yönden korna gelen bir sahneyi baştan hesaplar. "Günlük koşul" ve "Zor koşul" olarak iki seçenek vardır.
- Uygulamadaki sesler ESC-50'nin 5. katından gelir. Demo modeli 1-4. katlarla eğitildiği için bu sesleri eğitimde görmemiştir.

## İşlem sırası
1. `pyroomacoustics` ile tavan modülündeki 4 mikrofona gelen ses üretilir (korna, yankı, trafik gürültüsü).
2. 1 sn'lik pencereler 0,25 sn adımla işlenir.
3. Yön, gürültü çıkarmalı SRP-PHAT ile bulunur ve mikrofonlar o yöne hizalanıp toplanır (`src/live.py`).
4. EfficientAT gömmesi ve lojistik regresyon, pencerede korna olma olasılığını verir (`src/detectors.py`).
5. Seçili çalışma modunun uyarı kuralı uygulanır (`src/live.py`).
6. Açı, peddeki 4 motorun şiddetine çevrilir (`src/haptic.py`).

## Çalışma modları
- **Dengeli mod (varsayılan):** bir pencerenin olasılığı 0,958'i geçerse uyarı verir. Eşik, modelin iç doğrulamasında F1'i en yüksek yapan değerdir; ESC-50 testindeki F1 0,87 sonucu bu yönteme aittir.
- **Hassas mod:** bir pencere ≥ 0,95 ya da art arda iki pencere ≥ 0,90 olduğunda uyarı verir. Daha az korna kaçırır, buna karşılık daha çok yanlış uyarı üretir.

Hassas modun eşikleri demo sahnesine bakılarak seçilmedi. Seçim, 2024 tohumlu 300 rastgele deneme ve 8 dakikalık trafik sesiyle yapıldı. Aşağıdaki sayılar 2025 tohumlu ayrı doğrulama setindendir (`results_v3/esik_secimi.json`).

| | Dengeli mod | Hassas mod |
|---|---|---|
| Günlük koşul (5-10 m, 10 dB): algılanan | 142/150 | 146/150 |
| Günlük koşul: doğru bölge | 138/150 | 141/150 |
| Uzak ve gürültülü (10-25 m, 0 dB): algılanan | 143/150 | 144/150 |
| Uzak ve gürültülü: doğru bölge | 112/150 | 111/150 |
| Yalnız trafik sesinde yanlış uyarı (dakikada) | 0,38 | 0,50 |

Hassas mod ESC-50 üzerinde F1 0,82 verir: 38/40 korna yakalanır, 15/1960 yanlış alarm oluşur. Bu denemelerin hepsi simülasyondur, gerçek araç kaydı içermez.

## Komutlar
```bash
python -m src.app                       # uygulamayı açar (http://127.0.0.1:8765)
python -m src.uctan_uca                 # dört kornalı sabit sahne deneyi (results_v3/uctan_uca.json ve .gif)
python -m src.eval_live_v3 --n 150 --noise_min 8 --seed 2025 --tag _dogrulama   # rastgele deneme deneyi
```

Son komut, modelin kendi eşikleriyle (tek pencere 0,958; art arda iki pencere 0,895) çalışır.

## Yeni bir model eklemek
Model dosyasını ve bir `.json` tanım dosyasını `models/` klasörüne koyun (örnek: `v2_efficientat.json`). Uygulama açılışta bu dosyaları okur. Yeni bir model türü için `src/detectors.py` içine bir sınıf eklenir.
