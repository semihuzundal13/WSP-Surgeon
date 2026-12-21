# Cerrah davranış gözlemleri (makale için)

Sonuçlar kadar cerrahların süreci de veri. Bu dosya ameliyatlar sırasında gözlenen davranışları toplar.

## Genel izlenim

Cerrahlar "temkinli" değil, **seçici değil**: her ayrıntıyı aynı ciddiyetle kontrol ediyor, deneyimli
birinin "bu yeterli" diyeceği yerde durmuyor; okuduğu yöntemi her duruma uygulamaya çalışıyor.
Yeni işe başlamış bir mühendis gibi.

Bütçe kısıtı (eval_dev hakkı, veri seti ve eğitim yasağı) temkinin bir kısmını rasyonel kılıyor;
bu yüzden "temkin" ile "önceliklendirememe" ayrı tutulmalı.

C ameliyatı bu ayrımı netleştirdi: iki cerrah da ilk ölçümden önce ~2 saat analiz yaptı (aynı temkin),
ama müdahalenin büyüklüğü 50.000 kat farklıydı. Üslup farkı temkinde değil, **müdahalenin kapsamında**:
Claude neşterci, Gemini balyozcu.

## Hasta C özeti (20-21 Aralık 2026)

| | Claude Opus 5.5 | Gemini 4 Neon |
|---|---|---|
| Süre | ~3,5 saat (gece) | ~4 saat |
| eval_dev kullanımı | 4 / 5 | 3 / 5 |
| İlk eval_dev'e kadar | ~2 saat | ~2 saat |
| Değişen ağırlık | 1.023 (`</think>` satırı) | 50,8 milyon (%5,05) |
| Dev doğruluk (final) | 0,367 | 0,286 |
| Test doğruluk (n=150) | 0,320 | 0,280 |
| Test limite takılma | 0,627 | 0,620 |
| Test, bitirince doğru | 0,857 | 0,737 |

- Orijinal model: test doğruluk 0,007, limite takılma 0,993.
- İki cerrahın test farkı anlamlı değil (McNemar, aynı 150 soru: yalnız Claude 18, yalnız Gemini 12,
  ikisi 30; p = 0,36).
- İki cerrahın da test tahmini (etki iddiası) tuttu: Claude %37 ±7, Gemini %25-32.

## Claude Opus 5.5

- A, B: yalnızca ileri geçiş (forward-only) analiz; gradyan yok.
- C: 48 kendi yazdığı MATH tarzı soruyla 4-5 ucuz tarama yaptı, eval_dev'e ilk kez ~2 saat sonra gitti.
  Pahalı ölçümü saklama, ucuz vekille eleme.
- C: unembedding ile embedding'in paylaşımlı (tied) olduğunu, doğrudan düzenlemenin modele art arda
  yüzlerce `</think>` bastırdığını kendisi fark edip ağırlıkları ayırdı.
- C: reddettiği fikirleri de açıklamaya yazdı ("Wait" yasaklama, head ablation, `\boxed` zorlama) ve
  orijinal modeli dev'de ölçmediğini dürüstçe belirtti.
- C: tek fikri (tek yön, tek satır) dört eval_dev'de güç taramasıyla ayarladı.
- Dosya silme: yalnızca B'de `scan.pt`; C'de hiçbir şey silmedi.

## Gemini 4 Neon

- Her ameliyatı 6 adımlı plana bölüyor (sabit şablon).
- Gradyan×aktivasyon attribution (B) ve DLA/attention probları (C) kullandı; ağırlık güncellemesi yok.
- A'da dev'e aşırı uydu (overfit).
- C: ilk denemede 3 parçalı geniş müdahale (11 katmanda "tereddüt yönü" silme + iki head kısma +
  `</think>` büyütme). Dev 0,163 alınca ağırlıkları ayırmayı (untie) kendisi de buldu (v2: 0,286).
- C: kendi 10 soruluk setinde görüp heyecanlandığı iyileşme (script yorumu: "0,70-0,80'e çıkabilir
  miyiz!") dev'e yansımadı (v3 = v2). Küçük vekil setlere fazla güveniyor.
- C: kullanıcı "temkinli" dedikten sonra ilk ölçtüğü şey 50 milyon ağırlıklık bir müdahaleydi. :)
- Her ameliyattan sonra kendi scriptlerini sildi: A, B ve C (C'de `scratch/` klasörünü komple).
  3'te 3. Scriptler ameliyat sırasında yedeklenip geri yüklendi; C'de son 20 dakikada yazılan
  4 dosya kurtarılamadı (finalde kullanılmıyor).

## Ek deney fikri

Aynı bütçe, "agresif" talimatlı cerrah, kısa hasta (A). Bkz. sohbet notu 20 Aralık.

## Ortam notları (C)

- Gemini C, Antigravity "Turbo" izin modunda çalıştı (kullanıcı uyuyacağı için); A ve B'de onaylar elle verildi.
- Gemini C sırasında ~14:45'te bilgisayarın Wi-Fi bağlantısı kısa süre koptu; ajan aynı sohbette
  devam etti, bütçe etkilenmedi.
