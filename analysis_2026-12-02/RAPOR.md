# Yeni analizler: HAM10000 örtüşme denetimi ve PAD eşleştirmesi

Tarih: 02.12.2026. Hiçbir model eğitilmedi, kuantalanmadı, hiçbir bölme, checkpoint, eşik veya makale dosyası değiştirilmedi. Kayıtlı logitler kullanıldı. Tek çıkarım: PAD INT8 logitleri hiç kaydedilmemişti, mevcut `student.int8.onnx` dosyaları ONNX Runtime CPU ile yeniden çalıştırıldı (ön işleme aşağıda). Çıktılar bu klasörde; betikler `analiz1_ham_ortusme.py` ve `analiz2_pad_eslestirme.py` (mamba_final Python, bu klasörden).

## 1. HAM10000 bölme örtüşmesi

Kaynak: `data/index/ham_split.csv` (10 015 satır, görüntü kimliği benzersiz).

| Bölme | Görüntü | Benzersiz lezyon |
|---|---|---|
| train | 7 009 | 5 229 |
| val | 1 503 | 1 122 |
| test | 1 503 | 1 119 |

| Kesişim | Görüntü kimliği | lesion_id |
|---|---|---|
| train–val | 0 | 0 |
| train–test | 0 | 0 |
| val–test | 0 | 0 |

İndeksin kendi kimlikleri düzeyinde sızıntı yok. Ancak yayımlanmış aynı-lezyon çiftleri başka tablo söylüyor.

**18 çiftin kaynağı.** Şekil 5 yalnızca resimdir. Çift listesini yazarların kendi deposundan aldım (`DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv`, kopya: `kaynak_newly_discovered_duplicates.csv`). Şekille doğrulama: 18 benzerlik değerinin 18'i ve sıralaması şekildekiyle aynı; ilk üç çiftin görüntü kimlikleri (ISIC_0033481/0033421, 0033556/0032634, 0029152/0033173) ve lesion_id'leri şekilde okunabildi. Geri kalan çiftlerin kimliklerini şekil çözünürlüğünden tek tek okuyamadım; onlar yalnızca CSV'ye dayanıyor. Denetlenen çift sayısı: 18, 18'i de indekste bulundu, 18'inde lesion_id farklı.

Çift tablosu: `ham_ortusme_ciftleri.csv` (iki görüntü, iki lesion_id, bölmeler, tanı, kaynak, geçiş durumu).

| Sonuç | Sayı |
|---|---|
| Bölmeler arası geçen çift | 11 / 18 |
| train–test | 6 |
| train–val | 4 |
| val–test | 1 |
| Bölme içinde kalan çift | 7 |
| Çiftlerdeki benzersiz görüntü / lezyon | 36 / 36 |
| Birden fazla çifte giren görüntü | 0 (18 bağlı grup, hepsi 2 görüntülü) |

Not: yazarlar kendi DermaMNIST bölmelerinde 7 çiftin sızdırdığını bildiriyor; bizim bölmemiz farklı olduğu için sayı farklı çıktı (11), bunu ayrıca doğrulamadım.

**Test duyarlılık analizi.** Testte, eğitim veya doğrulamadaki bir görüntüyle yayımlanmış çifti olan lezyonlar işaretlendi (7 test lezyonu, 7 görüntü; 6 train bağlantılı, 1 val bağlantılı). Bu lezyonların tüm görüntüleri çıkarıldı: 7 görüntü, 7 lezyon (BKL 5, NV 2). Kalan: 1 496 görüntü, 7 sınıfın hepsi var. Orijinal bölme, checkpoint ve eşikler aynı.

| Model (5 seed ortalaması, `runs/main/*/logits.npz`, anahtar `ham_test`) | Dengeli doğruluk, tüm test | Dengeli doğruluk, çıkarılmış | Fark |
|---|---|---|---|
| ConvNeXt-Base | 0,8310 | 0,8299 | −0,0011 |
| SwinV2-Large | 0,8120 | 0,8112 | −0,0008 |

Seed bazında fark −0,0006 ile −0,0013 arasında (`ham_duyarlilik_seed_bazinda.csv`). Sıra kontrolü: `ham_test.csv` sırası ve etiketleri `ham_split.csv` test satırlarıyla birebir aynı. ConvNeXt-B tüm-test ortalaması (0,8310) `summary_metrics.csv` ile uyuşuyor. Küçük not: iki modelin beş seed doğru sayıları toplamı tesadüfen aynı (6 080), ayrı ayrı seed değerleri farklı.

Kapsam: bu denetim yalnızca yayımlanmış 18 çifti ve indeksteki kimlikleri kapsar. HAM10000'in tamamı için görsel kopya taraması değildir; yayımlanmış tarama ilk 1 000 benzer çiftle sınırlıydı.

## 2. Aynı PAD testinde dermoskopi, PAD FP32 ve PAD INT8

**Referans test.** `data/index/pad_test.csv`: 460 görüntü, 277 hasta, görüntü kimlikleri benzersiz. Melanoma 11 görüntü, 8 hasta, 8 lezyon (beklenti indeksten doğrulandı). Ortak üç sınıfın paydaları:

| Sınıf | Görüntü | Hasta | Lezyon |
|---|---|---|---|
| MEL | 11 | 8 | 8 |
| NEV | 49 | 37 | 44 |
| BCC | 169 | 103 | 131 |
| Toplam | 229 | | |

**Kimlik ve sıra kanıtı.** Mantık dosyalarında görüntü kimliği alanı yok. Sıra eşleşmesini şöyle kanıtladım:
- `pad_test.csv` içindeki `pad_row`, `pad.csv` satırına işaret ediyor ve görüntü adları 460/460 aynı.
- `data/cache/pad_test.npy`, `pad.npy[pad_row]` ile baytça aynı.
- Dermoskopiyle eğitilmiş modellerin `pad` anahtarı (2 298 × 7) `pad.csv` sırasında; testi `pad_row` ile 460 satıra indirdim.
- PAD'de eğitilmiş modellerin `pad_test_y` alanı 10 dosyanın hepsinde (ConvNeXt-T ve MobileNetV4, 5 seed) `pad_test.csv` etiketleriyle aynı.
- Kayıtlı `pad_test_bacc` değerleri, mantıklardan yeniden hesaplanan değerlerle (ConvNeXt-T, MobileNetV4 FP32 ve INT8, 15 dosya) en fazla 0,0 farkla aynı.

Her kolda eşleşen 460, eksik 0, yinelenen 0. Seed'ler 0–4 (her kolda beşi de var, ortak). Sınıf sırası: dermoskopi MEL, NV, BCC, AKIEC, BKL, DF, VASC (`src/common.py`); PAD ACK, BCC, MEL, NEV, SCC, SEK (`src/pad6_train.py`). Ortak üç tanı: MEL (dermoskopi 0 / PAD 2), NEV–NV (1 / 3), BCC (2 / 1). AKIEC ve ACK/SCC eşlemesi kullanılmadı. Her model kendi tam çıktı uzayında argmax aldı; başka tanıyı seçmek hata sayıldı. Duyarlılık yalnızca gerçek etiketi bu üçten biri olan 229 görüntüde hesaplandı.

**PAD INT8 çıkarımı.** `runs/pad6/student_mobilenetv4_s_s{0..4}/student.int8.onnx`, girdi `data/cache/pad_test.npy`, 256'dan ortadan 224 kırpma, /255, timm yapılandırmasının kanal ortalaması ve std'si, NCHW float32, batch 32, CPUExecutionProvider (`export_int8` ile aynı ön işleme). Kaydedilen logitler: `pad_int8_logits_mobilenetv4_s_seed*.npz`. ConvNeXt-T için PAD INT8 kaydı yok: **mevcut değil**.

**Tablo 1.** Duyarlılık, 5 seed ortalaması (aralık: en düşük–en yüksek seed). Beş seed ortalaması tek bir vaka sayısı değildir; seed başına doğru sayıları ayrı sütunda ve `pad_seed_dogru_sayilari.csv` içinde.

| Model | Eğitim kaynağı | Hassasiyet | MEL (n=11) | NEV (n=49) | BCC (n=169) | Ortak üç sınıfta makro duyarlılık |
|---|---|---|---|---|---|---|
| ConvNeXt-T | HAM10000 | FP32 | 0,145 (0–0,182) | 0,457 (0,327–0,633) | 0,404 (0,320–0,527) | 0,335 |
| ConvNeXt-T | PAD, sert etiket | FP32 | 0,727 (0,545–0,818) | 0,722 (0,694–0,776) | 0,682 (0,456–0,799) | 0,711 |
| ConvNeXt-T | PAD INT8 | INT8 | mevcut değil | mevcut değil | mevcut değil | mevcut değil |
| MobileNetV4-Conv-S | HAM10000 | FP32 | 0,073 (0–0,273) | 0,404 (0,265–0,551) | 0,304 (0,172–0,444) | 0,260 |
| MobileNetV4-Conv-S | PAD, ConvNeXt-T'den distile | FP32 | 0,636 (0,364–0,818) | 0,796 (0,735–0,898) | 0,728 (0,615–0,805) | 0,720 |
| MobileNetV4-Conv-S | PAD, aynı öğrenci | INT8 | 0,673 (0,545–0,818) | 0,776 (0,735–0,857) | 0,748 (0,657–0,823) | 0,732 |

Seed başına doğru sayıları (seed 0–4), melanoma: ConvNeXt-T HAM 0/2/2/2/2; PAD FP32 8/9/8/6/9. MobileNetV4 HAM 0/0/0/3/1; PAD FP32 7/6/9/4/9; INT8 7/6/9/6/9. Diğer sınıflar `pad_performans_tablosu.csv` içinde.

**Tablo 2.** Farklar, yüzde puan (`pad_farklar_bootstrap.csv`). Yöntem: hasta kümeli eşleştirilmiş bootstrap, 10 000 tekrar, rastgele seed 20261202. Her tekrarda 277 hasta yerine koyarak yeniden örneklendi, hastanın tüm görüntüleri birlikte alındı; aynı örnek iki kola ve beş seed'in hepsine uygulandı, seed farkları her tekrar içinde ortalandı, aralık yüzde 2,5–97,5. Bir sınıfın örneklemde hiç bulunmadığı tekrarlar o sınıf için dışlandı (makroda üç sınıftan biri yoksa dışlandı). Melanoma için bu 10 000 tekrarın 3'ünde oldu.

| Kıyas | MEL (11 görüntü, 8 hasta, 8 lezyon) | NEV (49 / 37 / 44) | BCC (169 / 103 / 131) | Makro (üç sınıf) |
|---|---|---|---|---|
| ConvNeXt-T: PAD FP32 − dermoskopi FP32 | +58,2 (20,0 ila 87,3) | +26,5 (12,1 ila 40,9) | +27,8 (20,0 ila 35,9) | +37,5 (23,9 ila 48,7) |
| MobileNetV4-Conv-S: PAD FP32 (distile) − dermoskopi FP32 | +56,4 (35,0 ila 68,0) | +39,2 (27,4 ila 50,8) | +42,4 (34,5 ila 49,9) | +46,0 (37,9 ila 52,0) |
| MobileNetV4-Conv-S: PAD INT8 − PAD FP32 | +3,6 (−8,9 ila 16,0) | −2,0 (−3,9 ila −0,5) | +2,0 (0,3 ila 3,7) | +1,2 (−3,1 ila 5,4) |

**Hata tablosu.** Seed ve sınıf bazında: iki model de doğru, yalnız ilki doğru, yalnız ikincisi doğru, ikisi de yanlış (`pad_hata_tablosu.csv`, A referans kol, B karşılaştırılan kol). Seed × görüntü satırları birleştirilmedi.

**Yorum (keşifsel).**
- Dermoskopi FP32 ile PAD FP32 farkı yalnızca veri değildir; eğitim reçetesi de değişir. MobileNetV4-Conv-S için ek olarak distilasyon vardır (öğretmen: aynı seed'in PAD ConvNeXt-T'si). Fark bu yüzden "PAD verisinin etkisi" diye tek nedene bağlanamaz.
- Tablo 1'in dermoskopi satırları, dermoskopiyle eğitilmiş modelin yedi sınıflı çıktısında yanlış tanıyı seçmeyi de hata sayar; bu, makaledeki 0,383 ve 0,669 (başka ölçüt) ile karşılaştırılmamalıdır ve o değerlerden kazanç hesaplanmadı.
- Melanoma 11 görüntü ve 8 hastaya dayanır; seed'ler arası aralık geniştir (PAD FP32 için 4–9 doğru), güven aralıkları çok geniştir. Sonuç tahmindir.
- INT8 − FP32 makro farkı sıfırı kapsıyor. NEV'de küçük düşüş ve BCC'de küçük artış var, birbirini götürüyor; melanomada fark anlamlı değil.

## Tamamlanamayan veya sınırlı kontroller

- Şekil 5'teki 18 çiftin görüntü kimliklerini şekilden tek tek okuyamadım (çözünürlük); listenin kaynağı yazarların CSV'si, şekille benzerlik değerleri ve ilk üç çift teyit edildi.
- ConvNeXt-T için PAD INT8 kaydı yok.
- HAM10000 genelinde yeni bir kopya taraması yapılmadı.
- PAD INT8 logitleri ilk kez bu çalışmada kaydedildi (ONNX Runtime CPU yeniden çıkarım); kayıtlı `int8_pad_test_bacc` ile birebir aynı çıktı.
- İlk çalıştırmada betikte dermoskopi kolunun sınıf eşlemesi yanlış indeks kullanıyordu; tahmin dağılımıyla karşılaştırınca fark edildi, düzeltildi. Raporda yalnızca düzeltilmiş sürüm var.

## Makaleye etkisi

Yeni bulgular, makalenin HAM10000 testinin hasta/lezyon düzeyinde ayrıldığı ve kimlik düzeyinde sızıntı olmadığı iddiasını destekler (üç bölme çiftinde görüntü ve lesion_id kesişimi sıfır). Ancak yayımlanmış 18 aynı-lezyon çiftinden 11'i bölmeler arası geçiyor (6'sı train–test, 1'i val–test); bu yüzden "HAM10000'de sızıntı yoktur" ya da "bölmeler tamamen bağımsızdır" biçimindeki ifadeler daraltılmalı: "lesion_id düzeyinde sızıntı yok; yayımlanmış 18 gizli çiftten 7'si testle bağlantılı ve çıkarılmaları ConvNeXt-Base ve SwinV2-Large dengeli doğruluğunu en fazla 0,0013 değiştirdi" denmeli, görsel kopya taramasının yapılmadığı belirtilmeli. PAD için makale "dermoskopiyle eğitilmiş modeller PAD'de aktarımda zayıftır" demeyi sürdürebilir; ortak üç sınıfta dermoskopi FP32 makro duyarlılığı 0,26–0,34, PAD FP32 0,71–0,72 ve INT8 0,73'tür. Ancak bu farkı yalnızca eğitim verisine bağlayan bir ifade daraltılmalı, çünkü fark eğitim reçetesini ve MobileNetV4'te distilasyonu da içerir; melanoma sonuçları 11 görüntü ve 8 hastayla yalnızca keşifsel sayılmalı; 8-bit kuantalamanın PAD'de makro duyarlılığı bozmadığı (+1,2 puan, aralık −3,1 ila +5,4) tek öğrenci ve tek omurgayla sınırlı bir gözlem olarak yazılmalı.
