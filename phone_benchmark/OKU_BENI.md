# VLI Benchmark

Huawei Mate 20 lite üzerinde FP32 ve INT8 model gecikmesini karşılaştırır. Android 7.0 (API 24) veya üstünü ve ARM işlemciyi hedefler. Android sürümü CSV için cihazdan okunur.

1. VLI-Benchmark.apk dosyasını telefona kopyalayın ve Dosyalar uygulamasından açın. Sistem sorarsa yalnızca bu kurulum için ilgili uygulamanın APK yüklemesine izin verin.
2. Benchmark sırasında telefonun şarjda olmaması, arka planda yoğun iş çalışmaması ve uygulamanın ekranda kalması önerilir. İlk ve sonraki ölçümlerin koşullarını karşılaştıracaksak, koşulları aynı tutun.
3. VLI Benchmark uygulamasını açın, **Ölçümü başlat** düğmesine basın ve ölçüm tamamlanınca **CSV kaydet** ile dosyayı kaydedin. Analiz için CSV yeterlidir.

APK dört sentetik PNG ve PAD-UFES-20 üzerinde daha önce eğitilmiş iki modelin seed 0 FP32 ve INT8 ONNX dosyalarını içerir. Uygulama ağ, kamera veya medya kitaplığı izni istemez. CSV, üretici/model, Android sürümü, API, ABI, model ve girdi hash’leri, her çalıştırmanın süresi ve model çıktılarını içerir. IMEI ve seri numarası okunmaz. Sentetik girdiler gecikme ve masaüstü tahmin uyumu içindir.

## Ölçüm protokolü

- ONNX Runtime Android 1.20.0, CPU, batch 1, intra-op ve inter-op birer iş parçacığı.
- Her mimari ve ölçüm türü için model başına 16 ısınma ve 80 ölçüm. Dört girdi FP32 ve INT8 arasında aynı sırada eşleştirilir. İlk çalışan hassasiyet dört girdide bir değişir.
- infer, önceden hazırlanmış tensörle ORT çalıştırma çağrısının süresi.
- decode_preprocess_infer, bellekteki PNG’nin çözülmesi, merkezden 224×224 kırpma, kanal normalizasyonu, tensör oluşturma ve ORT çağrısının birleşik süresi. Dosya okuma, oturum başlatma ve model çıktısının CSV’ye yazılması bu sürenin dışındadır.
- Tamamlanan bir koşudan 640 ham ölçüm satırı beklenir. desktop_reference.csv sentetik girdiler için masaüstünde alınan referans logitleri içerir. Masaüstü süreleri bu dosyada yer almaz.

Kaynak dosya src/BenchmarkActivity.java. prepare_assets.py sentetik girdileri ve masaüstü referansını üretir. build_apk.py yerel araç zinciriyle paketi derler, imzalar ve imzayı doğrular. Build Tools 34, JDK 17, Android API 28 sınıf arşivi ve ONNX Runtime Android 1.20.0 kullanılır. Yeniden derlemeler geçici bir imzalama anahtarı üretir.
