package org.vlibenchmark.mobile;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Build;
import android.os.Bundle;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;

public final class BenchmarkActivity extends Activity {
    private static final int SIZE = 224;
    private static final int INPUTS = 4;
    private static final int WARMUP = 16;
    private static final int REPEATS = 80;
    private static final int SAVE_CSV = 1;
    private static final float[] MEAN = {.485f, .456f, .406f};
    private static final float[] STD = {.229f, .224f, .225f};
    private static final long[] SHAPE = {1, 3, SIZE, SIZE};

    private Button start;
    private Button save;
    private TextView status;
    private String csv;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int margin = (int) (24 * getResources().getDisplayMetrics().density);
        layout.setPadding(margin, margin, margin, margin);
        TextView heading = new TextView(this);
        heading.setText("VLI Benchmark");
        heading.setTextSize(24);
        layout.addView(heading);
        status = new TextView(this);
        status.setText(Build.MODEL + " • Android " + Build.VERSION.RELEASE
                + "\n\nMobileNetV4-Conv-S ve FasterNet-T0\nFP32 / INT8 • CPU • çevrimdışı");
        layout.addView(status);
        start = new Button(this);
        start.setText("Ölçümü başlat");
        layout.addView(start);
        save = new Button(this);
        save.setText("CSV kaydet");
        save.setEnabled(false);
        layout.addView(save);
        setContentView(layout);
        start.setOnClickListener(view -> startBenchmark());
        save.setOnClickListener(view -> {
            Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
            intent.setType("text/csv");
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.putExtra(Intent.EXTRA_TITLE, "vli-benchmark.csv");
            startActivityForResult(intent, SAVE_CSV);
        });
    }

    private void startBenchmark() {
        csv = null;
        start.setEnabled(false);
        save.setEnabled(false);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText("Ölçüm başladı. Uygulamayı açık tut.");
        new Thread(() -> {
            try {
                String result = benchmark();
                runOnUiThread(() -> {
                    csv = result;
                    finishBenchmark("Ölçüm tamamlandı. CSV dosyasını kaydedebilirsin.");
                });
            } catch (Exception | LinkageError error) {
                runOnUiThread(() -> finishBenchmark("Ölçüm başarısız: " + error));
            }
        }, "vli-benchmark").start();
    }

    private void finishBenchmark(String message) {
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText(message);
        start.setEnabled(true);
        save.setEnabled(csv != null);
    }

    @Override protected void onActivityResult(int request, int result, Intent intent) {
        super.onActivityResult(request, result, intent);
        if (request == SAVE_CSV && result == RESULT_OK && intent != null && csv != null) {
            try (OutputStream output = getContentResolver().openOutputStream(intent.getData())) {
                if (output == null) throw new IllegalStateException("Dosya açılamadı");
                output.write(csv.getBytes(StandardCharsets.UTF_8));
                status.setText("CSV kaydedildi.");
            } catch (Exception error) {
                status.setText("CSV kaydedilemedi: " + error.getMessage());
            }
        }
    }

    private byte[] asset(String path) throws Exception {
        try (InputStream input = getAssets().open(path)) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] block = new byte[8192];
            int count;
            while ((count = input.read(block)) != -1) bytes.write(block, 0, count);
            return bytes.toByteArray();
        }
    }

    private String benchmark() throws Exception {
        StringBuilder result = new StringBuilder(
                "protocol,manufacturer,model,android,api,abi,runtime,provider,threads,"
                + "architecture,precision,model_sha256,measurement,iteration,input_id,"
                + "input_sha256,pair_order,elapsed_ns,argmax,logit_0,logit_1,logit_2,"
                + "logit_3,logit_4,logit_5\n");
        byte[][] png = new byte[INPUTS][];
        String[] inputHashes = new String[INPUTS];
        for (int i = 0; i < INPUTS; i++) {
            png[i] = asset("input" + i + ".png");
            inputHashes[i] = sha256(png[i]);
        }
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(1);
            options.setInterOpNumThreads(1);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            runPair(result, env, options, png, inputHashes, "MobileNetV4-Conv-S", "mobilenetv4");
            runPair(result, env, options, png, inputHashes, "FasterNet-T0", "fasternet");
        }
        return result.toString();
    }

    private void runPair(StringBuilder csv, OrtEnvironment env, OrtSession.SessionOptions options,
                         byte[][] png, String[] inputHashes, String architecture, String prefix)
            throws Exception {
        runOnUiThread(() -> status.setText(architecture + " ölçülüyor…"));
        byte[][] models = {asset(prefix + "_fp32.onnx"), asset(prefix + "_int8.onnx")};
        String[] modelHashes = {sha256(models[0]), sha256(models[1])};
        try (OrtSession fp32 = env.createSession(models[0], options);
             OrtSession int8 = env.createSession(models[1], options)) {
            OrtSession[] sessions = {fp32, int8};
            String[] names = {fp32.getInputNames().iterator().next(), int8.getInputNames().iterator().next()};
            for (boolean decode : new boolean[]{false, true}) {
                OnnxTensor[] prepared = new OnnxTensor[INPUTS];
                try {
                    if (!decode) {
                        for (int i = 0; i < INPUTS; i++) prepared[i] = preprocess(env, png[i]);
                    }
                    for (int iteration = -WARMUP; iteration < REPEATS; iteration++) {
                        int input = Math.floorMod(iteration, INPUTS);
                        int first = Math.floorMod(Math.floorDiv(iteration, INPUTS), 2);
                        for (int order = 0; order < sessions.length; order++) {
                            int model = (first + order) % sessions.length;
                            long begin = System.nanoTime();
                            OnnxTensor tensor = decode ? preprocess(env, png[input]) : prepared[input];
                            long elapsed;
                            float[] logits;
                            try (OrtSession.Result response = sessions[model].run(
                                    Collections.singletonMap(names[model], tensor))) {
                                elapsed = System.nanoTime() - begin;
                                logits = ((float[][]) response.get(0).getValue())[0];
                            } finally {
                                if (decode) tensor.close();
                            }
                            if (iteration >= 0) {
                                row(csv, architecture, model, modelHashes[model], decode, iteration,
                                        input, inputHashes[input], order + 1, elapsed, logits);
                            }
                        }
                    }
                } finally {
                    for (OnnxTensor tensor : prepared) if (tensor != null) tensor.close();
                }
            }
        }
    }

    private static OnnxTensor preprocess(OrtEnvironment env, byte[] png) throws Exception {
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inPreferredConfig = Bitmap.Config.ARGB_8888;
        options.inScaled = false;
        Bitmap image = BitmapFactory.decodeByteArray(png, 0, png.length, options);
        if (image == null) throw new IllegalStateException("Girdi PNG dosyası açılamadı");
        int[] pixels = new int[SIZE * SIZE];
        try {
            image.getPixels(pixels, 0, SIZE, (image.getWidth() - SIZE) / 2,
                    (image.getHeight() - SIZE) / 2, SIZE, SIZE);
        } finally {
            image.recycle();
        }
        float[] input = new float[pixels.length * 3];
        int[] shifts = {16, 8, 0};
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < pixels.length; i++) {
                float value = ((pixels[i] >> shifts[c]) & 255) / 255f;
                input[c * pixels.length + i] = (value - MEAN[c]) / STD[c];
            }
        }
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(input), SHAPE);
    }

    private static String sha256(byte[] data) throws Exception {
        StringBuilder hash = new StringBuilder();
        for (byte value : MessageDigest.getInstance("SHA-256").digest(data)) {
            hash.append(String.format(Locale.ROOT, "%02x", value & 255));
        }
        return hash.toString();
    }

    private static void field(StringBuilder csv, String value) {
        csv.append('"').append(value.replace("\"", "\"\"")).append("\",");
    }

    private static void row(StringBuilder csv, String architecture, int model, String modelHash,
                            boolean decode, int iteration, int input, String inputHash,
                            int order, long elapsed, float[] logits) {
        if (logits.length != 6) throw new IllegalStateException("Beklenen model çıktı boyutu 6");
        int winner = 0;
        for (int i = 0; i < logits.length; i++) {
            if (Float.isNaN(logits[i]) || Float.isInfinite(logits[i]))
                throw new IllegalStateException("Geçersiz model çıktısı: " + Arrays.toString(logits));
            if (logits[i] > logits[winner]) winner = i;
        }
        field(csv, "vli-mobile-1");
        field(csv, Build.MANUFACTURER);
        field(csv, Build.MODEL);
        field(csv, Build.VERSION.RELEASE);
        csv.append(Build.VERSION.SDK_INT).append(',');
        field(csv, Build.SUPPORTED_ABIS[0]);
        field(csv, "onnxruntime-android-1.20.0");
        field(csv, "CPU");
        csv.append("1,");
        field(csv, architecture);
        field(csv, model == 0 ? "FP32" : "INT8");
        field(csv, modelHash);
        field(csv, decode ? "decode_preprocess_infer" : "infer");
        csv.append(iteration).append(',').append(input).append(',');
        field(csv, inputHash);
        csv.append(order).append(',').append(elapsed).append(',').append(winner);
        for (float value : logits) csv.append(',').append(value);
        csv.append('\n');
    }
}
