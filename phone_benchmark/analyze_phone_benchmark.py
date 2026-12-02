"""Validate one phone benchmark run and summarize its paired latency measurements."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {"MobileNetV4-Conv-S": "mobilenetv4", "FasterNet-T0": "fasternet"}
MODES = ("infer", "decode_preprocess_infer")
PRECISIONS = ("FP32", "INT8")
META_FIELDS = ("protocol", "manufacturer", "model", "android", "api", "abi", "runtime", "provider", "threads")


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    data = read("vli-benchmark.csv")
    desktop = read("desktop_reference.csv")
    reference = {(r["architecture"], r["precision"], int(r["input_id"])): r for r in desktop}
    assert len(reference) == len(desktop) == 16
    devices = {tuple(row[key] for key in META_FIELDS) for row in data}
    assert len(devices) == 1
    meta = dict(zip(META_FIELDS, devices.pop()))
    assert meta["protocol"] == "vli-mobile-1" and meta["provider"] == "CPU" and meta["threads"] == "1"

    pairs = defaultdict(dict)
    groups = defaultdict(list)
    for row in data:
        arch, precision, mode = (row[k] for k in ("architecture", "precision", "measurement"))
        iteration, image = int(row["iteration"]), int(row["input_id"])
        assert mode in MODES and precision in PRECISIONS and 0 <= iteration < 80 and image == iteration % 4
        ref = reference[MODELS[arch], precision.lower(), image]
        for field in ("input_sha256", "model_sha256"):
            assert row[field] == ref[field]
        pair = pairs[arch, mode, iteration]
        assert precision not in pair
        pair[precision] = row
        elapsed = int(row["elapsed_ns"])
        assert elapsed > 0
        logits = [float(row[f"logit_{i}"]) for i in range(6)]
        assert all(map(math.isfinite, logits))
        assert int(row["argmax"]) == max(range(6), key=logits.__getitem__)
        delta = max(abs(value - float(ref[f"logit_{i}"])) for i, value in enumerate(logits))
        groups[arch, mode, precision].append((elapsed / 1e6, row["argmax"] == ref["argmax"], delta))

    assert len(data) == 640 and len(pairs) == 320 and len(groups) == 8
    for (_, _, iteration), pair in pairs.items():
        assert set(pair) == set(PRECISIONS)
        fp32, int8 = (pair[p] for p in PRECISIONS)
        assert fp32["input_sha256"] == int8["input_sha256"]
        assert (fp32["pair_order"], int8["pair_order"]) == (("1", "2") if iteration // 4 % 2 == 0 else ("2", "1"))

    output = []
    for arch in MODELS:
        for mode in MODES:
            stats = []
            for precision in PRECISIONS:
                times, matches, errors = zip(*groups[arch, mode, precision])
                assert len(times) == 80
                stats.append((statistics.median(times),
                              statistics.quantiles(times, n=100, method="inclusive")[94],
                              sum(matches), max(errors)))
            fp, low = stats
            output.append(dict(architecture=arch, measurement=mode, n_per_precision=80,
                               fp32_median_ms=fp[0], fp32_p95_ms=fp[1],
                               int8_median_ms=low[0], int8_p95_ms=low[1],
                               median_speedup=fp[0] / low[0],
                               median_reduction_percent=100 * (1 - low[0] / fp[0]),
                               fp32_desktop_argmax_matches=fp[2], int8_desktop_argmax_matches=low[2],
                               fp32_max_abs_logit_delta=fp[3], int8_max_abs_logit_delta=low[3]))
    with (ROOT / "phone_latency_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(meta)
    print(f"Validated {len(data)} measurements and {len(pairs)} pairs.")
    for row in output:
        print(row)


if __name__ == "__main__":
    main()
