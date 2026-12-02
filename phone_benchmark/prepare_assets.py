from pathlib import Path
import csv
import hashlib
import shutil

import numpy as np
import onnxruntime as ort
from PIL import Image

FOLDER = Path(__file__).resolve().parent
ASSETS = FOLDER / "assets"
RUNS = FOLDER.parent / "runs" / "pad6"
MODELS = {"mobilenetv4": "student_mobilenetv4_s_s0", "fasternet": "student_fasternet_rep_s0"}


def main():
    ASSETS.mkdir(exist_ok=True)
    x, y = np.meshgrid(np.arange(256), np.arange(256))
    inputs = []
    for i in range(4):
        rgb = np.stack(((x * (i + 1) + y * 2) % 256, (y * (i + 2) + i * 47) % 256,
                        ((x // (8 + i * 2) + y // 12 + i) % 2) * 190 + 32), axis=-1).astype(np.uint8)
        path = ASSETS / f"input{i}.png"
        Image.fromarray(rgb).save(path)
        center = rgb[16:240, 16:240].astype(np.float32) / np.float32(255)
        normalized = (center - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        inputs.append((path, normalized.transpose(2, 0, 1)[None]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with (FOLDER / "desktop_reference.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["architecture", "precision", "model_sha256", "input_id", "input_sha256",
                         "argmax", *[f"logit_{i}" for i in range(6)]])
        for architecture, run in MODELS.items():
            for precision, model in (("fp32", "student.onnx"), ("int8", "student.int8.onnx")):
                target = ASSETS / f"{architecture}_{precision}.onnx"
                shutil.copyfile(RUNS / run / model, target)
                model_hash = hashlib.sha256(target.read_bytes()).hexdigest()
                session = ort.InferenceSession(str(target), sess_options=opts, providers=["CPUExecutionProvider"])
                input_name = session.get_inputs()[0].name
                for i, (path, tensor) in enumerate(inputs):
                    logits = session.run(None, {input_name: tensor})[0][0]
                    assert logits.shape == (6,) and np.isfinite(logits).all()
                    writer.writerow([architecture, precision, model_hash, i,
                                     hashlib.sha256(path.read_bytes()).hexdigest(), int(logits.argmax()), *logits])


if __name__ == "__main__":
    main()
