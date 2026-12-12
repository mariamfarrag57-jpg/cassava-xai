"""Mobile-feasibility measurements (Section 4.6): parameters, file size, CPU latency.

Run as a script with the GPU hidden so timing is really on the CPU:

    CUDA_VISIBLE_DEVICES=-1 python -m cassava.efficiency --model outputs/models/x.keras \
        --images outputs/test_sample.npy --out outputs/efficiency/x.json
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .utils import file_size_mb, save_json


def export_tflite(
    model: tf.keras.Model, out_path: str | Path, quantize: bool = False
) -> float:
    """Export to TensorFlow Lite (the on-phone format). Returns size in MB.

    quantize=True applies dynamic-range (8-bit weight) quantisation.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        saved = os.path.join(tmp, "saved_model")
        model.export(saved, verbose=False)
        conv = tf.lite.TFLiteConverter.from_saved_model(saved)
        if quantize:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        out_path.write_bytes(conv.convert())
    return file_size_mb(out_path)


def timing(run, images, warmup):
    for i in range(warmup):
        run(images[i % len(images)])
    ms = []
    for x in images:
        start = time.perf_counter()
        run(x)
        ms.append((time.perf_counter() - start) * 1000)
    return dict(
        mean_ms=float(np.mean(ms)),
        median_ms=float(np.median(ms)),
        std_ms=float(np.std(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        images_s=1000 / float(np.mean(ms)),
    )


def measure(model_path, images, out_dir, warmup, n):
    import platform
    from .metrics import report
    from PIL import Image
    import io

    if tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Expected CPU")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    model = tf.keras.models.load_model(model_path, compile=False)
    stem = Path(model_path).stem
    y = np.load(Path(out_dir) / "labels.npy")
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                l
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if "model name" in l
            ),
            cpu,
        )
    res = dict(
        model=stem,
        cpu=cpu,
        platform=platform.platform(),
        python=platform.python_version(),
        tensorflow=tf.__version__,
        keras=tf.keras.__version__,
        threads=1,
        warmup=warmup,
        batch=1,
        n=min(n, len(images)),
        params=model.count_params(),
        keras_mb=file_size_mb(model_path),
    )
    indices = np.random.default_rng(42).permutation(len(images))[:n]
    sample = [images[i][None].astype(np.float32) for i in indices]
    fn = tf.function(lambda x: model(x, training=False))
    for label, quant in [
        ("keras", None),
        ("tflite_fp32", False),
        ("tflite_dynint8", True),
    ]:
        if quant is None:

            def run(x):
                return fn(x).numpy()

        else:
            path = Path(out_dir) / (stem + "_" + label + ".tflite")
            res[label + "_mb"] = export_tflite(model, path, quant)
            interp = tf.lite.Interpreter(model_path=str(path), num_threads=1)
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]["index"]
            output = interp.get_output_details()[0]["index"]

            def run(x):
                interp.set_tensor(inp, x)
                interp.invoke()
                return interp.get_tensor(output)

        stats = timing(run, sample, warmup)
        res.update({label + "_" + k: v for k, v in stats.items()})
        res[label + "_cpu_ms"] = stats["mean_ms"]
        probs = np.concatenate([run(im[None].astype(np.float32)) for im in images])
        metrics = report(y, probs, ["cbb", "cbsd", "cgm", "cmd", "healthy"])
        save_json(metrics, Path(out_dir) / (stem + "_" + label + "_metrics.json"))
        res[label + "_accuracy"] = metrics["accuracy"]
        res[label + "_macro_f1"] = metrics["macro_f1"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True, help=".npy uint8 array [N,H,W,3]")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True, help="output json")
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    images = np.load(a.images, mmap_mode="r")
    res = measure(a.model, images, str(Path(a.out).parent), a.warmup, a.n)
    save_json(res, a.out)
    print(res)


if __name__ == "__main__":
    main()
