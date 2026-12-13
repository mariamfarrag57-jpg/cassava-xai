# Lightweight and Explainable Cassava Leaf Disease Classification

**Noura Tarek and Mariam Emad** · Selected Topics, Phase 2

The study asks how inverse-frequency weighting changes class performance, how EfficientNetB0 and MobileNetV3-Large compare with a scratch CNN under CPU inference, and whether Grad-CAM highlights plausible symptom regions. The full study requires a GPU. Results are in [reports/full](reports/full/README.md).

## Reproduce

Use Python 3.11 or 3.12 and a clean environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_pipeline.py --smoke
```

For Colab use [the final notebook](notebooks/Cassava_Phase2_Noura_Mariam_Final.ipynb) and [the execution and submission guide](RUN_AND_SUBMIT.md). On Kaggle (Python 3.13 image) use [the Kaggle runner](notebooks/Cassava_Phase2_Kaggle_Runner.ipynb), which creates a Python 3.12 environment and executes the final notebook. Local full execution requires the explicit flag `--full`. Outputs go into separate smoke and full folders. A smoke run checks wiring only.

## Data contract

The [TFDS cassava 0.1.0 catalog](https://www.tensorflow.org/datasets/catalog/cassava) describes 9,430 labeled images. The pipeline verifies the builder schema and reads the [original archive](https://storage.googleapis.com/emcassavadata/cassavaleafdata.zip) directly using the [TFDS checksum](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/cassava.txt). This preserves native channels and filenames for audit. The original competition also offered unlabeled data outside this release. We pool the three labeled TFDS partitions and make a fresh grouped split. This study cannot be compared directly to benchmark scores on the publisher's test partition.

The split approximates 70/15/15 per class with seed 42. Decoded pixel equality and perceptual links form indivisible components. The latter screen uses the first 8 by 8 grayscale DCT block without DC and a Hamming cutoff of five. It can miss crops and group unrelated scenes. Original labels remain in conflicting groups. No reliable farm, plant or acquisition IDs exist in this schema. Filename and class paths never enter the network.

## Source map

| File under src/cassava | Purpose |
|---|---|
| audit.py, data.py | Verified source, grouped assignment, class weights and training-only augmentation |
| model.py, train.py | Model construction, two-stage transfer, checkpointing, MLflow and validation ranking |
| metrics.py, workflow.py | Epoch F1, frozen evaluation, registry, model reload, export |
| pipeline.py, explain.py | Figures, Grad-CAM, LIME, perturbation checks |
| efficiency.py | CPU subprocess and float32 and dynamic-range Lite measurements |

The YAML config defines training and measurement settings. The notebook and CLI share workflow.py. Tests use temporary stores. GitHub Actions runs the suite and builds the Gradio image. Release thresholds apply when reports/final_metrics.json exists. A failed threshold must be reported and cannot trigger tuning against this holdout.

## Results

Full study: 9,430 images, 224 × 224, five configurations (an unweighted CNN baseline and EfficientNetB0 and MobileNetV3-Large with and without class weights) × three seeds = 15 runs, executed on Kaggle (2 × T4). The duplicate-aware grouped split prevents leakage of detected exact and near duplicates; plant-level independence cannot be guaranteed because the data has no plant or farm IDs. Test set, mean ± SD over three seeds:

| Configuration | Accuracy | Macro F1 |
|---|---|---|
| CNN baseline | 0.612 ± 0.024 | 0.300 ± 0.027 |
| EfficientNetB0, unweighted | 0.828 ± 0.002 | 0.756 ± 0.008 |
| EfficientNetB0, weighted | 0.760 ± 0.013 | 0.690 ± 0.017 |
| MobileNetV3-Large, unweighted | **0.849 ± 0.002** | **0.779 ± 0.005** |
| MobileNetV3-Large, weighted | 0.777 ± 0.010 | 0.717 ± 0.008 |

- Champion `mobilenetv3large_unweighted_seed0` (registered alias `champion`); challenger `efficientnetb0_unweighted_seed2` (alias `challenger`). Both were selected on validation macro F1 only.
- Class weighting lowered macro F1 in all six paired seeds but raised the recall of the two smallest classes (healthy +0.076 to +0.127, CBB +0.069 to +0.129), with a larger loss in precision.
- TFLite float32 on one server CPU thread: MobileNetV3-Large 11.36 MB, 6.7 ms per image; EfficientNetB0 15.31 MB, 19.5 ms. Conversion kept the test scores. These are CPU measurements, not phone measurements.
- Grad-CAM: blurring the highlighted region lowered confidence more than a random region (0.36 vs 0.21), but after weight randomisation the 197 non-blank maps (of 1,414) remain partly similar (cosine 0.67) and much of the heat falls on background, so the maps are interpreted with caution.

## Deployment

Mount the verified champion export from a finished full study. On a POSIX shell run the following commands.

```bash
docker build -t cassava-xai .
docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD/outputs/full:/app/models:ro" cassava-xai
```

Visit http://localhost:7860. The interface displays research scores and approximate attribution. It has no clinical or agronomic validation. No trained weights are bundled.

## Verification record

The full study was executed on Kaggle (2 × Tesla T4, Python 3.12.16, TensorFlow 2.19.1, Keras 3.10). All 32 tests passed before training, `scripts/verify_study.py` passed on the finished output, and both registered models reloaded with identical predictions. `reports/final_metrics.json` passes the quality gate. The earlier local CPU smoke study remains in [reports/smoke](reports/smoke/README.md) as development evidence only. Docker and real phone performance have not been verified.
