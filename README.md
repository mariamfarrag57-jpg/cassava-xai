# Lightweight and Explainable Cassava Leaf Disease Classification

**Noura Tarek and Mariam Emad** · Selected Topics, Phase 2

The study asks how inverse-frequency weighting changes class performance, how EfficientNetB0 and MobileNetV3-Large compare with a scratch CNN under CPU inference, and whether Grad-CAM highlights plausible symptom regions. The full study requires a GPU. Read [the evidence checklist](PHASE2_CHECKLIST.md) before interpreting any results.

## Reproduce

Use Python 3.11 or 3.12 and a clean environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_pipeline.py --smoke
```

For Colab use [the final notebook](notebooks/Cassava_Phase2_Noura_Mariam_Final.ipynb) and [the execution and submission guide](RUN_AND_SUBMIT.md). Local full execution requires the explicit flag `--full`. Outputs go into separate smoke and full folders. A smoke run checks wiring only.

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

## Deployment

Mount the verified champion export from a finished full study. On a POSIX shell run the following commands.

```bash
docker build -t cassava-xai .
docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD/outputs/full:/app/models:ro" cassava-xai
```

Visit http://localhost:7860. The interface displays research scores and approximate attribution. It has no clinical or agronomic validation. No trained weights are bundled.

## Local verification record

Python 3.12.0 on Windows CPU passed 32 tests and pip check. The full archive audit is in reports/audit. The five-run smoke study, its exported MLflow columns and limitations are in [reports/smoke](reports/smoke/README.md). The smoke study was executed locally; its saved outputs are in reports/smoke. The notebook is set to full mode and must be re-run on a Colab GPU. The original store, raw run export, cache and weights stay in the local outputs directory and are excluded from the distribution. The full training grid, Google Colab GPU, Docker, GitHub Actions and real phone performance have not been verified.
