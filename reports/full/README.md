# Full study results

Outputs of the full run (`MODE="full"`): all 9,430 labelled images at 224 × 224, five configurations × three seeds (15 runs). Executed on Kaggle (2 × Tesla T4) with Python 3.12, TensorFlow 2.19.1 and Keras 3.10, using [the Kaggle runner](../../notebooks/Cassava_Phase2_Kaggle_Runner.ipynb). The executed notebook is [Cassava_Phase2_Noura_Mariam_Final.ipynb](../../notebooks/Cassava_Phase2_Noura_Mariam_Final.ipynb). `scripts/verify_study.py` passed on this folder.

| File or folder | Content |
|---|---|
| `audit.json`, `class_counts.csv`, `distribution.*`, `duplicates.csv`, `split.json` | Data audit and the frozen split (6,601 / 1,415 / 1,414) |
| `validation.csv`, `selection.json` | Validation macro F1 of all 15 runs and the frozen champion/challenger choice |
| `all_runs.csv`, `summary_mean_std.csv`, `weighted_minus_unweighted.csv` | Test metrics per run, mean ± SD per configuration, paired weighting differences |
| `runs/<run>/` | Per-run reports, confusion matrix, learning curves and test predictions |
| `history/` | Epoch-by-epoch training history |
| `registry.json`, `mlflow_runs.csv` | Model Registry (champion, challenger) and the exported MLflow run table |
| `xai/` | Grad-CAM examples, stability and randomisation checks, LIME agreement, and our manual review (`review.csv`) |
| `efficiency/`, `efficiency_all.csv`, `tradeoff.png` | CPU latency and size for Keras and TFLite (float32 and dynamic-range quantisation), measured on a server CPU |
| `final_metrics.json` | Champion test metrics and efficiency (also used by the CI quality gate) |

The MLflow database and model weights are not stored in Git.

## Main results (test set, mean ± SD over 3 seeds)

| Configuration | Accuracy | Macro F1 |
|---|---|---|
| CNN baseline | 0.612 ± 0.024 | 0.300 ± 0.027 |
| EfficientNetB0, unweighted | 0.828 ± 0.002 | 0.756 ± 0.008 |
| EfficientNetB0, weighted | 0.760 ± 0.013 | 0.690 ± 0.017 |
| MobileNetV3-Large, unweighted | 0.849 ± 0.002 | 0.779 ± 0.005 |
| MobileNetV3-Large, weighted | 0.777 ± 0.010 | 0.717 ± 0.008 |

Champion: `mobilenetv3large_unweighted_seed0` (test accuracy 0.847, macro F1 0.778, ROC-AUC 0.958). Challenger: `efficientnetb0_unweighted_seed2`.
