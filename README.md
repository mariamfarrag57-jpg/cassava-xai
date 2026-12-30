# Lightweight and Explainable Cassava Leaf Disease Classification

**Noura Tarek and Mariam Emad**  
Selected Topics Project — New Giza University

This project investigates how deep learning can classify cassava leaf diseases using photographs captured in real agricultural environments. Its focus is on balanced classification performance, lightweight models, reproducible evaluation, and explainable AI. Across three phases, the project progressed from a research proposal to a comparative implementation and then to an optimized classifier with additional class-balancing and explainability experiments.

The current best configuration is a **tuned MobileNetV3-Large with minority-class oversampling**, achieving **88.1% mean test accuracy** and **83.4% mean test macro F1** across three seeds in Phase 3.

## Problem and objectives

Cassava is an important food crop, particularly for smallholder farmers. Visual diagnosis can be difficult because some diseases have similar symptoms, field photographs have varying backgrounds and lighting, and expert assistance may be unavailable.

The project addresses three research gaps identified in the literature:

- Accuracy alone can hide poor performance on underrepresented disease classes.
- Lightweight and mobile-friendly models are often proposed without measuring model size or inference time.
- Visual explanations are often presented without checking their limitations or whether the highlighted image regions actually influence predictions.

The goal is to build a five-class image classifier, compare strategies for class imbalance, investigate computational efficiency, and assess model predictions with Grad-CAM and LIME. The system is an academic research prototype, not a validated agricultural diagnostic application.

## Dataset

The project uses the labeled **iCassava 2019** dataset, containing **9,430 RGB images** with five classes. Phase 2 pooled all three labeled TFDS partitions and used a new grouped split rather than retaining the original dataset partitions. Phase 3 also uses a grouped split of 9,430 images, with slightly different partition counts.

| Class | Abbreviation | Images | Share |
|---|---|---:|---:|
| Cassava Bacterial Blight | CBB | 777 | 8.2% |
| Cassava Brown Streak Disease | CBSD | 2,406 | 25.5% |
| Cassava Green Mite | CGM | 1,289 | 13.7% |
| Cassava Mosaic Disease | CMD | 4,431 | 47.0% |
| Healthy | — | 527 | 5.6% |
| **Total** | | **9,430** | **100%** |

![Dataset class distribution](phase3_results/figures/class_distribution.png)

The dataset is highly imbalanced: CMD contains approximately 8.4 times as many images as the Healthy class. Original image widths range from 420 to 1,622 pixels and heights from 347 to 1,240 pixels. Median dimensions are 543 × 500 pixels. Phase 2 verified that there were no missing or invalid labels or unreadable images. Images were resized to 224 × 224 for the classification pipeline.

| Dataset split | Phase 2 | Phase 3 |
|---|---:|---:|
| Train | 6,601 | 6,598 |
| Validation | 1,415 | 1,416 |
| Test | 1,414 | 1,416 |
| Total | 9,430 | 9,430 |

Detected duplicate groups were kept in a single subset before training or augmentation. Phase 2 identified 59 exact duplicate pairs and 54 additional near-duplicate pairs, with 54 conflicting-label pairs. Phase 3 records 101 duplicate pairs, 38 with conflicting labels; no recorded pair or duplicate group crosses a split in its manifest. The two audits and splits should not be treated as identical. Neither can rule out all undetected duplicates or plant-level leakage because plant and farm identifiers are unavailable.

[Dataset source](https://www.tensorflow.org/datasets/catalog/cassava) · [Sample images](phase3_results/figures/samples.png) · [Phase 3 split manifest](phase3_results/split.csv) · [Phase 3 duplicate audit](phase3_results/duplicates.csv)

## Project development across phases

| Feature | Phase 1 — Proposal | Phase 2 — Implementation | Phase 3 — Optimization |
|---|---|---|---|
| Research | Literature review and research gaps | Experimental research questions | Expanded experiments based on feedback |
| Data | Planned 70/15/15 stratified split | Duplicate-aware grouped split and audit | Updated grouped split; explicit resampling records |
| Models | Proposed EfficientNetB0 and MobileNetV3 | CNN baseline, EfficientNetB0, MobileNetV3-Large | Tuned MobileNetV3-Large with a deeper classification head |
| Imbalance handling | Proposed class weighting | Weighted vs. unweighted training | Oversampling, undersampling and combined balancing |
| Hyperparameters | Planned training strategy | Fixed hyperparameters | Optuna optimization |
| Explainability | Proposed Grad-CAM | Grad-CAM sanity checks; exploratory LIME | Expanded LIME evaluation and Grad-CAM comparison |
| Efficiency | Planned size and latency comparison | TensorFlow Lite CPU benchmark, quantization | Lightweight backbone retained; updated benchmark still needed |
| Evaluation | Proposed macro F1 and per-class metrics | 15 tracked runs, three seeds per configuration | 15 final runs plus 20 Optuna trials; loss tables and curves |

## Phase 1 — Research proposal

Phase 1 established the research problem and experimental methodology. Twelve studies were reviewed to identify shortcomings in class-imbalance evaluation, efficiency reporting and model explainability.

The proposed solution was to use ImageNet-pretrained lightweight models, compare weighted and unweighted training, evaluate with macro F1 and per-class metrics, measure CPU inference latency and model size, and investigate correct and incorrect predictions using Grad-CAM. The proposal also specified training-only augmentation, a held-out test set and repeated experiments with different seeds.

Following the Phase 1 feedback, the Phase 2 report added citations, reorganized related work into common themes, documented the dataset and duplicate-aware leakage controls, specified MobileNetV3-Large, clarified the CPU-based evaluation procedure, discussed the limitations of Grad-CAM and organized references according to IEEE numbering.

## Phase 2 — Implementation and comparative experiments

Three architectures were evaluated: a small CNN trained from scratch, ImageNet-pretrained EfficientNetB0, and ImageNet-pretrained MobileNetV3-Large. The pretrained models were tested with and without class weights, giving five configurations. Each was trained with three random seeds (0, 1 and 2), for a total of 15 runs on the same fixed split.

Transfer learning used a global average pooling layer, dropout of 0.30 and five-class softmax output. The pretrained backbone was initially frozen while the new head was trained, then its last 30% was unfrozen for fine-tuning (excluding batch normalization layers). The reference learning rates were 0.001 for head training and 0.00001 for fine-tuning. Early stopping and the best checkpoint were based on validation macro F1.

Class weights were computed from training samples only using w_c = N / (K × n_c). This gives larger weights to rare classes without resampling them.

### Phase 2 results

All results are mean ± standard deviation over three seeds.

| Configuration | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| CNN baseline | 29.8 ± 2.6% | 61.2 ± 2.4% | 30.0 ± 2.7% |
| EfficientNetB0 | 74.1 ± 0.4% | 82.8 ± 0.2% | 75.6 ± 0.8% |
| EfficientNetB0 + weights | 68.2 ± 1.1% | 76.0 ± 1.3% | 69.0 ± 1.7% |
| **MobileNetV3-Large** | **77.1 ± 0.7%** | **84.9 ± 0.2%** | **77.9 ± 0.5%** |
| MobileNetV3-Large + weights | 71.7 ± 1.2% | 77.7 ± 1.0% | 71.7 ± 0.8% |

MobileNetV3-Large without class weights was the strongest configuration. Seed 0 was selected as the Phase 2 champion based on validation macro F1 (77.53%). Its individual test accuracy was 84.72%, macro F1 was 77.80%, and macro ROC-AUC was 95.82%.

Class weighting increased recall for CBB and Healthy in the paired experiments but reduced precision and macro F1 for both pretrained architectures. This motivated the investigation of resampling strategies in Phase 3.

### Phase 2 efficiency and model tracking

| Selected Phase 2 model | Parameters | Float32 TFLite size | CPU latency | Dynamic-range size | Dynamic-range latency |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Large champion | 3,001,157 | 11.36 MB | 6.7 ms | 3.13 MB | 14.1 ms |
| EfficientNetB0 challenger | 4,055,976 | 15.31 MB | 19.5 ms | 4.34 MB | 32.1 ms |

Measurements used one server CPU thread, batch size 1 and 200 timed images, excluding image loading and resizing. MobileNetV3-Large was the smaller and faster of the pretrained candidates. Dynamic-range quantization reduced file size but did not improve latency on the measured CPU. These are not actual smartphone measurements.

Phase 2 logged the 15 experiments using MLflow, including hyperparameters, metrics and artifacts. The selected models were registered as `CassavaLeafDiseaseClassifier`, with the unweighted MobileNetV3-Large assigned the champion alias and unweighted EfficientNetB0 assigned the challenger alias. Reloaded champion predictions matched the saved model on the verification probe.

Phase 2 Grad-CAM analysis included 20 manually reviewed examples and quantitative checks across 1,414 test images. The mean predicted-class confidence drop was 0.358 after blurring the top 20% highlighted region, versus 0.210 for a random region of equal size. The green-leaf mask captured 53.6% of the heat on average, and LIME–Grad-CAM mean IoU was 0.188 over eight examples. Results suggested possible reliance on backgrounds and other shortcuts, not conclusive proof of symptom-based reasoning.

## Phase 3 — Optimization and feedback-driven improvements

Phase 3 extends the selected MobileNetV3-Large backbone. The project investigates whether additional hidden layers, Optuna-selected hyperparameters and alternative class-balancing methods improve predictive performance. It also adds explicit train/validation/test loss comparisons, augmentation figures, and a larger LIME evaluation.

![Phase 3 methodology](phase3_results/figures/methodology.png)

The workflow is dataset audit → grouped split → training-only balancing and augmentation → model and Optuna search → repeated training → validation-based selection → final test evaluation → Grad-CAM and LIME. The methodology figure's “Test once” label denotes the final evaluation stage; the saved results contain test metrics for all 15 final runs.

### Class balancing and augmentation

| Class | Original train | Oversampling | Undersampling | Combined |
|---|---:|---:|---:|---:|
| CBB | 543 | 1,500 | 543 | 1,500 |
| CBSD | 1,683 | 1,683 | 1,500 | 1,500 |
| CGM | 902 | 1,500 | 902 | 1,500 |
| CMD | 3,101 | 3,101 | 1,500 | 1,500 |
| Healthy | 369 | 1,500 | 369 | 1,500 |
| **Total** | **6,598** | **9,284** | **4,814** | **7,500** |

Oversampling adds 2,686 rotated copies: 957 CBB, 598 CGM and 1,131 Healthy. The saved oversampling manifest records actual rotations of 45°, 90°, 180° and 270°. The illustration additionally shows −45° and 135° as examples, not recorded training copies. Undersampling reduces the two majority classes (CBSD and CMD) to 1,500 examples each; combined balancing gives 1,500 examples per class. All resampling is confined to the training set according to the documented workflow.

![Class balancing comparison](phase3_results/figures/balancing_counts.png)

![Examples of rotated minority-class images](phase3_results/figures/oversampling_examples.png)

Ordinary augmentation is separate from oversampling: random transformations on training images produce variation across epochs. Examples illustrate horizontal flipping, +18° rotation, 10% zoom in, +15% brightness, +15% contrast and random combinations. The exact full augmentation ranges and implementation require the Phase 3 source notebook. Validation and test images retain their original class distributions and are not augmented according to the documented workflow.

![Training augmentation examples](phase3_results/figures/augmentation_examples.png)

[Augmentation across epochs](phase3_results/figures/augmentation_epochs.png) · [Balancing counts](phase3_results/balanced_counts.csv) · [Oversampling records](phase3_results/oversampled_copies.csv)

### Deeper model head and Optuna

Optuna investigates learning rates, dropout, the backbone unfreeze fraction, the number of additional dense layers and their width. Of 20 trials, 10 completed and 10 were pruned. Trial 16 achieved the highest validation macro F1 (0.79217).

| Hyperparameter | Phase 2 reference | Phase 3 selected |
|---|---:|---:|
| Head learning rate | 0.001 | 0.00032555 |
| Fine-tuning learning rate | 0.00001 | 0.00008959 |
| Backbone fraction selected for unfreezing | 30% | 51.96% |
| Dropout | 0.30 | 0.48961 |
| Additional hidden dense layers | 0 | 2 |
| Hidden-layer width parameter | — | 256 |

![Optuna optimization history](phase3_results/figures/optuna_history.png)

[Parameter importance](phase3_results/figures/optuna_importance.png) · [All trials](phase3_results/optuna_trials.csv) · [Best parameters](phase3_results/optuna_best.json)

### Phase 3 experiments and results

Five configurations were each trained with seeds 0, 1 and 2, producing 15 final runs in addition to the 20 Optuna trials. All configurations share the Phase 3 split. The best configuration is selected by mean validation macro F1, and its best validation seed becomes the champion.

| Configuration | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Phase 2 reference, retrained | 75.97 ± 0.18% | 85.8 ± 0.6% | 80.2 ± 0.6% |
| Tuned | 79.98 ± 0.22% | 87.8 ± 0.7% | 82.7 ± 1.0% |
| **Tuned + oversampling** | **81.26 ± 0.61%** | **88.1 ± 0.4%** | **83.4 ± 0.7%** |
| Tuned + undersampling | 78.89 ± 1.35% | 86.4 ± 1.5% | 81.6 ± 1.0% |
| Tuned + combined balancing | 80.18 ± 0.54% | 86.9 ± 0.8% | 82.5 ± 0.9% |

### Train, validation and test loss

| Configuration | Train loss | Validation loss | Test loss |
|---|---:|---:|---:|
| Phase 2 reference, retrained | 0.339 ± 0.039 | 0.495 ± 0.002 | 0.428 ± 0.014 |
| Tuned | 0.186 ± 0.053 | 0.441 ± 0.008 | 0.370 ± 0.020 |
| Tuned + oversampling | 0.088 ± 0.006 | 0.483 ± 0.012 | 0.386 ± 0.024 |
| Tuned + undersampling | 0.262 ± 0.121 | 0.484 ± 0.023 | 0.415 ± 0.032 |
| Tuned + combined balancing | 0.202 ± 0.008 | 0.502 ± 0.016 | 0.418 ± 0.007 |

![Loss scores per split](phase3_results/figures/loss_per_split.png)

![Champion training and validation curves](phase3_results/figures/curves_champion.png)

The tuned configuration without resampling has the lowest mean validation and test loss, while tuned oversampling has the highest macro F1. The champion's learning curves indicate a substantial training–validation gap, suggesting overfitting. Training loss comparisons also require caution because the balancing strategies change the training distribution.

[All individual runs](phase3_results/all_runs.csv) · [All learning curves](phase3_results/figures/curves_all_configs.png) · [Loss table](phase3_results/loss_table.csv) · [Selection record](phase3_results/selection.json)

## Final champion

The Phase 3 champion is **`tuned_oversample_seed2`**, selected by validation performance rather than test results.

| Split | Loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Training | 0.0816 | 97.26% | 96.33% |
| Validation | 0.4962 | 87.15% | 81.91% |
| Test | 0.4130 | 87.64% | 82.59% |

The individual champion correctly classified 1,241 of 1,416 test images. The higher 88.1% test accuracy and 83.4% test macro F1 stated earlier are the means across all three seeds of the winning configuration, not metrics of this single model.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| CBB | 70.97% | 75.21% | 73.03% | 117 |
| CBSD | 90.36% | 83.10% | 86.58% | 361 |
| CGM | 84.62% | 85.05% | 84.83% | 194 |
| CMD | 93.51% | 93.23% | 93.37% | 665 |
| Healthy | 66.67% | 86.08% | 75.14% | 79 |

![Final champion confusion matrix](phase3_results/figures/confusion_champion.png)

[Per-class F1 comparison](phase3_results/figures/per_class_f1.png) · [Champion classification report](phase3_results/champion_test.json)

## Progress and improvement from Phase 2 to Phase 3

The original Phase 2 champion configuration achieved 84.9% mean test accuracy and 77.9% mean test macro F1 on its original split. However, Phase 3 uses a slightly different split. To obtain a fair comparison, the Phase 2 reference configuration was retrained on the Phase 3 split.

| Metric (three-seed mean) | Retrained reference | Phase 3 tuned oversampling | Improvement |
|---|---:|---:|---:|
| Test accuracy | 85.8% | 88.1% | +2.3 percentage points |
| Test macro F1 | 80.2% | 83.4% | +3.2 percentage points |
| CBB recall | 73.8% | 77.5% | +3.7 percentage points |
| Healthy recall | 72.2% | 87.8% | +15.6 percentage points |

These results indicate that oversampling, together with the selected architecture and hyperparameters, improves classification performance on the Phase 3 split. The experiments do not isolate the contribution of the added dense layers from the other tuned parameters.

## Explainable AI — Grad-CAM and LIME

Phase 1 proposed Grad-CAM to investigate whether the model focuses on meaningful leaf regions. Phase 2 implemented Grad-CAM, manual reviews, a deletion test, brightness and weight-randomization checks, and an exploratory LIME comparison. Phase 3 expanded LIME analysis to 25 images: 20 correctly classified (four per class) and five incorrectly classified. No incorrectly classified CGM example appears in the saved LIME sample.

LIME uses local image segments (superpixels) to estimate which regions support or oppose a prediction. Grad-CAM uses convolutional gradients to identify influential regions. The Phase 3 figures compare original images, LIME-selected superpixels, signed weights and Grad-CAM overlays.

| Phase 3 LIME metric | Mean |
|---|---:|
| Local surrogate R² | 0.5543 |
| LIME–Grad-CAM intersection over union | 0.1244 |
| Confidence decrease after graying LIME regions | 0.1600 (16 percentage points) |

![LIME and Grad-CAM on correct predictions](phase3_results/figures/lime_correct.png)

![LIME and Grad-CAM on incorrect predictions](phase3_results/figures/lime_wrong.png)

The results indicate limited spatial agreement between the two explanation methods. The reduction in confidence suggests that the highlighted regions matter to predictions, but this is not proof of causality or correct identification of disease symptoms. Phase 2 and Phase 3 LIME statistics are based on different models and samples and should not be directly ranked.

[LIME per-image results](phase3_results/lime_results.csv) · [LIME summary](phase3_results/lime_summary.json)

## Technologies

- Python
- TensorFlow / Keras, TensorFlow Datasets
- CNN, EfficientNetB0, MobileNetV3-Large and ImageNet transfer learning
- NumPy, pandas, scikit-learn and Matplotlib
- MLflow experiment tracking and Model Registry (Phase 2)
- TensorFlow Lite and dynamic-range quantization (Phase 2)
- Optuna hyperparameter optimization (Phase 3)
- Grad-CAM and LIME
- Git and GitHub for source control

## Repository and reproducibility

The project repository is [cassava-xai](https://github.com/mariamfarrag57-jpg/cassava-xai). This README is intended for its root. Place the extracted `phase3_results/` directory alongside it so that all figures and data links work. Retain the Phase 1 proposal, executed Phase 2 notebook, Phase 2 source code and MLflow evidence, and the final Phase 3 notebook or code as separate project artifacts where applicable.

The inspected Phase 3 results package contains:

```text
README.md
phase3_results/
├── split.csv
├── duplicates.csv
├── balanced_counts.csv
├── oversampled_copies.csv
├── optuna_trials.csv
├── optuna_best.json
├── all_runs.csv
├── selection.json
├── test_table.csv
├── loss_table.csv
├── champion_test.json
├── lime_results.csv
├── lime_summary.json
├── runs/                  # 15 run settings and 15 training histories
└── figures/               # 16 generated figures
```

To review the experiments, start with the executed notebooks, then inspect the split and audit manifests, run tables, loss histories and explanation figures. To reproduce training, use the exact phase-specific source code, environment and dependency versions, dataset preparation, split, seeds and saved hyperparameters. The Phase 3 results package does not contain its executable code, saved model weights, dependency specification or updated MLflow artifacts, so exact execution commands and checkpoint reproduction cannot be established from these results alone.

## Limitations and future work

- Phase 3 uses a different grouped split from Phase 2; comparisons against the retrained reference are more appropriate.
- Possible label noise and undetected plant-level overlap remain.
- Only one dataset and one fixed split per phase were evaluated. Multiple seeds measure training variability, not generalization across farms or regions.
- The Phase 3 champion exhibits a training–validation gap, and minority-class recall gains involve precision trade-offs.
- The original Phase 2 CPU benchmark does not establish actual mobile-device performance. The deeper Phase 3 head requires a new model-size and latency benchmark before making updated efficiency claims.
- Grad-CAM and LIME provide interpretability evidence, not definitive proof of disease-specific reasoning; expert review and external testing are needed.
- The available Phase 3 archive is a results package, not a complete reproduction package.

## Conclusion

Phase 1 defined the research gaps and proposed a lightweight, imbalance-aware and explainable classifier. Phase 2 implemented and compared CNN and pretrained architectures, identifying unweighted MobileNetV3-Large as the strongest lightweight candidate while demonstrating that class weighting could reduce macro F1. Phase 3 investigated new solutions to that limitation, using Optuna, a deeper model head and training-only resampling. The tuned oversampling configuration achieved the best mean validation and test macro F1 on the Phase 3 split, with particularly improved Healthy recall.

The project demonstrates the importance of evaluating both overall and minority-class performance, validating model choices without using the test set for selection, measuring efficiency under defined conditions, and critically interpreting model explanations.

## References

- [iCassava 2019 fine-grained visual categorization challenge](https://arxiv.org/abs/1908.02900)
- [TensorFlow Datasets — Cassava](https://www.tensorflow.org/datasets/catalog/cassava)
- [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
- [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)
- [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391)
- [LIME: Why Should I Trust You?](https://arxiv.org/abs/1602.04938)
- [Optuna](https://optuna.org/)
- [MLflow](https://mlflow.org/)
