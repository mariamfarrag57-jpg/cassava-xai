# Running the study and preparing the submission

## 1. How the full study was run

We ran the full study (`MODE="full"`, 15 runs) on **Kaggle** with 2 × T4 GPUs, because a free Colab session was too short.

1. Upload `cassava-xai-final.zip` as a private Kaggle dataset.
2. Import `notebooks/Cassava_Phase2_Kaggle_Runner.ipynb`, add the dataset as input, and set *Accelerator = GPU T4 x2* and *Internet = On*.
3. *Save Version → Save & Run All (Commit)*. The runner creates a Python 3.12 environment (the Kaggle image uses 3.13), executes `notebooks/Cassava_Phase2_Noura_Mariam_Final.ipynb` and saves it with all outputs. It took about 11 hours.
4. From the *Output* tab download the executed notebook and `cassava_phase2_evidence.zip` (all results without model weights).

**Colab alternative:** put `cassava-xai-final.zip` in My Drive, open the final notebook with a GPU runtime, run Section 1, restart the session, then run Sections 2–12. Outputs go to `MyDrive/cassava_phase2_reviewed/full`.

**Resuming:** finished runs are reused. On Kaggle, add the output of an unfinished version as an input and commit again. Never change settings or choices after seeing test results.

## 2. MLflow screenshots

`mlflow.db` is inside `cassava_phase2_evidence.zip` (it is not stored in Git). On a laptop:

```bash
pip install mlflow==2.22.2
mlflow ui --backend-store-uri sqlite:///full/mlflow.db --port 5000
```

Open http://127.0.0.1:5000 and take screenshots of:
- **Experiments → cassava-xai-full:** the runs table with run name, backbone, weighting, seed, validation and test macro F1 (all 15 runs).
- **One run:** its metric curves.
- **Models → CassavaLeafDiseaseClassifier:** version 2 with alias `champion` and version 1 with alias `challenger`.

The artifact paths point to the Kaggle machine, so the *Artifacts* tab may be empty locally; runs, metrics and the registry still show. Save the screenshots in `reports/full/screenshots/`.

## 3. Paper

The draft with imported results is in `paper/` of the evidence zip. Before submitting:
- Write the abstract, discussion and conclusion from the actual results (`reports/full`).
- Compare every configuration with the CNN baseline, report the paired weighting differences, minority-class recall and precision, seed variability and the largest confusions.
- Fill in `reports/full/xai/review_template.csv` after looking at the Grad-CAM examples, and report the sanity-check results and their limits.
- Report CPU latency as a proxy only; no phone measurement was made.
- Check the references and figures, remove "DRAFT", and export to PDF.

## 4. GitHub and Moodle

- Each author commits her own work from her own GitHub account.
- The repository must contain the code, the executed notebook, `reports/full` (results, MLflow run table, screenshots) and `reports/final_metrics.json`. Check that GitHub Actions passes.
- Submit once on Moodle: repository link, final paper PDF and MLflow screenshots.
- Both authors should be ready to explain the split and leakage checks, model selection, results, errors and the Grad-CAM limitations.
