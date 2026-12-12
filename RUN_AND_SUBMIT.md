# Run and submit

## 1. Prepare Colab

1. Place cassava-xai-final.zip in My Drive at the top level. Upload notebooks/Cassava_Phase2_Noura_Mariam_Final.ipynb to Colab. Choose a Python 3.11 or 3.12 runtime with a GPU. Check Drive capacity for the archive, resized arrays, model versions, optimizer checkpoints and MLflow artifacts. Keep at least 10 GiB free.
2. Run section 1 and authorize Drive. It unpacks /content/cassava-xai and installs pinned TensorFlow and Keras plus TFDS, importlib-resources and MLflow. Restart the Python session after installation. Continue at section 2. If the VM was replaced, start from section 1. If Drive has detached, mount it again.
3. Keep MODE="smoke" in section 2. Inspect versions and GPU enumeration. Run sections 3–10. Any exception or missing COMPLETE.json means the run requires attention. The first run verifies and audits the full archive, then samples 200 photos from the full training fold in approximately the original proportions. Smoke trains five configurations at 64 pixels and one seed. Do not use its scores in the paper.
4. Use an unchanged copy of the project, restart the session to release memory, set MODE="full" and run sections 2–10 in order. Section 2 stops full training without a GPU. Inspect the audit and conflicts before training. Use the same data, code and settings for all 15 runs. No test-feedback tuning. Run an additional Colab cell containing `!python scripts/verify_study.py /content/drive/MyDrive/cassava_phase2_reviewed/full` after section 10. Confirm it prints both alias errors and the 15-run result. Check full/COMPLETE.json for mode full, 15 frozen checkpoints and the expected run IDs. Save a copy of the notebook with its full outputs and download the .ipynb. Reopen it to verify plots and tables are embedded.

## 2. Resume safely

Outputs reside at MyDrive/cassava_phase2_reviewed/{smoke,full}. The verified source and split cache are under the sibling data directory. Keep these paths unchanged. Use a single Colab session and close the UI before writing. SQLite on mounted Drive depends on filesystem locking. If locking fails, stop other sessions and use a persistent local POSIX volume with one writer. Preserve the original output path for absolute MLflow artifact URIs.

A partial download uses the .part suffix and requests a range on retry. For a checksum error move only the named corrupt download aside and rerun. Do not edit a manifest or overwrite a frozen experiment. On interruption repeat setup and rerun in order with the same mode. Completed validation reports require checkpoint hash matches. The last fully completed stage is reused. An interrupted stage restarts from its beginning, so the resumed stochastic sequence may differ. Inspect MLflow history for repeated epoch steps from a failed attempt. The stage CSV identifies the retained history. Test reports already committed are reused. If a failure occurs after scoring but before persistence the same frozen evaluation may be recomputed. A changed protocol requires a separate study directory. Never revise the original choices after seeing test metrics.

## 3. Evidence

Run section 11 once after section 10. If the iframe cannot display, run `output.serve_kernel_port_as_window(5000)` in Colab. On a local machine that created the study, run the following command from the repository root.

```bash
mlflow ui --backend-store-uri sqlite:///outputs/full/mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. Preserve the database and artifacts together. Never expose a tracking server publicly.

- Select cassava-xai-full in Experiments. Show run names, backbone, weighting, seed, selected validation macro-F1 and final test macro-F1. Capture all rows across screenshots if necessary. Open a run and capture its epoch curves and artifacts.
- Open Models, then CassavaLeafDiseaseClassifier. Capture both versions with champion and challenger aliases. Open each version to show its originating run. Match those IDs to registry.json and selection.json. Save the genuine screenshots alongside mlflow_runs.csv in reports. Stop the notebook UI with `ui.terminate()`.
- Back up the complete output directory privately. Preserve protocol.json, environment.txt, manifest.csv, duplicate and class tables, validation.csv, selection.json, all_runs.csv, summary_mean_std.csv, weighted_minus_unweighted.csv, all per-run reports and curves, efficiency_all.csv, xai, registry.json and the registered export. Avoid publishing raw data or credentials.

## 4. Finish the paper

Section 10 runs `python scripts/paper.py --results outputs/full` with the Colab path substituted. It writes DOCX and PDF under full/paper. Keep an edited copy separately because regeneration replaces these drafts.

Compare the scratch baseline with each transfer configuration. State if a stronger model fails to beat it. Report paired weighting changes, smallest training class recall and precision, seed variability, largest off-diagonal errors and plausible limitations. Inspect all seeded original/map/overlay triplets. Copy xai/review_template.csv to review.csv. For each image record visible signs, location of strongest heat and present, absent or uncertain evidence for each listed shortcut. Join its zero-based index to test rows of manifest.csv in order. Include contradictory cases. Compare blank maps, valid cosine counts, brightness stability, randomization, background mass, border concentration and targeted versus random deletion. If a stratum is empty, state that. Use the cited field guides and do not infer causal reliance or disease confirmation from an overlay.

Use efficiency_all.csv for latency distributions, throughput, size and post-conversion accuracy. Measurements include model invocation and tensor transfer on prepared inputs. Camera capture, decoding, resize, UI and network are excluded. These CPU results are a proxy. For device evidence, copy the identical .tflite files to one phone and use a Lite interpreter with one CPU thread, no accelerator and batch one. Feed identical float RGB inputs at 0–255. Warm up ten calls and measure 200 calls with a monotonic clock, then time the capture-to-display path separately. Record device, OS, runtime, delegates, power state and temperature. Repeat on the same inputs for each variant and compare predictions. Never attribute host timings to a phone.

Revise the abstract, discussion and conclusion using actual findings. Check references and figure pagination, remove DRAFT only after author review, and export the edited Word file to PDF.

## 5. GitHub and Moodle

Create or use the shared GitHub repository. Each author clones it with her own authenticated account, works on her own branch, reviews her changes and commits her actual contribution. Typical commands follow. Substitute the real URL and branch. Do not paste a token into the repository.

```bash
git clone <repository-url>
cd cassava-xai
git switch -c <your-branch>
python -m pytest -q
git status --short
git add -p
git add <new-files-you-authored>
git diff --cached --stat
git commit -m "<describe your actual contribution>"
git push -u origin HEAD
```

Merge reviewed pull requests before the deadline. Include the executed notebook, final PDF, run export, figures, screenshots and full final_metrics.json under reports. Run python scripts/quality_gate.py after copying that JSON. Inspect Actions and report any release failure honestly. Verify both authors' contribution histories and instructor access. Submit once per group on Moodle with the repository link, updated PDF and genuine MLflow screenshots. The official brief disallows late work. Both authors should rehearse the leakage controls, model choice, errors and explanation limitations for discussion.
