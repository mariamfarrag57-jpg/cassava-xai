# Phase 2 revision

The untouched repository backup is in the sibling original directory outside the submission ZIP. The proposal and official brief remain unchanged.

- Replaced the train-only TFDS sample pool with the complete labeled TFDS 0.1.0 archive. Added native image inspection, checksums, conflict reporting and a grouped manifest. The smoke sample is drawn exclusively from the master training partition.
- Added the unweighted scratch CNN and kept paired transfer configurations. Full training uses three seeds. Model inputs remain float RGB in 0–255. Float32 avoids reconstructing a mixed-precision graph with different ImageNet preprocessing.
- Removed test prediction from training. Validation macro-F1 chooses each stage and ranks configurations before the held-out evaluation. Outputs include per-class reports, comparisons, conversion metrics and seed variation.
- Made MLflow mandatory. Added persistent SQLite storage, stage checkpoints, artifact logging, genuine registry versions, alias and prediction checks, model export and real run-table export.
- Added registered-champion Grad-CAM, deterministic stratified examples, blank-map checks, fixed-class brightness and randomization controls, matched-area deletion, LIME and a shortcut review sheet.
- Extended CPU benchmarking to five validation representatives and three runtimes. Model-only measurements exclude input capture and decoding.
- Replaced stale notebook and CLI orchestration with the shared workflow. Updated CI, dependency constraints, test suite, app resizing, execution instructions, paper renderer and evidence map.

## Failures reproduced during validation

1. TFDS needed importlib-resources. TensorFlow Metadata 1.21 generated protobuf 6 code incompatible with the TensorFlow 2.19 runtime. Metadata 1.17.2 and protobuf 5.29.6 load the builder.
2. SQLAlchemy 2.1 removed an MLflow 2.22 import. The tested stack uses SQLAlchemy 2.0.45.
3. The first global pooling operation in the transfer networks was internal. Grad-CAM now uses the input to the final pooling operation. Tests exercise nested and flat graphs.
4. A clone populated by set_weights retained stale normalization statistics in EfficientNet. The pipeline reloads the stage checkpoint through Keras and compares original, exported and logged predictions. A regression test checks the normalization mean.
5. The quality gate previously failed on an empty checkout. CI runs it when a full report exists. A failing release threshold must never be used for test-driven training decisions.

## Instructor review

- Re-audited the source and reproduced the original manifest digest. Checked every cross-partition perceptual distance independently. The smoke subset now inherits full-pool component IDs and samples 200 imbalanced images to exercise real class weights.
- Added checks for corrupt resized caches, changed protocols, repeated MLflow IDs, stale alias exports, altered test reports and mismatched XAI results. The release check and paper refuse smoke evidence.
- Serialized stateful augmentation. Grad-CAM uses the actual classifier input to reconstruct logits, checks the resulting probabilities and fixes the target class. The randomization control preserves non-kernel values. Timing now samples with a fixed permutation.
- Added a 224-pixel ImageNet probe, a post-run verification script and regression tests. Regenerated the notebook from a fresh local smoke study and revised the methods and limitations.
