# Phase 1 feedback resolution

The manuscript in paper/ revises Cassava_Stage1_Proposal-6.docx. The original remains unchanged. scripts/paper.py generates both formats from the same text.

| Feedback | Revision and evidence |
|---|---|
| Support introductory claims | Section I cites the iCassava challenge, TFDS release and imbalance research. Unsupported field-deployment claims were removed. |
| Synthesize related work | Section II compares scratch and pretrained CNNs, imbalance strategies, architecture costs and attribution methods, then states three gaps. It retains the directly relevant verified subset from the proposal. Different study splits preclude a leaderboard. |
| Detail dataset and missing values | Section III and Table I use reports/audit. The TFDS release contains 9,430 labeled images across its three partitions. Each image decoded. No missing or invalid labels were observed. Width ranged from 420 to 1,622 pixels and height from 347 to 1,240. All had three channels. |
| Explain leakage controls | Sections III–IV describe exact and perceptual connected components, seed 42 and train-only weighting and augmentation. Of 59 exact pairs, 50 disagree on labels. Four additional near pairs disagree. Retaining original annotations preserves uncertainty and avoids manual relabeling. The lack of plant identifiers precludes a plant-level guarantee. |
| Clarify mobile evaluation and version | Section IV specifies MobileNetV3-Large, single-thread inference and conversion. The guide separates prepared-input timing from end-to-end device testing. |
| Limit Grad-CAM claims | Sections VII–IX distinguish attribution, anatomical plausibility and correctness. Manual shortcut review remains required after the full run. |
| IEEE citations | References are numbered by first appearance. Method papers, the dataset record and domain guides supplement the retained Phase 1 literature. |

Sections V–X add MLOps, Results, Explainability, Discussion, Limitations and Conclusion. The renderer rejects smoke results. The authors must interpret the final comparisons and review the exported PDF before submitting.

## Second review against the TA comments

The introduction now names all five targets, reports the combined CMD and CBSD proportion, and cites [1]?[3]. The comparison in Section II distinguishes a within-study architecture result from cross-study rankings. Section III and Table I report both source partition sizes and the measured split. Section IV specifies seeded CPU sampling, dynamic-range conversion, training-only transformations and checkpoint selection. Sections VII?IX separate observed image regions from diagnosis and identify disagreement between annotations as an evaluation limitation. The 14 references follow first-use order. The abstract and conclusion remain provisional until the full analysis is available.
