# Local CPU verification only

This development study uses 200 training-pool images. Training has 12 CBB, 35 CBSD, 19 CGM, 66 CMD and 8 healthy images. The resulting weights are 2.333, 0.800, 1.474, 0.424 and 3.500. Each configuration uses one seed at 64 pixels. Seed variability and a reliable weighting effect cannot be estimated here.

## What the 30-image smoke holdout shows

Weighted MobileNetV3-Large won validation with macro-F1 0.3091. Its unweighted counterpart scored 0.2811. Their holdout order reversed (0.2021 versus 0.2362). The registry keeps the validation winner. The scratch CNN scored 0.1273. Weighted EfficientNetB0 scored 0.1114, so the claim that every transfer configuration beats the baseline is unsupported.

The selected network got 7 of 30 right. It called 9 of 14 CMD examples CBB, and neither healthy example was classified correctly. The grid therefore has no correct healthy example.

## Reviewing the seeded Grad-CAM grid

- CBB #4 has upper-left activation covering yellow leaf tissue and surrounding plants. The small dark spots lower down are less emphasized. In #5 the peak lies on the lower-right edge. Blight localization is unclear.
- CBSD #7 has a broad upper band across several leaves. The incorrect #10 emphasizes the bottom-left vegetation below the yellow blade. Neither demonstrates vein-specific attribution.
- CGM #14 highlights the entire right edge over several leaves. Incorrect #28 emphasizes a lower corner including visible ground and a gap in the leaf. Fine mite damage is unresolved.
- CMD #25 is correct despite a peak near soil at lower left. In #17 the upper-left corner contains overlapping tissue. The heatmaps cannot distinguish a mosaic pattern from neighboring plants.
- Healthy #27 is classified as CBSD. Heat crosses a leaf boundary near the lower left. No clear hand or text marker is visible in these nine examples. Shadows, pale soil and lighting differences could still matter.

On average 57.8% of energy was outside the estimated vegetation mask. Yellow tissue can be counted as background. Targeted blur reduced predicted probability by 0.132 versus 0.054 for the matched random mask. Brightness cosine was 0.996 over 30 examples. Randomization cosine was 0.772 over only 17 valid pairs. The other 13 randomized maps had no usable energy. High residual similarity and a 2 by 2 spatial grid weaken any claim of symptom localization. The symmetric border statistic is uninformative at this resolution. Repeat the review on the full 224-pixel champion.

The portable MLflow CSV preserves the original IDs, timestamps, metrics and parameters. Machine paths and user tags are excluded. The raw export and registered artifacts remain in outputs/smoke. None of these scores are full-study evidence.
