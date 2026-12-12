"""Render Word and PDF from one manuscript and, optionally, verified full outputs."""

import argparse, csv, json
from pathlib import Path
from html import escape
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

ap = argparse.ArgumentParser()
ap.add_argument("--results", type=Path)
ap.add_argument("--audit", type=Path)
args = ap.parse_args()
root = args.results
audit = root or args.audit or Path(__file__).resolve().parents[1] / "reports" / "audit"


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


if root and (
    load(root / "COMPLETE.json")["mode"] != "full"
    or len(rows(root / "all_runs.csv")) != 15
    or load(root / "final_metrics.json").get("mode") != "full"
    or len(load(root / "COMPLETE.json")["selection"]["runs"]) != 15
    or load(root / "COMPLETE.json")["selection"] != load(root / "selection.json")
    or set(load(root / "selection.json")["runs"])
    != {r["run"] for r in rows(root / "all_runs.csv")}
):
    raise ValueError("Only a finished full study may supply results")
if audit and load(audit / "audit.json")["total"] != 9430:
    raise ValueError("Expected full audit")
dest = root / "paper" if root else Path(__file__).resolve().parents[1] / "paper"
dest.mkdir(exist_ok=True, parents=True)
base = dest / "Cassava_Phase2_DRAFT"
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.85)
sec.top_margin = sec.bottom_margin = Inches(0.8)
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)
sec.header.paragraphs[0].text = (
    "SELECTED TOPICS     /     PHASE 2                                      RESEARCH DRAFT"
)
sec.footer.paragraphs[0].text = (
    "Noura Tarek   /   Mariam Emad                                              iCassava 2019"
)
styles = getSampleStyleSheet()
styles["BodyText"].leading = 14
styles["BodyText"].spaceAfter = 5
for key in ["Heading1", "Heading2", "Title"]:
    styles[key].textColor = colors.HexColor("#16564D")
story = []


def p(s, kind="BodyText"):
    doc.add_paragraph(
        s,
        style={"Heading1": "Heading 1", "Heading2": "Heading 2", "Title": "Title"}.get(
            kind, "Normal"
        ),
    )
    story.append(Paragraph(escape(s), styles[kind]))


def h(s):
    p(s, "Heading1")


def sub(s):
    p(s, "Heading2")


def page():
    story.append(PageBreak())
    doc.add_page_break()


def table(data):
    t = doc.add_table(rows=0, cols=len(data[0]))
    t.style = "Light Shading Accent 1"
    for row in data:
        for cell, val in zip(t.add_row().cells, row):
            cell.paragraphs[0].add_run(str(val)).font.size = Pt(8)
    t2 = Table(data, repeatRows=1)
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16564D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]
        )
    )
    story.extend([Spacer(1, 8), t2, Spacer(1, 8)])


def fig(name, caption):
    f = root / name
    im = Image(str(f))
    scale = min(450 / im.imageWidth, 375 / im.imageHeight)
    im.drawWidth = im.imageWidth * scale
    im.drawHeight = im.imageHeight * scale
    story.append(im)
    doc.add_picture(str(f), width=Inches(im.drawWidth / 72))
    p(caption)


def fmt(v):
    return "undefined" if v is None or v == "" else f"{float(v):.3f}"


p("Lightweight and Explainable Cassava Leaf Disease Classification", "Title")
p("Noura Tarek and Mariam Emad")
p(
    "DRAFT / "
    + (
        "Full results imported. Interpretation and author review pending."
        if root
        else "Full study pending. No performance claims."
    )
)
h("Abstract")
p(
    "Can weighting the loss improve recognition of less common cassava conditions without making inference more expensive? We compare a small convolutional network with two pretrained networks on a common partition of labeled field photographs. Paired seeds separate the weighting comparison from variation in initialization. We measure CPU inference after conversion and test whether spatial explanations change when the trained weights are removed. These three questions require separate evidence."
)
h("I. Introduction")
p(
    "The iCassava challenge collected field images under variable conditions and highlighted the difficulty of expert annotation [1]. The TensorFlow Datasets (TFDS) release [2] includes cassava mosaic disease (CMD), cassava brown streak disease (CBSD), cassava bacterial blight (CBB), cassava green mite damage (CGM) and healthy leaves. CMD and CBSD account for 72.5% of records. A classifier can therefore score well on common conditions while missing many examples from a small class. Earlier cassava work explicitly investigated this imbalance [3]."
)
p(
    "A photograph can contain several leaves, bare soil or a hand. A model may also exploit acquisition conditions. We ask whether weighting changes minority recall and macro-F1, whether a compact network retains its performance after conversion, and whether attribution maps remain tied to learned features."
)
h("II. Related work")
sub("CNNs and transfer learning")
p(
    "Training a CNN from scratch [3], [4] provides a reference for the benefit of pretraining. Multi-scale features and attention improved recognition over plain EfficientNet in one cassava study [5]. Across four pretrained families, EfficientNet-B3 reached 87.7% accuracy [6]. This aggregate leaves minority recall unresolved. Differences in image sources and splits preclude ranking these systems by their published accuracies."
)
sub("Class imbalance")
p(
    "Rebalancing examples and changing the loss both alter minority influence [3], [4]. They can also trade precision for recall. We vary only the loss within each transfer pair and publish the difference for each seed. This design isolates the effect more directly than comparing independently augmented datasets."
)
page()
sub("Lightweight models and mobile efficiency")
p(
    "EfficientNet jointly scales resolution, depth and width [7]. MobileNetV3 uses hardware-aware architecture search [8]. A small parameter count alone cannot predict runtime because the execution backend and supported operators also matter. We compare EfficientNetB0 with MobileNetV3-Large under one timing protocol."
)
sub("Explainability")
p(
    "The attention mechanisms in [5] change learned features. Grad-CAM [9] instead estimates the spatial contribution to a specified score after training. Parameter randomization tests whether a map depends on learned weights [10]. LIME [11] provides a separate superpixel perturbation view whose resolution differs from the convolutional grid."
)
sub("Research gaps")
p(
    "A weighting gain may disappear across seeds, a compact checkpoint can execute slowly, and a correct label can accompany background attribution. Evaluating all three on one frozen set of models permits these failures to be reported together."
)
h("III. Dataset and audit")
p(
    "The original challenge includes unlabeled photographs [1]. Our population is the labeled TFDS cassava 0.1.0 archive [2], with 5,656 train, 1,889 validation and 1,885 test images (9,430 total). We pool these partitions before constructing a new grouped split. Comparisons with the official split are therefore indirect. No separate unlabeled challenge pool enters training."
)
if audit:
    a = load(audit / "audit.json")
    exact_conflicts = sum(
        r["exact"] == "True" and r["conflict"] == "True"
        for r in rows(audit / "duplicates.csv")
    )
    stat = {list(r.values())[0]: r for r in rows(audit / "resolution.csv")}
    p(
        f"The decoded archive contained {a['labeled']:,} labeled records, {a['missing']} missing labels, {a['invalid']} invalid labels and {a['corrupt']} unreadable images. We found {a['exact_pairs']} exact pairs and {a['near_pairs']} additional candidate pairs. Labels differed in {a['conflicting_pairs']} pairs, including {exact_conflicts} exact matches. We retained the original labels within intact groups."
    )
    p(
        "Brightness and contrast are grayscale thumbnail mean and SD. Ranges and medians follow. "
        + " ".join(
            f"{c.capitalize()} {float(stat['min'][c]):g} to {float(stat['max'][c]):g} (median {float(stat['50%'][c]):g})."
            for c in ["width", "height", "channels", "brightness", "contrast"]
        )
    )
    p("Table I. Class counts by split. Percentages refer to all images.")
    table(
        [["Class", "Train", "Validation", "Test", "Total", "%"]]
        + [
            [
                list(r.values())[0],
                r["train"],
                r["val"],
                r["test"],
                r["total"],
                f"{100*int(r['total'])/9430:.1f}",
            ]
            for r in rows(audit / "class_counts.csv")
        ]
    )
else:
    p(
        "Independent archive checks are pending. The audit records image dimensions and channels, missing or invalid targets, decoding errors and counts by class. Brightness and contrast are the mean and standard deviation of a 32 by 32 grayscale thumbnail."
    )
h("IV. Methodology")
p(
    "We hash decoded RGB pixels and dimensions with SHA-256. A second screen compares 63 low-frequency DCT bits, excluding DC. Distances up to five define candidate links. Connected components remain intact, even with disputed labels. We assign larger groups first, minimizing normalized squared class-count deviations from 70/15/15 targets with seeded ordering (42). Assertions check membership and disjointness. No reliable plant, farm or capture identifiers are provided."
)
page()
sub("Training and model selection")
p(
    "After assignment we resize RGB images bilinearly to 224 by 224. Training alone uses flips, rotation, zoom, brightness and contrast jitter. The scratch CNN rescales by 1/255 and applies three convolution and pooling blocks with 16, 32 and 64 filters. The ImageNet networks accept 0 to 255 inputs through built-in preprocessing. All heads use global average pooling, dropout 0.3 and five softmax outputs."
)
p(
    "Adam minimizes sparse cross-entropy with batches of 32. Each transfer network uses unit weights or N/(5 n_c), where N and n_c count only training images. We train the head for up to ten epochs at 0.001 and the upper 30% of backbone layers for up to thirty at 0.00001, freezing batch normalization. The unweighted scratch model trains for up to forty epochs at 0.001. Validation loss plateaus halve the learning rate after two epochs. Five epochs without improved validation macro-F1 stop a stage."
)
p(
    "We retain the highest validation macro-F1 across stages and rank configurations by their mean over seeds 0, 1 and 2. Ties use alphabetical architecture, unweighted first and then lowest seed for equal checkpoints. The best seed of each of the top two configurations becomes champion or challenger. We freeze the ranking and checkpoint hashes before evaluating all fifteen checkpoints."
)
sub("Evaluation and deployment proxy")
p(
    "We report accuracy, macro precision and recall, macro and support-weighted F1, one-vs-rest macro ROC-AUC, class reports and confusion matrices. Sample standard deviations quantify seed variation conditional on this split. For each configuration's validation winner, a CPU process compares Keras, float32 Lite and dynamic-range Lite at batch one and one thread. We warm up ten times and time the same 200 prepared inputs sampled without replacement (seed 42). Mean, median, standard deviation, P95 and throughput exclude image decoding and capture. Dynamic weight quantization requires no calibration. Each conversion is evaluated on the same final holdout."
)
h("V. MLOps")
p(
    "MLflow stores the configuration, split digest, learning curves, validation reports and loadable models. The final evaluation attaches test artifacts to the originating runs. The registry records champion and challenger under CassavaLeafDiseaseClassifier. A validation probe checks alias reloads against the original checkpoint before explanation and deployment."
)
h("VI. Results")
if not root:
    p(
        "The audit identified 60 images in groups with conflicting labels. This constrains interpretation of errors. Model comparisons require all 15 runs. We exclude the reduced development run from all estimates of predictive performance."
    )
else:

    def short(r):
        return r["backbone"] + (" W" if r["weighted"] == "True" else " U")

    summary = rows(root / "summary_mean_std.csv")
    p(
        "Table II. Held-out mean ± sample SD over three seeds. W denotes weighted loss and U denotes unit weights."
    )
    table(
        [["Network", "Accuracy", "Macro F1", "Weighted F1", "Macro AUC"]]
        + [
            [
                short(r),
                r["accuracy"],
                r["macro_f1"],
                r["weighted_f1"],
                r["macro_auc_ovr"],
            ]
            for r in summary
        ]
    )
    final = load(root / "final_metrics.json")
    p(
        f"The validation-selected champion was {final['model']} with validation macro-F1 {fmt(final['val_macro_f1'])}. Table III gives its held-out results."
    )
    table(
        [["Class", "Precision", "Recall", "F1", "Support"]]
        + [
            [k, fmt(v["precision"]), fmt(v["recall"]), fmt(v["f1"]), v["support"]]
            for k, v in final["test"]["per_class"].items()
        ]
    )
    page()
    fig("per_class.png", "Fig. 1. Per-class test F1 and variation over seeds.")
    page()
    fig(
        "runs/" + final["model"] + "/confusion.png",
        "Fig. 2. Row-normalized confusion and image counts.",
    )
    p(
        "Table IV. CPU proxy for the selected seed of each configuration. Lite measurements use float32."
    )
    table(
        [
            [
                "Model",
                "Parameters",
                "Keras MiB",
                "Lite MiB",
                "Mean ms",
                "P95 ms",
                "Lite F1",
            ]
        ]
        + [
            [r["model"], r["params"]]
            + [
                fmt(r[k])
                for k in [
                    "keras_mb",
                    "tflite_fp32_mb",
                    "tflite_fp32_mean_ms",
                    "tflite_fp32_p95_ms",
                    "tflite_fp32_macro_f1",
                ]
            ]
            for r in rows(root / "efficiency_all.csv")
        ]
    )
page()
h("VII. Explainability")
p(
    "For the predicted class, we average logit gradients over the last spatial tensor and rectify the weighted activation sum. The same class is held fixed under a brightness increase of eight intensity units and after kernel randomization. We compare maps by cosine similarity and count blank maps separately. We blur the highest-ranked fifth of pixels and compare the change in predicted-class probability with equally sized random regions."
)
p(
    "An Excess Green mask with Otsu thresholding estimates vegetation. The focus ratio divides the heatmap mass inside that mask by its area fraction. A ratio above one indicates concentration relative to uniform mass. Yellow lesions may fall outside the mask and other plants can fall inside. We separately audit the outer tenth of each edge. LIME agreement uses intersection over union with an equal-area Grad-CAM region."
)
p(
    "Using seed 42, we sample up to two correct and two incorrect examples per true class. Reviewers look for mosaic discoloration in CMD and fine pale spotting in green mite damage [12], angular blight spots in CBB [13], and vein-associated chlorosis in CBSD [14]. For healthy predictions they check whether apparently intact tissue is visible. They record soil, hands, surrounding vegetation, borders, glare and other distracting features. These cues guide review and cannot establish a diagnosis."
)
if root:
    x = final["xai"]
    p(
        f"Of {x['n_test_images']} maps, {x['blank_maps']} were blank. Mean cosine was {fmt(x['brightness_cosine'])} under brightness change and {fmt(x['randomized_cosine'])} after randomization. Mean confidence drops were {fmt(x['deletion_mean_drop_gradcam'])} for targeted blur and {fmt(x['deletion_mean_drop_random'])} for random blur. Mean vegetation focus was {fmt(x['mean_leaf_focus_ratio'])}."
    )
    fig(
        "xai/gradcam_examples.png",
        "Fig. 3. Seeded examples with true label, map and predicted probability. Human review pending.",
    )
else:
    p(
        "The full-study champion is pending. The reduced development run tests the explanation code only. Its low-resolution maps cannot establish symptom recognition."
    )
h("VIII. Discussion")
if root:
    pairs = rows(root / "weighted_minus_unweighted.csv")
    for b in sorted(set(r["backbone"] for r in pairs)):
        subset = [r for r in pairs if r["backbone"] == b]
        c = subset[0]["minority_class"]
        p(
            f"For {b}, weighted minus unweighted macro-F1 by seed was "
            + ", ".join(fmt(r["macro_f1"]) for r in subset)
            + f". Corresponding changes in {c} recall were "
            + ", ".join(fmt(r["recall_" + c]) for r in subset)
            + "."
        )
p(
    "The scratch and transfer models differ in architecture, pretraining and schedule. Their contrast cannot isolate the effect of pretraining. A change in minority recall should be interpreted alongside precision and the paired baseline comparison. An increase in recall can coincide with more false alarms. High randomized-map similarity or small deletion differences would weaken a symptom-based interpretation, even for a correct prediction."
)
h("IX. Limitations")
p(
    "Identical photographs with conflicting targets make some errors unavoidable. Repeated photographs give some groups more influence on image-level scores. The perceptual threshold can miss crops and link unrelated photographs. A single split cannot measure generalization to new farms. Coarse maps, correlated pixels and artificial blur limit causal interpretation. Seed variability excludes population uncertainty. No smartphone measurements or field validation are implied."
)
h("X. Conclusion")
p(
    "The protocol links a controlled weighting comparison with measured conversion cost and an audit of learned spatial evidence. Deployment recommendations require review of class-level errors, attribution failures and measurements on the intended device."
)
page()
h("References")
refs = [
    'E. Mwebaze, T. Gebru, A. Frome, S. Nsumba, and J. Tusubira, "iCassava 2019 fine-grained visual categorization challenge," arXiv:1908.02900, 2019.',
    'TensorFlow Datasets, "Cassava," ver. 0.1.0. [Online]. Available: https://www.tensorflow.org/datasets/catalog/cassava',
    'G. Sambasivam and G. D. Opiyo, "A predictive machine learning application in agriculture: Cassava disease detection and classification with imbalanced dataset using convolutional neural networks," Egyptian Informatics Journal, vol. 22, no. 1, pp. 27-34, 2021, doi: 10.1016/j.eij.2020.02.007.',
    'U. K. Lilhore et al., "Enhanced convolutional neural network model for cassava leaf disease identification and classification," Mathematics, vol. 10, no. 4, Art. no. 580, 2022, doi: 10.3390/math10040580.',
    'M. Liu, H. Liang, and M. Hou, "Research on cassava disease classification using the multi-scale fusion model based on EfficientNet and attention mechanism," Frontiers in Plant Science, vol. 13, Art. no. 1088531, 2022, doi: 10.3389/fpls.2022.1088531.',
    'A. G. Costa Junior, F. S. da Silva, and R. Rios, "Deep learning-based transfer learning for classification of cassava disease," arXiv:2502.19351, 2025.',
    'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. ICML, 2019, pp. 6105-6114.',
    'A. Howard et al., "Searching for MobileNetV3," arXiv:1905.02244, 2019.',
    'R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," arXiv:1610.02391, 2016.',
    'J. Adebayo et al., "Sanity checks for saliency maps," arXiv:1810.03292, 2018.',
    'M. T. Ribeiro, S. Singh, and C. Guestrin, "Why should I trust you? Explaining the predictions of any classifier," arXiv:1602.04938, 2016.',
    "IITA, Pest Control in Cassava Farms. [Online]. Available: https://www.iita.org/wp-content/uploads/2016/06/Pest_control_in_cassava_farms.pdf",
    "IITA, Growing Cassava in Nigeria. [Online]. Available: https://www.iita.org/wp-content/uploads/2016/06/Growing_cassava_in_Nigeria.pdf",
    "KEPHIS, National Performance Trials Manual, Jan. 2025, p. 106. [Online]. Available: https://www.kephis.go.ke/sites/default/files/2025-05/NPT%20MANUAL%20-%20ALL%20CROPS%20with%20photos-January%202025%20Edition.pdf",
]
for i, ref in enumerate(refs, 1):
    p(f"[{i}] {ref}" + (" (accessed Dec. 12, 2026)." if "[Online]" in ref else ""))
doc.save(str(base) + ".docx")


def footer(canvas, document):
    canvas.setFont("Helvetica", 9)
    canvas.drawString(55, 34, "RESEARCH DRAFT     /     Noura Tarek and Mariam Emad")
    canvas.drawRightString(535, 34, str(document.page))


SimpleDocTemplate(
    str(base) + ".pdf",
    pagesize=A4,
    leftMargin=55,
    rightMargin=55,
    topMargin=40,
    bottomMargin=55,
    title="Lightweight and Explainable Cassava Leaf Disease Classification",
    author="Noura Tarek and Mariam Emad",
).build(story, onFirstPage=footer, onLaterPages=footer)
