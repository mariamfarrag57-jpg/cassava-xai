"""Gradio demo: upload a cassava leaf photo -> disease, confidence and Grad-CAM heatmap."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from cassava.explain import GradCAM, overlay  # noqa: E402

CLASSES = {
    "cbb": "Cassava Bacterial Blight (CBB)",
    "cbsd": "Cassava Brown Streak Disease (CBSD)",
    "cgm": "Cassava Green Mite (CGM)",
    "cmd": "Cassava Mosaic Disease (CMD)",
    "healthy": "Healthy",
}
NAMES = list(CLASSES)
MODEL_PATH = os.environ.get("MODEL_PATH", str(ROOT / "models" / "cassava_final.keras"))

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
SIZE = model.input_shape[1]
cam = GradCAM(model)


def predict(image):
    if image is None:
        return {}, None
    x = np.asarray(
        Image.fromarray(image)
        .convert("RGB")
        .resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    )
    heat, probs = cam(x[None].astype(np.float32))
    labels = {CLASSES[n]: float(p) for n, p in zip(NAMES, probs[0])}
    return labels, overlay(x, heat[0])


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Cassava leaf photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Model scores"),
        gr.Image(label="Grad-CAM: approximate attribution"),
    ],
    title="Cassava leaf disease classifier",
    description="Research classifier with Grad-CAM explanation. "
    "By Noura Tarek and Mariam Emad.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
