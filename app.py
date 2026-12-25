"""Demo: upload a steel surface photo and get the predicted defect.  Run with:  streamlit run app.py"""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from model import CLASSES, IMG_SIZE, SmallCNN

HERE = Path(__file__).parent

ABOUT = {
    "Crazing": "a network of fine surface cracks",
    "Inclusion": "foreign material trapped in the surface",
    "Patches": "irregular dark or light areas",
    "Pitted": "small holes or pits in the surface",
    "Rolled": "rolled-in scale: oxide pressed into the steel during rolling",
    "Scratches": "long, thin marks",
}


@st.cache_resource
def load_model():
    model = SmallCNN()
    model.load_state_dict(torch.load(HERE / "steel_cnn.pt", map_location="cpu", weights_only=True))
    return model.eval()


def predict(image):
    """Same preprocessing as in training: grayscale, 128x128, 0-1, then centred."""
    x = np.array(image.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255
    x = (torch.tensor(x)[None, None] - 0.5) / 0.25
    with torch.no_grad():
        return load_model()(x).softmax(1)[0].numpy()


st.set_page_config(page_title="Steel Defect Classifier", page_icon="🔩")
st.title("Steel Surface Defect Classifier")
st.write("A small CNN that sorts photos of hot-rolled steel into 6 defect types.")

sample = st.selectbox("Try a test image", CLASSES)
upload = st.file_uploader("Or upload your own", type=["png", "jpg", "jpeg", "bmp"])
image = Image.open(upload) if upload else Image.open(HERE / "samples" / f"{sample}.png")

probs = predict(image)
top = int(probs.argmax())

left, right = st.columns(2)
left.image(image, caption="Input image", width="stretch")
right.metric("Prediction", CLASSES[top], f"{probs[top]:.0%} model confidence", delta_color="off")
right.write(f"**{CLASSES[top]}**: {ABOUT[CLASSES[top]]}.")
right.bar_chart(dict(zip(CLASSES, map(float, probs))), horizontal=True)

st.caption(
    "Trained only on close-up steel images from the NEU database. It always picks one of the 6 defects, "
    "so it will give a meaningless answer for clean steel or unrelated photos."
)
