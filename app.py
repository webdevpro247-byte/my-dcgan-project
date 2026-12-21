from pathlib import Path

import streamlit as st
import torch

from model import Generator, LATENT_DIM

MODEL_PATH = Path(__file__).parent / "generator.pth"

st.set_page_config(page_title="DCGAN Digit Generator")


@st.cache_resource
def load_generator():
    model = Generator()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model


st.title("DCGAN Digit Generator")
st.write("MNIST par train kiya hua DCGAN naye handwritten digits banata hai.")

count = st.slider("Kitni images?", 4, 64, 16, step=4)
seed = st.number_input("Seed", min_value=0, max_value=999999, value=42)

noise = torch.randn(count, LATENT_DIM, 1, 1, generator=torch.Generator().manual_seed(int(seed)))
with torch.no_grad():
    images = (load_generator()(noise) + 1) / 2

columns = st.columns(4)
for i, image in enumerate(images):
    columns[i % 4].image(image.squeeze(0).numpy(), width=120, clamp=True)
