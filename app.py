
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cnn_model.pth"

st.set_page_config(
    page_title="DigitVision AI",
    page_icon="🔢",
    layout="centered"
)

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@st.cache_resource
def load_model():
    model = DigitCNN()
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )
    model.eval()
    return model


st.title("🔢 DigitVision AI")
st.subheader("Handwritten Digit Recognition")
st.write("Upload a handwritten digit image (0–9).")

st.info("Supported formats: PNG, JPG, JPEG")

uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded Image",
        width=250
    )

    if st.button("Recognize Digit", type="primary"):

        # Normalize background and digit
        pixels = np.array(image, dtype=np.uint8)

        if pixels.mean() > 127:
            pixels = 255 - pixels

        # Threshold and crop digit
        binary = (pixels > 50).astype(np.uint8) * 255
        ys, xs = np.where(binary > 0)

        if len(xs) == 0:
            st.error("No visible digit found. Upload a clearer image.")
        else:
            cropped = binary[
                ys.min():ys.max() + 1,
                xs.min():xs.max() + 1
            ]

            h, w = cropped.shape
            side = max(h, w) + 8

            canvas = Image.new("L", (side, side), 0)
            digit = Image.fromarray(cropped)

            canvas.paste(
                digit,
                ((side - w) // 2, (side - h) // 2)
            )

            canvas = canvas.resize(
                (28, 28),
                Image.Resampling.LANCZOS
            )

            tensor = torch.tensor(
                np.array(canvas, dtype=np.float32) / 255.0
            ).reshape(1, 1, 28, 28)

            model = load_model()

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)[0]

            prediction = probabilities.argmax().item()
            confidence = probabilities[prediction].item() * 100

            st.success(f"Predicted Digit: {prediction}")
            st.metric("Model Confidence", f"{confidence:.2f}%")

            st.subheader("Digit Probabilities")

            for digit, probability in enumerate(probabilities):
                st.write(f"Digit {digit}: {probability.item() * 100:.2f}%")
                st.progress(probability.item())

            st.caption(
                "Educational demonstration. Results may vary "
                "with handwriting style and image quality."
            )

st.divider()
st.caption("DigitVision AI | CNN | MNIST | Digits 0–9")
