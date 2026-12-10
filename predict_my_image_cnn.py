
import torch
import torch.nn as nn
from PIL import Image
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cnn_model.pth"
IMAGE_PATH = BASE_DIR / "images" / "processed_digit.png"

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


print("Loading CNN model...")

model = DigitCNN()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("CNN model loaded successfully!")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        "processed_digit.png not found inside images folder!"
    )

# Load already-preprocessed image
image = Image.open(IMAGE_PATH).convert("L")
image = image.resize((28, 28), Image.Resampling.LANCZOS)

pixels = np.array(image, dtype=np.float32)

# MNIST format: white digit on black background
if pixels.mean() > 127:
    pixels = 255 - pixels

pixels = np.clip(pixels, 0, 255) / 255.0

tensor = torch.tensor(
    pixels,
    dtype=torch.float32
).reshape(1, 1, 28, 28)

# Prediction
with torch.no_grad():

    outputs = model(tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_digit = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_digit].item() * 100

print("\n========== HANDWRITTEN DIGIT RESULT ==========")
print("Image:", IMAGE_PATH.name)
print("Predicted Digit:", predicted_digit)
print(f"Model Confidence: {confidence:.2f}%")

print("\nAll Digit Probabilities:")

for digit, probability in enumerate(probabilities):
    print(f"{digit}: {probability.item() * 100:.2f}%")

print("\nPrediction Completed!")
