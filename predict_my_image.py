
import numpy as np
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).parent

IMAGE_FILE = BASE_DIR / "images" / "my_digit.png"
MODEL_FILE = BASE_DIR / "models" / "handwritten_model.npz"

print("Loading AI Model...")

model = np.load(MODEL_FILE)
weights = model["weights"]

print("Model Loaded Successfully!")

print("\nProcessing Handwritten Image...")

# Open image in grayscale
image = Image.open(IMAGE_FILE).convert("L")

# Convert black digit into white and white background into black
image = Image.eval(
    image,
    lambda pixel: 255 if pixel < 200 else 0
)

# Find digit boundaries
bbox = image.getbbox()

if bbox is None:
    raise ValueError("No handwritten digit found!")

# Crop only the digit
image = image.crop(bbox)

# Create square canvas with padding
width, height = image.size
side = max(width, height) + 20

canvas = Image.new("L", (side, side), 0)

x = (side - width) // 2
y = (side - height) // 2

canvas.paste(image, (x, y))

# Resize digit to 20 x 20
canvas = canvas.resize((20, 20), Image.Resampling.LANCZOS)

# Place in center of 28 x 28 canvas
final_image = Image.new("L", (28, 28), 0)
final_image.paste(canvas, (4, 4))

# Convert to NumPy
image_array = np.array(
    final_image,
    dtype=np.float32
) / 255.0

image_array = image_array.reshape(784)
image_array = np.append(image_array, 1.0)


print("Image Preprocessing Completed!")

# Save processed image for inspection
processed_image = final_image.resize((280, 280))
processed_image.save(BASE_DIR / "images" / "processed_digit.png")

print("Processed image saved successfully!")

# Predict digit

# Predict digit
print("\nPredicting Digit...")

scores = image_array @ weights
predicted_digit = int(np.argmax(scores))

print("\n========== AI PREDICTION ==========")
print("Predicted Handwritten Digit:", predicted_digit)
print("===================================")

