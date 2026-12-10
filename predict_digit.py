
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent

TEST_FILE = BASE_DIR / "data" / "mnist_test.csv"
MODEL_FILE = BASE_DIR / "models" / "handwritten_model.npz"

print("Loading Model...")

model = np.load(MODEL_FILE)
weights = model["weights"]

print("Model Loaded Successfully!")

print("\nLoading Test Image...")

test_data = np.loadtxt(
    TEST_FILE,
    delimiter=",",
    dtype=np.uint8
)

# Select one test image
index = 0

actual_digit = int(test_data[index, 0])

image = test_data[index, 1:].astype(np.float32) / 255.0

# Add bias
image = np.append(image, 1.0)

# Predict digit
scores = image @ weights

predicted_digit = int(np.argmax(scores))

print("\n========== PREDICTION RESULT ==========")
print("Actual Digit:", actual_digit)
print("Predicted Digit:", predicted_digit)

if actual_digit == predicted_digit:
    print("Result: Correct Prediction!")
else:
    print("Result: Wrong Prediction!")

print("=======================================")
