
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent

TEST_FILE = BASE_DIR / "data" / "mnist_test.csv"
MODEL_FILE = BASE_DIR / "models" / "handwritten_model.npz"

print("Loading Testing Dataset...")

test_data = np.loadtxt(
    TEST_FILE,
    delimiter=",",
    dtype=np.uint8
)

X_test = test_data[:, 1:].astype(np.float32) / 255.0
y_test = test_data[:, 0].astype(np.int64)

# Add bias
X_test = np.concatenate(
    [X_test, np.ones((len(X_test), 1), dtype=np.float32)],
    axis=1
)

print("Testing Dataset Loaded:", X_test.shape)

print("\nLoading Trained Model...")

model = np.load(MODEL_FILE)
weights = model["weights"]

print("Model Loaded Successfully!")

print("\nPredicting Digits...")

logits = X_test @ weights
predictions = np.argmax(logits, axis=1)

correct = np.sum(predictions == y_test)
total = len(y_test)

accuracy = (correct / total) * 100

print("\n========== EVALUATION RESULTS ==========")
print("Total Test Images:", total)
print("Correct Predictions:", correct)
print("Wrong Predictions:", total - correct)
print(f"Model Accuracy: {accuracy:.2f}%")
print("========================================")
