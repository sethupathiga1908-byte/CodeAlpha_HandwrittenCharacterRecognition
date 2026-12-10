
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

device = torch.device("cpu")

# Same CNN architecture used during training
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


print("Loading MNIST test dataset...")

test_data = np.loadtxt(
    DATA_DIR / "mnist_test.csv",
    delimiter=",",
    dtype=np.float32
)

X_test = torch.tensor(
    test_data[:, 1:].reshape(-1, 1, 28, 28) / 255.0,
    dtype=torch.float32
)

y_test = test_data[:, 0].astype(np.int64)

model = DigitCNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "cnn_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Evaluating CNN model...")

predictions = []

with torch.no_grad():
    for start in range(0, len(X_test), 256):
        images = X_test[start:start + 256]
        outputs = model(images)
        predicted = torch.argmax(outputs, dim=1)
        predictions.extend(predicted.numpy())

predictions = np.array(predictions)

# Confusion matrix
cm = np.zeros((10, 10), dtype=np.int64)
np.add.at(cm, (y_test, predictions), 1)

accuracy = np.mean(predictions == y_test) * 100

precision_values = []
recall_values = []
f1_values = []

for digit in range(10):

    tp = cm[digit, digit]
    fp = cm[:, digit].sum() - tp
    fn = cm[digit, :].sum() - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    precision_values.append(precision)
    recall_values.append(recall)
    f1_values.append(f1)

print("\n========== CNN TEST RESULTS ==========")
print("Total Test Images:", len(y_test))
print("Correct Predictions:", np.sum(predictions == y_test))
print("Wrong Predictions:", np.sum(predictions != y_test))
print(f"Accuracy: {accuracy:.2f}%")
print(f"Macro Precision: {np.mean(precision_values) * 100:.2f}%")
print(f"Macro Recall: {np.mean(recall_values) * 100:.2f}%")
print(f"Macro F1-Score: {np.mean(f1_values) * 100:.2f}%")

print("\n========== CONFUSION MATRIX ==========")
print(cm)

np.savetxt(
    BASE_DIR / "cnn_confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("\nConfusion matrix saved successfully!")
