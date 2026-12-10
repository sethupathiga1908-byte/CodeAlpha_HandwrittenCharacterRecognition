# DigitVision AI – Handwritten Digit Recognition

## 1. Project Overview

DigitVision AI is a deep learning-based handwritten digit recognition system that identifies handwritten digits from 0 to 9 using a Convolutional Neural Network (CNN).

The application allows users to upload an image of a handwritten digit and receive a predicted digit with its confidence score through an interactive Streamlit web interface.

## 2. Objectives

- Recognize handwritten digits from 0 to 9.
- Train a CNN model using the MNIST dataset.
- Evaluate model performance using standard metrics.
- Provide an easy-to-use image upload interface.
- Display prediction confidence and class probabilities.

## 3. Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Pillow (PIL)
- Streamlit
- MNIST Dataset

## 4. CNN Architecture

The model uses the following layers:

1. Input Layer – 28 × 28 grayscale image.
2. Convolution Layer – 32 filters with ReLU activation.
3. Max Pooling Layer.
4. Convolution Layer – 64 filters with ReLU activation.
5. Max Pooling Layer.
6. Flatten Layer.
7. Fully Connected Layer – 128 neurons.
8. Dropout Layer.
9. Output Layer – 10 classes (digits 0–9).

The model is trained using the Adam optimizer and Cross-Entropy Loss.

## 5. Dataset

The project uses the MNIST handwritten digit dataset.

- Training dataset: 60,000 images.
- Testing dataset: 10,000 images.
- Image size: 28 × 28 pixels.
- Number of classes: 10.

## 6. Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 99.11% |
| Precision (Macro) | 99.11% |
| Recall (Macro) | 99.10% |
| F1-Score (Macro) | 99.10% |
| Correct Predictions | 9,911 |
| Incorrect Predictions | 89 |

These results were obtained on the separate MNIST test dataset.

## 7. Application Features

- Upload handwritten digit images.
- Automatic image preprocessing.
- Predict digits from 0 to 9.
- Display prediction confidence.
- Display probabilities for all ten digits.
- Interactive Streamlit interface.
- Error handling for blank images.

## 8. Project Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
│
├── data/
│   ├── mnist_train.csv
│   └── mnist_test.csv
│
├── models/
│   └── cnn_model.pth
│
├── images/
│   ├── my_digit.png
│   └── processed_digit.png
│
├── train_cnn.py
├── evaluate_cnn.py
├── predict_my_image_cnn.py
├── app.py
├── cnn_confusion_matrix.csv
└── README.md
```

## 9. Installation

Install the required libraries:

```bash
pip install torch torchvision numpy pandas pillow streamlit matplotlib
```

## 10. Run the Application

Open the project folder in the terminal and execute:

```bash
python -m streamlit run app.py
```

Upload a handwritten digit image and click **Recognize Digit** to view the prediction.

## 11. Limitations

- The model is trained specifically for digits 0–9.
- Prediction quality depends on image clarity and handwriting style.
- Complex backgrounds and multiple digits may affect predictions.
- Confidence scores are model estimates, not guaranteed probabilities of correctness.

## 12. Conclusion

DigitVision AI demonstrates how Convolutional Neural Networks can recognize handwritten digits effectively. The trained CNN achieved 99.11%