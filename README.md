# 🤟 Sign Language Alphabet Recognition

A computer vision and deep learning project that recognizes American Sign Language (ASL) alphabet signs from images using a Convolutional Neural Network (CNN). The project also includes webcam-based prediction using OpenCV.

## 🎯 Project Overview

This project explores how deep learning can be used to classify static hand-sign images into ASL alphabet categories.

A CNN is trained using the ASL Alphabet dataset. The trained model can then process webcam frames and display its predicted class.

**Note:** This project currently focuses on static alphabet signs. It does not translate continuous sign-language conversations or sentences.

## ✨ Features

- CNN-based hand-sign image classification
- ASL alphabet dataset support
- Image preprocessing using TensorFlow/Keras
- Training and validation using an 80/20 split
- Model checkpointing based on validation accuracy
- Training and validation accuracy visualization
- Webcam-based prediction using OpenCV
- Real-time prediction display

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

## 📁 Project Structure

```text
sign_language/
│
├── data/
│   └── asl_alphabet/
│       ├── A/
│       ├── B/
│       ├── C/
│       └── ... 
│
├── models/
│   └── cnn_model.h5
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

The dataset and trained model must be downloaded or generated separately if they are not included in the repository.

## 📊 Dataset

This project uses the ASL Alphabet dataset.

Dataset source: [ASL Alphabet Dataset – Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

After downloading and extracting the dataset, arrange the training images so that each class has its own folder:

```text
data/asl_alphabet/
├── A/
├── B/
├── C/
├── ...
└── Z/
```

The folder names determine the class labels used during training.

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/chaithranarendrabhandarkar2004/sign_language.git
cd sign_language
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Make sure the dataset is arranged in the expected folder structure before training.

## 🧠 Model Training

Run:

```bash
python train.py
```

The training script:

1. Loads images from the dataset folders.
2. Resizes images to 64 × 64 pixels.
3. Normalizes pixel values.
4. Splits data into training and validation subsets.
5. Trains a CNN with convolutional and pooling layers.
6. Saves the best model based on validation accuracy.
7. Displays training and validation accuracy plots.

The trained model is saved at:

```text
models/cnn_model.h5
```

## 📷 Webcam Prediction

After training successfully, run:

```bash
python predict.py
```

The application opens the webcam and displays the predicted class.

Press **Q** to close the webcam window.

## 🔍 Current Limitations

- Predictions are based on static image classes.
- The current webcam implementation resizes the full camera frame instead of detecting and cropping the hand.
- Prediction quality can vary with lighting, background, camera position, and hand placement.
- The project does not currently recognize continuous gestures or translate complete sign-language sentences.
- Model performance should be evaluated on a separate test dataset before making accuracy claims.

## 🚀 Future Improvements

- Add hand detection and region-of-interest cropping.
- Convert webcam frames from BGR to RGB before model prediction.
- Add data augmentation to improve generalization.
- Include a confusion matrix and classification report.
- Save class labels alongside the trained model.
- Build a simple Streamlit or web-based interface.
- Explore sequence models for continuous gesture recognition.

## 📚 Learning Outcomes

Through this project, I explored:

- CNN architecture and image classification
- Image preprocessing
- Model training and validation
- TensorFlow/Keras model saving
- OpenCV webcam integration
- Real-time computer vision applications

## 👨‍💻 Author

**Chaithra Narendrabhandarkar**

GitHub: [@chaithranarendrabhandarkar2004](https://github.com/chaithranarendrabhandarkar2004)
