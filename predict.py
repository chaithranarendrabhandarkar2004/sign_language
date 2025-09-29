import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# Load trained model
model = load_model("models/cnn_model.h5")

# Class labels (A-Z, Space, Nothing, Delete depending on dataset)
labels = sorted(os.listdir("data/asl_alphabet"))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Preprocess frame
    roi = cv2.resize(frame, (64, 64))
    roi = roi.astype("float32") / 255.0
    roi = np.expand_dims(roi, axis=0)
    
    # Prediction
    preds = model.predict(roi)
    label = labels[np.argmax(preds)]
    
    # Display result
    cv2.putText(frame, f"Prediction: {label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Sign Language Recognizer", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
