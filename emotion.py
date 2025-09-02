# ==============================
# Part 1: Train Emotion Model (Run once, then comment out)
# ==============================
import pandas as pd
import numpy as np
from keras.models import Sequential, load_model
from keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import cv2
from keras.preprocessing.image import img_to_array

# -------------------------------
# Train only if model doesn't exist
# -------------------------------
import os
if not os.path.exists("emotion_model.hdf5"):
    print("[INFO] Loading FER2013 dataset...")
    data = pd.read_csv("fer2013.csv")

    pixels = data['pixels'].tolist()
    faces = []
    for pixel_sequence in pixels:
        face = [int(pixel) for pixel in pixel_sequence.split(' ')]
        face = np.asarray(face).reshape(48, 48, 1)
        faces.append(face.astype('float32'))

    faces = np.asarray(faces) / 255.0
    emotions = to_categorical(data['emotion'], num_classes=7)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(faces, emotions, test_size=0.2, random_state=42)

    print("[INFO] Building CNN model...")
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    print("[INFO] Training model... (this may take a while)")
    model.fit(X_train, y_train, validation_data=(X_test, y_test),
              epochs=30, batch_size=64, verbose=1)

    model.save("emotion_model.hdf5")
    print("[INFO] Model saved as emotion_model.hdf5")

# ==============================
# Part 2: Real-Time Mood Detection
# ==============================

# Load trained model
print("[INFO] Loading trained emotion model...")
emotion_classifier = load_model("emotion_model.hdf5", compile=False)

# Emotion categories
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Assign unique colors for each emotion
emotion_colors = {
    "Angry": (0, 0, 255),       # Red
    "Disgust": (0, 128, 0),     # Dark Green
    "Fear": (255, 0, 0),        # Blue
    "Happy": (0, 255, 255),     # Yellow
    "Sad": (128, 0, 128),       # Purple
    "Surprise": (255, 165, 0),  # Orange
    "Neutral": (192, 192, 192)  # Gray
}

# Haar cascade for face detection
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Open webcam (use 0 or 1 depending on your camera)
cap = cv2.VideoCapture(0)

print("[INFO] Starting Real-Time Crowd Mood Detection... Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        # Predict emotion
        preds = emotion_classifier.predict(roi, verbose=0)[0]
        label = EMOTIONS[preds.argmax()]

        # Draw bounding box
        color = emotion_colors[label]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Put label
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Show webcam stream
    cv2.imshow("Real-Time Crowd Mood Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
