# ---------------------- STEP 1: Import libraries ----------------------
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ---------------------- STEP 2: Load Dataset ----------------------
# Make sure fer2013.csv is in your working directory
data = pd.read_csv("fer2013.csv")

# Extract features and labels
pixels = data['pixels'].tolist()
emotion = data['emotion'].tolist()

# Convert string of pixels to numpy arrays
X = []
for pixel_sequence in pixels:
    face = [int(p) for p in pixel_sequence.split()]
    face = np.asarray(face).reshape(48, 48)  # FER2013 images are 48x48
    X.append(face)

X = np.array(X)
X = np.expand_dims(X, -1)  # Add channel dimension
X = X / 255.0  # Normalize to [0,1]

y = to_categorical(emotion, num_classes=7)  # FER2013 has 7 emotions

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------- STEP 3: Build CNN Model ----------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')  # 7 emotion classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---------------------- STEP 4: Train the Model ----------------------
model.fit(X_train, y_train, epochs=30, batch_size=64, validation_data=(X_val, y_val))

# Save model after training
model.save("emotion_model.h5")

# ---------------------- STEP 5: Real-Time Emotion Detection ----------------------
# Load trained model
from tensorflow.keras.models import load_model
model = load_model("emotion_model.h5")

# Emotion labels
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48,48))
        roi = roi_gray.reshape(1,48,48,1) / 255.0

        prediction = model.predict(roi, verbose=0)
        max_index = int(np.argmax(prediction))
        label = emotion_labels[max_index]

        cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
