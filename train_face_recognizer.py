import cv2
import numpy as np
import os

# Path to dataset
dataset_dir = 'dataset'

# Initialize face recognizer (LBPH)
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Lists for images and labels
faces = []
labels = []
label_map = {}

current_label = 0

# Loop through each student folder
for student_name in os.listdir(dataset_dir):
    student_dir = os.path.join(dataset_dir, student_name)

    if not os.path.isdir(student_dir):
        continue

    label_map[current_label] = student_name

    for image_name in os.listdir(student_dir):
        image_path = os.path.join(student_dir, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        faces.append(img)
        labels.append(current_label)

    current_label += 1

# Train the recognizer
recognizer.train(faces, np.array(labels))

# Save the trained model
recognizer.save('trainer.yml')

# Save label mapping for later use
import pickle
with open('labels.pickle', 'wb') as f:
    pickle.dump(label_map, f)

print("[INFO] Training complete. Model saved as trainer.yml")
