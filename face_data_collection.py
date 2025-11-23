import cv2
import os

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Ask user for student name or ID
student_name = input("Enter student name or ID: ")

# Create dataset folder if not exists
dataset_dir = 'dataset'
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

# Create folder for this student
student_dir = os.path.join(dataset_dir, student_name)
if not os.path.exists(student_dir):
    os.makedirs(student_dir)

# Initialize webcam
cap = cv2.VideoCapture(0)

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = frame[y:y+h, x:x+w]
        cv2.imwrite(os.path.join(student_dir, f"{count}.jpg"), face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, str(count), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Face Capture", frame)

    if cv2.waitKey(1) == 27 or count >= 50:  # ESC key or 50 images
        break

cap.release()
cv2.destroyAllWindows()

print(f"[INFO] Collected {count} face images for {student_name}")
