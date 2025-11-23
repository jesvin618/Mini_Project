import cv2
import pickle
import pandas as pd
from datetime import datetime

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer.yml')

# Load label mapping
with open('labels.pickle', 'rb') as f:
    label_map = pickle.load(f)

# Initialize webcam
cap = cv2.VideoCapture(0)

# Attendance DataFrame
attendance_df = pd.DataFrame(columns=['Name', 'Date', 'Time'])

# To avoid multiple entries within the same session
marked_names = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        id_, conf = recognizer.predict(roi_gray)

        if conf < 100:
            name = label_map[id_]

            if name not in marked_names:
                now = datetime.now()
                date_str = now.strftime("%Y-%m-%d")
                time_str = now.strftime("%H:%M:%S")

                new_row = pd.DataFrame([{
                    'Name': name,
                    'Date': date_str,
                    'Time': time_str
                }])

                attendance_df = pd.concat([attendance_df, new_row], ignore_index=True)
                marked_names.add(name)
                print(f"[INFO] Marked attendance for {name} at {time_str}")

            color = (0, 255, 0)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == 27:  # ESC key to exit
        break

# Save attendance to CSV
attendance_df.to_csv('attendance.csv', index=False)
print("[INFO] Attendance saved to attendance.csv")

cap.release()
cv2.destroyAllWindows()
