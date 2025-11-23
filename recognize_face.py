import cv2
import pickle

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

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        # Predict the label
        id_, conf = recognizer.predict(roi_gray)

        if conf < 100:  # lower is better; adjust as needed
            name = label_map[id_]
            color = (0, 255, 0)
            stroke = 2
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, stroke)
        else:
            name = "Unknown"
            color = (0, 0, 255)
            stroke = 2
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, stroke)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, stroke)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()
