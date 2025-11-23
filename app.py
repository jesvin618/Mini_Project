# app.py - Final polished Smart Attendance System (single file)
import streamlit as st
import os
import cv2
import numpy as np
import pickle
from PIL import Image
from datetime import datetime
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore
from streamlit_calendar import calendar
from st_aggrid import AgGrid

# ========== Firebase Initialization ==========
cred_path = os.path.join("firebase_config", "serviceAccountKey.json")
if not firebase_admin._apps:
    cred = credentials.Certificate(cred_path)
    firebase_admin.initialize_app(cred)
db = firestore.client()

# ========== Dataset folder setup ==========
dataset_path = "dataset"
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# ========== Streamlit page setup ==========
st.set_page_config(page_title="Smart Attendance System", layout="wide")

# ========== Custom CSS for Professional Styling ==========
st.markdown(
    """
    <style>
    @font-face {
      font-family: 'SegoeUI';
      src: local('Segoe UI'), local('SegoeUI');
    }
    .stApp {
        font-family: 'SegoeUI', Arial, sans-serif;
    }
    /* Page padding */
    .css-18e3th9 { padding: 1rem 2rem 2rem 2rem; }
    /* Glass card */
    .glass-card {
        background: rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
        border: 1px solid rgba(255,255,255,0.03);
        color: #e9eef2;
    }
    /* Header banner */
    .header-banner {
        background: linear-gradient(90deg, rgba(3,37,65,0.9), rgba(8,56,79,0.9));
        border-radius: 8px;
        padding: 14px 18px;
        color: #ffffff;
        margin-bottom: 12px;
    }
    .stButton>button {
        border-radius: 8px;
        background-color: #0b4a6f;
        color: white;
        height: 42px;
        width: 200px;
        font-size: 14px;
        border: none;
        box-shadow: 0 6px 12px rgba(11,74,111,0.15);
    }
    .stButton>button:hover {
        background-color: #08384f;
    }
    .metric-card {
        background: rgba(255,255,255,0.03);
        padding: 12px;
        border-radius: 8px;
        text-align: center;
        color: #ffffff;
    }
    .badge {
        display:inline-block;
        padding:6px 10px;
        border-radius:20px;
        font-size:13px;
        color:white;
        background:#4CAF50;
    }
    .badge.off { background: #6c757d; }
    /* small tweaks for dark background text */
    .stTextInput>div>div>input, .stSelectbox>div>div {
        border-radius: 8px;
        background: rgba(255,255,255,0.02);
        color: #e9eef2;
    }
    /* Hide streamlit default footer */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

# ========== Session state defaults ==========
defaults = {
    "logged_in": False,
    "role": None,
    "username": None,
    "attendance_running": False,
    "period": None,
    "recent_marks": [],  # list of dicts: {"name":..., "time":..., "period":...}
    "marked_today_set": set(),  # store keys to avoid duplicates across session runtime
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ========== Sidebar Branding ==========
try:
    st.sidebar.image("college_logo.png", width=140)
except Exception:
    pass
st.sidebar.title("Smart Attendance System")

# ========== Logout button ==========
if st.session_state.logged_in:
    if st.sidebar.button("Logout"):
        for k in defaults:
            st.session_state[k] = defaults[k]
        st.sidebar.success("Logged out successfully.")
        st.rerun()

# ========== Login / Home Page ==========
if not st.session_state.logged_in:
    # nice landing area
    st.markdown(
        """
        <div style="display:flex; gap:30px; align-items:center;">
          <div style="flex:1">
            <h1 style="color:#063a55; margin-bottom:6px;">Smart Attendance System</h1>
            <p style="color:#0b4a6f; font-size:16px; max-width:700px;">
              An easy-to-deploy face recognition attendance system for classrooms.
              Uses LBPH face recognizer, OpenCV for detection, and Firebase Firestore for attendance logging.
              Register students with multiple face captures to improve recognition accuracy.
            </p>
            <ul style="color:#0b4a6f;">
              <li>Admin: register students & staff, retrain model</li>
              <li>Staff: live camera attendance, name overlay, duplicate prevention</li>
              <li>Student: view personal attendance records and monthly percentage</li>
            </ul>
          </div>
          <div style="width:380px">
            <div class="glass-card">
              <h3 style="margin-top:0">Login</h3>
              <small>Use the sidebar to login (credentials saved in Firebase)</small>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Login")
    username_in = st.sidebar.text_input("Username")
    password_in = st.sidebar.text_input("Password", type="password")
    if st.sidebar.button("Login"):
        try:
            user_ref = db.collection("users").document(username_in).get()
            if user_ref.exists:
                user_data = user_ref.to_dict()
                if user_data.get("password") == password_in:
                    st.session_state.logged_in = True
                    st.session_state.role = user_data.get("role")
                    st.session_state.username = username_in
                    st.sidebar.success(f"Logged in as {user_data.get('role')}")
                    st.rerun()
                else:
                    st.sidebar.error("Incorrect password")
            else:
                st.sidebar.error("User not found")
        except Exception as e:
            st.sidebar.error("Firebase error: " + str(e))
    st.stop()

# ========== After login header ==========
role = st.session_state.role or "User"
page_title = f"{role} Dashboard"
st.markdown(f"<div class='header-banner'><h2 style='margin:0'>{page_title}</h2></div>", unsafe_allow_html=True)

# ========== Helpers ==========
def detect_and_crop_face(frame, face_cascade, target_size=(200, 200)):
    """Detect largest face, return resized grayscale face array and original box"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    if len(faces) == 0:
        return None, None
    # pick largest face (area)
    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]
    try:
        face = cv2.equalizeHist(face)
    except Exception:
        pass
    face_resized = cv2.resize(face, target_size)
    return face_resized, (x, y, w, h)

def train_recognizer_and_save():
    """Train LBPH on cropped faces saved in dataset folder (files named <username>_<n>.jpg)."""
    face_samples = []
    ids = []
    label_ids = {}
    current_id = 0
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(".jpg") or file.lower().endswith(".png"):
                path = os.path.join(root, file)
                # username assumed as file prefix before last underscore
                label = os.path.splitext(file)[0].rsplit("_", 1)[0]
                if label not in label_ids:
                    label_ids[label] = current_id
                    current_id += 1
                id_ = label_ids[label]
                try:
                    pil_image = Image.open(path).convert("L")
                    image_array = np.array(pil_image, "uint8")
                    face_samples.append(image_array)
                    ids.append(id_)
                except Exception:
                    continue
    if face_samples and ids:
        with open("labels.pickle", "wb") as f:
            pickle.dump(label_ids, f)
        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
        except Exception:
            raise RuntimeError("OpenCV face module not available. Install opencv-contrib-python.")
        recognizer.train(face_samples, np.array(ids))
        recognizer.write("trainer.yml")
        return label_ids
    else:
        return {}

def add_recent_mark(name, time_str, period):
    entry = {"name": name, "time": time_str, "period": period}
    lst = st.session_state.get("recent_marks", [])
    lst.insert(0, entry)
    st.session_state.recent_marks = lst[:12]

def compute_month_percentage(username):
    try:
        docs = db.collection("attendance").where("student_name", "==", username).stream()
        recs = [d.to_dict() for d in docs]
        if not recs:
            return 0.0, 0
        df = pd.DataFrame(recs)
        df["date_dt"] = pd.to_datetime(df["date"])
        now = datetime.now()
        this_month = df[df["date_dt"].dt.month == now.month]
        # determine total sessions in month based on unique dates in attendance collection
        all_docs = db.collection("attendance").stream()
        all_recs = [d.to_dict() for d in all_docs]
        if not all_recs:
            total_sessions = len(this_month)
        else:
            all_df = pd.DataFrame(all_recs)
            all_df["date_dt"] = pd.to_datetime(all_df["date"])
            month_dates = all_df[all_df["date_dt"].dt.month == now.month]["date"].unique()
            total_sessions = len(month_dates) if len(month_dates) > 0 else 1
        student_present = len(this_month)
        percentage = (student_present / total_sessions) * 100
        return round(percentage, 2), student_present
    except Exception:
        return 0.0, 0

# ========== Admin Dashboard ==========
if role == "Admin":
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    cols = st.columns(3)
    docs = db.collection("attendance").stream()
    data = [doc.to_dict() for doc in docs]
    total_attendance = len(data)
    total_students = len([doc.id for doc in db.collection("users").where("role", "==", "Student").stream()])
    total_staff = len([doc.id for doc in db.collection("users").where("role", "==", "Staff").stream()])
    cols[0].markdown(f"<div class='metric-card'><h3 style='margin:2px'>{total_students}</h3><div>Students</div></div>", unsafe_allow_html=True)
    cols[1].markdown(f"<div class='metric-card'><h3 style='margin:2px'>{total_staff}</h3><div>Staff</div></div>", unsafe_allow_html=True)
    cols[2].markdown(f"<div class='metric-card'><h3 style='margin:2px'>{total_attendance}</h3><div>Attendance Records</div></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    left, right = st.columns((2, 1))

    with left:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Register New Student with Face Data")
        student_name = st.text_input("Student full name (e.g. John Doe)", key="admin_student_name")
        # encourage a lot of images for LBPH
        num_images = st.number_input("Images to capture (recommended 50-120)", min_value=20, max_value=300, value=70, key="admin_num_images")
        capture_button = st.button("Start Capture & Register", key="admin_start_capture")
        if capture_button and student_name.strip():
            username = student_name.replace(" ", "").lower()
            password = username + "123"
            # add to firestore
            db.collection("users").document(username).set({
                "username": username,
                "password": password,
                "role": "Student",
                "full_name": student_name
            })
            st.success(f"Created user {username}. Now capturing face images...")
            # prepare face cascade for cropping
            face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot open webcam for capture.")
            else:
                count = 0
                while count < num_images:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to capture frame.")
                        break
                    face_img, bbox = detect_and_crop_face(frame, face_cascade, target_size=(200,200))
                    if face_img is None:
                        # show message and continue if face not found
                        cv2.waitKey(30)
                        continue
                    # save face_img as file
                    filename = os.path.join(dataset_path, f"{username}_{count}.jpg")
                    try:
                        Image.fromarray(face_img).save(filename)
                    except Exception:
                        cv2.imwrite(filename, face_img)
                    count += 1
                cap.release()
                st.success(f"Captured {count} face images for {student_name}. Training model now...")
                with st.spinner("Training model — please wait..."):
                    label_map = train_recognizer_and_save()
                st.success("Model trained and saved (labels.pickle & trainer.yml).")

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Attendance Analytics (Monthly trend)")
        docs = db.collection("attendance").stream()
        records = [d.to_dict() for d in docs]
        if records:
            df = pd.DataFrame(records)
            if "date" in df.columns:
                df_grouped = df.groupby("date").size().reset_index(name="count")
                df_grouped = df_grouped.sort_values("date")
                st.line_chart(df_grouped.set_index("date")["count"])
                st.markdown("### Attendance Records Table")
                AgGrid(df)
            else:
                st.info("Attendance dates are missing in records.")
        else:
            st.info("No attendance records yet.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Register New Staff")
        staff_username = st.text_input("Staff username", key="admin_staff_username")
        staff_password = st.text_input("Staff password", key="admin_staff_password")
        if st.button("Register Staff", key="admin_register_staff") and staff_username and staff_password:
            db.collection("users").document(staff_username).set({
                "username": staff_username,
                "password": staff_password,
                "role": "Staff"
            })
            st.success(f"Staff '{staff_username}' registered successfully.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Export Attendance")
        docs = db.collection("attendance").stream()
        records = [d.to_dict() for d in docs]
        if records:
            df = pd.DataFrame(records)
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download attendance.csv", data=csv, file_name="attendance.csv", mime="text/csv")
            st.write("Tip: Use your browser's Print -> Save as PDF to produce a PDF export.")
        else:
            st.info("No attendance data to export.")
        st.markdown("</div>", unsafe_allow_html=True)

# ========== Staff Dashboard ==========
elif role == "Staff":
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Live Attendance Control")
    periods = ["Period 1 (9-10)", "Period 2 (10-11)", "Period 3 (11-12)", "Period 4 (1-2)", "Period 5 (2-3)", "Period 6 (3-4)"]
    selected_period = st.selectbox("Select Period for Attendance", periods, index=0)
    col1, col2, col3 = st.columns([1, 1, 1])
    badge_html = "<span class='badge'>LIVE</span>" if st.session_state.attendance_running else "<span class='badge off'>INACTIVE</span>"
    col3.markdown(badge_html, unsafe_allow_html=True)

    if col1.button("Start Attendance", key="staff_start"):
        st.session_state.attendance_running = True
        st.session_state.period = selected_period
        st.rerun()
    if col2.button("Stop Attendance", key="staff_stop"):
        st.session_state.attendance_running = False
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    left_col, right_col = st.columns((2, 1))
    with right_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Recent Attendance Log")
        recent = st.session_state.get("recent_marks", [])
        if recent:
            for item in recent:
                st.write(f"{item['time']} — **{item['name']}** — {item.get('period','N/A')}")
        else:
            st.info("No recent marks in this session.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Controls & Info")
        st.write("Live view shows face boxes with name and confidence. Close the OpenCV window (ESC) or click Stop Attendance to finish.")
        st.markdown("</div>", unsafe_allow_html=True)

    with left_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Live Camera View")
        if st.session_state.attendance_running:
            # load labels
            labels = {}
            if os.path.exists("labels.pickle"):
                with open("labels.pickle", "rb") as f:
                    labels = pickle.load(f)
            else:
                st.warning("No trained labels found. Register students first.")
                st.stop()

            try:
                recognizer = cv2.face.LBPHFaceRecognizer_create()
            except Exception as e:
                st.error("OpenCV 'face' module not available. Install opencv-contrib-python.")
                st.stop()

            if not os.path.exists("trainer.yml"):
                st.warning("No trainer.yml found. Train model first (Admin -> Register).")
                st.stop()
            try:
                recognizer.read("trainer.yml")
            except Exception as e:
                st.error("Failed to load trained model: " + str(e))
                st.stop()

            face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
            reverse_labels = {v: k for k, v in labels.items()}

            # persistent set across reruns to avoid duplicates
            if "marked_today_set" not in st.session_state:
                st.session_state["marked_today_set"] = set()

            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot open webcam.")
                st.stop()

            # recognition parameters
            CONF_THRESHOLD = 70  # percentage 0-100 (higher => stricter)
            # LBPH distance -> confidence_pct = 100 - conf (approx)
            try:
                while st.session_state.attendance_running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
                    for (x, y, w, h) in faces:
                        roi_gray = gray[y:y+h, x:x+w]
                        # equalize + resize to match training size
                        try:
                            roi_gray = cv2.equalizeHist(roi_gray)
                        except Exception:
                            pass
                        try:
                            roi_resized = cv2.resize(roi_gray, (200, 200))
                        except Exception:
                            roi_resized = roi_gray
                        try:
                            id_, conf = recognizer.predict(roi_resized)
                        except Exception:
                            # fallback: try predicting using raw roi_gray
                            try:
                                id_, conf = recognizer.predict(roi_gray)
                            except Exception:
                                continue
                        confidence_pct = max(0, min(100, int(100 - conf)))
                        name = reverse_labels.get(int(id_)) if int(id_) in reverse_labels else None

                        if name and confidence_pct >= CONF_THRESHOLD:
                            color = (0, 200, 0)  # green
                            label_text = f"{name} ({confidence_pct}%)"
                            cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                            # create unique key to avoid duplicates per date+period
                            today = datetime.now().strftime("%Y-%m-%d")
                            key = f"{name}_{today}_{st.session_state.period}"
                            if key not in st.session_state["marked_today_set"]:
                                now_time = datetime.now().strftime("%H:%M:%S")
                                try:
                                    db.collection("attendance").add({
                                        "student_name": name,
                                        "date": today,
                                        "time": now_time,
                                        "period": st.session_state.period
                                    })
                                except Exception:
                                    # safe continue if DB write fails
                                    pass
                                st.session_state["marked_today_set"].add(key)
                                add_recent_mark(name, now_time, st.session_state.period)
                        else:
                            # unknown or low confidence
                            label_text = f"Unknown ({confidence_pct}%)"
                            cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

                    # overlay session stats
                    cv2.putText(frame, f"Detected: {len(faces)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    cv2.putText(frame, f"Marked this session: {len(st.session_state.get('recent_marks', []))}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

                    cv2.imshow("Attendance - Press ESC to exit", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        st.session_state.attendance_running = False
                        break
                # end while
            except Exception as e:
                st.error("Live capture error: " + str(e))
            finally:
                cap.release()
                cv2.destroyAllWindows()
                st.session_state.attendance_running = False
                st.success("Attendance session ended.")
        else:
            st.info("Attendance is not running. Click Start Attendance to open live view.")
        st.markdown("</div>", unsafe_allow_html=True)

# ========== Student Dashboard ==========
elif role == "Student":
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Student Dashboard")
    st.write("Welcome!")

    username = st.session_state.get("username")
    if not username:
        st.warning("No username in session.")
        st.stop()

    docs = db.collection("attendance").where("student_name", "==", username).stream()
    records = [d.to_dict() for d in docs]
    if records:
        df = pd.DataFrame(records)
        st.markdown("## Your Attendance Records")
        st.dataframe(df.sort_values(["date", "time"], ascending=[False, True]))

        percent, present_count = compute_month_percentage(username)
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Attendance This Month")
        st.write(f"Present: **{present_count}** sessions")
        st.write(f"Attendance Percentage (this month): **{percent}%**")
        st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("Attendance Calendar")
        events = []
        for idx, row in df.iterrows():
            title = f"Present ({row.get('period','N/A')})"
            events.append({"title": title, "start": f"{row['date']}T{row['time']}", "end": f"{row['date']}T{row['time']}"})
        calendar_options = {
            "initialView": "dayGridMonth",
            "headerToolbar": {"left":"prev,next today","center":"title","right":"dayGridMonth,timeGridWeek,timeGridDay"}
        }
        calendar(events=events, options=calendar_options)
    else:
        st.warning("No attendance records found.")

# ========== Footer ==========
st.markdown("""
---
<center>
Developed by <b>Jesvin</b> | © 2025 MCA Project
</center>
""", unsafe_allow_html=True)
