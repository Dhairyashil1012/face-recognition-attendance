# app.py
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import io
from utils.db import init_db, get_users, get_attendance, add_admin, get_admin, delete_user
from utils.face_utils import load_user_db, recognize_frame, create_user_from_image
from passlib.hash import bcrypt
import os
import json
from datetime import datetime, date


# app.py (top section)
from dotenv import load_dotenv
load_dotenv()
import os
ADMIN_USER = os.getenv("ADMIN_USER")
ADMIN_PW = os.getenv("ADMIN_PW")

# require env vars on first-run
if not ADMIN_USER or not ADMIN_PW:
    raise RuntimeError("ADMIN_USER and ADMIN_PW must be set in .env")

# create admin if not exists
from utils.db import get_admin, add_admin
from passlib.hash import bcrypt
if get_admin(ADMIN_USER) is None:
    hash_pw = bcrypt.hash(ADMIN_PW)
    add_admin(ADMIN_USER, hash_pw)


# Initialize DB
init_db()

# --- Simple admin bootstrap (run once) ---
# ADMIN_USER = "admin"
# ADMIN_PW = "admin123"  # change this in production
if get_admin(ADMIN_USER) is None:
    hash_pw = bcrypt.hash(ADMIN_PW[:72])  # truncate to 72 bytes

    add_admin(ADMIN_USER, hash_pw)

# Streamlit UI
st.set_page_config(page_title="Face Recognition Attendance (Prod)", layout="wide")
st.title("🔒 Face Recognition Attendance — Production")

# Authentication
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.subheader("Admin Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        admin = get_admin(username)
        if admin and bcrypt.verify(password, admin.password_hash):
            st.session_state.logged_in = True
            st.success("Logged in.")
        else:
            st.error("Invalid credentials.")
    st.stop()

# After login
st.sidebar.title("Controls")
mode = st.sidebar.radio("Mode", ["Live", "Add User", "Manage Users", "Attendance"])

# Load DB users
names_list, embeddings_list = load_user_db()

if mode == "Live":
    st.header("Live Camera (Recognition + Auto Attendance)")
    cap = cv2.VideoCapture(0)
    FRAME_WINDOW = st.image([])
    run = st.checkbox("Run Camera", value=False)
    while run and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("No camera input.")
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_annot, rec = recognize_frame(frame_rgb, names_list, embeddings_list, mark_att=True)
        FRAME_WINDOW.image(frame_annot)
        if st.button("Stop"):
            run = False
            break
    cap.release()

elif mode == "Add User":
    st.header("Add New User")
    name = st.text_input("Full name (unique)")
    st.write("Capture face from camera or upload an image.")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Capture from Camera"):
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            if ret and name:
                create_user_from_image(name, frame)
                st.success(f"User {name} added.")
                names_list, embeddings_list = load_user_db()
            else:
                st.error("Capture failed or name empty.")
    with col2:
        uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png"])
        if uploaded and name:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            create_user_from_image(name, img)
            st.success(f"User {name} added via upload.")
            names_list, embeddings_list = load_user_db()

elif mode == "Manage Users":
    st.header("Manage Users")
    users = get_users()
    if users:
        df = pd.DataFrame([{"Name":u.name, "Image":u.image_path} for u in users])
        st.dataframe(df)
        del_name = st.text_input("Enter exact name to delete")
        if st.button("Delete User"):
            delete_user(del_name)
            st.success(f"Deleted {del_name} if existed.")
            names_list, embeddings_list = load_user_db()
    else:
        st.info("No users present.")

elif mode == "Attendance":
    st.header("Attendance Records")
    rows = get_attendance()
    if rows:
        df = pd.DataFrame([{"Name":r.user_name, "Timestamp":r.timestamp} for r in rows])
        st.dataframe(df)
        # CSV export
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV", data=csv, file_name=f"attendance_{date.today().isoformat()}.csv", mime="text/csv")
    else:
        st.info("No attendance yet.")
