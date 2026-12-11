
import streamlit as st
import pandas as pd
import sqlite3
import hashlib
import joblib
import json
import uuid
import os
from datetime import datetime

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="MediShield",
    page_icon="🏥",
    layout="wide"
)

DB_NAME = "medishield.db"
MODEL_PATH = "MediShield_Final_Model.pkl"
ADMIN_PASSWORD = os.getenv("MEDISHIELD_ADMIN_PASSWORD", "admin123")

FEATURES = ["HR (BPM)", "RESP (BPM)", "SpO2 (%)", "TEMP (*C)"]

# ---------------- DATABASE ----------------

def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                pin_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS readings (
                reading_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                heart_rate REAL,
                respiration REAL,
                spo2 REAL,
                temperature REAL,
                prediction TEXT,
                created_at TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS records (
                record_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                original_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                description TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def add_event(patient_id, description):
    with get_connection() as conn:
        previous = conn.execute(
            "SELECT event_hash FROM events ORDER BY rowid DESC LIMIT 1"
        ).fetchone()

        previous_hash = previous[0] if previous else "GENESIS"

        created_at = datetime.now().isoformat(timespec="seconds")
        event_id = str(uuid.uuid4())

        content = (
            event_id + patient_id + description
            + previous_hash + created_at
        )

        event_hash = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        conn.execute("""
            INSERT INTO events
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            event_id, patient_id, description,
            previous_hash, event_hash, created_at
        ))

def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

initialize_database()

# ---------------- LOAD ML MODEL ----------------

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

# ---------------- HELPER FUNCTIONS ----------------

def get_patient(patient_id):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?",
            (patient_id,)
        ).fetchone()

def verify_event_chain():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT event_id, patient_id, description,
                   previous_hash, event_hash, created_at
            FROM events ORDER BY rowid
        """).fetchall()

    previous_hash = "GENESIS"

    for row in rows:
        event_id, patient_id, description, old_hash, saved_hash, created_at = row

        if old_hash != previous_hash:
            return False

        content = (
            event_id + patient_id + description
            + old_hash + created_at
        )

        calculated_hash = hash_text(content)

        if calculated_hash != saved_hash:
            return False

        previous_hash = saved_hash

    return True

def predict_health(hr, resp, spo2, temp):
    if model is None:
        raise FileNotFoundError(
            "The trained model file is missing from the repository."
        )

    values = [hr, resp, spo2, temp]

    if hasattr(model, "feature_names_in_"):
        names = list(model.feature_names_in_)
        normalized = {
            name.strip().lower(): value
            for name, value in zip(FEATURES, values)
        }
        row = pd.DataFrame([[
            normalized.get(name.strip().lower(), values[i])
            for i, name in enumerate(names)
        ]], columns=names)
        prediction = model.predict(row)[0]
    else:
        prediction = model.predict([values])[0]

    return str(prediction)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏥 MediShield")
page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Patient Registration",
        "Patient Login",
        "Health Monitoring",
        "Medical Record Integrity",
        "Administrator Dashboard"
    ]
)

# ---------------- HOME ----------------

if page == "Home":
    st.title("MediShield – Patient Health Monitoring System")
    st.write(
        "An ML-based patient monitoring and medical record "
        "integrity verification prototype."
    )

    st.subheader("Project Implementations")

    st.markdown("""
    **1. Patient Identity Verification and Monitoring**
    - Patient registration and unique ID
    - Patient identity verification
    - ML-based health condition prediction
    - Abnormal reading alerts

    **2. Medical Record Integrity Verification**
    - SHA-256 record hashing
    - Original hash storage
    - Medical record modification detection

    **3. Verified Patient Care and Tamper-Evident History**
    - Administrator alert acknowledgement
    - Follow-up reading verification
    - Unresolved alert escalation
    - Hash-linked event history
    """)

    if model is None:
        st.error("ML model not found. Add MediShield_Final_Model.pkl to the repository.")
    else:
        st.success("Trained ML model loaded successfully.")

# ---------------- PATIENT REGISTRATION ----------------

elif page == "Patient Registration":
    st.title("Patient Registration")

    with st.form("registration_form"):
        name = st.text_input("Patient name")
        pin = st.text_input("Create a 4-digit PIN", type="password")
        confirm_pin = st.text_input("Confirm PIN", type="password")
        submitted = st.form_submit_button("Register")

    if submitted:
        if not name.strip():
            st.error("Enter the patient's name.")
        elif not pin.isdigit() or len(pin) != 4:
            st.error("PIN must contain exactly 4 digits.")
        elif pin != confirm_pin:
            st.error("PINs do not match.")
        else:
            patient_id = "MED" + uuid.uuid4().hex[:8].upper()
            pin_hash = hash_text(pin)

            try:
                with get_connection() as conn:
                    conn.execute("""
                        INSERT INTO patients
                        VALUES (?, ?, ?, ?)
                    """, (
                        patient_id, name.strip(), pin_hash,
                        datetime.now().isoformat(timespec="seconds")
                    ))

                add_event(patient_id, "Patient registered")
                st.success("Registration successful!")
                st.write("Your unique Patient ID:")
                st.code(patient_id)
                st.warning("Save this ID. You need it to log in.")

            except sqlite3.Error:
                st.error("Registration could not be completed.")

# ---------------- PATIENT LOGIN ----------------

elif page == "Patient Login":
    st.title("Patient Identity Verification")

    with st.form("login_form"):
        patient_id = st.text_input("Patient ID").strip().upper()
        pin = st.text_input("4-digit PIN", type="password")
        submitted = st.form_submit_button("Verify Identity")

    if submitted:
        patient = get_patient(patient_id)

        if patient and patient[2] == hash_text(pin):
            st.session_state["patient_id"] = patient_id
            st.success(f"Identity verified. Welcome, {patient[1]}!")
        else:
            st.error("Invalid Patient ID or PIN.")

    if st.session_state.get("patient_id"):
        st.info("Currently logged in as: " + st.session_state["patient_id"])
        if st.button("Log out"):
            st.session_state.pop("patient_id", None)
            st.rerun()

# ---------------- HEALTH MONITORING ----------------

elif page == "Health Monitoring":
    st.title("Patient Health Monitoring")

    patient_id = st.session_state.get("patient_id")

    if not patient_id:
        st.warning("Please verify your identity using Patient Login first.")
    else:
        st.write("Patient ID:", patient_id)

        with st.form("health_form"):
            hr = st.number_input("Heart Rate (BPM)", 20.0, 250.0, 75.0)
            resp = st.number_input("Respiration Rate (BPM)", 1.0, 100.0, 18.0)
            spo2 = st.number_input("SpO2 (%)", 50.0, 100.0, 98.0)
            temp = st.number_input("Temperature (°C)", 20.0, 45.0, 37.0)

            submitted = st.form_submit_button("Analyze Health Reading")

        if submitted:
            try:
                prediction = predict_health(hr, resp, spo2, temp)
                reading_id = str(uuid.uuid4())
                created_at = datetime.now().isoformat(timespec="seconds")

                with get_connection() as conn:
                    conn.execute("""
                        INSERT INTO readings
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        reading_id, patient_id, hr, resp,
                        spo2, temp, prediction, created_at
                    ))

                    if prediction.strip().lower() == "abnormal":
                        conn.execute("""
                            INSERT INTO alerts
                            VALUES (?, ?, ?, ?, ?)
                        """, (
                            str(uuid.uuid4()), patient_id,
                            "ML model flagged a reading as abnormal.",
                            "Pending", created_at
                        ))

                add_event(
                    patient_id,
                    "Health reading analyzed: " + prediction
                )

                st.subheader("ML Prediction")
                if prediction.strip().lower() == "abnormal":
                    st.error("Alert: The model classified this reading as Abnormal.")
                else:
                    st.success("The model classified this reading as Normal.")

                st.caption(
                    "This is a prototype prediction, not a medical diagnosis. "
                    "Seek professional medical advice for concerning readings."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        with get_connection() as conn:
            history = pd.read_sql_query(
                "SELECT heart_rate, respiration, spo2, temperature, "
                "prediction, created_at FROM readings "
                "WHERE patient_id = ? ORDER BY created_at DESC",
                conn, params=(patient_id,)
            )

        st.subheader("Patient Reading History")
        st.dataframe(history, use_container_width=True)

# ---------------- MEDICAL RECORD INTEGRITY ----------------

elif page == "Medical Record Integrity":
    st.title("Medical Record Integrity Verification")

    patient_id = st.session_state.get("patient_id")

    if not patient_id:
        st.warning("Please log in as a patient first.")
    else:
        st.write("Patient ID:", patient_id)

        uploaded_file = st.file_uploader(
            "Upload a medical record",
            type=["pdf", "txt", "csv", "png", "jpg", "jpeg"]
        )

        if uploaded_file:
            file_bytes = uploaded_file.getvalue()
            current_hash = hashlib.sha256(file_bytes).hexdigest()

            st.write("SHA-256 hash of uploaded file:")
            st.code(current_hash)

            if st.button("Store Original Record Hash"):
                record_id = str(uuid.uuid4())

                with get_connection() as conn:
                    conn.execute("""
                        INSERT INTO records
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        record_id, patient_id,
                        uploaded_file.name, current_hash,
                        datetime.now().isoformat(timespec="seconds")
                    ))

                add_event(patient_id, "Original medical record hash stored")
                st.success("Original hash stored successfully.")

            if st.button("Verify Uploaded Record"):
                with get_connection() as conn:
                    saved = conn.execute("""
                        SELECT original_hash FROM records
                        WHERE patient_id = ? AND filename = ?
                        ORDER BY created_at DESC LIMIT 1
                    """, (patient_id, uploaded_file.name)).fetchone()

                if saved and saved[0] == current_hash:
                    st.success("Verified – No change detected.")
                elif saved:
                    st.error("Potentially Tampered – Hash mismatch detected.")
                else:
                    st.warning("No original hash found for this filename.")

# ---------------- ADMINISTRATOR DASHBOARD ----------------

elif page == "Administrator Dashboard":
    st.title("Administrator Dashboard")

    admin_password = st.text_input(
        "Administrator password", type="password"
    )

    if admin_password != ADMIN_PASSWORD:
        st.warning("Enter the administrator password to continue.")
    else:
        st.success("Administrator access granted.")

        with get_connection() as conn:
            alerts = pd.read_sql_query("""
                SELECT alert_id, patient_id, message, status, created_at
                FROM alerts ORDER BY created_at DESC
            """, conn)

        st.subheader("Patient Health Alerts")

        if alerts.empty:
            st.info("No health alerts available.")
        else:
            st.dataframe(alerts, use_container_width=True)

            selected_alert = st.selectbox(
                "Select alert",
                alerts["alert_id"].tolist()
            )

            if st.button("Acknowledge Selected Alert"):
                with get_connection() as conn:
                    alert = conn.execute("""
                        SELECT patient_id FROM alerts WHERE alert_id = ?
                    """, (selected_alert,)).fetchone()

                    if alert:
                        conn.execute("""
                            UPDATE alerts SET status = 'Acknowledged'
                            WHERE alert_id = ?
                        """, (selected_alert,))

                        add_event(
                            alert[0],
                            "Administrator acknowledged health alert"
                        )
                        st.success("Alert acknowledged.")
                        st.rerun()

            if st.button("Escalate Selected Alert"):
                with get_connection() as conn:
                    alert = conn.execute("""
                        SELECT patient_id FROM alerts WHERE alert_id = ?
                    """, (selected_alert,)).fetchone()

                    if alert:
                        conn.execute("""
                            UPDATE alerts SET status = 'Escalated'
                            WHERE alert_id = ?
                        """, (selected_alert,))

                        add_event(
                            alert[0],
                            "Unresolved health alert escalated by administrator"
                        )
                        st.warning("Alert escalated.")
                        st.rerun()

        st.subheader("Follow-up Reading Verification")

        followup_patient = st.text_input("Enter Patient ID for follow-up")
        if st.button("Verify Latest Follow-up Reading"):
            with get_connection() as conn:
                latest = conn.execute("""
                    SELECT prediction FROM readings
                    WHERE patient_id = ?
                    ORDER BY created_at DESC LIMIT 1
                """, (followup_patient.strip().upper(),)).fetchone()

            if latest:
                st.write("Latest ML result:", latest[0])
                add_event(
                    followup_patient.strip().upper(),
                    "Administrator checked latest follow-up reading"
                )
            else:
                st.warning("No reading found for this patient.")

        st.subheader("Tamper-Evident Patient-Care History")

        with get_connection() as conn:
            events = pd.read_sql_query("""
                SELECT patient_id, description, previous_hash,
                       event_hash, created_at
                FROM events ORDER BY rowid DESC
            """, conn)

        st.dataframe(events, use_container_width=True)

        if st.button("Verify Event History"):
            if verify_event_chain():
                st.success("Event history verified. No hash-chain changes detected.")
            else:
                st.error("Hash-chain mismatch detected. History may have been modified.")

st.sidebar.caption("MediShield MCA Project Prototype")
