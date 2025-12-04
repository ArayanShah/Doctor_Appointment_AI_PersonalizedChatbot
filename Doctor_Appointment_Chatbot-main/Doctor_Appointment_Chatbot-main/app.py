from flask import Flask, render_template, request, jsonify
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage
import mysql.connector
import re
import random
import datetime
import json
import os

app = Flask(__name__)

# Gemini (LangChain) settings
MODEL = "gemini-2.0-flash"
llm = ChatGoogleGenerativeAI(
    model=MODEL,
    google_api_key=os.getenv("GOOGLE_API_KEY", "AIzaSyCdBwR5Nt8LFNKm0dzFrprak3Oh8UM9L6c"),
    temperature=0.3
)

# MySQL settings
db = mysql.connector.connect(
    host=os.getenv("MYSQL_HOST", "localhost"),
    user=os.getenv("MYSQL_USER", "root"),
    password=os.getenv("MYSQL_PASSWORD", "Arayan@143"),
    port=int(os.getenv("MYSQL_PORT", "3307")),
    database=os.getenv("MYSQL_DB", "hospital")
)

# Hospital Info
HOSPITAL_NAME = "Sawai Man Singh Hospital (SMS)"
HOSPITAL_LOCATION = "Jawahar Lal Nehru Marg, Ashok Nagar, Jaipur, Rajasthan 302001"
TODAY_DATE = datetime.date.today().strftime("%Y-%m-%d")

# In-memory chat history
chat_history = {}
user_language = {}
MAX_HISTORY = 50

# Initial Prompt
PROMPT = (
    f"You are a hospital appointment chatbot for {HOSPITAL_NAME}.\n"
    f"Today's date is {TODAY_DATE}. Always use this as current date.\n"
    "Steps:\n"
    "1. Collect step by step: patient name, patient age, phone number, symptoms, date (YYYY-MM-DD), time (HH:MM AM/PM).\n"
    "2. Rules: Sunday closed, timings 10:00–20:00, max 4 appointments per doctor per day.\n"
    "3. When all details are ready, output in this format:\n"
    "<BOOK_NOW>{\"name\":\"...\",\"age\":\"...\",\"phone\":\"...\",\"symptoms\":\"...\",\"date\":\"YYYY-MM-DD\",\"time\":\"HH:MM AM/PM\"}</BOOK_NOW>\n"
    "4. For booking status check, output:\n"
    "<CHECK_BOOKING>{\"booking_number\":\"APT123456\"}</CHECK_BOOKING>\n"
    "5. For booking cancellation, output:\n"
    "<CANCEL_BOOKING>{\"booking_number\":\"APT123456\"}</CANCEL_BOOKING>\n"
    "6. If user asks about hospital facilities or services, provide a detailed list of services and facilities available.\n"
    "7. If the user only says casual things like 'thanks', 'ok', 'hello', or 'bye', "
    "then just reply politely in the same language and DO NOT repeat booking details.\n"
    "Do not use emojis or bullet points."
)

# ---------------- Helpers ----------------
def generate_booking_number():
    return "APT" + str(random.randint(100000, 999999))

def parse_time_24h(time_text: str) -> str:
    ttxt = time_text.strip().lower()
    ttxt = re.sub(r"\s*baje.*", "", ttxt)  
    try_formats = ["%I:%M %p", "%I %p", "%I:%M", "%H:%M", "%I"]
    for fmt in try_formats:
        try:
            t = datetime.datetime.strptime(ttxt.upper(), fmt).time()
            return t.strftime("%H:%M")
        except:
            continue
    raise ValueError(f"Invalid time format: {time_text}")

def suggest_doctor(symptoms: str):
    cursor = db.cursor(dictionary=True)
    cursor.execute("SELECT ID, Name, Specialization FROM doctors")
    doctors = cursor.fetchall()

    mapping = {
        "fever": "General",
        "बुखार": "General",
        "child": "Pediatrics",
        "बच्चा": "Pediatrics",
        "cough": "ENT",
        "खांसी": "ENT",
        "bone": "Orthopedics",
        "हड्डी": "Orthopedics",
        "pregnancy": "Gynecology",
        "गर्भ": "Gynecology",
        "heart": "Cardiology",
        "दिल": "Cardiology",
        "skin": "Dermatology",
        "चर्म": "Dermatology",
    }

    for key, spec in mapping.items():
        if key.lower() in symptoms.lower():
            for doc in doctors:
                if doc["Specialization"].lower() == spec.lower():
                    return doc
    return doctors[0] if doctors else None

def save_appointment(patient_name: str, patient_age: int, phone: str, symptoms: str, date_str: str, time_24h: str, doctor_id: int) -> str:
    booking_no = generate_booking_number()
    cursor = db.cursor(dictionary=True)
    cursor.execute(
        """
        INSERT INTO appointments
        (booking_number, patient_name, patient_age, phone_number, symptoms, doctor_id, appointment_date, appointment_time)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (booking_no, patient_name, patient_age, phone, symptoms, doctor_id, date_str, time_24h),
    )
    db.commit()
    return booking_no

def get_appointment_by_booking(booking_no: str):
    cursor = db.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT a.booking_number, a.patient_name, a.patient_age, a.phone_number, a.symptoms,
               a.appointment_date, a.appointment_time,
               d.Name AS doctor_name, d.Specialization
        FROM appointments a
        LEFT JOIN doctors d ON d.ID = a.doctor_id
        WHERE a.booking_number=%s
        """,
        (booking_no,),
    )
    return cursor.fetchone()

def cancel_appointment(booking_no: str):
    cursor = db.cursor()
    cursor.execute("DELETE FROM appointments WHERE booking_number=%s", (booking_no,))
    db.commit()
    return cursor.rowcount > 0

def format_date(val):
    if isinstance(val, datetime.date):
        return val.strftime("%Y-%m-%d")
    return str(val)

def format_time(val):
    if isinstance(val, datetime.time):
        return val.strftime("%I:%M %p")
    if isinstance(val, str):
        try:
            return datetime.datetime.strptime(val, "%H:%M:%S").strftime("%I:%M %p")
        except:
            try:
                return datetime.datetime.strptime(val, "%H:%M").strftime("%I:%M %p")
            except:
                return val
    return str(val)

def get_weekday_from_date(date_val):
    if isinstance(date_val, datetime.date):
        return date_val.strftime("%A")
    if isinstance(date_val, str):
        try:
            return datetime.datetime.strptime(date_val, "%Y-%m-%d").strftime("%A")
        except:
            return ""
    return ""

# LangChain LLM Wrapper
def call_llm(messages):
    lc_messages = []
    for m in messages:
        if m["role"] == "system":
            lc_messages.append(SystemMessage(content=m["content"]))
        elif m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        else:
            lc_messages.append(AIMessage(content=m["content"]))
    response = llm.invoke(lc_messages)
    return response.content

# ---------------- Routes ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_msg = data.get("message", "").strip()
    sid = "web_user"

    if sid not in chat_history:
        chat_history[sid] = [{"role": "system", "content": PROMPT}]
        user_language[sid] = None
        welcome = (
            f"Welcome to {HOSPITAL_NAME}!\n"
            f"We are here to help you with appointment booking.\n\n"
            f"Aap kis language me baat karna chahte hain? Hindi ya English?\n"
            f"(Which language do you prefer? Hindi or English?)"
        )
        return jsonify({"reply": welcome})

    if user_language[sid] is None:
        if "english" in user_msg.lower():
            user_language[sid] = "english"
            chat_history[sid].append({"role": "system", "content": "Please respond in English."})
        elif "hindi" in user_msg.lower():
            user_language[sid] = "hindi"
            chat_history[sid].append({"role": "system", "content": "Kripya Hindi me jawab dein."})

    chat_history[sid].append({"role": "user", "content": user_msg})
    if len(chat_history[sid]) > MAX_HISTORY:
        chat_history[sid] = chat_history[sid][-MAX_HISTORY:]

    try:
        llm_reply = call_llm(chat_history[sid])
    except Exception as e:
        return jsonify({"reply": f"API error: {e}"})

    # Handle special tags
    book_match = re.search(r"<BOOK_NOW>(.+)</BOOK_NOW>", llm_reply, flags=re.DOTALL)
    check_match = re.search(r"<CHECK_BOOKING>(.+)</CHECK_BOOKING>", llm_reply, flags=re.DOTALL)
    cancel_match = re.search(r"<CANCEL_BOOKING>(.+)</CANCEL_BOOKING>", llm_reply, flags=re.DOTALL)

    if check_match:
        try:
            payload = json.loads(check_match.group(1))
            booking_no = payload.get("booking_number", "").strip().upper()
            rec = get_appointment_by_booking(booking_no)
            if not rec:
                return jsonify({"reply": f"Booking number {booking_no} not found."})
            date_str = format_date(rec["appointment_date"])
            time_str = format_time(rec["appointment_time"])
            weekday = get_weekday_from_date(rec["appointment_date"])
            reply = (
                f"Hospital: {HOSPITAL_NAME}\n"
                f"Location: {HOSPITAL_LOCATION}\n\n"
                f"Booking Status (#{rec['booking_number']}):\n"
                f"Patient: {rec['patient_name']}, Age: {rec['patient_age']}\n"
                f"Phone: {rec['phone_number']}\n"
                f"Doctor: {rec['doctor_name']} ({rec['Specialization']})\n"
                f"Date: {date_str} ({weekday})\n"
                f"Time: {time_str}\n"
                f"Symptoms: {rec['symptoms']}"
            )
            return jsonify({"reply": reply})
        except Exception as e:
            return jsonify({"reply": f"Booking check error: {e}"})

    if cancel_match:
        try:
            payload = json.loads(cancel_match.group(1))
            booking_no = payload.get("booking_number", "").strip().upper()
            if not booking_no:
                return jsonify({"reply": "Please provide a valid booking number."})

            success = cancel_appointment(booking_no)
            if not success:
                return jsonify({"reply": f"Booking number {booking_no} not found or already cancelled."})

            return jsonify({"reply": f"Booking {booking_no} has been successfully cancelled at {HOSPITAL_NAME}."})
        except Exception as e:
            return jsonify({"reply": f"Cancellation error: {e}"})

    if book_match:
        try:
            payload = json.loads(book_match.group(1))
            name = payload.get("name", "").strip()
            age = payload.get("age", "").strip()
            phone = payload.get("phone", "").strip()
            symptoms = payload.get("symptoms", "").strip()
            date_str = payload.get("date", "").strip()
            time_in = payload.get("time", "").strip()

            if not (name and age and phone and symptoms and date_str and time_in):
                return jsonify({"reply": "Details missing. Please provide name, age, phone, symptoms, date, and time."})

            if not re.fullmatch(r"\d{10}", phone):
                return jsonify({"reply": "Please provide a valid 10-digit phone number."})

            booking_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
            today = datetime.date.today()
            if booking_date < today:
                return jsonify({"reply": "Past date booking not allowed."})
            if booking_date.weekday() == 6:
                return jsonify({"reply": "Hospital is closed on Sunday."})

            time_24h = parse_time_24h(time_in)
            if not (datetime.time(10, 0) <= datetime.datetime.strptime(time_24h, "%H:%M").time() <= datetime.time(20, 0)):
                return jsonify({"reply": "Hospital timings are 10:00–20:00."})

            doc = suggest_doctor(symptoms)
            if not doc:
                return jsonify({"reply": "No suitable doctor available for the given symptoms."})

            booking_no = save_appointment(name, age, phone, symptoms, date_str, time_24h, doc["ID"])
            display_time = datetime.datetime.strptime(time_24h, "%H:%M").strftime("%I:%M %p")
            weekday = get_weekday_from_date(date_str)
            confirm = (
                f"Hospital: {HOSPITAL_NAME}\n"
                f"Location: {HOSPITAL_LOCATION}\n\n"
                f"Appointment booked!\n"
                f"Booking No: {booking_no}\n"
                f"Patient: {name}, Age: {age}\n"
                f"Phone: {phone}\n"
                f"Doctor: {doc['Name']} ({doc['Specialization']})\n"
                f"Date: {date_str} ({weekday})\n"
                f"Time: {display_time}"
            )
            return jsonify({"reply": confirm})
        except Exception as e:
            return jsonify({"reply": f"Booking error: {e}"})

    # Default reply
    chat_history[sid].append({"role": "assistant", "content": llm_reply})
    return jsonify({"reply": llm_reply})

# Run app
if __name__ == "__main__":
    app.run(debug=True)
