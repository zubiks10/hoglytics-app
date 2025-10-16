import streamlit as st
import pandas as pd
import plotly.express as px
import sqlite3
import os
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import numpy as np
from streamlit_autorefresh import st_autorefresh
import warnings
import cv2
from ultralytics import YOLO

warnings.filterwarnings("ignore", message=".*The keyword arguments have been deprecated.*")

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="Hoglytics Executive Dashboard", layout="wide")

# -------------------------
# SESSION DEFAULTS
# -------------------------
for key, default in [
    ("logged_in", False),
    ("user_email", ""),
    ("user_role", ""),
    ("show_login_popup", False),
    ("chat_history", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# -------------------------
# USERS & DB SETUP
# -------------------------
USERS = {
    "admin@hoglytics.com": {"password": "admin123", "role": "root"},
    "viewer@hoglytics.com": {"password": "viewer123", "role": "viewer"}
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "hoglytics.db")
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cur = conn.cursor()

# -------------------------
# TABLES
# -------------------------
cur.execute("""CREATE TABLE IF NOT EXISTS MalePiglets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    barcode TEXT UNIQUE,
    birth_date DATE,
    breed TEXT,
    pen_id REAL,
    weight REAL,
    health_status TEXT,
    mother_id TEXT,
    father_id TEXT,
    location TEXT,
    notes TEXT
)""")
cur.execute("""CREATE TABLE IF NOT EXISTS FemalePiglets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    barcode TEXT UNIQUE,
    birth_date DATE,
    breed TEXT,
    pen_id REAL,
    weight REAL,
    health_status TEXT,
    mother_id TEXT,
    father_id TEXT,
    location TEXT,
    notes TEXT
)""")
cur.execute("""CREATE TABLE IF NOT EXISTS AdminLogs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    admin_name TEXT,
    action TEXT,
    details TEXT
)""")
cur.execute("""CREATE TABLE IF NOT EXISTS Subscribers (
    email TEXT PRIMARY KEY,
    password TEXT,
    farm_name TEXT,
    role TEXT DEFAULT 'subscriber'
)""")
conn.commit()

# -------------------------
# HELPERS
# -------------------------
def log_action(user_email, action, details=""):
    cur.execute("INSERT INTO AdminLogs (admin_name, action, details) VALUES (?,?,?)",
                (user_email, action, details))
    conn.commit()

def verify_credentials(email, password):
    # Check in USERS first
    if email in USERS and USERS[email]["password"] == password:
        return True
    # Check in Subscribers table
    cur.execute("SELECT password FROM Subscribers WHERE email=?", (email,))
    row = cur.fetchone()
    if row and row[0] == password:
        return True
    return False

def get_user_role(email):
    if email in USERS:
        return USERS[email]["role"]
    cur.execute("SELECT role FROM Subscribers WHERE email=?", (email,))
    row = cur.fetchone()
    return row[0] if row else "viewer"

def load_all_piglets():
    df_m = pd.read_sql("SELECT * FROM MalePiglets", conn)
    df_m["gender"] = "Male"
    df_f = pd.read_sql("SELECT * FROM FemalePiglets", conn)
    df_f["gender"] = "Female"
    df = pd.concat([df_m, df_f], ignore_index=True) if not df_m.empty or not df_f.empty else pd.DataFrame()
    df["birth_date"] = pd.to_datetime(df.get("birth_date", []), errors="coerce")
    return df

def card(c, t, v, c1, c2, e, selected=False):
    style = "border: 3px solid #FFD700;" if selected else ""
    c.markdown(f"""
    <div style='background: linear-gradient(135deg,{c1},{c2});
                padding:15px; border-radius:12px; text-align:center; color:white; font-weight:700; {style}'>
        <h4>{e} {t}</h4>
        <h3>{v}</h3>
    </div>
    """, unsafe_allow_html=True)

def get_bot_response(user_input: str) -> str:
    user_input = user_input.lower()
    if "login" in user_input:
        return "To log in, use your Hoglytics credentials."
    elif "add" in user_input or "piglet" in user_input:
        return "Go to ➕ Add Pig tab and fill out the details."
    elif "ai" in user_input or "prediction" in user_input:
        return "AI prediction estimates piglet weight using Linear Regression."
    elif "camera" in user_input or "yolo" in user_input:
        return "In 🎥 Live Detection, turn the camera ON to detect sick pigs."
    elif "admin" in user_input or "logs" in user_input:
        return "Admins can view and manage logs in 🛠 Admin Panel."
    elif "logout" in user_input:
        return "Click Logout in the sidebar to end your session safely."
    else:
        return "I'm not sure about that 🤔."

# -------------------------
# LOGIN
# -------------------------
def show_login():
    st.markdown("### Hoglytics Login")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if verify_credentials(email, password):
            st.session_state.user_email = email
            st.session_state.user_role = get_user_role(email)
            st.session_state.logged_in = True
            st.session_state.show_login_popup = True
            log_action(email, "LOGIN", "success")
        else:
            st.error("Invalid credentials.")
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    if col1.button("Quick Viewer Login"):
        st.session_state.user_email = "viewer@hoglytics.com"
        st.session_state.user_role = "viewer"
        st.session_state.logged_in = True
        st.session_state.show_login_popup = True
        log_action("viewer@hoglytics.com", "LOGIN", "quick viewer login")
    if col2.button("Quick Root Login"):
        st.session_state.user_email = "admin@hoglytics.com"
        st.session_state.user_role = "root"
        st.session_state.logged_in = True
        st.session_state.show_login_popup = True
        log_action("admin@hoglytics.com", "LOGIN", "quick root login")

# -------------------------
# DASHBOARD
# -------------------------
def show_dashboard():
    st.markdown(
        "<h1 style='text-align:center; color:#00BFFF;'>Hoglytics Monitoring Dashboard</h1>",
        unsafe_allow_html=True
    )

    if st.session_state.show_login_popup:
        st.success(f"Welcome {st.session_state.user_email}!")
        st.session_state.show_login_popup = False

    st.sidebar.success(f"Logged in as {st.session_state.user_email} ({st.session_state.user_role})")
    if st.sidebar.button("Logout"):
        log_action(st.session_state.user_email, "LOGOUT")
        st.session_state.logged_in = False
        st.session_state.user_email = ""
        st.session_state.user_role = ""
        return

    # Sidebar filters
    gender_filter = st.sidebar.selectbox("Filter by Gender", ["All", "Male", "Female"])
    breed_filter = st.sidebar.selectbox(
        "Filter by Breed",
        ["All","Berkshire","Chester White","Duroc","Hampshire","Landrace","Large Black","Pietrain","Tamworth","Yorkshire"]
    )
    sick_threshold = st.sidebar.slider("Sick Alert (%)", 0, 100, 20)
    refresh_rate = st.sidebar.slider("Auto-Refresh (sec)", 1, 10, 5)
    st_autorefresh(interval=refresh_rate * 1000, key="auto_refresh")

    # Load data
    piglets_df = load_all_piglets()
    if gender_filter != "All":
        piglets_df = piglets_df[piglets_df["gender"] == gender_filter]
    if breed_filter != "All":
        piglets_df = piglets_df[piglets_df["breed"] == breed_filter]

    tabs = st.tabs([
        "🏠 Dashboard",
        "📊 Piglet Records",
        "📈 AI Prediction",
        "🎥 Live Detection",
        "🛠 Admin",
        "➕ Add Pig",
        "💬 Chatbot"
    ])

    # ---------------- TAB 1: Dashboard KPIs ----------------
    selected_card = st.session_state.get("selected_card", None)
    with tabs[0]:
        st.markdown("### Executive KPIs")
        total = len(piglets_df)
        healthy = len(piglets_df[piglets_df["health_status"]=="Healthy"])
        sick = len(piglets_df[piglets_df["health_status"]=="Sick"])
        avg_weight = round(piglets_df["weight"].mean(),2) if not piglets_df.empty else 0
        sick_pct = round(sick / total *100 if total>0 else 0,2)
        col1, col2, col3, col4, col5 = st.columns(5)
        # Cards with selectable logic
        if col1.button("Total Piglets"): st.session_state.selected_card = "total"
        if col2.button("Healthy %"): st.session_state.selected_card = "healthy"
        if col3.button("Sick %"): st.session_state.selected_card = "sick"
        if col4.button("Avg Weight"): st.session_state.selected_card = "avg"
        if col5.button("Sick Count"): st.session_state.selected_card = "sick_count"

        card(col1,"Total Piglets",total,"#00BFFF","#1E90FF","🐖", selected=(selected_card=="total"))
        card(col2,"Healthy %",f"{round(healthy/total*100 if total>0 else 0,1)}%","#32CD32","#00FF7F","💚", selected=(selected_card=="healthy"))
        card(col3,"Sick %",f"{sick_pct}%","#FF6347","#FF4500","🩸", selected=(selected_card=="sick"))
        card(col4,"Avg Weight",avg_weight,"#FFD700","#FFA500","⚖️", selected=(selected_card=="avg"))
        card(col5,"Sick Count",sick,"#FF69B4","#FF1493","🐷", selected=(selected_card=="sick_count"))

        if sick_pct >= sick_threshold:
            st.warning(f"⚠️ Sick rate {sick_pct}% exceeds threshold of {sick_threshold}%!")
        if not piglets_df.empty:
            fig_pie = px.pie(piglets_df, names="health_status", title="Health Status Breakdown", hole=0.4)
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig_pie, use_container_width=True)

    # ---------------- TAB 2: Piglet Records ----------------
    with tabs[1]:
        st.markdown("### Piglet Records")
        st.dataframe(piglets_df, use_container_width=True) if not piglets_df.empty else st.info("No piglets found.")

    # ---------------- TAB 3: AI Prediction ----------------
    with tabs[2]:
        st.markdown("### AI Prediction: Weight, Feed, Water, Alerts & Herd Totals")
        if len(piglets_df) > 5:
            piglets_df["age_days"] = (pd.Timestamp.now() - piglets_df["birth_date"]).dt.days
            df_model = piglets_df.dropna(subset=["age_days","weight"])
            if len(df_model) >= 5:
                X = df_model[["age_days"]]
                y = df_model["weight"]
                poly = PolynomialFeatures(degree=2)
                X_poly = poly.fit_transform(X)
                weight_model = LinearRegression().fit(X_poly, y)

                future_age = st.number_input(
                    "Enter future age in days for prediction:",
                    min_value=int(df_model["age_days"].min()),
                    max_value=200,
                    value=60,
                    step=1
                )
                weight_threshold = st.number_input("Weight alert threshold (kg)", value=35.0)
                feed_threshold = st.number_input("Daily feed alert threshold (kg/day)", value=3.0)
                water_threshold = st.number_input("Daily water alert threshold (L/day)", value=5.0)

                results, alerts, daily_records = [], [], []

                for idx, row in df_model.iterrows():
                    current_age = row["age_days"]
                    if pd.isna(current_age) or future_age < current_age:
                        continue
                    current_age = int(current_age)
                    days_array = np.arange(current_age, future_age + 1).reshape(-1, 1)
                    days_poly = poly.transform(days_array)
                    weight_preds = weight_model.predict(days_poly)
                    feed_preds = 0.05*weight_preds + 0.002*(weight_preds**2)
                    water_preds = 0.08*weight_preds + 0.5*feed_preds + 0.001*(weight_preds**2)
                    cumulative_feed = np.cumsum(feed_preds)
                    cumulative_water = np.cumsum(water_preds)
                    piglet_id = row["barcode"] if "barcode" in row else idx
                    results.append({
                        "Piglet ID": piglet_id,
                        "Current Age": current_age,
                        "Predicted Weight": weight_preds[-1],
                        "Daily Feed": feed_preds[-1],
                        "Daily Water": water_preds[-1],
                        "Cumulative Feed": cumulative_feed[-1],
                        "Cumulative Water": cumulative_water[-1]
                    })
                    piglet_alerts = []
                    if weight_preds[-1] > weight_threshold:
                        piglet_alerts.append(f"Weight > {weight_threshold} kg")
                    if feed_preds[-1] > feed_threshold:
                        piglet_alerts.append(f"Feed > {feed_threshold} kg/day")
                    if water_preds[-1] > water_threshold:
                        piglet_alerts.append(f"Water > {water_threshold} L/day")
                    alerts.append(", ".join(piglet_alerts) if piglet_alerts else "OK")
                    daily_records.append(pd.DataFrame({
                        "Piglet ID": piglet_id,
                        "Day": np.arange(current_age, future_age+1),
                        "Weight": weight_preds,
                        "Feed": feed_preds,
                        "Water": water_preds
                    }))

                pred_df = pd.DataFrame(results)
                pred_df["Alerts"] = alerts
                st.markdown("#### Individual Piglet Predictions")
                st.dataframe(pred_df.style.apply(
                    lambda x: ['background-color: #ffcccc' if '>' in str(val) else '' for val in x], axis=1
                ))
                total_feed = pred_df["Cumulative Feed"].sum()
                total_water = pred_df["Cumulative Water"].sum()
                st.markdown("#### Herd Totals")
                st.markdown(f"**Total Cumulative Feed for Herd:** {total_feed:.2f} kg")
                st.markdown(f"**Total Cumulative Water for Herd:** {total_water:.2f} L")
                if st.checkbox("Show Average Daily Herd Progression"):
                    combined_daily = pd.concat(daily_records)
                    avg_daily = combined_daily.groupby("Day")[["Weight","Feed","Water"]].mean().reset_index()
                    fig = px.line(avg_daily, x="Day", y=["Weight","Feed","Water"], markers=True,
                                  labels={"value":"Average","variable":"Metric"}, title="Average Daily Herd Progression")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Insufficient valid data for prediction.")
        else:
            st.info("Not enough records for AI prediction.")

    # ---------------- TAB 4: Live Detection ----------------
    with tabs[3]:
        st.markdown("### 🎥 Live Sick Pig Detection")
        camera_on = st.checkbox("Turn Camera ON")
        camera_feed = st.empty()
        trend_chart = st.empty()
        if camera_on:
            model_path = "sick_pig_model.pt"
            yolo_model = YOLO(model_path) if os.path.exists(model_path) else YOLO("yolov8n.pt")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Camera not detected")
            else:
                flash = True
                sick_history, timestamps = [], []
                stop_button = st.button("🛑 Stop Camera")
                while camera_on and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Camera feed error")
                        break
                    results = yolo_model(frame)[0]
                    annotated_frame = results.plot()
                    current_sick = 0
                    for box, cls_name, conf in zip(results.boxes.xyxy, results.names.values(), results.boxes.conf):
                        x1,y1,x2,y2 = map(int, box)
                        color = (0,255,255) if (cls_name.lower()=="sick" and flash) else (0,200,0)
                        cv2.rectangle(annotated_frame,(x1,y1),(x2,y2),color,3)
                        if cls_name.lower()=="sick":
                            current_sick +=1
                    flash = not flash
                    camera_feed.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
                    timestamps.append(datetime.now())
                    sick_history.append(current_sick)
                    trend_df = pd.DataFrame({"Time":timestamps,"Sick Count":sick_history})
                    trend_fig = px.line(trend_df, x="Time", y="Sick Count", markers=True)
                    trend_fig.update_layout(plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', font=dict(color='white'))
                    trend_chart.plotly_chart(trend_fig, use_container_width=True)
                    if stop_button or cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                cap.release()
                cv2.destroyAllWindows()

    # ---------------- TAB 5: Admin ----------------
    with tabs[4]:
        st.markdown("### 🛠 Admin Panel")
        if st.session_state.user_role == "root":
            logs_df = pd.read_sql("SELECT * FROM AdminLogs ORDER BY timestamp DESC", conn)
            st.subheader("Admin Logs")
            st.dataframe(logs_df, use_container_width=True)
            if st.button("Clear All Logs"):
                cur.execute("DELETE FROM AdminLogs")
                conn.commit()
                st.success("Logs cleared successfully.")
            st.markdown("---")
            st.markdown("### Manage Subscribers")
            sub_action = st.radio("Subscriber Action", ["Add Subscriber", "Update Subscriber", "Delete Subscriber", "View Subscribers"])
            sub_email = st.text_input("Subscriber Email", key="sub_email")
            sub_password = st.text_input("Subscriber Password", type="password", key="sub_pass")
            sub_farm = st.text_input("Farm Name", key="sub_farm")
            if sub_action == "Add Subscriber" and st.button("Add Subscriber"):
                try:
                    cur.execute("INSERT INTO Subscribers (email,password,farm_name) VALUES (?,?,?)",
                                (sub_email, sub_password, sub_farm))
                    conn.commit()
                    st.success(f"Subscriber {sub_email} added successfully")
                    log_action(st.session_state.user_email, "ADD_SUBSCRIBER", sub_email)
                except sqlite3.IntegrityError:
                    st.error("Subscriber with this email already exists.")
            if sub_action == "Update Subscriber" and st.button("Update Subscriber"):
                cur.execute("UPDATE Subscribers SET password=?, farm_name=? WHERE email=?",
                            (sub_password, sub_farm, sub_email))
                conn.commit()
                st.success(f"Subscriber {sub_email} updated successfully")
                log_action(st.session_state.user_email, "UPDATE_SUBSCRIBER", sub_email)
            if sub_action == "Delete Subscriber" and st.button("Delete Subscriber"):
                cur.execute("DELETE FROM Subscribers WHERE email=?", (sub_email,))
                conn.commit()
                st.success(f"Subscriber {sub_email} deleted")
                log_action(st.session_state.user_email, "DELETE_SUBSCRIBER", sub_email)
            if sub_action == "View Subscribers":
                subs_df = pd.read_sql("SELECT email, farm_name, role FROM Subscribers", conn)
                st.dataframe(subs_df, use_container_width=True)
        else:
            st.warning("Only admins can view logs and manage subscribers.")

    # ---------------- TAB 6: Add / Update / Delete Piglet ----------------
    with tabs[5]:
        st.markdown("### ➕ Add / Update / Delete Piglet")
        if st.session_state.user_role not in ["root", "subscriber"]:
            st.info("Viewers cannot modify piglet records.")
        else:
            action = st.radio("Action", ["Add Piglet", "Update Piglet", "Delete Piglet"])
            piglets_df = load_all_piglets()
            if st.session_state.user_role == "subscriber":
                cur.execute("SELECT farm_name FROM Subscribers WHERE email=?", (st.session_state.user_email,))
                farm_name_row = cur.fetchone()
                if farm_name_row:
                    farm_name = farm_name_row[0]
                    piglets_df = piglets_df[piglets_df["location"] == farm_name]

            gender = st.selectbox("Gender", ["Male", "Female"], key="add_gender")
            barcode = st.text_input("Barcode")
            breed = st.selectbox("Breed", ["Landrace","Yorkshire","Duroc","Berkshire","Chester White","Hampshire","Large Black","Pietrain","Tamworth"])
            birth_date = st.date_input("Birth Date")
            pen_id = st.number_input("Pen ID", min_value=0)
            weight = st.number_input("Weight", min_value=0.0, format="%.2f")
            health_status = st.selectbox("Health Status", ["Healthy","Sick"])
            mother_id = st.text_input("Mother ID")
            father_id = st.text_input("Father ID")
            location = st.text_input("Location")
            notes = st.text_area("Notes")

            if action == "Add Piglet" and st.button("Add Piglet"):
                table = "MalePiglets" if gender == "Male" else "FemalePiglets"
                cur.execute(f"""INSERT INTO {table} 
                                (barcode,birth_date,breed,pen_id,weight,health_status,mother_id,father_id,location,notes) 
                                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                            (barcode,birth_date,breed,pen_id,weight,health_status,mother_id,father_id,location,notes))
                conn.commit()
                st.success("Piglet added successfully")
                log_action(st.session_state.user_email, "ADD_PIGLET", barcode)

            if action == "Delete Piglet" and st.button("Delete Piglet"):
                table = "MalePiglets" if gender == "Male" else "FemalePiglets"
                cur.execute(f"DELETE FROM {table} WHERE barcode=?", (barcode,))
                conn.commit()
                st.success(f"Piglet {barcode} deleted")
                log_action(st.session_state.user_email, "DELETE_PIGLET", barcode)

    # ---------------- TAB 7: Chatbot ----------------
    with tabs[6]:
        st.markdown("### 💬 Hoglytics Chatbot")
        user_input = st.text_input("Ask Hoglytics Tech Support")
        if user_input:
            response = get_bot_response(user_input)
            st.session_state.chat_history.append((user_input, response))
        for query, reply in reversed(st.session_state.chat_history):
            st.markdown(f"**You:** {query}")
            st.markdown(f"**Bot:** {reply}")

# -------------------------
# RUN APP
# -------------------------
if __name__ == "__main__":
    if not st.session_state.logged_in:
        show_login()
    else:
        show_dashboard()
