import re
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI Customer Support System", layout="wide")

model = joblib.load("model.joblib")

# ---------------- FUNCTIONS ----------------
def clean_text(text):
    return re.sub(r'[^a-z\s]', ' ', str(text).lower())

def get_priority(text):
    text = text.lower()
    if any(w in text for w in ["not working","urgent","down","failed","cannot login"]):
        return "High"
    elif any(w in text for w in ["payment","refund","bill"]):
        return "Medium"
    return "Low"

def predict_ticket(text):
    cleaned = clean_text(text)
    category = model.predict([cleaned])[0]
    confidence = float(model.predict_proba([cleaned]).max()) if hasattr(model,"predict_proba") else 0.85
    priority = get_priority(text)
    return category, priority, confidence

# ---------------- STYLE ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#0f172a,#1e293b);
    color:white;
}
.title {
    font-size:3rem;
    font-weight:800;
    text-align:center;
    background:linear-gradient(90deg,#38bdf8,#6366f1);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}
.card {
    background:rgba(255,255,255,0.05);
    padding:20px;
    border-radius:15px;
    text-align:center;
    box-shadow:0 4px 20px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown('<div class="title">🤖 AI Customer Support System</div>', unsafe_allow_html=True)

# ---------------- FORM ----------------
st.subheader("📝 Create Support Ticket")

col1, col2 = st.columns(2)

with col1:
    name = st.text_input("Customer Name")
    issue_type = st.selectbox("Issue Type", [
        "Technical Issue","Billing Problem","Account Issue","Plan Upgrade"
    ])

with col2:
    urgency = st.selectbox("Urgency Level", ["Low","Medium","High"])
    contact = st.text_input("Email")

description = st.text_area(
    "Describe the Problem",
    placeholder="Explain the issue clearly..."
)

# ---------------- SESSION ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- ANALYZE ----------------
if st.button("🚀 Analyze Ticket"):
    if description.strip() == "":
        st.error("Please enter problem description")
    else:
        with st.spinner("AI Processing..."):
            category, priority, confidence = predict_ticket(description)

        st.session_state.history.append({
            "Customer": name,
            "Category": category,
            "Priority": priority,
            "Confidence": confidence*100
        })

        # -------- SUMMARY --------
        st.subheader("📋 Ticket Summary")
        st.write(f"Customer: {name}")
        st.write(f"Issue Type: {issue_type}")
        st.write(f"Urgency: {urgency}")
        st.write(f"Email: {contact}")

        # -------- KPI --------
        c1, c2, c3 = st.columns(3)

        c1.markdown(f'<div class="card"><h4>Category</h4><h2>{category}</h2></div>', unsafe_allow_html=True)

        color = "red" if priority=="High" else "orange" if priority=="Medium" else "green"
        c2.markdown(f'<div class="card"><h4>Priority</h4><h2 style="color:{color}">{priority}</h2></div>', unsafe_allow_html=True)

        c3.markdown(f'<div class="card"><h4>Confidence</h4><h2>{confidence*100:.2f}%</h2></div>', unsafe_allow_html=True)

        # -------- GAUGE --------
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence*100,
            gauge={"axis":{"range":[0,100]}}
        ))
        st.plotly_chart(fig, use_container_width=True)

# ---------------- DASHBOARD ----------------
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)

    st.subheader("📊 Analytics Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(px.pie(df, names="Category", title="Category Distribution"), use_container_width=True)

    with col2:
        st.plotly_chart(px.bar(df, x="Category", color="Priority", title="Priority Analysis"), use_container_width=True)

    st.plotly_chart(px.line(df, y="Confidence", title="Confidence Trend"), use_container_width=True)

    st.subheader("📂 Ticket History")
    st.dataframe(df, use_container_width=True)