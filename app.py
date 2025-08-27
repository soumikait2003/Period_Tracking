import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from datetime import timedelta, date
from PIL import Image
import os
import pickle
import calendar

DATA_FILE = "user_data.pkl"

image = Image.open("period_cartoon.png")

def save_data(data):
    with open(DATA_FILE, 'wb') as f:
        pickle.dump(data, f)
    st.success("Your data has been saved!")

def load_data():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, 'rb') as f:
                data = pickle.load(f)
            data['start_date'] = pd.to_datetime(data['start_date']).dt.date  
            return data
        except (pickle.UnpicklingError, FileNotFoundError):
            st.error("Error loading data. Starting with an empty dataset.")
            return pd.DataFrame(columns=['start_date', 'period_length', 'cycle_length'])
    else:
        return pd.DataFrame(columns=['start_date', 'period_length', 'cycle_length'])


def get_predictions(df):
    df_sorted = df.sort_values(by='start_date')
    df_sorted['start_date_ordinal'] = df_sorted['start_date'].apply(lambda x: x.toordinal())
    if len(df_sorted) < 2:
        return None
    X = df_sorted[['start_date_ordinal', 'period_length', 'cycle_length']]
    y = df_sorted['cycle_length']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    last_cycle = df_sorted.iloc[-1]
    last_date = pd.to_datetime(last_cycle['start_date'])
    predicted_cycle_length = model.predict([[
        last_date.toordinal(), 
        last_cycle['period_length'], 
        last_cycle['cycle_length']
    ]])
    next_period_date = last_date + timedelta(days=int(predicted_cycle_length))
    ovulation_date = next_period_date - timedelta(days=14)
    fertile_start = ovulation_date - timedelta(days=5)
    fertile_end = ovulation_date + timedelta(days=1)
    return {
        'next_period_date': next_period_date,
        'ovulation_date': ovulation_date,
        'fertile_start': fertile_start,
        'fertile_end': fertile_end
    }

def generate_calendar_html(year, month, predictions, period_length=5):
    cal = calendar.Calendar(firstweekday=calendar.MONDAY)
    month_days = cal.monthdayscalendar(year, month)
    next_period_date = predictions['next_period_date'].date() if predictions else None
    fertile_start = predictions['fertile_start'].date() if predictions else None
    fertile_end = predictions['fertile_end'].date() if predictions else None
    ovulation_date = predictions['ovulation_date'].date() if predictions else None
    today = date.today()

    html_str = f"""
    <style>
        .calendar-bg {{
            background: linear-gradient(120deg, #fff3f6 0%, #e3ebe3 100%);
            border-radius: 18px;
            box-shadow: 0 4px 24px #ee639a22;
            padding: 1.25em;
            margin-bottom: 24px;
            font-family: 'Inter','Montserrat', Arial, sans-serif;
        }}
        .calendar-table {{
            width: 100%;
            border-collapse: collapse;
        }}
        .calendar-table th, .calendar-table td {{
            text-align: center;
            padding: 0.7em;
            border: 1px solid #e8e8e8;
            width: 14.28%;
        }}
        .calendar-table th {{
            background-color: #f5f5f5;
            color: #333;
            font-weight: 600;
            font-size: 1.15em;
        }}
        .day {{
            height: 38px;
            width: 38px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: auto;
            font-weight: 600;
            font-size: 1.05em;
            transition: background 0.25s ease;
        }}
        .day.period {{
            background-color: #ee639a;
            color: #fff;
            box-shadow: 0 0 10px #ee639a88;
        }}
        .day.fertile {{
            background-color: #86ca9f;
            color: #fff;
            box-shadow: 0 0 11px #68b273aa;
        }}
        .day.ovulation {{
            background-image: linear-gradient(45deg, #3b82f6, #6dd5fa);
            color: #fff;
            border: 2px solid #1e6efb;
            box-shadow: 0 0 12px #3b82f666;
        }}
        .today {{
            border: 2.2px solid #d85764;
            border-radius: 50%;
            transition: transform 0.3s ease;
        }}
        .today:hover {{
            transform: scale(1.12);
        }}
        /* Calendar legend */
        .legend {{
            display: flex;
            flex-direction: column;
            gap: 10px;
            margin-top: 8px;
            font-weight: 600;
            color: #333;
            font-family: 'Inter','Montserrat', Arial, sans-serif;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .legend-dot {{
            width: 18px;
            height: 18px;
            border-radius: 50%;
            box-shadow: 0 0 8px #ee639a33;
        }}
        .period-dot {{ background-color: #ee639a; }}
        .fertile-dot {{ background-color: #86ca9f; }}
        .ovulation-dot {{ background-image: linear-gradient(45deg, #3b82f6, #6dd5fa); }}
    </style>
    <div class="calendar-bg">
        <h3 style="text-align:center; font-weight: 700; color:#e43a5d; letter-spacing: 0.02em;">{calendar.month_name[month]} {year}</h3>
        <table class="calendar-table">
            <thead>
                <tr>
                    <th>Mo</th><th>Tu</th><th>We</th><th>Th</th><th>Fr</th><th>Sa</th><th>Su</th>
                </tr>
            </thead>
            <tbody>
    """
    for week in month_days:
        html_str += "<tr>"
        for day in week:
            if day == 0:
                html_str += "<td></td>"
            else:
                day_date = date(year, month, day)
                is_period_day = False
                is_fertile_day = False
                is_ovulation_day = False
                if next_period_date:
                    period_end = next_period_date + timedelta(days=period_length - 1)
                    if next_period_date <= day_date <= period_end:
                        is_period_day = True
                if fertile_start and fertile_end:
                    if fertile_start <= day_date <= fertile_end:
                        is_fertile_day = True
                if ovulation_date and ovulation_date == day_date:
                    is_ovulation_day = True

                day_class = "day"
                if is_ovulation_day:
                    day_class += " ovulation"
                elif is_period_day:
                    day_class += " period"
                elif is_fertile_day:
                    day_class += " fertile"
                if day_date == today:
                    day_class += " today"

                html_str += f'<td><div class="{day_class}">{day}</div></td>'
        html_str += "</tr>"
    html_str += "</tbody></table>"

    # Calendar
    html_str += """
        <div class="legend" style="max-width: 220px; margin: 10px auto 0 auto;">
            <div class="legend-item"><div class="legend-dot period-dot"></div>Period Days</div>
            <div class="legend-item"><div class="legend-dot fertile-dot"></div>Fertile Window</div>
            <div class="legend-item"><div class="legend-dot ovulation-dot"></div>Ovulation Day</div>
        </div>
    """

    html_str += "</div>"
    return html_str

st.set_page_config(page_title="MyRitu", page_icon="🩸", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(120deg, #fff3f6 0%, #e3ebe3 100%);
        color: #404040;
        font-family: 'Inter', 'Montserrat', Arial, sans-serif;
        min-height: 100vh;
        padding: 18px 40px 40px;
    }
    .stylish-title {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 16px;
        font-size: 4.3em;
        font-weight: 800;
        letter-spacing: 0.1em;
        color: #e43a5d;
        margin-bottom: 1em;
        font-family: 'Montserrat', 'Inter', Arial, sans-serif;
        text-shadow: 2px 2px 8px #db256a33;
    }
    .main-header {
        color: #222;
        font-size: 2.05em;
        font-weight: 700;
        font-family: 'Inter', 'Montserrat', Arial, sans-serif;
        margin-bottom: 0.45em;
        letter-spacing: 0.01em;
        border-bottom: 2px solid #e43a5d33;
        padding-bottom: 5px;
    }
    .info-card {
        background: linear-gradient(90deg,#fce0ec 0%,#ecfaee 100%);
        border-radius: 16px;
        box-shadow: 0 4px 20px #e43a5d22;
        padding: 26px 32px 20px 26px;
        font-size: 1.13em;
        margin-bottom: 24px;
        font-family: 'Inter', 'Montserrat', Arial, sans-serif;
        transition: box-shadow 0.25s ease;
    }
    .info-card:hover {
        box-shadow: 0 6px 30px #e43a5d44;
    }
    .stSidebar .stForm {
        border: 2px solid #e43a5d;
        border-radius: 14px;
        background: white;
        padding: 16px;
        margin-bottom: 20px;
        box-shadow: 0 3px 7px #e43a5d11;
    }
    .stButton>button {
        background: linear-gradient(90deg,#e43a5d 40%,#f293a2 100%);
        color: white;
        font-weight: 700;
        padding: 12px 28px;
        border-radius: 9px;
        border: none;
        font-size: 1.05em;
        margin-top: 10px;
        box-shadow: 0 3px 10px #e43a5d1a;
        transition: background 0.3s ease, box-shadow 0.3s ease;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg,#d73451 60%,#f7b1b7 100%);
        box-shadow: 0 5px 14px #e43a5d2a;
    }
    .stDataFrame {
        border-radius: 14px !important;
        font-family: 'Inter', 'Montserrat', Arial, sans-serif;
    }
    .streamlit-expanderHeader {
        font-family: 'Inter', 'Montserrat', Arial, sans-serif !important;
        font-weight: 700 !important;
        color: #e43a5d !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='stylish-title'>🩸MyRitu</div>", unsafe_allow_html=True)

df = load_data()

st.sidebar.markdown("<h3 style='color: #e43a5d; text-align: center; margin-bottom:15px;'>🩸 Log Your Data</h3>", unsafe_allow_html=True)
with st.sidebar.form("cycle_form"):
    start_date = st.date_input("Last Period Start Date")
    period_length = st.number_input("Period Length (days)", min_value=1, max_value=20, value=5)
    cycle_length = st.number_input("Cycle Length (days)", min_value=1, max_value=60, value=28)
    submitted = st.form_submit_button("Save Data")

if submitted:
    new_data = pd.DataFrame([{
        'start_date': start_date, 
        'period_length': period_length, 
        'cycle_length': cycle_length
    }])
    df = pd.concat([df, new_data], ignore_index=True)
    save_data(df)
    st.rerun()

st.sidebar.markdown("---")
if st.sidebar.button("Delete All Saved Data"):
    if os.path.exists(DATA_FILE):
        os.remove(DATA_FILE)
        st.sidebar.success("All your saved data has been deleted.")
        st.rerun()
    else:
        st.sidebar.warning("No data file found to delete.")

st.markdown("<div class='main-header'>Cycle History</div>", unsafe_allow_html=True)
if not df.empty:
    st.dataframe(df.sort_values(by='start_date', ascending=False), use_container_width=True)
else:
    st.info("No cycle data logged yet. Use the sidebar to add your first entry!")

st.markdown("<div class='main-header'>Trends & Predictions</div>", unsafe_allow_html=True)
if len(df) >= 2:
    try:
        df_sorted = df.sort_values(by='start_date')
        df_sorted['start_date'] = pd.to_datetime(df_sorted['start_date'])
        chart_df = df_sorted[['start_date', 'period_length', 'cycle_length']].set_index('start_date')
        st.line_chart(chart_df)

        predictions = get_predictions(df)
        if predictions:
            st.markdown(
                f"<div class='info-card'><b>Your next period is predicted:</b> <span style='color:#e43a5d; font-weight:700;'>{predictions['next_period_date'].strftime('%B %d, %Y')}</span><br>"
                f"<b>Ovulation:</b> {predictions['ovulation_date'].strftime('%B %d, %Y')}<br>"
                f"<b>Fertile window:</b> {predictions['fertile_start'].strftime('%B %d')} to {predictions['fertile_end'].strftime('%B %d')}</div>",
                unsafe_allow_html=True
            )
        else:
            st.info("Please log at least two full cycles to enable predictions and trends.")
        st.subheader("Upcoming Cycle Calendar")
        col1, col2 = st.columns([1.2, 0.8])
        with col1:
            st.markdown(generate_calendar_html(
                predictions['next_period_date'].year,
                predictions['next_period_date'].month,
                predictions), unsafe_allow_html=True)
        with col2:
            st.markdown("""
                <div style="margin-top: 15px; font-weight: 600; color: #333; font-family: 'Inter','Montserrat', Arial, sans-serif;">
                    <div style="display: flex; align-items: center; margin-bottom: 8px;">
                        <div style="width: 20px; height: 20px; border-radius: 50%; background-color: #ee639a; margin-right: 12px; box-shadow: 0 0 8px #ee639a44;"></div> Period Days
                    </div>
                    <div style="display: flex; align-items: center; margin-bottom: 8px;">
                        <div style="width: 20px; height: 20px; border-radius: 50%; background-color: #86ca9f; margin-right: 12px; box-shadow: 0 0 8px #68b273aa;"></div> Fertile Window
                    </div>
                    <div style="display: flex; align-items: center;">
                        <div style="width: 20px; height: 20px; border-radius: 50%; background-image: linear-gradient(45deg, #3b82f6, #6dd5fa); margin-right: 12px; box-shadow: 0 0 8px #3b82f666;"></div> Ovulation Day
                    </div>
                </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.warning("Ensure you have at least two complete cycle data points.")
else:
    st.warning("Please log at least two full cycles to enable predictions and trends.")

with st.expander(" Wellness Tips", expanded=False):
    col1, col2 = st.columns([1, 1])
    with col1:
         st.image(image, use_container_width=True)

    with col2:
        st.markdown("""
        <div style="font-family: 'Inter', sans-serif; font-size: 1.1em; line-height: 1.6; color: #5a3e46;">
            <ul style="list-style: none; padding-left: 0; color: #4e2c3a;">
                <li style="margin-bottom:14px;">🌿 <b>Warm ginger water:</b> Start your day with this to ease cramps and aid digestion.</li>
                <li style="margin-bottom:14px;">🍵 <b>Tulsi (Holy Basil) tea:</b> Natural anti-inflammatory and stress relief.</li>
                <li style="margin-bottom:14px;">🥗 <b>Iron-rich foods:</b> Jaggery, sesame, and dates replenish lost energy naturally.</li>
                <li style="margin-bottom:14px;">🍯 <b>Honey with warm water:</b> Balances hormones and boosts immunity.</li>
                <li style="margin-bottom:14px;">🧘‍♀️ <b>Yoga poses:</b> Balasana and Supta Baddha Konasana for tension relief.</li>
                <li style="margin-bottom:14px;">💆‍♀️ <b>Sesame oil massage:</b> Gentle warm oil massage on abdomen supports circulation and relaxation.</li>
                <li style="margin-bottom:14px;">🌸 <b>Keep calm and meditate:</b> Helps regulate mood and hormonal balance.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


with st.expander("Wellness Videos ", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.video("https://www.youtube.com/watch?v=XCRPbZ_vVb4&t=71s", format="youtube", start_time=0)
    with col2:
        st.video("https://www.youtube.com/watch?v=h36poEtEbi4", format="youtube", start_time=0)
    with col3:
        st.video("https://www.youtube.com/watch?v=E-8gvJlkY8c", format="youtube", start_time=0)


with st.expander(" Helplines "):
    st.markdown("""
        <div class='info-card'>
            <ul style='font-size:1.09em; margin-left: 15px;'>
                <li><b>Aasra:</b> +91-22-27546669 (24/7 Crisis Helpline)</li>
                <li><b>National Commission for Women:</b> 011-26942369, 26944754</li>
                <li><b>Women Helpline:</b> 1091 (Domestic abuse/violence)</li>
                <li><b>Emergency Services:</b> 112 (Police/Fire/Ambulance)</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
