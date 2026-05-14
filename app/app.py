import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page Config ──
st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="wide")

# ── Load model & data ──
@st.cache_resource
def load_model():
    with open('model_and_key_components.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv('data/attrition_data.csv')

saved = load_model()
model = saved['model']
unique_values = saved['unique_values']
df = load_data()

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main { background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a3e 0%, #0f0c29 100%); border-right: 1px solid rgba(139,92,246,.3); }
[data-testid="stSidebar"] .css-1d391kg, [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.kpi-card {
    background: linear-gradient(135deg, rgba(139,92,246,.15), rgba(59,130,246,.10));
    border: 1px solid rgba(139,92,246,.25);
    border-radius: 16px; padding: 24px; text-align: center;
    backdrop-filter: blur(10px); transition: transform .2s, box-shadow .2s;
}
.kpi-card:hover { transform: translateY(-4px); box-shadow: 0 12px 40px rgba(139,92,246,.2); }
.kpi-value { font-size: 2.4rem; font-weight: 800; background: linear-gradient(135deg,#8b5cf6,#3b82f6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 4px 0; }
.kpi-label { font-size: .85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }
.kpi-delta { font-size: .8rem; margin-top: 4px; }
.kpi-delta.bad { color: #f87171; } .kpi-delta.good { color: #34d399; }

.section-header {
    font-size: 1.5rem; font-weight: 700; margin: 32px 0 16px;
    background: linear-gradient(135deg,#8b5cf6,#3b82f6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-title {
    font-size: 2.8rem; font-weight: 800; text-align: center; margin-bottom: 8px;
    background: linear-gradient(135deg,#8b5cf6,#06b6d4);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { text-align: center; color: #94a3b8; font-size: 1.05rem; margin-bottom: 32px; }

.predict-box {
    background: linear-gradient(135deg, rgba(16,185,129,.12), rgba(59,130,246,.08));
    border: 1px solid rgba(16,185,129,.3); border-radius: 16px; padding: 28px; text-align: center;
}
.predict-box.danger {
    background: linear-gradient(135deg, rgba(248,113,113,.12), rgba(239,68,68,.08));
    border-color: rgba(248,113,113,.3);
}
.predict-result { font-size: 1.6rem; font-weight: 700; }
.predict-result.safe { color: #34d399; } .predict-result.risk { color: #f87171; }

.gauge-label { text-align:center; color:#94a3b8; font-size:.85rem; margin-top:4px; }

div[data-testid="stTabs"] button {
    font-weight: 600; font-size: 1rem; color: #94a3b8;
    border-bottom: 2px solid transparent; padding: 12px 24px;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #8b5cf6; border-bottom: 2px solid #8b5cf6;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──
st.sidebar.markdown("## 👥 Navigation")
page = st.sidebar.radio("Go to", ["📊 Dashboard", "🔮 Predict Attrition", "📁 Data Explorer"], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("**Built by Surabh Chavhan**")

# ══════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown('<div class="hero-title">Employee Attrition Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Explore workforce insights and attrition patterns at a glance</div>', unsafe_allow_html=True)

    # ── KPI Row ──
    total = len(df)
    left_count = df['Attrition'].sum()
    stayed = total - left_count
    attr_rate = left_count / total * 100
    avg_salary = df['MonthlyIncome'].mean()
    avg_age = df['Age'].mean()
    avg_satisfaction = df['JobSatisfaction'].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, value, delta, cls in [
        (c1, "Total Employees", f"{total:,}", None, None),
        (c2, "Attrition Rate", f"{attr_rate:.1f}%", f"▲ {left_count} left", "bad"),
        (c3, "Avg Salary", f"${avg_salary:,.0f}", f"{stayed} stayed", "good"),
        (c4, "Avg Age", f"{avg_age:.0f} yrs", None, None),
        (c5, "Avg Satisfaction", f"{avg_satisfaction:.1f}/4", None, None),
    ]:
        delta_html = f'<div class="kpi-delta {cls}">{delta}</div>' if delta else ""
        col.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{delta_html}</div>', unsafe_allow_html=True)

    st.markdown("")

    # ── Filters ──
    with st.expander("🎛️  Filter Data", expanded=False):
        fc1, fc2, fc3 = st.columns(3)
        dept_filter = fc1.multiselect("Department", df['Department'].unique(), default=list(df['Department'].unique()))
        gender_filter = fc2.multiselect("Gender", df['Gender'].unique(), default=list(df['Gender'].unique()))
        age_range = fc3.slider("Age Range", int(df['Age'].min()), int(df['Age'].max()), (int(df['Age'].min()), int(df['Age'].max())))

    filtered = df[
        (df['Department'].isin(dept_filter)) &
        (df['Gender'].isin(gender_filter)) &
        (df['Age'].between(age_range[0], age_range[1]))
    ]

    # ── Row 1: Attrition overview charts ──
    st.markdown('<div class="section-header">📈 Attrition Overview</div>', unsafe_allow_html=True)
    r1c1, r1c2, r1c3 = st.columns([1, 1, 1])

    # Donut chart
    attr_counts = filtered['Attrition'].value_counts().reset_index()
    attr_counts.columns = ['Attrition', 'Count']
    attr_counts['Label'] = attr_counts['Attrition'].map({True: 'Left', False: 'Stayed'})
    fig_donut = px.pie(attr_counts, values='Count', names='Label', hole=0.55,
                       color='Label', color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'})
    fig_donut.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            font_color='#e2e8f0', showlegend=True, margin=dict(t=30, b=10, l=10, r=10),
                            title=dict(text="Attrition Split", font_size=14))
    r1c1.plotly_chart(fig_donut, use_container_width=True)

    # By department
    dept_attr = filtered.groupby(['Department', 'Attrition']).size().reset_index(name='Count')
    dept_attr['Label'] = dept_attr['Attrition'].map({True: 'Left', False: 'Stayed'})
    fig_dept = px.bar(dept_attr, x='Department', y='Count', color='Label', barmode='group',
                      color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'})
    fig_dept.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                           font_color='#e2e8f0', margin=dict(t=30, b=10, l=10, r=10),
                           title=dict(text="By Department", font_size=14),
                           xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor='rgba(148,163,184,.1)'))
    r1c2.plotly_chart(fig_dept, use_container_width=True)

    # By gender
    gen_attr = filtered.groupby(['Gender', 'Attrition']).size().reset_index(name='Count')
    gen_attr['Label'] = gen_attr['Attrition'].map({True: 'Left', False: 'Stayed'})
    fig_gen = px.bar(gen_attr, x='Gender', y='Count', color='Label', barmode='group',
                     color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'})
    fig_gen.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          font_color='#e2e8f0', margin=dict(t=30, b=10, l=10, r=10),
                          title=dict(text="By Gender", font_size=14),
                          xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor='rgba(148,163,184,.1)'))
    r1c3.plotly_chart(fig_gen, use_container_width=True)

    # ── Row 2: Salary & Age distributions ──
    st.markdown('<div class="section-header">💰 Salary & Age Analysis</div>', unsafe_allow_html=True)
    r2c1, r2c2 = st.columns(2)

    filtered_plot = filtered.copy()
    filtered_plot['Status'] = filtered_plot['Attrition'].map({True: 'Left', False: 'Stayed'})

    fig_salary = px.box(filtered_plot, x='Status', y='MonthlyIncome', color='Status',
                        color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'})
    fig_salary.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                             font_color='#e2e8f0', showlegend=False, margin=dict(t=30, b=10, l=10, r=10),
                             title=dict(text="Monthly Income Distribution", font_size=14),
                             yaxis=dict(gridcolor='rgba(148,163,184,.1)'))
    r2c1.plotly_chart(fig_salary, use_container_width=True)

    fig_age = px.histogram(filtered_plot, x='Age', color='Status', barmode='overlay', nbins=20,
                           color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'}, opacity=0.7)
    fig_age.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          font_color='#e2e8f0', margin=dict(t=30, b=10, l=10, r=10),
                          title=dict(text="Age Distribution by Attrition", font_size=14),
                          xaxis=dict(showgrid=False), yaxis=dict(gridcolor='rgba(148,163,184,.1)'))
    r2c2.plotly_chart(fig_age, use_container_width=True)

    # ── Row 3: Satisfaction & Job Role ──
    st.markdown('<div class="section-header">⭐ Satisfaction & Role Insights</div>', unsafe_allow_html=True)
    r3c1, r3c2 = st.columns(2)

    # Satisfaction heatmap
    sat_cols = ['EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction', 'WorkLifeBalance']
    sat_data = filtered_plot.groupby('Status')[sat_cols].mean()
    fig_heat = go.Figure(data=go.Heatmap(
        z=sat_data.values, x=[c.replace('Satisfaction', ' Sat.') for c in sat_cols],
        y=sat_data.index.tolist(), colorscale=[[0, '#1a1a3e'], [0.5, '#8b5cf6'], [1, '#06b6d4']],
        text=np.round(sat_data.values, 2), texttemplate='%{text}', textfont_size=14))
    fig_heat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                           font_color='#e2e8f0', margin=dict(t=30, b=10, l=10, r=10),
                           title=dict(text="Avg Satisfaction Scores", font_size=14))
    r3c1.plotly_chart(fig_heat, use_container_width=True)

    # Attrition by job role
    role_attr = filtered[filtered['Attrition'] == True].groupby('JobRole').size().reset_index(name='Left')
    role_attr = role_attr.sort_values('Left', ascending=True)
    fig_role = px.bar(role_attr, x='Left', y='JobRole', orientation='h',
                      color='Left', color_continuous_scale=['#3b82f6', '#f87171'])
    fig_role.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                           font_color='#e2e8f0', showlegend=False, coloraxis_showscale=False,
                           margin=dict(t=30, b=10, l=10, r=10),
                           title=dict(text="Attrition by Job Role", font_size=14),
                           xaxis=dict(showgrid=True, gridcolor='rgba(148,163,184,.1)'),
                           yaxis=dict(showgrid=False))
    r3c2.plotly_chart(fig_role, use_container_width=True)

    # ── Row 4: Overtime & Years ──
    st.markdown('<div class="section-header">🕐 Overtime & Tenure</div>', unsafe_allow_html=True)
    r4c1, r4c2 = st.columns(2)

    ot = filtered.groupby(['OverTime', 'Attrition']).size().reset_index(name='Count')
    ot['OT'] = ot['OverTime'].map({True: 'Yes', False: 'No'})
    ot['Label'] = ot['Attrition'].map({True: 'Left', False: 'Stayed'})
    fig_ot = px.bar(ot, x='OT', y='Count', color='Label', barmode='group',
                    color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'})
    fig_ot.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                         font_color='#e2e8f0', margin=dict(t=30, b=10, l=10, r=10),
                         title=dict(text="Overtime vs Attrition", font_size=14),
                         xaxis=dict(showgrid=False), yaxis=dict(gridcolor='rgba(148,163,184,.1)'))
    r4c1.plotly_chart(fig_ot, use_container_width=True)

    fig_yrs = px.scatter(filtered_plot, x='YearsAtCompany', y='MonthlyIncome', color='Status',
                         size='Age', opacity=0.6, color_discrete_map={'Left': '#f87171', 'Stayed': '#8b5cf6'})
    fig_yrs.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          font_color='#e2e8f0', margin=dict(t=30, b=10, l=10, r=10),
                          title=dict(text="Tenure vs Income (bubble = age)", font_size=14),
                          xaxis=dict(gridcolor='rgba(148,163,184,.1)'),
                          yaxis=dict(gridcolor='rgba(148,163,184,.1)'))
    r4c2.plotly_chart(fig_yrs, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  PAGE 2 — PREDICT
# ══════════════════════════════════════════════════════════════
elif page == "🔮 Predict Attrition":
    st.markdown('<div class="hero-title">Predict Employee Attrition</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Enter employee details to predict whether they are likely to leave</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("##### 👤 Personal & Role Info")
        age = st.slider("Age", 18, 70, 30)
        department = st.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
        job_role = st.selectbox("Job Role", ['Sales Executive', 'Research Scientist', 'Laboratory Technician',
                                             'Manufacturing Director', 'Healthcare Representative', 'Manager',
                                             'Sales Representative', 'Research Director', 'Human Resources'])
        monthly_income = st.slider("Monthly Income ($)", 1000, 20000, 5000, step=500)
        num_companies_worked = st.slider("Companies Worked", 0, 10, 2)
        over_time = st.checkbox("Works Overtime?")
        percent_salary_hike = st.slider("Salary Hike %", 10, 25, 15)

    with col_right:
        st.markdown("##### 📊 Satisfaction & Growth")
        environment_satisfaction = st.select_slider("Environment Satisfaction", [1, 2, 3, 4], value=2)
        job_satisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], value=2)
        relationship_satisfaction = st.select_slider("Relationship Satisfaction", [1, 2, 3, 4], value=2)
        work_life_balance = st.select_slider("Work-Life Balance", [1, 2, 3, 4], value=2)
        training_times_last_year = st.slider("Training Sessions Last Year", 0, 6, 2)
        years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 3)
        years_with_curr_manager = st.slider("Years With Current Manager", 0, 15, 3)

    st.markdown("")
    predict_btn = st.button("🔮  Predict Now", use_container_width=True, type="primary")

    if predict_btn:
        input_data = pd.DataFrame({
            'Age': [age], 'Department': [department],
            'EnvironmentSatisfaction': [environment_satisfaction], 'JobRole': [job_role],
            'JobSatisfaction': [job_satisfaction], 'MonthlyIncome': [monthly_income],
            'NumCompaniesWorked': [num_companies_worked], 'OverTime': [over_time],
            'PercentSalaryHike': [percent_salary_hike],
            'RelationshipSatisfaction': [relationship_satisfaction],
            'TrainingTimesLastYear': [training_times_last_year],
            'WorkLifeBalance': [work_life_balance],
            'YearsSinceLastPromotion': [years_since_last_promotion],
            'YearsWithCurrManager': [years_with_curr_manager]
        })

        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[:, 1]
        prob_pct = probability[0] * 100

        rc1, rc2 = st.columns([1, 1])

        if prediction[0] == 0:
            rc1.markdown(f'''<div class="predict-box">
                <div class="predict-result safe">✅ Employee Likely to STAY</div>
                <p style="color:#94a3b8;margin-top:8px">Risk Score: {prob_pct:.1f}%</p>
            </div>''', unsafe_allow_html=True)
        else:
            rc1.markdown(f'''<div class="predict-box danger">
                <div class="predict-result risk">⚠️ Employee Likely to LEAVE</div>
                <p style="color:#94a3b8;margin-top:8px">Risk Score: {prob_pct:.1f}%</p>
            </div>''', unsafe_allow_html=True)

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob_pct, number={'suffix': '%', 'font': {'color': '#e2e8f0'}},
            gauge={'axis': {'range': [0, 100], 'tickcolor': '#94a3b8'},
                   'bar': {'color': '#f87171' if prob_pct > 50 else '#34d399'},
                   'bgcolor': 'rgba(0,0,0,0)',
                   'steps': [{'range': [0, 30], 'color': 'rgba(52,211,153,.15)'},
                             {'range': [30, 70], 'color': 'rgba(251,191,36,.15)'},
                             {'range': [70, 100], 'color': 'rgba(248,113,113,.15)'}]}))
        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#e2e8f0',
                                height=250, margin=dict(t=20, b=20, l=30, r=30))
        rc2.plotly_chart(fig_gauge, use_container_width=True)
        rc2.markdown('<div class="gauge-label">Attrition Risk Gauge</div>', unsafe_allow_html=True)

        if prediction[0] == 1:
            st.markdown('<div class="section-header">💡 Retention Recommendations</div>', unsafe_allow_html=True)
            recs = [
                ("🎓", "Invest in training & career development programs for this employee."),
                ("💰", "Review compensation — ensure the salary is competitive in the market."),
                ("⚖️", "Improve work-life balance through flexible hours or remote work options."),
                ("📈", "Consider a promotion or new role to reignite career growth."),
                ("🤝", "Assign a mentor to provide guidance and increase engagement."),
                ("🏆", "Recognize achievements more frequently to boost job satisfaction."),
            ]
            cols = st.columns(3)
            for i, (icon, text) in enumerate(recs):
                cols[i % 3].info(f"{icon} {text}")

# ══════════════════════════════════════════════════════════════
#  PAGE 3 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════
elif page == "📁 Data Explorer":
    st.markdown('<div class="hero-title">Data Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Browse, filter and download the raw employee dataset</div>', unsafe_allow_html=True)

    ec1, ec2, ec3 = st.columns(3)
    search_col = ec1.selectbox("Filter Column", df.columns)
    if df[search_col].dtype == 'object' or df[search_col].dtype == 'bool':
        vals = df[search_col].unique().tolist()
        selected = ec2.multiselect("Values", vals, default=vals)
        explorer_df = df[df[search_col].isin(selected)]
    else:
        min_v, max_v = int(df[search_col].min()), int(df[search_col].max())
        rng = ec2.slider("Range", min_v, max_v, (min_v, max_v))
        explorer_df = df[df[search_col].between(rng[0], rng[1])]

    ec3.metric("Rows Shown", f"{len(explorer_df):,}")

    st.dataframe(explorer_df, use_container_width=True, height=500)

    csv = explorer_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️  Download Filtered Data as CSV", csv, "filtered_employees.csv", "text/csv",
                       use_container_width=True)

    # Quick stats
    st.markdown('<div class="section-header">📊 Quick Stats for Selection</div>', unsafe_allow_html=True)
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Rows", len(explorer_df))
    sc2.metric("Avg Income", f"${explorer_df['MonthlyIncome'].mean():,.0f}")
    sc3.metric("Avg Age", f"{explorer_df['Age'].mean():.0f}")
    attr_r = explorer_df['Attrition'].sum() / len(explorer_df) * 100 if len(explorer_df) > 0 else 0
    sc4.metric("Attrition %", f"{attr_r:.1f}%")
