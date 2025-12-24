import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from draw_chart import ChartCreator

# --- 1. SETTINGS & DATA ---
st.set_page_config(layout="wide", page_title="Customer Analytics Dashboard")

@st.cache_data
def initialize_data():
    events = pd.read_csv("../../data/enriched_events.csv")
    events["timestamp"]=pd.to_datetime(events["timestamp"])
    users = pd.read_csv("../../data/persona_segment.csv")
    # Pre-calculate diagnostic metrics
    users['inactive_days'] = users['T'] - users['recency']
    return events, users

@st.cache_data
def get_chart_creator(events, users):
    return ChartCreator(events, users)

events, users = initialize_data()
creator = get_chart_creator(events, users)

# --- 2. SIDEBAR FILTERS ---
st.sidebar.header("Global Dashboard Filters")

# Segment Filter
all_categories = ["All"] + list(users['customer_category'].unique())
selected_segment = st.sidebar.selectbox("Target Segment", options=all_categories)

# Attribute Filter for Distributions
dist_attributes = ['frequency', 'recency', 'T', 'monetary_value', 'predicted_purchases_6month', 'CLV']
selected_dist_attr = st.sidebar.selectbox("Distribution Attribute", options=dist_attributes)

# Attribute Filter for Mean Comparison
mean_attributes = ['frequency', 'recency', 'T', 'inactive_days', 'monetary_value', 'predicted_purchases_6month', 'CLV']
selected_mean_attr = st.sidebar.selectbox("Comparison Metric", options=mean_attributes, index=6)

st.sidebar.divider()
st.sidebar.info("Dashboard uses BG/NBD & Gamma-Gamma models to predict future behavior.")

# --- 3. DASHBOARD LAYOUT ---

st.title("🚀 Customer Lifecycle & Persona Insights")
st.divider()
# ROW 1: Key Metrics (KPIs)
_,left_col, right_col,_ = st.columns([0.3,1.8, 2.4,0.3])

# =========================
# LEFT: KPIs (2x2 GRID)
# =========================
with left_col:
    # Vertical centering spacer
    st.markdown(
        """
        <div style="height: 10vh;"></div>
        """,
        unsafe_allow_html=True
    )

    kpi_row1 = st.columns(2)
    kpi_row2 = st.columns(2)

    kpi_row1[0].metric("Total Users", "489")
    kpi_row1[1].metric("Avg. CLV", "$832,539")

    kpi_row2[0].metric("Avg. Retention Rate", "4.8%")
    kpi_row2[1].metric("Predicted Purchases (6m)", "700")
# =========================
# RIGHT: FUNNEL
# =========================
with right_col:
    st.subheader("Conversion Funnel")
    fig_funnel = creator.draw_funnel()
    st.plotly_chart(fig_funnel, use_container_width=True)

# Create 4 columns to use the middle two as a "centering" or "shrinking" mechanism
# This makes the charts smaller on large screens
_, col_ret, col_clv, _ = st.columns([0.1, 1, 1, 0.1])

with col_ret:
    st.caption("Monthly Retention (%)")
    retention_fig, _ = creator.draw_cohort() 
    # Specifying a smaller width through the column container
    st.pyplot(retention_fig, use_container_width=False)

with col_clv:
    st.caption("LTV Cohort Growth (%)")
    _, clv_fig = creator.draw_cohort()
    st.pyplot(clv_fig, use_container_width=False)


st.divider()
col1, col2, col3 = st.columns([0.5, 2, 1])
with col2:
    st.subheader("Segment Composition")
    treemap = creator.draw_segmentation_treemap()
    st.pyplot(treemap,width="stretch")

st.divider()

# ROW 3: Segment Deep Dive (The filters from sidebar apply here)
st.subheader(f"Segment Analysis: {selected_segment}")
col_dist, col_mean = st.columns(2)

with col_dist:
    # Filter data for distribution
    plot_df = users if selected_segment == "All" else users[users['customer_category'] == selected_segment]
    
    fig_hist = px.histogram(
        plot_df, 
        x=selected_dist_attr, 
        color="customer_category",
        marginal="box",
        title=f"Distribution: {selected_dist_attr.title()}",
        template="plotly_dark", # Changed to dark to match your dashboard
        barmode="overlay"
    )
    
    # Increase height and adjust margins to prevent label cutoff
    fig_hist.update_layout(
        height=600, 
        margin=dict(t=50, b=50, l=50, r=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_mean:
    # Calculation for Mean Comparison
    comp_df = users.groupby('customer_category')[selected_mean_attr].mean().reset_index().sort_values(selected_mean_attr, ascending=False)
    
    fig_bar = px.bar(
        comp_df,
        x='customer_category',
        y=selected_mean_attr,
        text_auto='.2s',
        title=f"Avg {selected_mean_attr.title()} by Group",
        color=selected_mean_attr,
        color_continuous_scale='Blues',
        template="plotly_dark" # Changed to dark
    )
    
    # Match height with the distribution chart for symmetry
    fig_bar.update_layout(
        height=600,
        margin=dict(t=50, b=50, l=50, r=50)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ROW 4: Cohort Performance (The "Leaky Bucket" check)
