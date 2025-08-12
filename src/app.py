# src/app.py
import streamlit as st
import pandas as pd
import numpy as np
from data_loader import get_clean_data
from visualization import plot_price_distribution, plot_price_vs_horsepower, plot_correlation_heatmap
from model import train_and_evaluate, save_pipeline, load_pipeline
import os

DATA_PATH = 'data/cars.csv'
MODEL_PATH = 'models/pipeline.joblib'

st. set_page_config(page_title='Car Price Explorer', layout='wide')

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return get_clean_data(path)

@st.cache_resource
def load_model_if_exists(path: str):
    if os.path.exists(path):
        return load_pipeline(path)
    return None

def main():
    st.title('Car Price Explorer')
    st.write('Upload a CSV or use the default dataset to explore car prices and build a price model.')

    # Sidebar - data selection $ model controls
    st.sidebar.header('Data & Model')
    uploaded = st.sidebar.file_uploader('Upload CSV', type=['csv'])
    if uploaded is not None:
        df = get_clean_data(uploaded)
    else:
        df = load_data(DATA_PATH)

    st.sidebar.write(f'Rows: {len(df)}')

    # Data Preview
    st.subheader("Data Preview")
    st.dataframe(df.head(100))

    # Basic stats
    st.subheader('Summary Statistics')
    st.write(df.describe())

    # Visualization
    st.subheader('Visualization')
    col1, col2 = st.columns(2)
    with col1:
        fig1 = plot_price_distribution(df, log_scale=False)
        st.pyplot(fig1)
    with col2:
        fig2 = plot_price_vs_horsepower(df)
        st.pyplot(fig2)

    # Correlation heatmap
    st.subheader('Correlation Matrix')
    fig3 = plot_correlation_heatmap(df)
    st.pyplot(fig3)

    # Model Training
    st.sidebar.subheader("Train Model")
    model_choice = st.sidebar.selectbox("Model Type", ['random_forest', 'linear'])
    if st.sidebar.button('Train Model'):
        with st.spinner('Training...'):
            pipeline, metrics = train_and_evaluate(df, model_type=model_choice)
            os.makedirs('Models', exist_ok=True)
            save_pipeline(pipeline, MODEL_PATH)
            st.success('Model Trained and Saved')
            st.write(metrics)

    # Load existing model
    model = load_model_if_exists(MODEL_PATH)
    if model is not None:
        st.sidebar.success("Model Loaded From Disk.")
        st.subheader("Prediction")
        # Build an input form with default values from dataset medians
        default = df.median(numeric_only=True, skipna=True)
        comp = st.selectbox('Company', options=sorted(df['company'].dropna().unique()))
        engine = st.selectbox('Engine', options=sorted(df['engine'].dropna().unique()))
        fuel_type = st.selectbox('Fuel Type', options=sorted(df['fuel_type'].dropna().unique()))
        horsepower = st.number_input('Horsepower', value=float(default.get('horsepower', 400)))
        cc = st.number_input('CC / Battery', value=float(default.get('cc_battery', 2000)))
        top_speed = st.number_input('Top Speed (km/h)', value=float(default.get('top_speed', 250)))
        zero100 = st.number_input('0-100 KM/H (sec)', value = float(default.get('0_to_100', 5.0)))
        seats = st.number_input('Seats', value=int(default.get('seats', 2)))
        torque = st.number_input('Torque (Nm)', value=float(default.get('torque', 500)))

        if st.button('Predict Price'):
            input_df = pd.DataFrame([{
                'company': comp,
                'engine': engine,
                'fuel_type': fuel_type,
                'horsepower': horsepower,
                'top_speed': top_speed,
                'cc_battery': cc,
                'seats': seats,
                '0_to_100': zero100,
                'torque': torque,
            }])
            pred = model.predict(input_df[0])
            st.metric('Estimated Price', f'${pred:,.0f}')

if __name__ == '__main__':
    main()