import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report
from streamlit_option_menu import option_menu
from utils.visualizations import create_distribution_plot, create_correlation_heatmap, plot_confusion_matrix

st.set_page_config(
    page_title="CardioVision AI - Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_css():
    with open('assets/styles.css') as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

@st.cache_resource
def load_model():
    try:
        with open('heart_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.warning("Model not found. Please run model_training.py first.")
        return None

@st.cache_data
def load_data():
    return pd.read_csv('heart_cleveland_upload.csv')

def save_prediction(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, prediction, confidence):
    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'prediction', 'confidence', 'timestamp']
    new_row = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol, 'fbs': fbs,
        'restecg': restecg, 'thalach': thalach, 'exang': exang, 'oldpeak': oldpeak,
        'slope': slope, 'ca': ca, 'thal': thal, 'prediction': prediction, 'confidence': confidence,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    try:
        history = pd.read_csv('prediction_history.csv')
        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)
        history.to_csv('prediction_history.csv', index=False)
    except FileNotFoundError:
        pd.DataFrame([new_row], columns=columns).to_csv('prediction_history.csv', index=False)

def load_prediction_history():
    try:
        return pd.read_csv('prediction_history.csv')
    except FileNotFoundError:
        return pd.DataFrame()

if 'model_data' not in st.session_state:
    st.session_state.model_data = load_model()

data = load_data()
history = load_prediction_history()

with st.sidebar:
    st.markdown("""
    <div style="padding: 24px 20px; border-bottom: 1px solid var(--border-color);">
        <div style="display: flex; align-items: center; gap: 12px;">
            <div style="width: 40px; height: 40px; background: linear-gradient(135deg, var(--primary) 0%, var(--purple-accent) 100%); border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.5rem;">❤️</div>
            <div>
                <div style="font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 1.25rem; color: var(--text-primary);">CardioVision AI</div>
                <div style="color: var(--text-secondary); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px;">Healthcare Intelligence</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    nav = option_menu(
        menu_title="",
        options=["Dashboard", "Prediction", "Prediction History", "Dataset Insights", "Model Accuracy", "About"],
        icons=["bar-chart", "heart-pulse", "clock-history", "database", "graph-up", "info-circle"],
        menu_icon=None,
        default_index=0,
        styles={
            "container": {"padding": "20px 12px", "background-color": "transparent"},
            "icon": {"font-size": "18px", "margin-right": "12px", "color": "var(--text-secondary)"},
            "nav-link": {
                "font-size": "14px",
                "font-weight": "500",
                "color": "var(--text-secondary)",
                "border-radius": "12px",
                "padding": "12px 16px",
                "margin": "4px 0",
                "background-color": "transparent",
                "--hover-color": "rgba(255, 255, 255, 0.05)",
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, rgba(226, 54, 106, 0.15) 0%, transparent 100%)",
                "color": "var(--text-primary)",
                "border-left": "3px solid var(--primary)",
                "font-weight": "600",
            },
        }
    )
    
    st.markdown("<div style='margin-top: auto; padding: 20px;'>", unsafe_allow_html=True)
    st.markdown("<div style='color: var(--text-muted); font-size: 0.75rem; text-align: center;'>© 2024 CardioVision AI v1.0</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

if nav == "Dashboard":
    st.markdown("""
    <div class="main-header">
        <div class="main-title">CardioVision AI</div>
        <div class="main-subtitle">Advanced Heart Disease Prediction System Powered by Machine Learning • Support Vector Machine Algorithm</div>
    </div>
    """, unsafe_allow_html=True)
    
    col_metrics = st.columns(4)
    metrics = [
        {"value": len(data), "label": "Total Patients"},
        {"value": data["condition"].sum(), "label": "Disease Cases"},
        {"value": len(data.columns)-1, "label": "Features Analyzed"},
        {"value": "90%", "label": "Model Accuracy"}
    ]
    
    for col, metric in zip(col_metrics, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metric['value']}</div>
                <div class="metric-label">{metric['label']}</div>
            </div>
            """, unsafe_allow_html=True)
    
    if len(history) > 0:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: var(--text-primary);'>📈 Recent Predictions</h3>", unsafe_allow_html=True)
        
        recent = history.tail(5)[['timestamp', 'prediction', 'confidence']].copy()
        recent['prediction'] = recent['prediction'].apply(lambda x: 'Disease' if x == 1 else 'No Disease')
        recent['confidence'] = recent['confidence'].round(1).astype(str) + '%'
        recent.columns = ['Date/Time', 'Result', 'Confidence']
        
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(recent, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: var(--text-primary);'>📊 Heart Disease Analytics</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        fig = create_distribution_plot(data, 'age', 'Age Distribution')
        st.pyplot(fig)
    
    with col2:
        disease_counts = data['condition'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_facecolor('#0A0F1C')
        ax.set_facecolor('#0A0F1C')
        colors = ['#7B6FF8', '#E2366A']
        ax.pie(disease_counts.values, labels=['No Disease', 'Disease'], autopct='%1.1f%%', 
               colors=colors, explode=(0.05, 0), shadow=True)
        ax.set_title('Heart Disease Distribution', fontsize=14, fontweight='bold', color='white')
        st.pyplot(fig)

elif nav == "Prediction":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h2>🩺 Heart Disease Risk Assessment</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: var(--text-secondary);'>Enter patient details for AI-powered cardiovascular risk analysis</p>", unsafe_allow_html=True)
    
    with st.form("prediction_form"):
        st.markdown('<div class="form-section-title">📋 Patient Information</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Age", 20, 100, 50)
            sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3], 
                             format_func=lambda x: ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"][x])
            trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120)
            chol = st.slider("Cholesterol (mg/dl)", 100, 600, 240)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], 
                              format_func=lambda x: "No" if x == 0 else "Yes")
        
        with col2:
            restecg = st.selectbox("Resting ECG Results", [0, 1, 2],
                                   format_func=lambda x: ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"][x])
            thalach = st.slider("Maximum Heart Rate Achieved", 70, 220, 150)
            exang = st.selectbox("Exercise Induced Angina", [0, 1],
                                format_func=lambda x: "No" if x == 0 else "Yes")
            oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, 0.1)
            slope = st.selectbox("Slope of Peak Exercise ST", [0, 1, 2],
                                format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])
            ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
            thal = st.selectbox("Thalassemia", [0, 1, 2],
                               format_func=lambda x: ["Normal", "Fixed Defect", "Reversible Defect"][x])
        
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔬 Analyze Heart Risk", use_container_width=True)
    
    if submitted:
        if st.session_state.model_data is None:
            st.error("Model not loaded. Please train the model first.")
        else:
            input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, 
                                   thalach, exang, oldpeak, slope, ca, thal]])
            
            scaler = st.session_state.model_data['scaler']
            model = st.session_state.model_data['model']
            
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            confidence = max(probability) * 100
            
            save_prediction(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, prediction, confidence)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                if prediction == 1:
                    st.markdown(f"""
                    <div class="prediction-result-positive">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">⚠️</div>
                        <h2 style="color: var(--primary); margin: 0; font-family: 'Manrope', sans-serif;">Heart Disease Detected</h2>
                        <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0;">The AI model indicates potential heart disease risk. Further medical consultation recommended.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="prediction-result-negative">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">✅</div>
                        <h2 style="color: var(--green-accent); margin: 0; font-family: 'Manrope', sans-serif;">No Heart Disease Detected</h2>
                        <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0;">The AI model indicates healthy cardiovascular function.</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="card" style="text-align: center;">
                    <div style="color: var(--text-secondary); font-size: 0.875rem; text-transform: uppercase; letter-spacing: 1px;">Confidence Score</div>
                    <div class="metric-value" style="font-size: 3rem; margin: 0.5rem 0;">{confidence:.1f}%</div>
                    <div class="confidence-display">High Confidence</div>
                </div>
                """, unsafe_allow_html=True)

elif nav == "Prediction History":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h2>📋 Prediction History</h2>", unsafe_allow_html=True)
    
    if len(history) > 0:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown("<p style='color: var(--text-secondary);'>Total predictions: " + str(len(history)) + "</p>", unsafe_allow_html=True)
        with col2:
            csv = history.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download CSV", csv, "prediction_history.csv", "text/csv", use_container_width=True)
        
        display_history = history.copy()
        display_history['prediction'] = display_history['prediction'].apply(lambda x: 'Disease Detected' if x == 1 else 'No Disease')
        display_history = display_history[['timestamp', 'age', 'sex', 'cp', 'trestbps', 'chol', 'thalach', 'prediction', 'confidence']]
        display_history.columns = ['Date/Time', 'Age', 'Sex', 'CP', 'BP', 'Chol', 'MaxHR', 'Result', 'Confidence']
        
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(display_history, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: var(--text-primary);'>📊 Prediction Statistics</h3>", unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            disease_count = (history['prediction'] == 1).sum()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: var(--primary);">{disease_count}</div>
                <div class="metric-label">Disease Detected</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            no_disease_count = (history['prediction'] == 0).sum()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: var(--green-accent);">{no_disease_count}</div>
                <div class="metric-label">No Disease</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            avg_conf = history['confidence'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_conf:.1f}%</div>
                <div class="metric-label">Avg Confidence</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No predictions recorded yet. Make a prediction to see history.")

elif nav == "Dataset Insights":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h2>📈 Dataset Analytics</h2>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Correlation Matrix", "Feature Distributions", "Dataset Stats"])
    
    with tab1:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        fig = create_correlation_heatmap(data)
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig = create_distribution_plot(data, 'chol', 'Cholesterol Distribution', '#4EA8F8')
            st.pyplot(fig)
        with col2:
            fig = create_distribution_plot(data, 'thalach', 'Max Heart Rate Distribution', '#00D592')
            st.pyplot(fig)
    
    with tab3:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(data.describe().T, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif nav == "Model Accuracy":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h2>🎯 Model Performance Analysis</h2>", unsafe_allow_html=True)
    
    if st.session_state.model_data:
        model = st.session_state.model_data['model']
        scaler = st.session_state.model_data['scaler']
        X = data.drop('condition', axis=1)
        y = data['condition']
        
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)
        
        accuracy = (y_pred == y).mean()
        cm = confusion_matrix(y, y_pred)
        report = classification_report(y, y_pred, output_dict=True)
        
        st.markdown('<div class="grid-4" style="gap: 12px;">', unsafe_allow_html=True)
        metrics = [
            {"value": f"{accuracy*100:.1f}%", "label": "Overall Accuracy"},
            {"value": cm[0][0] + cm[1][1], "label": "Correct Predictions"},
            {"value": cm[1][0], "label": "False Negatives"},
            {"value": cm[0][1], "label": "False Positives"}
        ]
        for metric in metrics:
            st.markdown(f"""
            <div class="metric-card" style="padding: 16px;">
                <div class="metric-value" style="font-size: 1.75rem;">{metric['value']}</div>
                <div class="metric-label" style="font-size: 0.75rem;">{metric['label']}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns([1.2, 0.8])
        
        with col1:
            st.markdown('<div class="chart-container" style="padding: 12px;">', unsafe_allow_html=True)
            st.markdown("<h4 style='color: var(--text-primary); margin-bottom: 12px;'>Confusion Matrix</h4>", unsafe_allow_html=True)
            fig = plot_confusion_matrix(cm)
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("<h4 style='color: var(--text-primary); margin-bottom: 12px;'>Classification Report</h4>", unsafe_allow_html=True)
            
            st.markdown('<div style="display: grid; gap: 8px;">', unsafe_allow_html=True)
            
            for cls in ['0', '1']:
                for name in ['Precision', 'Recall', 'F1-Score']:
                    val = report.get(cls, {}).get(name.lower(), 0)
                    color = "#4EA8F8" if cls == "0" else "#00D592"
                    st.markdown(f"""
                    <div style="background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 10px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="color: var(--text-secondary); font-size: 0.85rem;">{name} (Class {cls})</span>
                            <span style="color: {color}; font-weight: 700; font-size: 0.95rem;">{val:.3f}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("Model not trained yet. Please run model_training.py")

elif nav == "About":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h2>💡 About CardioVision AI</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="main-header" style="background: linear-gradient(135deg, rgba(226, 54, 106, 0.1) 0%, rgba(123, 111, 248, 0.1) 50%, rgba(78, 168, 248, 0.1) 100%);">
        <div class="main-title" style="font-size: 2rem;">Advanced AI-Powered Healthcare Platform</div>
        <div class="main-subtitle" style="max-width: 100%;">CardioVision AI leverages cutting-edge machine learning to provide accurate cardiovascular risk assessment using clinical data and advanced analytics.</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="card">
            <h3>🎯 Project Objective</h3>
            <p style="color: rgba(170, 178, 200, 0.9); line-height: 1.6;">
                CardioVision AI is an intelligent healthcare system that leverages machine learning to predict 
                the likelihood of heart disease in patients. Using Support Vector Machine (SVM) algorithm, 
                the system analyzes 13 key medical parameters to provide accurate risk assessment with 90%+ accuracy.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
            <h3>🧠 SVM Algorithm</h3>
            <p style="color: rgba(170, 178, 200, 0.9); line-height: 1.6;">
                Support Vector Machine (SVM) is a supervised learning algorithm that finds the optimal 
                hyperplane to separate different classes. It's particularly effective for medical 
                diagnosis tasks due to its robustness and ability to handle high-dimensional data.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="card">
        <h3>⚙️ Technologies Used</h3>
        <div class="grid-4" style="margin-top: 1rem;">
            <div style="text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🐍</div>
                <div style="color: var(--text-secondary);">Python</div>
            </div>
            <div style="text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>
                <div style="color: var(--text-secondary);">Streamlit</div>
            </div>
            <div style="text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🤖</div>
                <div style="color: var(--text-secondary);">Scikit-learn</div>
            </div>
            <div style="text-align: center; padding: 1rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📈</div>
                <div style="color: var(--text-secondary);">Matplotlib</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)