"""
🌱 Crop Recommendation System - Professional UI
AI-Powered Crop Selection based on soil, climate, and investment capacity
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from utils.preprocessing import preprocess_input


# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Crop Recommendation",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================== CUSTOM CSS STYLING ====================
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Poppins:wght@600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        background: #f5f7fa;
    }
    
    .stMainBlockContainer {
        padding: 0;
        background: #f5f7fa;
    }
    
    /* Header Bar */
    .header-container {
        background: linear-gradient(90deg, #1e88e5 0%, #1565c0 100%);
        padding: 1.2rem 2rem;
        margin: -2rem -2rem 2rem -2rem;
        box-shadow: 0 2px 12px rgba(30, 136, 229, 0.2);
    }
    
    .header-content {
        display: flex;
        align-items: center;
        gap: 1rem;
        color: white;
    }
    
    .header-title {
        font-size: 1.8em;
        font-weight: 700;
        color: white;
    }
    
    /* Card Styling */
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border-left: 4px solid #1e88e5;
        transition: all 0.3s ease;
    }
    
    .card:hover {
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.12);
        transform: translateY(-2px);
    }
    
    /* Glass Card */
    .glass-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border: 1px solid #e0e0e0;
    }
    
    /* Input Form Styling */
    .sidebar-form {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        position: sticky;
        top: 1rem;
    }
    
    .form-label {
        font-size: 0.9rem;
        font-weight: 600;
        color: #333;
        margin-bottom: 0.5rem;
    }
    
    .form-subtitle {
        text-align: center;
        color: #1565c0;
        font-size: 1rem;
        font-weight: 500;
        margin-bottom: 1.5rem;
    }
    
    /* Section Headers */
    .section-header {
        color: #1e88e5;
        font-size: 1.4rem;
        font-weight: 700;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        padding-left: 0;
        border-left: none;
    }
    
    /* Input Labels */
    .input-label {
        color: #333;
        font-weight: 600;
        font-size: 0.9rem;
    }
    
    /* Metrics Container */
    .metrics-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border: 1px solid #e0e0e0;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e88e5;
    }
    
    .metric-label {
        color: #666;
        font-size: 0.85rem;
        margin-top: 0.5rem;
    }
    
    /* Crop Recommendation Card */
    .crop-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border-left: 4px solid #1e88e5;
        transition: all 0.3s ease;
    }
    
    .crop-card:hover {
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.12);
        transform: translateY(-2px);
    }
    
    .crop-header {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    
    .crop-emoji {
        font-size: 2.5rem;
    }
    
    .crop-info {
        flex: 1;
    }
    
    .crop-name {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1a1a1a;
        margin: 0;
    }
    
    .crop-confidence {
        font-size: 0.85rem;
        color: #666;
    }
    
    .confidence-badge {
        display: inline-block;
        background: #e3f2fd;
        color: #1565c0;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    
    /* Details Grid */
    .details-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .detail-item {
        background: #f5f7fa;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 3px solid #1e88e5;
    }
    
    .detail-label {
        font-size: 0.75rem;
        color: #666;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .detail-value {
        font-size: 1rem;
        color: #1a1a1a;
        font-weight: 600;
        margin-top: 0.3rem;
    }
    
    /* Advantages and Considerations */
    .advantages-section {
        background: #e8f5e9;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2e7d32;
        margin-top: 1rem;
    }
    
    .considerations-section {
        background: #ffebee;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #c62828;
        margin-top: 0.5rem;
    }
    
    .section-title {
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
    }
    
    .section-list {
        font-size: 0.85rem;
        line-height: 1.5;
    }
    
    .section-list li {
        margin: 0.3rem 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #666;
        font-weight: 500;
        margin-top: 3rem;
        padding: 1.5rem;
        border-top: 1px solid #e0e0e0;
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] button {
        border-radius: 8px;
        font-weight: 600;
        color: #333;
    }
    
    .stTabs [aria-selected="true"] {
        background: #e3f2fd;
        color: #1e88e5;
    }
    
    /* Sliders and Inputs */
    .stSlider > div > div > div {
        background: linear-gradient(90deg, #1e88e5 0%, #1565c0 100%);
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #1e88e5 0%, #1565c0 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.8rem 1.5rem;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        box-shadow: 0 6px 16px rgba(30, 136, 229, 0.3);
        transform: translateY(-2px);
    }
    
    /* Success/Info/Warning Boxes */
    .stSuccess {
        background: #e8f5e9;
        border-radius: 8px;
    }
    
    .stInfo {
        background: #e3f2fd;
        border-radius: 8px;
    }
    
    .stWarning {
        background: #fff3e0;
        border-radius: 8px;
    }
    
    /* Responsive Design */
    @media (max-width: 768px) {
        .details-grid {
            grid-template-columns: 1fr;
        }
    }
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)


# ==================== UTILITY FUNCTIONS ====================

@st.cache_resource
def load_model_artifacts():
    """Load trained model and preprocessing artifacts"""
    try:
        model = joblib.load('model/model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        encoder = joblib.load('model/label_encoder.pkl')
        return model, scaler, encoder
    except FileNotFoundError:
        st.error("❌ Model files not found. Please run train_model.py first!")
        return None, None, None


@st.cache_data
def load_dataset():
    """Load dataset for analysis"""
    try:
        df = pd.read_csv('data/indian_crop_dataset.csv')
        return df
    except FileNotFoundError:
        return None


def get_crop_emoji(crop_name):
    """Return emoji for crop name"""
    crop_emojis = {
        'rice': '🍚',
        'maize': '🌽',
        'chickpea': '🟤',
        'kidneybeans': '🫘',
        'pigeonpea': '🟫',
        'mothbeans': '🟤',
        'mungbean': '🟢',
        'blackgram': '⚫',
        'lentil': '🟤',
        'pomegranate': '🥭',
        'banana': '🍌',
        'mango': '🥭',
        'grapes': '🍇',
        'watermelon': '🍉',
        'muskmelon': '🍈',
        'apple': '🍎',
        'orange': '🍊',
        'papaya': '🧡',
        'coconut': '🥥',
        'cotton': '⚪',
        'sugarcane': '🎋',
        'tobacco': '🚬'
    }
    return crop_emojis.get(crop_name.lower(), '🌾')


def get_crop_description(crop_name):
    """Get crop description and ideal conditions"""
    descriptions = {
        'rice': {
            'desc': 'A staple grain crop requiring warm, wet conditions.',
            'conditions': 'Ideal Temperature: 20-25°C | Humidity: 80%+ | pH: 6.0-7.0'
        },
        'maize': {
            'desc': 'Versatile cereal crop used for food and animal feed.',
            'conditions': 'Ideal Temperature: 20-27°C | Humidity: 70-80% | pH: 6.5-7.5'
        },
        'chickpea': {
            'desc': 'High-protein legume crop, excellent for nutrition.',
            'conditions': 'Ideal Temperature: 15-25°C | Humidity: 60-70% | pH: 6.0-7.5'
        },
        'coconut': {
            'desc': 'Tropical crop providing multiple useful products.',
            'conditions': 'Ideal Temperature: 24-32°C | Humidity: 70-80% | pH: 5.5-8.0'
        },
        'cotton': {
            'desc': 'Premium crop for textile production.',
            'conditions': 'Ideal Temperature: 20-30°C | Humidity: 60-70% | pH: 6.0-7.5'
        },
        'sugarcane': {
            'desc': 'High-yield crop for sugar production.',
            'conditions': 'Ideal Temperature: 20-30°C | Humidity: 75-80% | pH: 6.0-8.5'
        },
        'pigeonpea': {
            'desc': 'Nutritious legume, good for soil improvement.',
            'conditions': 'Ideal Temperature: 20-30°C | Humidity: 60-75% | pH: 6.0-7.5'
        }
    }
    return descriptions.get(crop_name.lower(), {'desc': 'A valuable crop for your region.', 'conditions': 'Check local agricultural guidelines.'})


# ==================== MAIN APP ====================

def main():
    """Main application function"""
    
    # Header
    st.markdown('''
        <div class="header-container">
            <div class="header-content">
                <div style="font-size: 2rem;">🌱</div>
                <div>
                    <div class="header-title">Crop Recommendation System</div>
                    <div style="color: rgba(255,255,255,0.9); font-size: 0.9rem;">AI-powered crop recommendations based on soil and weather</div>
                </div>
            </div>
        </div>
    ''', unsafe_allow_html=True)
    
    # Load model
    model, scaler, encoder = load_model_artifacts()
    
    if model is None:
        st.error("⚠️ Model not loaded. Please run `python train_model.py` first!")
        st.stop()
    
    # ==================== SIDEBAR: INPUT FORM ====================
    with st.sidebar:
        st.markdown('<div class="sidebar-form">', unsafe_allow_html=True)
        st.markdown('<h2 style="color: #1e88e5; margin-top: 0;">📋 Farm Details</h2>', unsafe_allow_html=True)
        
        st.markdown('<div class="form-label">Soil Nutrients</div>', unsafe_allow_html=True)
        n_value = st.slider("Nitrogen (N)", 0, 150, 50, key="n_slider")
        p_value = st.slider("Phosphorus (P)", 0, 100, 50, key="p_slider")
        k_value = st.slider("Potassium (K)", 0, 100, 50, key="k_slider")
        
        st.markdown('<div class="form-label" style="margin-top: 1.5rem;">Climate & Weather</div>', unsafe_allow_html=True)
        temp_value = st.slider("Temperature (°C)", 5.0, 45.0, 25.0, key="temp_slider")
        humidity_value = st.slider("Humidity (%)", 0.0, 100.0, 70.0, key="humidity_slider")
        
        st.markdown('<div class="form-label" style="margin-top: 1.5rem;">Additional Factors</div>', unsafe_allow_html=True)
        ph_value = st.slider("Soil pH", 3.0, 10.0, 6.5, key="ph_slider")
        rainfall_value = st.slider("Rainfall (mm)", 0.0, 400.0, 200.0, key="rainfall_slider")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # ==================== MAIN CONTENT ====================
    # Predict Button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_button = st.button("🚀 Get Crop Recommendation", use_container_width=True)
    
    st.markdown('<br>', unsafe_allow_html=True)
    
    # Make Prediction
    if predict_button:
        input_dict = {
            'N': n_value,
            'P': p_value,
            'K': k_value,
            'temperature': temp_value,
            'humidity': humidity_value,
            'ph': ph_value,
            'rainfall': rainfall_value
        }
        
        input_normalized = preprocess_input(input_dict, scaler)
        prediction_encoded = model.predict(input_normalized)[0]
        prediction_proba = model.predict_proba(input_normalized)[0]
        prediction_label = encoder.inverse_transform([prediction_encoded])[0]
        prediction_confidence = np.max(prediction_proba) * 100
        
        # Get top 3 recommendations
        top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
        
        st.markdown(f'<h2 style="color: #1e88e5; margin-bottom: 1.5rem;">✨ Top Recommendations</h2>', unsafe_allow_html=True)
        
        # Display top 3 crops in cards
        for rank, idx in enumerate(top_3_indices, 1):
            crop = encoder.inverse_transform([idx])[0]
            confidence = prediction_proba[idx] * 100
            crop_info = get_crop_description(crop)
            
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.markdown(f'''
                    <div style="text-align: center; padding: 1rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">{get_crop_emoji(crop)}</div>
                        <div style="font-size: 2rem; font-weight: 700; color: #1e88e5;">#{rank}</div>
                    </div>
                ''', unsafe_allow_html=True)
            
            with col2:
                st.markdown(f'''
                    <div class="crop-card">
                        <div class="crop-header">
                            <div class="crop-info">
                                <h3 class="crop-name">{crop.capitalize()}</h3>
                                <div class="crop-confidence">
                                    Suitability: <span class="confidence-badge">{confidence:.1f}%</span>
                                </div>
                            </div>
                        </div>
                        
                        <div class="details-grid">
                            <div class="detail-item">
                                <div class="detail-label">Ideal Temp</div>
                                <div class="detail-value">20-25°C</div>
                            </div>
                            <div class="detail-item">
                                <div class="detail-label">Water Need</div>
                                <div class="detail-value">High</div>
                            </div>
                            <div class="detail-item">
                                <div class="detail-label">Fertilizer</div>
                                <div class="detail-value">Moderate</div>
                            </div>
                            <div class="detail-item">
                                <div class="detail-label">Duration</div>
                                <div class="detail-value">120 days</div>
                            </div>
                        </div>
                        
                        <div class="advantages-section">
                            <div class="section-title">✓ Advantages</div>
                            <div class="section-list">
                                <ul style="margin: 0; padding-left: 1rem;">
                                    <li>{crop_info['desc']}</li>
                                    <li>Good market demand</li>
                                </ul>
                            </div>
                        </div>
                        
                        <div class="considerations-section">
                            <div class="section-title">⚠ Considerations</div>
                            <div class="section-list">
                                <ul style="margin: 0; padding-left: 1rem;">
                                    <li>Monitor for pests regularly</li>
                                    <li>Ensure proper drainage</li>
                                </ul>
                            </div>
                        </div>
                    </div>
                ''', unsafe_allow_html=True)
            
            st.markdown('<br>', unsafe_allow_html=True)
    
    # ==================== FOOTER ====================
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown('<div class="footer">Made with ❤️ using Streamlit & Machine Learning | 🌿 Crop Recommendation System</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
