# -*- coding: utf-8 -*-
import streamlit as st
import numpy as np
import joblib
import os
import warnings
from utils.preprocessing import preprocess_input
from PIL import Image

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Crop Recommendation System", layout="wide")

# Modern minimalist styling with nature tones
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    body {
        background-color: #f9f7f2;
    }
    
    .main-header {
        text-align: center;
        color: #00d4ff;
        font-size: 3.5em;
        font-weight: bold;
        margin-bottom: 5px;
        text-shadow: 0 0 30px rgba(0,212,255,0.6), 0 0 60px rgba(0,212,255,0.3);
        letter-spacing: 2px;
    }
    
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1.1em;
        margin-bottom: 40px;
        letter-spacing: 1px;
        font-style: italic;
    }
    
    .info-card {
        padding: 20px;
        border-radius: 15px;
        color: white;
        font-weight: 600;
        margin-bottom: 15px;
        border-left: 5px solid;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: transform 0.3s ease;
    }
    
    .info-card:hover {
        transform: translateY(-5px);
    }
    
    .cyan-card {
        background: linear-gradient(135deg, #00d4ff 0%, #0099cc 100%);
        border-left-color: #00ffff;
    }
    
    .green-card {
        background: linear-gradient(135deg, #00ff00 0%, #00cc00 100%);
        border-left-color: #00ff00;
    }
    
    .orange-card {
        background: linear-gradient(135deg, #ff9900 0%, #ff6600 100%);
        border-left-color: #ffcc00;
    }
    
    .purple-card {
        background: linear-gradient(135deg, #9966ff 0%, #6633cc 100%);
        border-left-color: #cc99ff;
    }
    
    .section-title {
        color: #00d4ff;
        font-size: 1.8em;
        font-weight: bold;
        margin-top: 20px;
        margin-bottom: 25px;
        border-bottom: 3px solid #00d4ff;
        padding-bottom: 15px;
        text-shadow: 0 0 10px rgba(0,212,255,0.3);
    }
    
    .recommendation-card-container {
        display: flex;
        flex-wrap: wrap;
        gap: 20px;
        margin-bottom: 30px;
    }
    
    .recommendation-card {
        flex: 1;
        min-width: 280px;
        border-radius: 20px;
        border: 2px solid;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0,0,0,0.5);
        transition: all 0.4s cubic-bezier(0.23, 1, 0.320, 1);
        background: linear-gradient(135deg, rgba(10,30,60,0.9), rgba(10,20,40,0.8));
        position: relative;
    }
    
    .recommendation-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: radial-gradient(circle at top right, rgba(0,255,0,0.05), transparent);
        pointer-events: none;
    }
    
    .recommendation-card:hover {
        transform: translateY(-12px) scale(1.02);
        box-shadow: 0 15px 50px rgba(0,0,0,0.7), 0 0 30px rgba(0,212,255,0.2);
        border-width: 3px;
    }
    
    .rec-rank-1 {
        border-color: #00ff00;
    }
    
    .rec-rank-1 .card-header {
        background: linear-gradient(135deg, rgba(0,255,0,0.2), rgba(0,100,0,0.2));
        border-bottom: 2px solid #00ff00;
    }
    
    .rec-rank-2 {
        border-color: #00d4ff;
    }
    
    .rec-rank-2 .card-header {
        background: linear-gradient(135deg, rgba(0,212,255,0.2), rgba(0,100,150,0.2));
        border-bottom: 2px solid #00d4ff;
    }
    
    .rec-rank-3 {
        border-color: #ff9900;
    }
    
    .rec-rank-3 .card-header {
        background: linear-gradient(135deg, rgba(255,153,0,0.2), rgba(255,100,0,0.2));
        border-bottom: 2px solid #ff9900;
    }
    
    .card-header {
        padding: 20px;
        text-align: center;
    }
    
    .card-header-title {
        font-size: 1.4em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    
    .card-content {
        padding: 20px;
    }
    
    .confidence-label {
        font-size: 0.9em;
        color: #999;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
    }
    
    .confidence-bar {
        height: 12px;
        border-radius: 10px;
        overflow: hidden;
        background: #1a1a1a;
        border: 1px solid #333;
        margin-bottom: 15px;
    }
    
    .about-section {
        border: 3px solid #00d4ff;
        border-radius: 20px;
        padding: 40px 30px;
        background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(0,100,150,0.08));
        margin-top: 40px;
        box-shadow: 0 8px 32px rgba(0,212,255,0.15), inset 0 0 20px rgba(0,212,255,0.05);
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .about-section:hover {
        box-shadow: 0 10px 40px rgba(0,212,255,0.25), inset 0 0 25px rgba(0,212,255,0.1);
    }
    
    .about-title {
        font-size: 2.2em;
        font-weight: bold;
        color: #00ff00;
        margin-bottom: 8px;
        letter-spacing: 1px;
    }
    
    .about-subtitle {
        font-size: 1.2em;
        color: #888;
        margin-bottom: 25px;
        letter-spacing: 0.5px;
    }
    
    .about-text {
        color: #ddd;
        line-height: 1.8;
        font-size: 1em;
        margin-bottom: 25px;
    }
    
    .about-stats {
        color: #00ff00;
        font-weight: bold;
        margin-top: 20px;
        font-size: 1.1em;
    }
    
    .about-divider {
        border-top: 1px solid rgba(0,212,255,0.3);
        margin: 25px 0;
    }
    
    .about-tech {
        color: #ddd;
        font-size: 0.95em;
        line-height: 1.6;
    }
    
    .footer-section {
        border-top: 2px solid #00d4ff;
        margin-top: 50px;
        padding-top: 40px;
        padding-bottom: 20px;
        background: linear-gradient(180deg, rgba(0,212,255,0.05), transparent);
    }
    
    .footer-title {
        color: #00d4ff;
        font-size: 1.5em;
        font-weight: bold;
        margin-bottom: 25px;
        text-align: center;
        text-shadow: 0 0 15px rgba(0,212,255,0.4);
        letter-spacing: 1px;
    }
    
    .model-details-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 15px;
    }
    
    .model-detail-box {
        background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(0,100,150,0.1));
        border: 1.5px solid #00d4ff;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    
    .model-detail-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,212,255,0.3);
        border-color: #00ffff;
    }
    
    .model-detail-label {
        color: #999;
        font-size: 0.85em;
        margin-bottom: 8px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .model-detail-value {
        color: #00ff00;
        font-size: 1.2em;
        font-weight: bold;
    }
    
    .model-list {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 15px;
        margin-top: 15px;
    }
    
    .model-item {
        background: linear-gradient(135deg, rgba(0,255,0,0.1), rgba(0,200,0,0.05));
        border: 1.5px solid #00ff00;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        color: #00ff00;
        font-weight: 600;
        font-size: 0.95em;
        box-shadow: 0 4px 12px rgba(0,255,0,0.1);
        transition: all 0.3s ease;
    }
    
    .model-item:hover {
        transform: translateY(-3px);
        border-color: #00ffff;
        box-shadow: 0 6px 18px rgba(0,255,0,0.25);
        color: #00ffff;
    }
    
    .footer-bottom {
        text-align: center;
        margin-top: 25px;
        padding-top: 15px;
        border-top: 1px solid #333;
        color: #666;
        font-size: 0.85em;
    }
    
    img {
        height: 200px;
        object-fit: cover;
        border-radius: 8px;
    }
    
    /* Input Section Styling */
    .stSlider {
        margin-bottom: 15px;
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #0099cc 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: bold !important;
        padding: 12px 30px !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 15px rgba(0,212,255,0.4) !important;
        transition: all 0.3s ease !important;
        font-size: 1.1em !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 25px rgba(0,212,255,0.6) !important;
        background: linear-gradient(135deg, #00e6ff 0%, #00aadd 100%) !important;
    }
    
    /* Divider Styling */
    hr {
        border-color: rgba(0,212,255,0.3) !important;
        border-width: 1px !important;
        margin: 40px 0 !important;
    }
    
    /* Input Container */
    .stContainer {
        background: transparent !important;
    }
    
    /* Info Box Styling */
    .stInfo {
        background-color: rgba(0,212,255,0.1) !important;
        border-left: 4px solid #00d4ff !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_artifacts():
    try:
        # Try multiple path strategies
        possible_paths = []
        
        # Strategy 1: Use __file__ directory
        base_path = os.path.dirname(os.path.abspath(__file__))
        possible_paths.append(base_path)
        
        # Strategy 2: Use current working directory
        possible_paths.append(os.getcwd())
        
        # Strategy 3: Check if we're in a subdirectory
        if os.path.basename(os.getcwd()) != 'crop_recommendation':
            crop_rec_path = os.path.join(os.getcwd(), 'crop_recommendation')
            if os.path.exists(crop_rec_path):
                possible_paths.append(crop_rec_path)
        
        model_path = None
        for path in possible_paths:
            test_model_path = os.path.join(path, 'model', 'model.pkl')
            if os.path.exists(test_model_path):
                model_path = path
                break
        
        # If model not found, try to train it
        if model_path is None:
            # Use the first viable path (typically __file__ directory)
            model_path = possible_paths[0]
            model_dir = os.path.join(model_path, 'model')
            
            # Check if Dataset directory exists
            dataset_path = os.path.join(model_path, 'Dataset')
            data_path = os.path.join(model_path, 'data')
            
            if os.path.exists(dataset_path) or os.path.exists(data_path):
                # Try to import and run training
                try:
                    from train_model import train_model as train_fn
                    original_cwd = os.getcwd()
                    os.chdir(model_path)
                    train_fn()
                    os.chdir(original_cwd)
                except Exception as train_error:
                    os.chdir(original_cwd) if 'original_cwd' in locals() else None
                    return None, None, None, f"Training failed: {str(train_error)}"
            else:
                return None, None, None, f"Model files not found at {model_path}/model/ and Dataset directory missing. Cannot auto-train."
        
        model = joblib.load(os.path.join(model_path, 'model/model.pkl'))
        scaler = joblib.load(os.path.join(model_path, 'model/scaler.pkl'))
        try:
            encoders = joblib.load(os.path.join(model_path, 'model/encoders.pkl'))
        except:
            encoders = {'crop': joblib.load(os.path.join(model_path, 'model/label_encoder.pkl'))}
        return model, scaler, encoders, None
    except Exception as e:
        return None, None, None, str(e)

def get_crop_images(crop_name):
    """Get all crop images from crop-specific folder in crop_images"""
    base_path = os.path.dirname(os.path.abspath(__file__))
    crop_images_dir = os.path.join(base_path, 'crop_images')
    
    images = []
    crop_folder_path = None
    
    # Mapping of model crop names to actual folder names
    crop_folder_mapping = {
        'Arhar/Tur': 'Arhar_Tur',
        'Arhar': 'Arhar',
    }
    
    # Try exact match first with mapping
    if crop_name in crop_folder_mapping:
        crop_folder_path = os.path.join(crop_images_dir, crop_folder_mapping[crop_name])
    
    # Try direct folder (exact name)
    if crop_folder_path is None or not os.path.exists(crop_folder_path):
        direct_path = os.path.join(crop_images_dir, crop_name)
        if os.path.exists(direct_path):
            crop_folder_path = direct_path
    
    # Case-insensitive search if not found yet
    if crop_folder_path is None or not os.path.exists(crop_folder_path):
        try:
            all_folders = [f for f in os.listdir(crop_images_dir) if os.path.isdir(os.path.join(crop_images_dir, f))]
            
            # Try exact case-insensitive match
            for folder in all_folders:
                if folder.lower() == crop_name.lower():
                    crop_folder_path = os.path.join(crop_images_dir, folder)
                    break
            
            # Try with slash/underscore conversion
            if crop_folder_path is None or not os.path.exists(crop_folder_path):
                normalized_crop = crop_name.replace('_', '/').lower()
                for folder in all_folders:
                    normalized_folder = folder.replace('_', '/').lower()
                    if normalized_folder == normalized_crop:
                        crop_folder_path = os.path.join(crop_images_dir, folder)
                        break
        except:
            pass
    
    # Check if folder exists
    if crop_folder_path is None or not os.path.exists(crop_folder_path):
        return images
    
    # Find all images in the folder (support more formats including webp)
    try:
        for file in os.listdir(crop_folder_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.avif', '.webp')):
                image_path = os.path.join(crop_folder_path, file)
                try:
                    images.append(Image.open(image_path))
                except:
                    continue
    except:
        pass
    
    return images

st.markdown('<div class="main-header">CROP RECOMMENDATION SYSTEM</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Crop Recommendation Based on Your Farm Conditions</div>', unsafe_allow_html=True)

# Info cards
col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    <div class="info-card cyan-card">
        <span style="font-size: 1.3em;">[NPK] What is NPK?</span><br><br>
        NPK stands for Nitrogen, Phosphorus, and Potassium - the three primary nutrients essential for crop growth and development.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card orange-card">
        <span style="font-size: 1.3em;">+ Key Benefits</span><br><br>
        * Balanced Nutrition<br>
        * Better Crop Health<br>
        * Higher Yield Quality<br>
        * Sustainable Farming
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card green-card">
        <span style="font-size: 1.3em;">[?] How It Works</span><br><br>
        Our AI model analyzes soil nutrients, temperature, humidity, pH, and rainfall to recommend the best crops for your farm.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card purple-card">
        <span style="font-size: 1.3em;">[*] System Accuracy</span><br><br>
        99.94% Accuracy | Decision Tree, Random Forest, SVM, XGBoost | 8313+ Training Samples
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Input section
st.markdown('<div class="section-title">[+] Enter Your Farm Details</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    n_value = st.slider("Nitrogen (N) - mg/kg", 0, 150, 50, key="n_slider")
    temp_value = st.slider("Temperature - °C", 5.0, 45.0, 25.0, step=0.5, key="temp_slider")

with col2:
    p_value = st.slider("Phosphorus (P) - mg/kg", 0, 100, 50, key="p_slider")
    humidity_value = st.slider("Humidity - %", 0.0, 100.0, 70.0, step=1.0, key="humidity_slider")

with col3:
    k_value = st.slider("Potassium (K) - mg/kg", 0, 100, 50, key="k_slider")
    ph_value = st.slider("Soil pH", 3.0, 10.0, 6.5, step=0.1, key="ph_slider")

rainfall_value = st.slider("Rainfall - mm", 0.0, 400.0, 200.0, step=10.0, key="rainfall_slider")

# Load model
model, scaler, encoders, error_msg = load_model_artifacts()

if error_msg:
    st.error(f"[!] Error: {error_msg}")
    st.stop()

crop_encoder = encoders.get('crop') if encoders else None

# Button to get recommendations
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    button_clicked = st.button("[>] Get Crop Recommendations", use_container_width=True, key="rec_button")

if button_clicked:
    try:
        input_dict = {
            'n': n_value,
            'p': p_value,
            'k': k_value,
            'temperature': temp_value,
            'humidity': humidity_value,
            'ph': ph_value,
            'rainfall': rainfall_value
        }
        
        input_normalized = preprocess_input(input_dict, scaler, encoders)
        prediction_proba = model.predict_proba(input_normalized)[0]
        
        top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
        
        st.markdown("---")
        st.markdown('<div class="section-title">[#] Top Recommended Crops</div>', unsafe_allow_html=True)
        
        # Display 3 cards side by side
        cols = st.columns(3, gap="medium")
        
        colors_rank = ['rec-rank-1', 'rec-rank-2', 'rec-rank-3']
        emojis = ['[1]', '[2]', '[3]']
        confidence_colors = ['#00ff00', '#00d4ff', '#ff9900']
        
        for col_idx, (col, rank_num) in enumerate(zip(cols, [1, 2, 3])):
            idx = top_3_indices[col_idx]
            crop = crop_encoder.inverse_transform([idx])[0]
            confidence = prediction_proba[idx] * 100
            confidence_str = f"{confidence:.1f}"
            
            with col:
                # Build and render recommendation card
                card_class = colors_rank[col_idx]
                emoji = emojis[col_idx]
                color = confidence_colors[col_idx]
                
                card_html = f'<div class="recommendation-card {card_class}"><div class="card-header"><div class="card-header-title">{emoji} {crop.upper()}</div><div style="font-size: 0.85em; color: #aaa;">Rank #{rank_num}</div></div><div class="card-content"><div class="confidence-label"><span>Confidence Level</span><span style="color: {color}; font-weight: bold;">{confidence_str}%</span></div><div class="confidence-bar"><div style="background: linear-gradient(90deg, {color}, {color}dd); height: 100%; width: {confidence}%; border-radius: 10px;"></div></div></div></div>'
                st.markdown(card_html, unsafe_allow_html=True)
                
                # Show images - Display up to 2 images side by side
                crop_images = get_crop_images(crop)
                if crop_images:
                    img_cols = st.columns(min(2, len(crop_images)))
                    for i, img_col in enumerate(img_cols):
                        if i < len(crop_images):
                            with img_col:
                                st.image(crop_images[i], use_container_width=True, caption=None)
                else:
                    st.info("[*] No images available")
        
        st.markdown("---")
        
        # About section
        st.markdown("""
        <div class="about-section">
            <div class="about-title">About This Application</div>
            <div class="about-subtitle">[*] Intelligent Crop Recommendation System</div>
            <div class="about-text">
                An AI-powered application using Machine Learning and Data Science to recommend the most suitable crops based on soil nutrients, weather conditions, and environmental factors.
            </div>
            <div class="about-divider"></div>
            <div style="color: #888; font-size: 0.95em; margin-bottom: 15px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;">Model Details:</div>
            <div class="about-text" style="font-size: 0.95em; margin-bottom: 15px;">
                Optimized Random Forest | 80.29% Test Accuracy | Real-time Predictions
            </div>
            <div class="about-divider"></div>
            <div class="about-tech">
                <div style="margin-bottom: 12px; font-weight: 600;">Created with Machine Learning & Data Science</div>
                <div style="margin-bottom: 12px;">Powered by scikit-learn • Random Forest (Optimized) • Pandas • NumPy</div>
                <div style="margin-bottom: 12px;">Trained on 46,065 Data Samples (from 398,339 combined records)</div>
                <div style="margin-bottom: 12px;">59 Crop Varieties • 38 States • 7 Seasons • Random Forest (250 estimators)</div>
                <div style="margin-bottom: 12px;">7 Soil & Weather Features • 92.92% Training Accuracy | 80.29% Test Accuracy</div>
                <div style="margin-bottom: 12px;">93.59% Training F1-Score | 80.72% Test F1-Score • Balanced Class Weights</div>
                <div style="margin-top: 18px; font-size: 0.9em; color: #666;">
                    © 2026 Haritnavinya | All right reserved
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"[!] Error: {str(e)}")


