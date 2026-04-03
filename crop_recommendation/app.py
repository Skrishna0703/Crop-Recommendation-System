import streamlit as st
import numpy as np
import joblib
import os
import warnings
from utils.preprocessing import preprocess_input
from PIL import Image

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Crop Recommendation System", layout="centered")

@st.cache_resource
def load_model_artifacts():
    try:
        base_path = os.path.dirname(os.path.abspath(__file__))
        model = joblib.load(os.path.join(base_path, 'model/model.pkl'))
        scaler = joblib.load(os.path.join(base_path, 'model/scaler.pkl'))
        try:
            encoders = joblib.load(os.path.join(base_path, 'model/encoders.pkl'))
        except:
            encoders = {'crop': joblib.load(os.path.join(base_path, 'model/label_encoder.pkl'))}
        return model, scaler, encoders, None
    except Exception as e:
        return None, None, None, str(e)

def get_crop_images(crop_name):
    """Get all crop images from crop-specific folder in crop_images"""
    base_path = os.path.dirname(os.path.abspath(__file__))
    crop_folder = os.path.join(base_path, 'crop_images', crop_name)
    
    images = []
    
    # Check if folder exists
    if not os.path.exists(crop_folder):
        return images
    
    # Find all images in the folder
    for file in os.listdir(crop_folder):
        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
            image_path = os.path.join(crop_folder, file)
            try:
                images.append(Image.open(image_path))
            except:
                continue
    
    return images

st.write("Crop Recommendation System")
st.write("")

model, scaler, encoders, error_msg = load_model_artifacts()

if error_msg:
    st.write(f"Error: {error_msg}")
    st.stop()

crop_encoder = encoders.get('crop') if encoders else None

st.write("Enter Your Farm Details")
st.write("")

n_value = st.slider("Nitrogen (N) - mg/kg", 0, 150, 50)
p_value = st.slider("Phosphorus (P) - mg/kg", 0, 100, 50)
k_value = st.slider("Potassium (K) - mg/kg", 0, 100, 50)
temp_value = st.slider("Temperature - Celsius", 5.0, 45.0, 25.0, step=0.5)
humidity_value = st.slider("Humidity - %", 0.0, 100.0, 70.0, step=1.0)
ph_value = st.slider("Soil pH", 3.0, 10.0, 6.5, step=0.1)
rainfall_value = st.slider("Rainfall - mm", 0.0, 400.0, 200.0, step=10.0)

if st.button("Get Recommendations", use_container_width=True):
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
        
        st.write("")
        st.write("Recommended Crops:")
        st.write("")
        
        for rank, idx in enumerate(top_3_indices, 1):
            crop = crop_encoder.inverse_transform([idx])[0]
            confidence = prediction_proba[idx] * 100
            
            st.write(f"#{rank} {crop.upper()} - Confidence: {confidence:.1f}%")
            
            crop_images = get_crop_images(crop)
            if crop_images:
                # Display up to 2 images side by side
                num_images = min(len(crop_images), 2)
                cols = st.columns(num_images)
                
                for col_idx in range(num_images):
                    with cols[col_idx]:
                        st.image(crop_images[col_idx], width=250)
            else:
                st.write(f"(No images found - add images to crop_images/{crop}/ folder)")
            
            st.divider()
        
    except Exception as e:
        st.write(f"Error: {str(e)}")
