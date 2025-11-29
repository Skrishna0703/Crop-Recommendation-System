"""
🌱 Crop Recommendation System - Quick Setup Guide
Execute this to verify everything is ready to go!
"""

import os
import sys

def check_project_structure():
    """Check if all required files exist"""
    print("\n" + "="*60)
    print("🔍 CHECKING PROJECT STRUCTURE")
    print("="*60)
    
    required_files = [
        'app.py',
        'train_model.py',
        'requirements.txt',
        'README.md',
        'utils/preprocessing.py',
        'data/indian_crop_dataset.csv'
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - MISSING")
            all_exist = False
    
    return all_exist


def check_model_files():
    """Check if model artifacts exist"""
    print("\n" + "="*60)
    print("🤖 CHECKING MODEL FILES")
    print("="*60)
    
    model_files = [
        'model/model.pkl',
        'model/scaler.pkl',
        'model/label_encoder.pkl'
    ]
    
    all_exist = True
    for file in model_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"⏳ {file} - Need to train (run: python train_model.py)")
            all_exist = False
    
    return all_exist


def print_next_steps(model_ready):
    """Print next steps"""
    print("\n" + "="*60)
    print("📋 NEXT STEPS")
    print("="*60)
    
    if not model_ready:
        print("\n1️⃣  TRAIN THE MODEL (First time only):")
        print("   Command: python train_model.py")
        print("   This will:")
        print("   - Load and preprocess the dataset")
        print("   - Train RandomForestClassifier")
        print("   - Save model artifacts")
        print("")
    
    print("2️⃣  INSTALL DEPENDENCIES:")
    print("   Command: pip install -r requirements.txt")
    print("")
    
    print("3️⃣  RUN THE STREAMLIT APP:")
    print("   Command: streamlit run app.py")
    print("")
    
    print("4️⃣  OPEN IN BROWSER:")
    print("   URL: http://localhost:8501")
    print("")
    
    print("="*60)
    print("✨ Ready to go! Happy farming! 🌾")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("\n🌱 CROP RECOMMENDATION SYSTEM - SETUP CHECK")
    
    # Check structure
    structure_ok = check_project_structure()
    
    # Check models
    model_ready = check_model_files()
    
    # Print guidance
    print_next_steps(model_ready)
    
    # Summary
    if structure_ok:
        if model_ready:
            print("\n✅ Everything is ready! Run: streamlit run app.py")
        else:
            print("\n⚠️  First, train the model: python train_model.py")
    else:
        print("\n❌ Some files are missing. Check the structure above.")
