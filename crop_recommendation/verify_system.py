"""
System Verification Script
Checks if all components of the Crop Recommendation System are working correctly
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib

def check_files():
    """Check if all required files exist"""
    print("\n" + "="*70)
    print("🔍 CHECKING SYSTEM FILES")
    print("="*70)
    
    required_files = {
        'Code Files': [
            'app.py',
            'train_model.py',
            'utils/__init__.py',
            'utils/preprocessing.py',
            'requirements.txt'
        ],
        'Data Files': [
            'Dataset/indian_crop_dataset.csv'
        ],
        'Model Files': [
            'model/model.pkl',
            'model/scaler.pkl',
            'model/label_encoder.pkl'
        ]
    }
    
    all_good = True
    
    for category, files in required_files.items():
        print(f"\n📁 {category}:")
        for file in files:
            if os.path.exists(file):
                size = os.path.getsize(file)
                print(f"  ✓ {file:<40} ({size:,} bytes)")
            else:
                print(f"  ✗ {file:<40} (MISSING)")
                all_good = False
    
    return all_good

def check_model():
    """Check if model is properly trained"""
    print("\n" + "="*70)
    print("🤖 CHECKING TRAINED MODEL")
    print("="*70)
    
    try:
        model = joblib.load('model/model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        encoder = joblib.load('model/label_encoder.pkl')
        
        print("\n✓ Model loaded successfully")
        print(f"  • Model type: {type(model).__name__}")
        print(f"  • Number of trees: {model.n_estimators}")
        print(f"  • Max depth: {model.max_depth}")
        
        print(f"\n✓ Scaler loaded successfully")
        print(f"  • Scaler type: {type(scaler).__name__}")
        print(f"  • Features: {scaler.n_features_in_}")
        
        print(f"\n✓ Label encoder loaded successfully")
        print(f"  • Crops: {len(encoder.classes_)}")
        print(f"  • Classes: {', '.join(sorted(encoder.classes_))}")
        
        return True, model, scaler, encoder
        
    except Exception as e:
        print(f"\n✗ Error loading model: {str(e)}")
        return False, None, None, None

def check_data():
    """Check if dataset is intact"""
    print("\n" + "="*70)
    print("📊 CHECKING DATASET")
    print("="*70)
    
    try:
        df = pd.read_csv('Dataset/indian_crop_dataset.csv')
        
        print(f"\n✓ Dataset loaded successfully")
        print(f"  • Rows: {len(df):,}")
        print(f"  • Columns: {df.shape[1]}")
        print(f"  • Memory: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
        
        print(f"\n✓ Column Check:")
        required_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
        for col in required_cols:
            if col in df.columns:
                print(f"  ✓ {col:<15} (type: {df[col].dtype})")
            else:
                print(f"  ✗ {col:<15} (MISSING)")
                return False
        
        print(f"\n✓ Data Quality:")
        print(f"  • Missing values: {df.isnull().sum().sum()}")
        print(f"  • Duplicates: {df.duplicated().sum()}")
        print(f"  • Unique crops: {df['label'].nunique()}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error loading dataset: {str(e)}")
        return False

def check_prediction(model, scaler, encoder):
    """Test prediction with sample data"""
    print("\n" + "="*70)
    print("🎯 TESTING PREDICTION")
    print("="*70)
    
    try:
        # Sample input data
        sample_input = {
            'N': 50,
            'P': 50,
            'K': 50,
            'temperature': 25.0,
            'humidity': 70.0,
            'ph': 6.5,
            'rainfall': 200.0
        }
        
        print(f"\n📋 Sample Input:")
        for key, value in sample_input.items():
            print(f"  • {key:<15}: {value}")
        
        # Prepare input
        feature_order = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        input_array = np.array([sample_input[feat] for feat in feature_order]).reshape(1, -1)
        input_normalized = scaler.transform(input_array)
        
        # Make prediction
        prediction_encoded = model.predict(input_normalized)[0]
        prediction_proba = model.predict_proba(input_normalized)[0]
        prediction_label = encoder.inverse_transform([prediction_encoded])[0]
        prediction_confidence = np.max(prediction_proba) * 100
        
        # Get top 3
        top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
        
        print(f"\n✓ Prediction Results:")
        print(f"  • Top recommendation: {prediction_label.upper()}")
        print(f"  • Confidence: {prediction_confidence:.2f}%")
        
        print(f"\n✓ Top 3 Recommendations:")
        for rank, idx in enumerate(top_3_indices, 1):
            crop = encoder.inverse_transform([idx])[0]
            confidence = prediction_proba[idx] * 100
            print(f"  {rank}. {crop.capitalize():<20} ({confidence:.2f}%)")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def check_requirements():
    """Check if all required packages are installed"""
    print("\n" + "="*70)
    print("📦 CHECKING DEPENDENCIES")
    print("="*70)
    
    required_packages = [
        'streamlit',
        'pandas',
        'numpy',
        'sklearn',
        'joblib',
        'plotly',
        'scipy'
    ]
    
    print("\n✓ Installed Packages:")
    all_installed = True
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package:<20} installed")
        except ImportError:
            print(f"  ✗ {package:<20} NOT INSTALLED")
            all_installed = False
    
    if not all_installed:
        print("\n  📝 Install missing packages:")
        print("     pip install -r requirements.txt")
    
    return all_installed

def main():
    """Run all checks"""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  🌾 CROP RECOMMENDATION SYSTEM - VERIFICATION  ".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")
    
    results = {}
    
    # Run checks
    results['Files'] = check_files()
    results['Dependencies'] = check_requirements()
    results['Data'] = check_data()
    
    model_ok, model, scaler, encoder = check_model()
    results['Model'] = model_ok
    
    if model_ok:
        results['Prediction'] = check_prediction(model, scaler, encoder)
    else:
        results['Prediction'] = False
    
    # Summary
    print("\n" + "="*70)
    print("📋 VERIFICATION SUMMARY")
    print("="*70)
    
    for check, status in results.items():
        icon = "✓" if status else "✗"
        status_text = "PASSED" if status else "FAILED"
        print(f"\n{icon} {check:<30} {status_text}")
    
    print("\n" + "="*70)
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n✨ ALL CHECKS PASSED! System is ready to use.")
        print("\n🚀 Start the application with:")
        print("   streamlit run app.py")
        return 0
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
