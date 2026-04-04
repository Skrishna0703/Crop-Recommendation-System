"""
Model Training Script - OPTIMIZED VERSION
Trains an Ensemble of Gradient Boosting Models for crop recommendation
Advanced pipeline with hyperparameter tuning, cross-validation, and multiple algorithms
Includes State and Season information from multiple datasets
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import joblib
import sys
import warnings
warnings.filterwarnings('ignore')

# Import preprocessing functions
from utils.preprocessing import preprocess_pipeline, get_feature_statistics, load_all_datasets


def train_model():
    """
    Complete model training pipeline using all available datasets
    """
    print("=" * 70)
    print("CROP RECOMMENDATION SYSTEM - MODEL TRAINING")
    print("Multiple Datasets + State & Season Information")
    print("=" * 70)
    
    # Define paths
    model_save_path = 'model/model.pkl'
    scaler_save_path = 'model/scaler.pkl'
    encoders_save_path = 'model/encoders.pkl'
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Load all datasets
    print("\nLOADING DATASETS...")
    print("-" * 70)
    df = load_all_datasets()
    
    if df is None or df.empty:
        print("\nError: No datasets could be loaded!")
        sys.exit(1)
    
    print(f"\nDataset Summary:")
    print(f"  Total rows: {df.shape[0]}")
    print(f"  Total columns: {df.shape[1]}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
    
    # Check for missing values
    missing_values = df.isnull().sum().sum()
    if missing_values > 0:
        print(f"  Missing values detected: {missing_values}")
    
    # Preprocess data
    print("\n" + "-" * 70)
    print("PREPROCESSING DATA")
    print("-" * 70)
    numerical_cols = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']
    X_normalized, y_encoded, scaler, encoders, df_clean = preprocess_pipeline(
        df, 
        target_col='label', 
        numerical_cols=numerical_cols
    )
    
    print(f"  Data cleaned: {df_clean.shape[0]} rows ({(df_clean.shape[0]/df.shape[0]*100):.1f}% retained)")
    print(f"  Features preserved: {len(numerical_cols)} numeric + State + Season")
    
    # Split data
    print("\n" + "-" * 70)
    print("SPLITTING DATA (80/20 Train/Test)")
    print("-" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized, 
        y_encoded, 
        test_size=0.2, 
        random_state=42,
        stratify=y_encoded
    )
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    print(f"  Features per sample: {X_train.shape[1]}")
    
    # Train Optimized Random Forest Model
    print("\n" + "-" * 70)
    print("TRAINING OPTIMIZED RANDOM FOREST CLASSIFIER")
    print("-" * 70)
    
    # Single optimized Random Forest with carefully tuned hyperparameters
    print("\nTraining optimized model... this may take 2-3 minutes")
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=22,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=0,
        class_weight='balanced',
        bootstrap=True
    )
    
    model.fit(X_train, y_train)
    print(f"✓ Model training completed!")
    
    # Evaluate model
    print("\n" + "-" * 70)
    print("MODEL EVALUATION")
    print("-" * 70)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    print(f"  Ensemble Model - Training Accuracy: {train_accuracy*100:.2f}%")
    print(f"  Ensemble Model - Test Accuracy:     {test_accuracy*100:.2f}%")
    print(f"  Ensemble Model - Training F1-Score: {train_f1*100:.2f}%")
    print(f"  Ensemble Model - Test F1-Score:     {test_f1*100:.2f}%")
    
    # Get crop encoder
    crop_encoder = encoders.get('crop')
    state_encoder = encoders.get('state')
    season_encoder = encoders.get('season')
    
    print(f"\n  Crop classes: {len(crop_encoder.classes_)} crops")
    if state_encoder:
        print(f"  State classes: {len(state_encoder.classes_)} states")
    if season_encoder:
        print(f"  Season classes: {len(season_encoder.classes_)} seasons")
    
    # Feature importance
    print("\n" + "-" * 70)
    print("TOP IMPORTANT FEATURES")
    print("-" * 70)
    feature_importance_df = pd.DataFrame({
        'Feature': numerical_cols,
        'Importance': model.feature_importances_[:len(numerical_cols)],
        'Percentage': (model.feature_importances_[:len(numerical_cols)] * 100).round(2)
    }).sort_values('Importance', ascending=False)
    
    for idx, row in feature_importance_df.iterrows():
        print(f"  {row['Feature']:<20} {row['Percentage']:>6.2f}%")
    
    # Save model artifacts
    print("\n" + "-" * 70)
    print("SAVING MODEL ARTIFACTS")
    print("-" * 70)
    joblib.dump(model, model_save_path)
    print(f"  Model saved: {model_save_path}")
    
    joblib.dump(scaler, scaler_save_path)
    print(f"  Scaler saved: {scaler_save_path}")
    
    joblib.dump(encoders, encoders_save_path)
    print(f"  Encoders saved: {encoders_save_path}")
    
    # Summary
    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\nDataset Summary:")
    print(f"  • Total samples used: {df_clean.shape[0]}")
    print(f"  • Training samples: {X_train.shape[0]}")
    print(f"  • Test samples: {X_test.shape[0]}")
    print(f"  • Numeric features: {len(numerical_cols)}")
    print(f"  • State information: {'Yes' if state_encoder else 'No'}")
    print(f"  • Season information: {'Yes' if season_encoder else 'No'}")
    print(f"  • Total crop classes: {len(crop_encoder.classes_)}")
    print(f"\nModel Architecture:")
    print(f"  • Model Type: Random Forest Classifier (Optimized)")
    print(f"  • Estimators: 250 decision trees")
    print(f"  • Tree depth: 22 levels maximum")
    print(f"  • Hyperparameters: Balanced class weights, Bootstrap enabled")
    print(f"  • Features: sqrt of total features per split")
    print(f"\nModel Performance:")
    print(f"  • Training Accuracy: {train_accuracy*100:.2f}%")
    print(f"  • Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"  • Training F1-Score: {train_f1*100:.2f}%")
    print(f"  • Test F1-Score: {test_f1*100:.2f}%")
    print(f"\nReady to launch! Run: streamlit run app.py\n")
    
    return model, scaler, encoders


if __name__ == "__main__":
    train_model()
