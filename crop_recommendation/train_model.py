"""
Model Training Script
Trains the RandomForestClassifier for crop recommendation
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Import preprocessing functions
from utils.preprocessing import preprocess_pipeline


def train_model():
    """
    Complete model training pipeline
    """
    print("=" * 60)
    print("🌱 CROP RECOMMENDATION SYSTEM - MODEL TRAINING")
    print("=" * 60)
    
    # Define paths
    data_path = 'data/indian_crop_dataset.csv'
    model_save_path = 'model/model.pkl'
    scaler_save_path = 'model/scaler.pkl'
    encoder_save_path = 'model/label_encoder.pkl'
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Load dataset
    print("\n📂 Loading dataset...")
    df = pd.read_csv(data_path)
    print(f"   ✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   ✓ Columns: {list(df.columns)}")
    
    # Preprocess data
    print("\n🔧 Preprocessing data...")
    numerical_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    X_normalized, y_encoded, scaler, encoder, df_clean = preprocess_pipeline(
        df, 
        target_col='label', 
        numerical_cols=numerical_cols
    )
    print(f"   ✓ Data cleaned: {df_clean.shape[0]} rows remaining")
    print(f"   ✓ Features normalized using StandardScaler")
    print(f"   ✓ Target labels encoded")
    print(f"   ✓ Number of crop classes: {len(encoder.classes_)}")
    print(f"   ✓ Crops: {', '.join(encoder.classes_)}")
    
    # Split data
    print("\n📊 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized, 
        y_encoded, 
        test_size=0.2, 
        random_state=42,
        stratify=y_encoded
    )
    print(f"   ✓ Training set: {X_train.shape[0]} samples")
    print(f"   ✓ Test set: {X_test.shape[0]} samples")
    
    # Train RandomForestClassifier
    print("\n🧠 Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    model.fit(X_train, y_train)
    print(f"   ✓ Model training completed!")
    
    # Evaluate model
    print("\n📈 Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   ✓ Training Accuracy: {model.score(X_train, y_train):.4f}")
    print(f"   ✓ Test Accuracy: {accuracy:.4f}")
    
    print("\n📋 Classification Report:")
    print(classification_report(
        y_test, 
        y_pred, 
        target_names=encoder.classes_
    ))
    
    # Feature importance
    print("\n🔍 Top 5 Important Features:")
    feature_importance = pd.DataFrame({
        'feature': numerical_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance.head())
    
    # Save model
    print("\n💾 Saving model artifacts...")
    joblib.dump(model, model_save_path)
    print(f"   ✓ Model saved to {model_save_path}")
    
    joblib.dump(scaler, scaler_save_path)
    print(f"   ✓ Scaler saved to {scaler_save_path}")
    
    joblib.dump(encoder, encoder_save_path)
    print(f"   ✓ Label encoder saved to {encoder_save_path}")
    
    print("\n" + "=" * 60)
    print("✨ Model training completed successfully!")
    print("=" * 60)
    
    return model, scaler, encoder


if __name__ == "__main__":
    train_model()
