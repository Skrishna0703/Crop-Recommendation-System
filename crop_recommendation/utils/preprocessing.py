"""
Data Preprocessing Module
Handles data loading, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(filepath):
    """
    Load the dataset from CSV file
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        print(f"Error: File {filepath} not found!")
        return None


def clean_data(df):
    """
    Clean the dataset by handling missing values and outliers
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset
    
    Returns:
    --------
    pd.DataFrame
        Cleaned dataset
    """
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Handle missing values (fill with median for numerical columns)
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col].fillna(df[col].median(), inplace=True)
    
    return df


def remove_outliers(df, columns, method='iqr'):
    """
    Remove outliers using IQR method
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    columns : list
        Numerical columns to check for outliers
    method : str
        Method to use ('iqr' or 'zscore')
    
    Returns:
    --------
    pd.DataFrame
        Dataset without outliers
    """
    if method == 'iqr':
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            df = df[(df[col] >= (Q1 - 1.5 * IQR)) & (df[col] <= (Q3 + 1.5 * IQR))]
    
    return df


def normalize_features(X):
    """
    Normalize numerical features using StandardScaler
    
    Parameters:
    -----------
    X : pd.DataFrame or np.ndarray
        Feature matrix
    
    Returns:
    --------
    np.ndarray
        Normalized features
    scaler : StandardScaler
        Fitted scaler object
    """
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)
    return X_normalized, scaler


def encode_labels(y):
    """
    Encode categorical labels to numerical values
    
    Parameters:
    -----------
    y : pd.Series
        Target variable (crop names)
    
    Returns:
    --------
    np.ndarray
        Encoded labels
    encoder : LabelEncoder
        Fitted label encoder object
    """
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    return y_encoded, encoder


def preprocess_pipeline(df, target_col='label', numerical_cols=None):
    """
    Complete preprocessing pipeline
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset
    target_col : str
        Name of target column
    numerical_cols : list
        List of numerical feature columns
    
    Returns:
    --------
    tuple
        (X_normalized, y_encoded, scaler, encoder)
    """
    if numerical_cols is None:
        numerical_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Clean data
    df = clean_data(df)
    
    # Remove outliers
    df = remove_outliers(df, numerical_cols)
    
    # Separate features and target
    X = df[numerical_cols].copy()
    y = df[target_col].copy()
    
    # Normalize features
    X_normalized, scaler = normalize_features(X)
    
    # Encode labels
    y_encoded, encoder = encode_labels(y)
    
    return X_normalized, y_encoded, scaler, encoder, df


def preprocess_input(input_dict, scaler):
    """
    Preprocess user input for prediction
    
    Parameters:
    -----------
    input_dict : dict
        Dictionary with input features
    scaler : StandardScaler
        Fitted scaler object
    
    Returns:
    --------
    np.ndarray
        Normalized input features
    """
    feature_order = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    input_array = np.array([input_dict[feat] for feat in feature_order]).reshape(1, -1)
    input_normalized = scaler.transform(input_array)
    return input_normalized
