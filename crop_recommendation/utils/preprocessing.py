"""
Data Preprocessing Module
Handles data loading, cleaning, and feature engineering for Crop Recommendation System
Includes State and Season information from multiple datasets
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')


def load_all_datasets():
    """
    Load and combine all available datasets with State and Season information
    
    Returns:
    --------
    pd.DataFrame
        Combined dataset with standardized features
    """
    datasets = []
    
    # 1. Load Custom Crops Yield Historical Dataset (most complete)
    try:
        df_custom = pd.read_csv('Dataset/Custom_Crops_yield_Historical_Dataset.csv')
        if not df_custom.empty:
            df_custom_processed = df_custom[[
                'State Name', 'Crop', 'N_req_kg_per_ha', 'P_req_kg_per_ha', 
                'K_req_kg_per_ha', 'Temperature_C', 'Humidity_%', 'pH', 'Rainfall_mm'
            ]].copy()
            
            df_custom_processed.columns = ['state', 'label', 'n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']
            df_custom_processed['season'] = 'Mixed'
            df_custom_processed = df_custom_processed.dropna()
            
            if len(df_custom_processed) > 0:
                datasets.append(df_custom_processed)
                print(f"✓ Custom Crops dataset: {len(df_custom_processed)} rows")
    except Exception as e:
        print(f"⚠ Custom Crops dataset: {str(e)}")
    
    # 2. Load India Agriculture Crop Production (with State and Season)
    try:
        df_india = pd.read_csv('Dataset/India Agriculture Crop Production.csv')
        if not df_india.empty:
            df_india_processed = df_india[[
                'State', 'Crop', 'Season', 'Yield'
            ]].copy()
            
            df_india_processed.columns = ['state', 'label', 'season', 'yield']
            df_india_processed = df_india_processed.dropna()
            
            # Estimate NPK from yield
            df_india_processed['n'] = df_india_processed['yield'].apply(lambda x: np.clip(x * 0.5, 10, 150))
            df_india_processed['p'] = df_india_processed['yield'].apply(lambda x: np.clip(x * 0.3, 5, 100))
            df_india_processed['k'] = df_india_processed['yield'].apply(lambda x: np.clip(x * 0.3, 5, 100))
            df_india_processed['temperature'] = 25.0
            df_india_processed['humidity'] = 70.0
            df_india_processed['ph'] = 6.5
            df_india_processed['rainfall'] = 150.0
            
            df_india_processed = df_india_processed[['state', 'label', 'n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall', 'season']]
            
            if len(df_india_processed) > 0:
                datasets.append(df_india_processed)
                print(f"✓ India Agriculture dataset: {len(df_india_processed)} rows")
    except Exception as e:
        print(f"⚠ India Agriculture dataset: {str(e)}")
    
    # 3. Load primary Indian crop dataset
    try:
        df_primary = pd.read_csv('Dataset/indian_crop_dataset.csv')
        if not df_primary.empty:
            df_primary_processed = df_primary[[
                'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label'
            ]].copy()
            
            df_primary_processed.columns = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
            df_primary_processed['state'] = 'Unknown'
            df_primary_processed['season'] = 'Mixed'
            df_primary_processed = df_primary_processed[['state', 'label', 'n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall', 'season']]
            df_primary_processed = df_primary_processed.dropna()
            
            if len(df_primary_processed) > 0:
                datasets.append(df_primary_processed)
                print(f"✓ Primary Indian crop dataset: {len(df_primary_processed)} rows")
    except Exception as e:
        print(f"⚠ Primary dataset: {str(e)}")
    
    # 4. Load Crop Yield dataset
    try:
        df_yield = pd.read_csv('Dataset/crop_yield.csv')
        if not df_yield.empty and 'Crop' in df_yield.columns:
            available_cols = df_yield.columns.tolist()
            crop_col = 'Crop' if 'Crop' in available_cols else None
            
            if crop_col:
                df_yield_processed = df_yield[[crop_col]].copy()
                df_yield_processed.columns = ['label']
                df_yield_processed['state'] = 'Unknown'
                df_yield_processed['season'] = 'Mixed'
                df_yield_processed['n'] = 50.0
                df_yield_processed['p'] = 50.0
                df_yield_processed['k'] = 50.0
                df_yield_processed['temperature'] = 25.0
                df_yield_processed['humidity'] = 70.0
                df_yield_processed['ph'] = 6.5
                df_yield_processed['rainfall'] = 150.0
                df_yield_processed = df_yield_processed.dropna()
                
                if len(df_yield_processed) > 0:
                    datasets.append(df_yield_processed)
                    print(f"✓ Crop Yield dataset: {len(df_yield_processed)} rows")
    except Exception as e:
        print(f"⚠ Crop Yield dataset: {str(e)}")
    
    # Combine all datasets
    if len(datasets) > 0:
        combined_df = pd.concat(datasets, ignore_index=True)
        print(f"\n✓ COMBINED DATASET: {len(combined_df)} total rows")
        return combined_df
    else:
        print("✗ No datasets loaded!")
        return None

def load_data(filepath):
    """
    Load single dataset from CSV file
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    
    Returns:
    --------
    pd.DataFrame or None
        Loaded dataset or None if file not found
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"✗ Error: File {filepath} not found!")
        return None
    except Exception as e:
        print(f"✗ Error loading file: {str(e)}")
        return None


def clean_data(df):
    """
    Clean the dataset by handling missing values and duplicates
    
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
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    if duplicates_removed > 0:
        print(f"  Removed duplicates: {duplicates_removed} rows")
    
    # Handle missing values (drop rows with NaN)
    df = df.dropna()
    
    return df


def remove_outliers(df, columns, method='iqr', multiplier=1.5):
    """
    Remove outliers using IQR or Z-score method
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    columns : list
        Numerical columns to check for outliers
    method : str
        Method to use ('iqr' or 'zscore')
    multiplier : float
        IQR multiplier (default 1.5)
    
    Returns:
    --------
    pd.DataFrame
        Dataset without outliers
    """
    initial_rows = len(df)
    
    if method == 'iqr':
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    elif method == 'zscore':
        from scipy import stats
        z_scores = np.abs(stats.zscore(df[columns]))
        df = df[(z_scores < 3).all(axis=1)]
    
    outliers_removed = initial_rows - len(df)
    if outliers_removed > 0:
        print(f"   ✓ Removed {outliers_removed} outlier rows")
    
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
    tuple
        (X_normalized, scaler)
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
    tuple
        (y_encoded, encoder)
    """
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    return y_encoded, encoder


def preprocess_pipeline(df, target_col='label', numerical_cols=None):
    """
    Complete preprocessing pipeline with State and Season encoding
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw combined dataset
    target_col : str
        Name of target column
    numerical_cols : list
        List of numerical feature columns
    
    Returns:
    --------
    tuple
        (X_normalized, y_encoded, scaler, encoders_dict, df_clean)
    """
    if numerical_cols is None:
        numerical_cols = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']
    
    print("\n" + "="*60)
    print("PREPROCESSING PIPELINE")
    print("="*60)
    
    # Clean data
    df = clean_data(df)
    
    # Remove outliers
    df = remove_outliers(df, numerical_cols)
    
    print(f"\nDataset shape after cleaning: {df.shape}")
    
    # Separate features and target
    X = df[numerical_cols].copy()
    y = df[target_col].copy()
    
    # Prepare for encoding categorical features
    categorical_features = {}
    if 'state' in df.columns:
        categorical_features['state'] = df['state'].copy()
    if 'season' in df.columns:
        categorical_features['season'] = df['season'].copy()
    
    # Normalize numeric features
    X_normalized, scaler = normalize_features(X)
    print(f"✓ Numeric features normalized: {len(numerical_cols)} columns")
    
    # Encode labels (crops)
    y_encoded, crop_encoder = encode_labels(y)
    print(f"✓ Crop labels encoded: {len(crop_encoder.classes_)} crops")
    
    # Encode categorical features
    encoders = {'crop': crop_encoder}
    state_encoder = None
    season_encoder = None
    
    if 'state' in categorical_features:
        state_encoded, state_encoder = encode_labels(categorical_features['state'])
        encoders['state'] = state_encoder
        print(f"✓ State encoded: {len(state_encoder.classes_)} unique states")
    
    if 'season' in categorical_features:
        season_encoded, season_encoder = encode_labels(categorical_features['season'])
        encoders['season'] = season_encoder
        print(f"✓ Season encoded: {len(season_encoder.classes_)} unique seasons")
    
    print("="*60 + "\n")
    
    return X_normalized, y_encoded, scaler, encoders, df


def preprocess_input(input_dict, scaler, encoders=None):
    """
    Preprocess user input for prediction
    
    Parameters:
    -----------
    input_dict : dict
        Dictionary with input features: n, p, k, temperature, humidity, ph, rainfall
    scaler : StandardScaler
        Fitted scaler object
    encoders : dict
        Dictionary of fitted encoders (state, season, crop)
    
    Returns:
    --------
    np.ndarray
        Normalized input features
    
    Raises:
    -------
    ValueError: If required features are missing
    """
    feature_order = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Validate required numeric features
    missing_features = [f for f in feature_order if f not in input_dict]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")
    
    # Create input array with numeric features
    input_array = np.array([input_dict[feat] for feat in feature_order]).reshape(1, -1)
    input_normalized = scaler.transform(input_array)
    
    return input_normalized


def get_feature_statistics(df, numerical_cols):
    """
    Get statistics for numerical features
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    numerical_cols : list
        Numerical columns
    
    Returns:
    --------
    pd.DataFrame
        Statistics summary
    """
    stats = df[numerical_cols].describe().T
    return stats
