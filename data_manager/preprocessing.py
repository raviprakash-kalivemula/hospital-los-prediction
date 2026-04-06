"""
Data Preprocessing Module
Handles cleaning, encoding, scaling, and feature engineering for hospital datasets.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from django.core.files.base import ContentFile


# Expected columns and their types
CATEGORICAL_COLS = ['gender', 'insurance', 'admission_type', 'diagnosis']
BINARY_COLS = ['icu_admission', 'diabetes', 'heart_disease', 'hypertension',
               'copd', 'kidney_disease', 'obesity']
NUMERIC_COLS = ['age', 'prev_hospitalizations', 'comorbidity_count',
                'wbc_count', 'hemoglobin', 'creatinine', 'blood_glucose',
                'heart_rate', 'systolic_bp', 'temperature', 'respiratory_rate']
TARGET_REGRESSION = 'length_of_stay'
TARGET_CLASSIFICATION = 'los_category'


def preprocess_dataset(dataset):
    """
    Full preprocessing pipeline for a dataset.
    Returns a dict with status message and stats.
    """
    df = pd.read_csv(dataset.file.path)
    original_shape = df.shape
    stats = {}

    # 1. Remove duplicates
    n_duplicates = df.duplicated().sum()
    df = df.drop_duplicates()
    stats['duplicates_removed'] = int(n_duplicates)

    # 2. Handle missing values
    missing_before = df.isnull().sum().sum()

    # Numeric: fill with median
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Binary: fill with 0
    for col in BINARY_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(0).astype(int)

    # Categorical: fill with mode
    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    stats['missing_values_filled'] = int(missing_before)

    # 3. Create LOS category if not present
    if TARGET_CLASSIFICATION not in df.columns and TARGET_REGRESSION in df.columns:
        df[TARGET_CLASSIFICATION] = pd.cut(
            df[TARGET_REGRESSION],
            bins=[0, 3, 7, 14, float('inf')],
            labels=['Short', 'Medium', 'Long', 'Critical']
        )

    # 4. Encode categorical variables (Label Encoding for model training)
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = list(le.classes_)

    # Encode target category
    if TARGET_CLASSIFICATION in df.columns:
        category_mapping = {'Short': 0, 'Medium': 1, 'Long': 2, 'Critical': 3}
        df['los_category_encoded'] = df[TARGET_CLASSIFICATION].map(category_mapping)

    # 5. Scale numeric features
    scaler_cols = NUMERIC_COLS.copy()
    existing_scaler_cols = [c for c in scaler_cols if c in df.columns]
    if existing_scaler_cols:
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(df[existing_scaler_cols])
        for i, col in enumerate(existing_scaler_cols):
            df[f'{col}_scaled'] = scaled_values[:, i]

    stats['final_shape'] = df.shape
    stats['label_encoders'] = label_encoders

    # Save processed file
    csv_content = df.to_csv(index=False)
    processed_filename = f'processed_{dataset.file.name.split("/")[-1]}'
    dataset.processed_file.save(processed_filename, ContentFile(csv_content.encode()), save=False)
    dataset.is_preprocessed = True
    dataset.status = 'ready'
    dataset.rows = len(df)
    dataset.columns = len(df.columns)
    dataset.save()

    message = (
        f"Removed {stats['duplicates_removed']} duplicates, "
        f"filled {stats['missing_values_filled']} missing values. "
        f"Shape: {original_shape} → {df.shape}"
    )

    return {'message': message, 'stats': stats}


def get_feature_columns(df):
    """Get feature column names for model training."""
    # Use encoded categoricals + numeric + binary columns
    encoded_cols = [f'{col}_encoded' for col in CATEGORICAL_COLS if f'{col}_encoded' in df.columns]
    numeric_available = [col for col in NUMERIC_COLS if col in df.columns]
    binary_available = [col for col in BINARY_COLS if col in df.columns]
    return encoded_cols + numeric_available + binary_available


def prepare_training_data(dataset, task_type='classification'):
    """
    Prepare X, y arrays from a processed dataset.
    task_type: 'classification' or 'regression'
    """
    file_path = dataset.processed_file.path if dataset.processed_file else dataset.file.path
    df = pd.read_csv(file_path)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values

    if task_type == 'classification':
        if 'los_category_encoded' in df.columns:
            y = df['los_category_encoded'].values
        else:
            raise ValueError("Classification target 'los_category_encoded' not found. Preprocess the dataset first.")
    else:
        if TARGET_REGRESSION in df.columns:
            y = df[TARGET_REGRESSION].values
        else:
            raise ValueError(f"Regression target '{TARGET_REGRESSION}' not found.")

    return X, y, feature_cols
