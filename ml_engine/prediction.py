"""
Prediction Module
Load trained models and make predictions on new patient data.
"""
import os
import numpy as np
import joblib
from django.conf import settings
from .models import TrainingRun


# Mapping from raw input to encoded features
CATEGORY_MAPPINGS = {
    'gender': {'Female': 0, 'Male': 1},
    'insurance': {'Medicaid': 0, 'Medicare': 1, 'Private': 2, 'Self-Pay': 3},
    'admission_type': {'Elective': 0, 'Emergency': 1, 'Urgent': 2},
    'diagnosis': {
        'Acute MI': 0, 'Appendicitis': 1, 'Asthma Exacerbation': 2,
        'Cancer Treatment': 3, 'Cellulitis': 4, 'COPD': 5,
        'DVT/PE': 6, 'Diabetes Complications': 7, 'GI Bleeding': 8,
        'Heart Failure': 9, 'Hip Fracture': 10, 'Kidney Failure': 11,
        'Liver Disease': 12, 'Pancreatitis': 13, 'Pneumonia': 14,
        'Sepsis': 15, 'Stroke': 16, 'Surgical Recovery': 17,
        'Trauma': 18, 'UTI': 19
    }
}

LOS_CATEGORIES = {0: 'Short (0-3 days)', 1: 'Medium (4-7 days)',
                  2: 'Long (8-14 days)', 3: 'Critical (>14 days)'}


def prepare_input(patient_data, feature_names):
    """
    Convert raw patient data dict to a feature vector matching training features.
    """
    features = {}

    # Encode categorical features
    for cat_col, mapping in CATEGORY_MAPPINGS.items():
        encoded_key = f'{cat_col}_encoded'
        if encoded_key in feature_names:
            raw_val = patient_data.get(cat_col, '')
            features[encoded_key] = mapping.get(raw_val, 0)

    # Numeric features
    numeric_keys = ['age', 'prev_hospitalizations', 'comorbidity_count',
                    'wbc_count', 'hemoglobin', 'creatinine', 'blood_glucose',
                    'heart_rate', 'systolic_bp', 'temperature', 'respiratory_rate']
    for key in numeric_keys:
        if key in feature_names:
            features[key] = float(patient_data.get(key, 0))

    # Binary features
    binary_keys = ['icu_admission', 'diabetes', 'heart_disease', 'hypertension',
                   'copd', 'kidney_disease', 'obesity']
    for key in binary_keys:
        if key in feature_names:
            features[key] = int(patient_data.get(key, 0))

    # Build feature vector in correct order
    feature_vector = np.array([features.get(f, 0) for f in feature_names]).reshape(1, -1)
    return feature_vector


def get_production_model(task_type='classification'):
    """Get the current production model for a given task type."""
    try:
        run = TrainingRun.objects.filter(
            is_production=True,
            task_type=task_type,
            status='completed'
        ).first()

        if not run:
            # Fallback: get best model by accuracy/r2
            runs = TrainingRun.objects.filter(task_type=task_type, status='completed')
            if task_type == 'classification':
                run = max(runs, key=lambda r: r.metrics.get('accuracy', 0), default=None)
            else:
                run = max(runs, key=lambda r: r.metrics.get('r2_score', 0), default=None)

        if not run:
            return None, None

        model_path = run.model_file
        if not os.path.exists(model_path):
            return None, run

        if run.model_type == 'lstm':
            from .trainers.lstm_trainer import LSTMTrainer
            data = LSTMTrainer.load_model(model_path)
        else:
            from .trainers.base_trainer import BaseTrainer
            data = BaseTrainer.load_model(model_path)

        return data, run

    except Exception as e:
        print(f"Error loading production model: {e}")
        return None, None


def predict_single(patient_data, task_type='classification'):
    """
    Make a prediction for a single patient.
    Returns: dict with prediction, category, confidence, etc.
    """
    model_data, training_run = get_production_model(task_type)

    if model_data is None:
        return {'error': 'No trained model available. Please train a model first.'}

    model = model_data['model']
    feature_names = model_data['feature_names']
    model_type = model_data.get('model_type', '')

    # Prepare input
    X = prepare_input(patient_data, feature_names)

    result = {
        'model_type': training_run.get_model_type_display(),
        'task_type': task_type,
        'training_run_id': training_run.pk,
    }

    if model_type == 'lstm':
        X_reshaped = X.reshape((X.shape[0], 1, X.shape[1]))
        if task_type == 'classification':
            proba = model.predict(X_reshaped, verbose=0)
            predicted_class = int(np.argmax(proba, axis=1)[0])
            result['predicted_category'] = LOS_CATEGORIES.get(predicted_class, 'Unknown')
            result['predicted_class'] = predicted_class
            result['confidence'] = round(float(np.max(proba)) * 100, 1)
            result['class_probabilities'] = {
                LOS_CATEGORIES[i]: round(float(p) * 100, 1)
                for i, p in enumerate(proba[0])
            }
        else:
            predicted_los = float(model.predict(X_reshaped, verbose=0)[0][0])
            result['predicted_los'] = round(max(1, predicted_los), 1)
    else:
        if task_type == 'classification':
            predicted_class = int(model.predict(X)[0])
            result['predicted_category'] = LOS_CATEGORIES.get(predicted_class, 'Unknown')
            result['predicted_class'] = predicted_class
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
                result['confidence'] = round(float(np.max(proba)) * 100, 1)
                result['class_probabilities'] = {
                    LOS_CATEGORIES[i]: round(float(p) * 100, 1)
                    for i, p in enumerate(proba[0])
                }
        else:
            predicted_los = float(model.predict(X)[0])
            result['predicted_los'] = round(max(1, predicted_los), 1)

    # Add feature vector for SHAP
    result['feature_vector'] = X
    result['feature_names'] = feature_names

    return result
