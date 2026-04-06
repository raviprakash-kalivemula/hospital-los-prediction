"""
Patient Risk Score Calculator
Computes a composite risk score (0-100) based on multiple factors.
"""
import numpy as np

# Category-to-score mapping (single source of truth)
_CAT_SCORES = {
    'Short (0-3 days)': 10, 'Medium (4-7 days)': 25,
    'Long (8-14 days)': 35, 'Critical (>14 days)': 40,
}

# Risk-level thresholds (single source of truth)
RISK_LEVELS = [
    (75, 'Critical', '#dc3545'),
    (50, 'High',     '#fd7e14'),
    (25, 'Moderate', '#ffc107'),
    (0,  'Low',      '#28a745'),
]

RISK_DESCRIPTIONS = {
    'Critical': 'Patient requires immediate attention and intensive monitoring.',
    'High':     'Patient may require extended care and close monitoring.',
    'Moderate': 'Patient has moderate risk factors. Standard monitoring recommended.',
    'Low':      'Patient has low risk. Expected short stay with standard care.',
}


def _age_points(age):
    """Return age-factor points (0-10)."""
    if age >= 80:
        return 10
    elif age >= 70:
        return 7
    elif age >= 60:
        return 5
    elif age >= 50:
        return 3
    return 1


def _risk_level(score):
    """Return (risk_level, risk_color) for a given score."""
    for threshold, level, color in RISK_LEVELS:
        if score >= threshold:
            return level, color
    return 'Low', '#28a745'


def calculate_risk_score(patient_data, predicted_los=None, predicted_category=None):
    """
    Compute a composite patient risk score (0-100).

    Components:
    - Predicted LOS severity (40%)
    - ICU admission (20%)
    - Comorbidity burden (20%)
    - Age factor (10%)
    - Vital signs abnormality (10%)
    """
    score = 0.0

    # 1. LOS Severity (40 points max)
    if predicted_los is not None:
        if predicted_los <= 3:
            los_score = 10
        elif predicted_los <= 7:
            los_score = 25
        elif predicted_los <= 14:
            los_score = 35
        else:
            los_score = 40
    elif predicted_category:
        los_score = _CAT_SCORES.get(predicted_category, 20)
    else:
        los_score = 0
    score += los_score

    # 2. ICU Admission (20 points)
    icu = int(patient_data.get('icu_admission', 0))
    if icu:
        score += 20

    # 3. Comorbidity Burden (20 points max)
    from .utils import COMORBIDITY_FIELDS
    n_comorbidities = sum(int(patient_data.get(c, 0)) for c in COMORBIDITY_FIELDS)
    comorbidity_score = min(20, n_comorbidities * 4)
    score += comorbidity_score

    # 4. Age Factor (10 points max)
    age = float(patient_data.get('age', 40))
    ap = _age_points(age)
    score += ap

    # 5. Vital Signs Abnormality (10 points max)
    vital_score = 0
    hr = float(patient_data.get('heart_rate', 80))
    if hr > 100 or hr < 60:
        vital_score += 3

    sbp = float(patient_data.get('systolic_bp', 120))
    if sbp > 160 or sbp < 90:
        vital_score += 3

    temp = float(patient_data.get('temperature', 37.0))
    if temp > 38.5 or temp < 36.0:
        vital_score += 2

    rr = float(patient_data.get('respiratory_rate', 18))
    if rr > 24 or rr < 12:
        vital_score += 2

    score += min(10, vital_score)

    # Ensure within 0–100
    score = max(0, min(100, score))

    # Risk level
    risk_level, risk_color = _risk_level(score)

    return {
        'score': round(score, 1),
        'risk_level': risk_level,
        'risk_color': risk_color,
        'breakdown': {
            'los_severity': los_score,
            'icu_factor': 20 if icu else 0,
            'comorbidity_burden': comorbidity_score,
            'age_factor': ap,
            'vital_signs': min(10, vital_score),
        }
    }
