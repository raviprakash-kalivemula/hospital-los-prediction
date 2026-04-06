"""
Readmission Risk Prediction Module
Estimates 30-day readmission probability using a weighted clinical formula.
"""

import math

# Weight configuration for readmission factors
_WEIGHTS = {
    'previous_hospitalizations': 0.25,
    'comorbidity_count': 0.20,
    'age_factor': 0.15,
    'icu_factor': 0.15,
    'los_severity': 0.15,
    'risk_score': 0.10,
}

_LOS_CATEGORY_SCORE = {
    'Short': 0.2,
    'Medium': 0.4,
    'Long': 0.7,
    'Critical': 1.0,
}


def predict_readmission(patient_data, predicted_category=None, risk_score=0):
    """
    Predict 30-day readmission risk.

    Returns dict with:
        - probability: float (0-100 %)
        - risk_level: str (Low / Moderate / High / Very High)
        - risk_color: str CSS colour
        - contributing_factors: list[dict] with factor, value, contribution
        - recommendations: list[str]
    """
    prev_hosp = min(int(patient_data.get('prev_hospitalizations', 0)), 10)
    comorbidity = min(int(patient_data.get('comorbidity_count', 0)), 10)
    age = int(patient_data.get('age', 50))
    icu = int(patient_data.get('icu_admission', 0))

    # --- Normalised component scores (0-1) ---
    # Previous hospitalisations: each adds ~0.15, capped at 1
    hosp_score = min(prev_hosp * 0.15, 1.0)

    # Comorbidity: diminishing returns
    comorbidity_score = min(comorbidity * 0.12, 1.0)

    # Age: increased risk above 60, peaks at 90+
    if age < 40:
        age_score = 0.1
    elif age < 60:
        age_score = 0.25
    elif age < 75:
        age_score = 0.55
    elif age < 85:
        age_score = 0.75
    else:
        age_score = 0.95

    # ICU
    icu_score = 0.8 if icu else 0.0

    # LOS severity
    los_score = _LOS_CATEGORY_SCORE.get(predicted_category, 0.3)

    # Overall risk score component (normalised 0-1)
    risk_norm = min(risk_score / 100.0, 1.0)

    # --- Weighted sum ---
    raw = (
        _WEIGHTS['previous_hospitalizations'] * hosp_score
        + _WEIGHTS['comorbidity_count'] * comorbidity_score
        + _WEIGHTS['age_factor'] * age_score
        + _WEIGHTS['icu_factor'] * icu_score
        + _WEIGHTS['los_severity'] * los_score
        + _WEIGHTS['risk_score'] * risk_norm
    )

    # Sigmoid transform to keep 0-100 %
    probability = round(100 / (1 + math.exp(-6 * (raw - 0.35))), 1)

    # --- Contributing factors detail ---
    factors = [
        {
            'factor': 'Previous Hospitalisations',
            'value': str(prev_hosp),
            'contribution': round(hosp_score * _WEIGHTS['previous_hospitalizations'] * 100, 1),
        },
        {
            'factor': 'Comorbidity Burden',
            'value': str(comorbidity),
            'contribution': round(comorbidity_score * _WEIGHTS['comorbidity_count'] * 100, 1),
        },
        {
            'factor': 'Age Factor',
            'value': f'{age} years',
            'contribution': round(age_score * _WEIGHTS['age_factor'] * 100, 1),
        },
        {
            'factor': 'ICU Admission',
            'value': 'Yes' if icu else 'No',
            'contribution': round(icu_score * _WEIGHTS['icu_factor'] * 100, 1),
        },
        {
            'factor': 'LOS Severity',
            'value': predicted_category or 'Unknown',
            'contribution': round(los_score * _WEIGHTS['los_severity'] * 100, 1),
        },
        {
            'factor': 'Clinical Risk Score',
            'value': f'{risk_score:.0f}/100',
            'contribution': round(risk_norm * _WEIGHTS['risk_score'] * 100, 1),
        },
    ]
    # Sort by contribution desc
    factors.sort(key=lambda f: f['contribution'], reverse=True)

    # --- Risk level ---
    if probability >= 60:
        level = 'Very High'
        color = '#dc3545'
    elif probability >= 40:
        level = 'High'
        color = '#fd7e14'
    elif probability >= 25:
        level = 'Moderate'
        color = '#ffc107'
    else:
        level = 'Low'
        color = '#28a745'

    # --- Recommendations ---
    recs = []
    if probability >= 60:
        recs.append('Comprehensive discharge planning with home care referral')
        recs.append('Schedule follow-up within 48 hours of discharge')
        recs.append('Medication reconciliation by clinical pharmacist')
    elif probability >= 40:
        recs.append('Schedule follow-up within 7 days of discharge')
        recs.append('Patient education on warning signs')
        recs.append('Consider transitional care programme')
    elif probability >= 25:
        recs.append('Routine follow-up within 14 days')
        recs.append('Ensure discharge instructions are comprehensive')
    else:
        recs.append('Standard discharge process')
        recs.append('Routine follow-up as clinically indicated')

    if prev_hosp >= 3:
        recs.append('Frequent re-admitter – case management review recommended')
    if comorbidity >= 4:
        recs.append('Multimorbidity: coordinate outpatient specialist care')

    return {
        'probability': probability,
        'risk_level': level,
        'risk_color': color,
        'contributing_factors': factors,
        'recommendations': recs,
    }
