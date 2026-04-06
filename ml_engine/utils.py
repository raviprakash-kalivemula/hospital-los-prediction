"""
Shared utilities for ml_engine app.
Centralises constants and helpers used across views, risk_score, and API.
"""

COMORBIDITY_FIELDS = [
    'diabetes', 'heart_disease', 'hypertension',
    'copd', 'kidney_disease', 'obesity',
]


def compute_comorbidity_count(patient_data):
    """Calculate and inject ``comorbidity_count`` into *patient_data* dict."""
    patient_data['comorbidity_count'] = sum(
        int(patient_data.get(c, 0)) for c in COMORBIDITY_FIELDS
    )
    return patient_data
