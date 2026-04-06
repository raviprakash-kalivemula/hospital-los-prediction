"""
Bed Allocation Recommendation Module
Recommends optimal bed type based on patient risk, predicted LOS, and clinical factors.
"""


def recommend_bed(patient_data, predicted_category=None, risk_level=None, risk_score=0):
    """
    Recommend bed allocation based on clinical decision rules.

    Returns dict with:
        - bed_type: str (ICU / Long-term Ward / General Ward / Observation Bed)
        - priority: str (Critical / High / Medium / Low)
        - priority_color: str (CSS colour)
        - reasoning: list[str] explaining the decision
        - estimated_stay: str
        - special_requirements: list[str]
    """
    icu_admission = int(patient_data.get('icu_admission', 0))
    age = int(patient_data.get('age', 50))
    comorbidity_count = int(patient_data.get('comorbidity_count', 0))
    temperature = float(patient_data.get('temperature', 37.0))
    heart_rate = int(patient_data.get('heart_rate', 80))
    respiratory_rate = int(patient_data.get('respiratory_rate', 18))

    reasoning = []
    special_requirements = []

    # ---- Determine base bed type from category + risk ----
    if icu_admission == 1 or risk_level == 'Critical':
        bed_type = 'ICU'
        priority = 'Critical'
        if icu_admission:
            reasoning.append('Patient flagged for ICU admission')
        if risk_level == 'Critical':
            reasoning.append(f'Risk score is Critical ({risk_score:.0f}/100)')

    elif predicted_category == 'Critical' or risk_level == 'High':
        bed_type = 'Long-term Ward'
        priority = 'High'
        if predicted_category == 'Critical':
            reasoning.append('Predicted stay >14 days requires long-term care')
        if risk_level == 'High':
            reasoning.append(f'High risk score ({risk_score:.0f}/100)')

    elif predicted_category == 'Long':
        bed_type = 'Long-term Ward'
        priority = 'Medium'
        reasoning.append('Predicted stay 8-14 days, long-term ward recommended')

    elif predicted_category == 'Medium':
        bed_type = 'General Ward'
        priority = 'Medium'
        reasoning.append('Predicted stay 4-7 days, general ward appropriate')

    else:  # Short
        bed_type = 'Observation Bed'
        priority = 'Low'
        reasoning.append('Predicted short stay (0-3 days), observation sufficient')

    # ---- Age + comorbidity override: bump up one level ----
    if age >= 80 and comorbidity_count >= 3 and bed_type != 'ICU':
        old_bed = bed_type
        upgrade_map = {
            'Observation Bed': 'General Ward',
            'General Ward': 'Long-term Ward',
            'Long-term Ward': 'ICU',
        }
        bed_type = upgrade_map.get(bed_type, bed_type)
        priority_map = {
            'Low': 'Medium',
            'Medium': 'High',
            'High': 'Critical',
        }
        priority = priority_map.get(priority, priority)
        reasoning.append(
            f'Upgraded from {old_bed} → {bed_type} '
            f'(age {age} + {comorbidity_count} comorbidities)'
        )

    # ---- Abnormal vitals → special requirements ----
    if temperature > 38.5:
        special_requirements.append('Isolation precautions – fever detected')
    if heart_rate > 120:
        special_requirements.append('Continuous cardiac monitoring recommended')
    if respiratory_rate > 25:
        special_requirements.append('Supplemental oxygen / respiratory support')

    # ---- Comorbidity-based extras ----
    if int(patient_data.get('diabetes', 0)):
        special_requirements.append('Blood glucose monitoring q4h')
    if int(patient_data.get('kidney_disease', 0)):
        special_requirements.append('Renal panel & fluid balance monitoring')
    if int(patient_data.get('copd', 0)):
        special_requirements.append('Respiratory therapy & nebuliser access')

    # ---- Estimated stay text ----
    stay_map = {
        'Short': '1-3 days',
        'Medium': '4-7 days',
        'Long': '8-14 days',
        'Critical': '15+ days',
    }
    estimated_stay = stay_map.get(predicted_category, 'Unknown')

    # ---- Priority colour ----
    color_map = {
        'Critical': '#dc3545',
        'High': '#fd7e14',
        'Medium': '#ffc107',
        'Low': '#28a745',
    }

    return {
        'bed_type': bed_type,
        'priority': priority,
        'priority_color': color_map.get(priority, '#6c757d'),
        'reasoning': reasoning,
        'estimated_stay': estimated_stay,
        'special_requirements': special_requirements,
    }
