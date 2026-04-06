"""
Staff Allocation Recommendation Module
Determines nurse/doctor/specialist staffing needs based on bed type, risk level, and clinical factors.
"""


# ---- Staffing ratio tables (per-patient) ----
_NURSE_RATIO = {
    'ICU': '1:1',
    'Long-term Ward': '1:4',
    'General Ward': '1:6',
    'Observation Bed': '1:8',
}

_DOCTOR_FREQUENCY = {
    'ICU': 'Continuous (intensivist on-unit)',
    'Long-term Ward': 'Rounds every 4 hours',
    'General Ward': 'Rounds every 8 hours',
    'Observation Bed': 'Rounds every 12 hours',
}

# Specialist mapping: (condition_key, specialist name)
_SPECIALIST_MAP = [
    ('diabetes', 'Endocrinologist'),
    ('kidney_disease', 'Nephrologist'),
    ('heart_disease', 'Cardiologist'),
    ('hypertension', 'Cardiologist'),
    ('copd', 'Pulmonologist'),
    ('obesity', 'Bariatric Specialist'),
]


def recommend_staff(patient_data, bed_type='General Ward', risk_level='Low', risk_score=0):
    """
    Recommend staffing allocation.

    Returns dict with:
        - nurse_ratio: str  (e.g. "1:1")
        - doctor_frequency: str
        - specialists: list[str] unique specialist names
        - support_staff: list[str] auxiliary needs
        - staffing_notes: list[str]
        - urgency: str (Immediate / Within 1 hour / Routine)
    """
    age = int(patient_data.get('age', 50))
    comorbidity_count = int(patient_data.get('comorbidity_count', 0))
    icu_admission = int(patient_data.get('icu_admission', 0))

    nurse_ratio = _NURSE_RATIO.get(bed_type, '1:6')
    doctor_freq = _DOCTOR_FREQUENCY.get(bed_type, 'Rounds every 8 hours')

    # ---- Specialists ----
    specialists = []
    seen = set()
    for key, spec in _SPECIALIST_MAP:
        if int(patient_data.get(key, 0)) and spec not in seen:
            specialists.append(spec)
            seen.add(spec)
    # ICU always needs intensivist
    if bed_type == 'ICU' and 'Intensivist' not in seen:
        specialists.insert(0, 'Intensivist')

    # ---- Support staff ----
    support_staff = []
    if age >= 70:
        support_staff.append('Geriatric care assistant')
    if comorbidity_count >= 3:
        support_staff.append('Clinical pharmacist for polypharmacy review')
    if bed_type in ('ICU', 'Long-term Ward'):
        support_staff.append('Physiotherapist')
        support_staff.append('Dietitian')
    if int(patient_data.get('copd', 0)):
        support_staff.append('Respiratory therapist')

    # ---- Staffing notes ----
    notes = []
    if icu_admission:
        notes.append('ICU admission flag set – immediate staffing required')
    if risk_level in ('Critical', 'High'):
        notes.append(f'{risk_level} risk (score {risk_score:.0f}) – prioritise senior medical staff')
    if comorbidity_count >= 4:
        notes.append(f'{comorbidity_count} comorbidities – multidisciplinary team recommended')

    # ---- Urgency ----
    if bed_type == 'ICU' or risk_level == 'Critical':
        urgency = 'Immediate'
    elif risk_level == 'High':
        urgency = 'Within 1 hour'
    else:
        urgency = 'Routine'

    return {
        'nurse_ratio': nurse_ratio,
        'doctor_frequency': doctor_freq,
        'specialists': specialists,
        'support_staff': support_staff,
        'staffing_notes': notes,
        'urgency': urgency,
    }
