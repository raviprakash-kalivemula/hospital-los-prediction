"""
Early Warning System Module
Computes a Modified Early Warning Score (MEWS) from patient vital signs
and maps the score to clinical risk tiers with recommended actions.
"""

import math


# ---- MEWS component scoring tables ----
def _score_heart_rate(hr):
    """0-3 score for heart rate."""
    if hr < 40:
        return 3
    if hr <= 50:
        return 2
    if hr <= 100:
        return 0
    if hr <= 110:
        return 1
    if hr <= 130:
        return 2
    return 3


def _score_respiratory_rate(rr):
    """0-3 score for respiratory rate."""
    if rr < 9:
        return 3
    if rr <= 14:
        return 0
    if rr <= 20:
        return 1
    if rr <= 29:
        return 2
    return 3


def _score_systolic_bp(sbp):
    """0-3 score for systolic blood pressure."""
    if sbp < 70:
        return 3
    if sbp < 80:
        return 2
    if sbp < 100:
        return 1
    if sbp <= 180:
        return 0
    if sbp <= 200:
        return 2
    return 3


def _score_temperature(temp):
    """0-3 score for temperature (°C)."""
    if temp < 35.0:
        return 3
    if temp < 36.0:
        return 1
    if temp <= 37.5:
        return 0
    if temp <= 38.5:
        return 1
    if temp <= 39.5:
        return 2
    return 3


def _score_consciousness(patient_data):
    """
    0 = Alert, 1 = Reacting to voice, 2 = Reacting to pain, 3 = Unresponsive.
    Approximated from available clinical data.
    """
    icu = int(patient_data.get('icu_admission', 0))
    comorbidity = int(patient_data.get('comorbidity_count', 0))
    if icu and comorbidity >= 4:
        return 2
    if icu:
        return 1
    return 0


def calculate_mews(patient_data):
    """
    Calculate MEWS and return a detailed breakdown.

    Returns dict with:
        - total_score: int (0-15)
        - risk_tier: str (Low / Moderate / High / Critical)
        - tier_color: str CSS colour
        - components: list[dict] with name, value, score
        - recommended_actions: list[str]
        - deterioration_probability: float (0-1) estimated chance of clinical deterioration
        - monitoring_interval: str
    """
    hr = int(patient_data.get('heart_rate', 80))
    rr = int(patient_data.get('respiratory_rate', 18))
    temp = float(patient_data.get('temperature', 37.0))
    sbp = int(patient_data.get('systolic_bp', 120))

    components = [
        {'name': 'Heart Rate', 'value': f'{hr} bpm', 'score': _score_heart_rate(hr)},
        {'name': 'Respiratory Rate', 'value': f'{rr} /min', 'score': _score_respiratory_rate(rr)},
        {'name': 'Systolic BP', 'value': f'{sbp} mmHg', 'score': _score_systolic_bp(sbp)},
        {'name': 'Temperature', 'value': f'{temp:.1f} °C', 'score': _score_temperature(temp)},
        {'name': 'Consciousness', 'value': 'See note', 'score': _score_consciousness(patient_data)},
    ]

    total = sum(c['score'] for c in components)

    # ---- Tier mapping ----
    if total <= 2:
        tier = 'Low'
        tier_color = '#28a745'
        monitoring = 'Every 4-6 hours'
    elif total <= 4:
        tier = 'Moderate'
        tier_color = '#ffc107'
        monitoring = 'Every 1-2 hours'
    elif total <= 6:
        tier = 'High'
        tier_color = '#fd7e14'
        monitoring = 'Every 30 minutes'
    else:
        tier = 'Critical'
        tier_color = '#dc3545'
        monitoring = 'Continuous monitoring'

    # ---- Deterioration probability (sigmoid-like mapping from MEWS, 0-100%) ----
    deterioration_prob = round(100 / (1 + math.exp(-(total - 5) * 0.8)), 1)

    # ---- Recommended actions ----
    actions = []
    if total >= 7:
        actions.append('URGENT: Activate Rapid Response Team (RRT)')
        actions.append('Consider ICU transfer immediately')
        actions.append('Notify attending physician stat')
    elif total >= 5:
        actions.append('Escalate to senior nurse / registrar')
        actions.append('Increase monitoring frequency')
        actions.append('Review medications and interventions')
    elif total >= 3:
        actions.append('Notify nursing staff of elevated MEWS')
        actions.append('Increase vital sign monitoring')
    else:
        actions.append('Continue routine monitoring')

    # Vital-specific actions
    if hr > 120:
        actions.append('Investigate tachycardia – ECG recommended')
    if rr > 25:
        actions.append('Assess respiratory function – consider ABG')
    if sbp < 90:
        actions.append('Assess for hypotension – consider fluid resuscitation')
    if temp > 38.5:
        actions.append('Investigate febrile episode – blood cultures recommended')

    return {
        'total_score': total,
        'max_score': 15,
        'risk_tier': tier,
        'tier_color': tier_color,
        'components': components,
        'recommended_actions': actions,
        'deterioration_probability': deterioration_prob,
        'monitoring_interval': monitoring,
    }
