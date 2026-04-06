"""
Patient Similarity Finder Module
Finds historical patients with similar clinical profiles using cosine similarity
on normalised feature vectors from PredictionLog records.
"""

import json
import numpy as np

# Feature keys used for similarity (must match keys stored in PredictionLog.input_data)
_FEATURE_KEYS = [
    'age', 'heart_rate', 'respiratory_rate', 'temperature', 'systolic_bp',
    'comorbidity_count', 'prev_hospitalizations', 'icu_admission',
    'diabetes', 'hypertension', 'heart_disease', 'kidney_disease',
    'copd', 'obesity',
]


def _extract_vector(data_dict):
    """Extract a numeric numpy vector from a dict (or JSON string)."""
    if isinstance(data_dict, str):
        data_dict = json.loads(data_dict)
    return np.array([float(data_dict.get(k, 0)) for k in _FEATURE_KEYS], dtype=np.float64)


def _cosine_similarity(a, b):
    """Cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def find_similar_patients(patient_data, top_n=5):
    """
    Find the most similar historical patients from PredictionLog.

    Args:
        patient_data: dict with current patient features
        top_n: number of similar patients to return

    Returns dict with:
        - similar_patients: list[dict] each with {similarity, predicted_category,
          risk_score, los_days, age, comorbidity_count, key_differences}
        - total_records: int  total logs searched
        - average_los: float  average LOS among similar patients
        - common_category: str  most frequent category among top matches
    """
    # Import here to avoid circular imports at module level
    from ml_engine.models import PredictionLog

    logs = PredictionLog.objects.all().order_by('-created_at')[:500]  # limit for performance
    if not logs.exists():
        return {
            'similar_patients': [],
            'total_records': 0,
            'average_los': 0,
            'common_category': 'N/A',
        }

    current_vec = _extract_vector(patient_data)

    scored = []
    for log in logs:
        try:
            log_data = log.input_data if isinstance(log.input_data, dict) else json.loads(log.input_data)
            log_vec = _extract_vector(log_data)
            sim = _cosine_similarity(current_vec, log_vec)
            scored.append((sim, log, log_data))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    # Sort descending by similarity
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_n]

    similar = []
    los_values = []
    categories = []
    for sim, log, log_data in top:
        # Key differences
        diffs = []
        for k in ['age', 'comorbidity_count', 'icu_admission', 'temperature', 'heart_rate']:
            cur_val = float(patient_data.get(k, 0))
            hist_val = float(log_data.get(k, 0))
            if abs(cur_val - hist_val) > 0.1:
                diffs.append(f'{k}: {hist_val:.0f} vs current {cur_val:.0f}')

        los_days = log.predicted_los if log.predicted_los else 0
        cat = log.predicted_category or 'Unknown'
        los_values.append(float(los_days))
        categories.append(cat)

        similar.append({
            'similarity': round(sim * 100, 1),  # percentage
            'predicted_category': cat,
            'risk_score': float(log.risk_score) if log.risk_score else 0,
            'los_days': float(los_days),
            'age': int(log_data.get('age', 0)),
            'comorbidity_count': int(log_data.get('comorbidity_count', 0)),
            'key_differences': diffs[:4],  # limit to 4 differences
        })

    # Summary
    avg_los = round(np.mean(los_values), 1) if los_values else 0
    if categories:
        from collections import Counter
        common_cat = Counter(categories).most_common(1)[0][0]
    else:
        common_cat = 'N/A'

    return {
        'similar_patients': similar,
        'total_records': len(scored),
        'average_los': avg_los,
        'common_category': common_cat,
    }
