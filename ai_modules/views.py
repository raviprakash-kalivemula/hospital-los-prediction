"""
AI Modules Views
Standalone recommendations page and helper function for predict_view integration.
"""
import json
from django.shortcuts import render, get_object_or_404
from django.contrib.auth.decorators import login_required
from ml_engine.models import PredictionLog
from ml_engine.risk_score import calculate_risk_score

from .bed_allocation import recommend_bed
from .staff_allocation import recommend_staff
from .early_warning import calculate_mews
from .patient_similarity import find_similar_patients
from .readmission import predict_readmission
from .charts import (
    create_mews_gauge, create_readmission_gauge,
    create_readmission_factors_chart, create_mews_components_chart,
    create_similarity_radar,
)


def get_all_recommendations(patient_data, result, risk):
    """
    Run all 5 AI modules and return a single dict of results + charts.
    Called from ml_engine predict_view to embed in prediction result page.
    """
    predicted_category = result.get('predicted_category', '')
    # Map verbose category names like "Short (0-3 days)" → "Short"
    cat_short = predicted_category.split('(')[0].strip() if predicted_category else ''
    risk_level = risk.get('risk_level', 'Low')
    risk_score = risk.get('score', 0)

    # 1. Bed Allocation
    bed = recommend_bed(patient_data, cat_short, risk_level, risk_score)

    # 2. Staff Allocation
    staff = recommend_staff(patient_data, bed['bed_type'], risk_level, risk_score)

    # 3. Early Warning (MEWS)
    mews = calculate_mews(patient_data)

    # 4. Patient Similarity
    similarity = find_similar_patients(patient_data)

    # 5. Readmission Risk
    readmission = predict_readmission(patient_data, cat_short, risk_score)

    # Charts
    mews_gauge = create_mews_gauge(mews)
    mews_bar = create_mews_components_chart(mews['components'])
    readmission_gauge = create_readmission_gauge(readmission)
    readmission_factors = create_readmission_factors_chart(readmission['contributing_factors'])
    similarity_radar = create_similarity_radar(patient_data, similarity['similar_patients'])

    return {
        'bed': bed,
        'staff': staff,
        'mews': mews,
        'similarity': similarity,
        'readmission': readmission,
        'charts': {
            'mews_gauge': mews_gauge,
            'mews_bar': mews_bar,
            'readmission_gauge': readmission_gauge,
            'readmission_factors': readmission_factors,
            'similarity_radar': similarity_radar,
        },
    }


@login_required
def recommendations(request, prediction_id):
    """
    Standalone page showing all AI recommendations for a past prediction.
    Accessed from prediction history or result page.
    """
    prediction = get_object_or_404(PredictionLog, pk=prediction_id, created_by=request.user)
    patient_data = prediction.input_data if isinstance(prediction.input_data, dict) else json.loads(prediction.input_data)

    # Rebuild result / risk dicts from prediction log
    result = {
        'predicted_category': prediction.predicted_category or '',
        'predicted_los': prediction.predicted_los,
    }
    risk = calculate_risk_score(
        patient_data,
        predicted_los=prediction.predicted_los,
        predicted_category=prediction.predicted_category,
    )

    ai_data = get_all_recommendations(patient_data, result, risk)

    context = {
        'prediction': prediction,
        'patient_data': patient_data,
        'result': result,
        'risk': risk,
        'ai': ai_data,
    }
    return render(request, 'ai_modules/recommendations.html', context)
