import json
import pandas as pd
import numpy as np
from django.shortcuts import render, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from ml_engine.models import TrainingRun, PredictionLog
from data_manager.models import Dataset
from .charts import (
    create_model_comparison_chart,
    create_confusion_matrix_chart,
    create_feature_importance_chart,
    create_metrics_radar_chart,
    create_los_distribution_chart,
    create_prediction_timeline_chart,
)
from .pdf_report import generate_prediction_report


@login_required
def dashboard(request):
    """Main visualization dashboard."""
    task_type = request.GET.get('task', 'classification')
    runs = TrainingRun.objects.filter(task_type=task_type, status='completed')

    charts = {}

    if runs.exists():
        # Model comparison chart
        charts['comparison'] = create_model_comparison_chart(runs, task_type)

        # Feature importance (from best model)
        best_run = runs.filter(is_production=True).first() or runs.first()
        if best_run and best_run.metrics.get('feature_importance'):
            charts['feature_importance'] = create_feature_importance_chart(
                best_run.metrics['feature_importance']
            )

        # Confusion matrix for best model
        if task_type == 'classification' and best_run and best_run.metrics.get('confusion_matrix'):
            charts['confusion_matrix'] = create_confusion_matrix_chart(
                best_run.metrics['confusion_matrix']
            )

        # Radar chart comparing models
        if len(runs) >= 2:
            charts['radar'] = create_metrics_radar_chart(runs, task_type)

    # Prediction timeline
    predictions = PredictionLog.objects.all()[:100]
    if predictions.exists():
        charts['prediction_timeline'] = create_prediction_timeline_chart(predictions)

    # LOS distribution from latest dataset
    latest_dataset = Dataset.objects.filter(status='ready').first()
    if latest_dataset:
        try:
            df = pd.read_csv(latest_dataset.file.path)
            if 'length_of_stay' in df.columns:
                charts['los_distribution'] = create_los_distribution_chart(df)
        except Exception:
            pass

    context = {
        'task_type': task_type,
        'charts': charts,
        'runs': runs,
    }
    return render(request, 'visualizations/dashboard.html', context)


@login_required
def shap_dashboard(request):
    """Dedicated SHAP explanation dashboard."""
    from ml_engine.prediction import get_production_model
    from ml_engine.explainability import get_global_shap
    from data_manager.preprocessing import prepare_training_data

    task_type = request.GET.get('task', 'classification')
    charts = {}

    model_data, run = get_production_model(task_type)
    if model_data and run:
        try:
            dataset = run.dataset
            X, y, feature_names = prepare_training_data(dataset, task_type)
            global_shap = get_global_shap(model_data, X, feature_names)
            if 'summary_chart' in global_shap:
                charts['global_shap'] = global_shap['summary_chart']
            charts['feature_importance_data'] = global_shap.get('feature_importance', {})
        except Exception as e:
            charts['error'] = str(e)

    # Recent predictions with SHAP
    recent_preds = PredictionLog.objects.exclude(shap_values={}).order_by('-created_at')[:5]

    context = {
        'task_type': task_type,
        'charts': charts,
        'recent_predictions': recent_preds,
        'model_name': run.get_model_type_display() if run else 'None',
    }
    return render(request, 'visualizations/shap_dashboard.html', context)


@login_required
def download_report(request, prediction_id):
    """Download PDF report for a prediction."""
    prediction = get_object_or_404(PredictionLog, pk=prediction_id, created_by=request.user)
    pdf_buffer = generate_prediction_report(prediction)
    response = HttpResponse(pdf_buffer, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="patient_report_{prediction_id}.pdf"'
    return response
