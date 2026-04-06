import json
import numpy as np
import pandas as pd
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse, HttpResponse
from django.views.decorators.http import require_POST
from django.core.paginator import Paginator
from accounts.decorators import admin_required, doctor_required
from data_manager.models import Dataset
from data_manager.preprocessing import prepare_training_data
from .models import TrainingRun, PredictionLog
from .prediction import predict_single, get_production_model, CATEGORY_MAPPINGS, LOS_CATEGORIES
from .risk_score import calculate_risk_score
from .explainability import get_shap_explanation
from .utils import compute_comorbidity_count


def _has_any_model():
    """Return True if at least one production model exists."""
    cls_model, _ = get_production_model('classification')
    reg_model, _ = get_production_model('regression')
    return cls_model is not None or reg_model is not None


# ========== MODEL TRAINING ==========

def _get_trainer(model_type, task_type):
    """Factory function to get the right trainer for model_type + task_type."""
    if task_type == 'classification':
        if model_type == 'logistic_regression':
            from .trainers.classification_trainer import LogisticRegressionTrainer
            return LogisticRegressionTrainer()
        elif model_type == 'random_forest':
            from .trainers.classification_trainer import RandomForestClassifierTrainer
            return RandomForestClassifierTrainer()
        elif model_type == 'xgboost':
            from .trainers.classification_trainer import XGBoostClassifierTrainer
            return XGBoostClassifierTrainer()
        elif model_type == 'lstm':
            try:
                from .trainers.lstm_trainer import LSTMTrainer
                return LSTMTrainer(task_type='classification')
            except ImportError:
                return None  # TensorFlow not installed
        elif model_type == 'ensemble':
            from .trainers.ensemble_trainer import EnsembleClassifierTrainer
            return EnsembleClassifierTrainer()
    else:  # regression
        if model_type == 'linear_regression':
            from .trainers.regression_trainer import LinearRegressionTrainer
            return LinearRegressionTrainer()
        elif model_type == 'random_forest':
            from .trainers.regression_trainer import RandomForestRegressorTrainer
            return RandomForestRegressorTrainer()
        elif model_type == 'xgboost':
            from .trainers.regression_trainer import XGBoostRegressorTrainer
            return XGBoostRegressorTrainer()
        elif model_type == 'lstm':
            try:
                from .trainers.lstm_trainer import LSTMTrainer
                return LSTMTrainer(task_type='regression')
            except ImportError:
                return None  # TensorFlow not installed
        elif model_type == 'ensemble':
            from .trainers.ensemble_trainer import EnsembleRegressorTrainer
            return EnsembleRegressorTrainer()
    return None


@admin_required
def train_model(request):
    """Train a model on a selected dataset."""
    datasets = Dataset.objects.filter(status='ready')

    if request.method == 'POST':
        dataset_id = request.POST.get('dataset')
        model_type = request.POST.get('model_type')
        task_type = request.POST.get('task_type')

        dataset = get_object_or_404(Dataset, pk=dataset_id)
        trainer = _get_trainer(model_type, task_type)

        if trainer is None:
            messages.error(request, f'Invalid model/task combination: {model_type} / {task_type}')
            return redirect('ml_engine:train')

        # Create training run record
        run = TrainingRun.objects.create(
            dataset=dataset,
            model_type=model_type,
            task_type=task_type,
            status='training',
            created_by=request.user,
        )

        try:
            # Prepare data
            X, y, feature_names = prepare_training_data(dataset, task_type)

            # Run training pipeline
            metrics = trainer.run_pipeline(X, y, feature_names)

            # Save model
            model_path = trainer.save_model(run)

            # Update run
            run.status = 'completed'
            run.metrics = metrics
            run.feature_names = feature_names
            run.hyperparameters = trainer.hyperparameters
            run.training_time = metrics.get('training_time', 0)
            run.model_file = model_path
            run.save()

            messages.success(request, f'{run.get_model_type_display()} trained successfully! '
                           f'Training time: {run.training_time}s')

        except Exception as e:
            run.status = 'failed'
            run.notes = str(e)
            run.save()
            messages.error(request, f'Training failed: {str(e)}')

        return redirect('ml_engine:comparison')

    context = {
        'datasets': datasets,
        'classification_models': [
            ('logistic_regression', 'Logistic Regression'),
            ('random_forest', 'Random Forest'),
            ('xgboost', 'XGBoost'),
            ('lstm', 'LSTM (Deep Learning)'),
            ('ensemble', 'Ensemble (Stacking)'),
        ],
        'regression_models': [
            ('linear_regression', 'Linear Regression'),
            ('random_forest', 'Random Forest'),
            ('xgboost', 'XGBoost'),
            ('lstm', 'LSTM (Deep Learning)'),
            ('ensemble', 'Ensemble (Stacking)'),
        ],
    }
    return render(request, 'ml_engine/train.html', context)


@login_required
def model_comparison(request):
    """Compare all trained models."""
    task_type = request.GET.get('task', 'classification')
    runs = TrainingRun.objects.filter(task_type=task_type, status='completed')

    # Build comparison data
    comparison_data = []
    for run in runs:
        row = {
            'id': run.pk,
            'model': run.get_model_type_display(),
            'model_type': run.model_type,
            'dataset': run.dataset.name,
            'training_time': run.training_time,
            'is_production': run.is_production,
            'created_at': run.created_at.strftime('%Y-%m-%d %H:%M'),
        }
        row.update(run.metrics)
        comparison_data.append(row)

    context = {
        'task_type': task_type,
        'runs': runs,
        'comparison_data': json.dumps(comparison_data, default=str),
        'comparison_list': comparison_data,
    }
    return render(request, 'ml_engine/comparison_dashboard.html', context)


@admin_required
@require_POST
def set_production(request, pk):
    """Set a model as the production model for its task type."""
    run = get_object_or_404(TrainingRun, pk=pk)
    # Remove production flag from other models of same task type
    TrainingRun.objects.filter(task_type=run.task_type, is_production=True).update(is_production=False)
    run.is_production = True
    run.save()
    messages.success(request, f'{run.get_model_type_display()} set as production model for {run.get_task_type_display()}.')
    return redirect('ml_engine:comparison')


@admin_required
@require_POST
def delete_run(request, pk):
    """Delete a training run."""
    run = get_object_or_404(TrainingRun, pk=pk)
    import os
    if run.model_file and os.path.exists(run.model_file):
        os.remove(run.model_file)
    run.delete()
    messages.success(request, 'Training run deleted.')
    return redirect('ml_engine:comparison')


@login_required
def run_detail(request, pk):
    """View detailed metrics for a training run."""
    run = get_object_or_404(TrainingRun, pk=pk)

    # Generate charts from run metrics
    importance_chart = None
    confusion_chart = None
    if run.metrics.get('feature_importance'):
        from visualizations.charts import create_feature_importance_chart
        importance_chart = create_feature_importance_chart(run.metrics['feature_importance'])
    if run.task_type == 'classification' and run.metrics.get('confusion_matrix'):
        from visualizations.charts import create_confusion_matrix_chart
        confusion_chart = create_confusion_matrix_chart(run.metrics['confusion_matrix'])

    context = {
        'run': run,
        'metrics': run.metrics,
        'importance_chart': importance_chart,
        'confusion_chart': confusion_chart,
    }
    return render(request, 'ml_engine/run_detail.html', context)


# ========== PREDICTION ==========

@doctor_required
def predict_view(request):
    """Single patient prediction form."""
    if request.method == 'POST':
        # --- Server-side validation ---
        errors = []
        try:
            age = int(request.POST.get('age', 50))
            if not (0 <= age <= 120):
                errors.append('Age must be between 0 and 120.')
        except (ValueError, TypeError):
            errors.append('Age must be a valid number.')
            age = 50

        try:
            temperature = float(request.POST.get('temperature', 37.0))
            if not (35.0 <= temperature <= 42.0):
                errors.append('Temperature must be between 35°C and 42°C.')
        except (ValueError, TypeError):
            errors.append('Temperature must be a valid number.')
            temperature = 37.0

        try:
            heart_rate = int(request.POST.get('heart_rate', 80))
            if not (30 <= heart_rate <= 200):
                errors.append('Heart rate must be between 30 and 200 bpm.')
        except (ValueError, TypeError):
            errors.append('Heart rate must be a valid number.')
            heart_rate = 80

        try:
            systolic_bp = int(request.POST.get('systolic_bp', 120))
            if not (60 <= systolic_bp <= 250):
                errors.append('Systolic BP must be between 60 and 250 mmHg.')
        except (ValueError, TypeError):
            errors.append('Systolic BP must be a valid number.')
            systolic_bp = 120

        try:
            respiratory_rate = int(request.POST.get('respiratory_rate', 18))
            if not (8 <= respiratory_rate <= 50):
                errors.append('Respiratory rate must be between 8 and 50.')
        except (ValueError, TypeError):
            errors.append('Respiratory rate must be a valid number.')
            respiratory_rate = 18

        if errors:
            for err in errors:
                messages.error(request, err)
            return redirect('ml_engine:predict')

        patient_data = {
            'age': age,
            'gender': request.POST.get('gender', 'Male'),
            'insurance': request.POST.get('insurance', 'Private'),
            'admission_type': request.POST.get('admission_type', 'Emergency'),
            'diagnosis': request.POST.get('diagnosis', 'Pneumonia'),
            'prev_hospitalizations': request.POST.get('prev_hospitalizations', 0),
            'icu_admission': request.POST.get('icu_admission', 0),
            'diabetes': request.POST.get('diabetes', 0),
            'heart_disease': request.POST.get('heart_disease', 0),
            'hypertension': request.POST.get('hypertension', 0),
            'copd': request.POST.get('copd', 0),
            'kidney_disease': request.POST.get('kidney_disease', 0),
            'obesity': request.POST.get('obesity', 0),
            'comorbidity_count': 0,
            'wbc_count': request.POST.get('wbc_count', 9.0),
            'hemoglobin': request.POST.get('hemoglobin', 13.0),
            'creatinine': request.POST.get('creatinine', 1.0),
            'blood_glucose': request.POST.get('blood_glucose', 120),
            'heart_rate': heart_rate,
            'systolic_bp': systolic_bp,
            'temperature': temperature,
            'respiratory_rate': respiratory_rate,
        }

        # Calculate comorbidity count
        compute_comorbidity_count(patient_data)

        # Run both classification and regression predictions
        cls_result = predict_single(patient_data, 'classification')
        reg_result = predict_single(patient_data, 'regression')

        # Merge results
        result = {}
        if 'error' not in cls_result:
            result.update(cls_result)
        if 'error' not in reg_result:
            result['predicted_los'] = reg_result.get('predicted_los')
            result['regression_model'] = reg_result.get('model_type')
            # Carry over feature data for SHAP when only regression model exists
            if 'feature_vector' not in result:
                result['feature_vector'] = reg_result.get('feature_vector')
                result['feature_names'] = reg_result.get('feature_names')

        if 'error' in cls_result and 'error' in reg_result:
            messages.error(request, cls_result.get('error', 'No model available'))
            return redirect('ml_engine:predict')

        # Calculate risk score
        risk = calculate_risk_score(
            patient_data,
            predicted_los=result.get('predicted_los'),
            predicted_category=result.get('predicted_category')
        )

        # Get SHAP explanation
        shap_data = {}
        if 'feature_vector' in result and 'feature_names' in result:
            model_data, _ = get_production_model('classification')
            if model_data is None:
                model_data, _ = get_production_model('regression')
            if model_data:
                task = 'classification' if 'predicted_category' in result else 'regression'
                shap_data = get_shap_explanation(
                    model_data, result['feature_vector'],
                    result['feature_names'], task
                )

        # Log prediction
        log = PredictionLog.objects.create(
            training_run_id=result.get('training_run_id'),
            input_data=patient_data,
            predicted_los=result.get('predicted_los'),
            predicted_category=result.get('predicted_category', ''),
            risk_score=risk['score'],
            shap_values=shap_data.get('shap_values', {}),
            created_by=request.user,
        )

        # AI Modules – clinical decision support
        from ai_modules.views import get_all_recommendations
        ai_data = get_all_recommendations(patient_data, result, risk)

        context = {
            'patient_data': patient_data,
            'result': result,
            'risk': risk,
            'shap_data': shap_data,
            'prediction_id': log.pk,
            'ai': ai_data,
        }
        return render(request, 'ml_engine/predict_result.html', context)

    # GET: show prediction form
    has_model = _has_any_model()
    context = {
        'has_model': has_model,
        'diagnoses': sorted(CATEGORY_MAPPINGS['diagnosis'].keys()),
        'admission_types': list(CATEGORY_MAPPINGS['admission_type'].keys()),
        'genders': list(CATEGORY_MAPPINGS['gender'].keys()),
        'insurances': list(CATEGORY_MAPPINGS['insurance'].keys()),
    }
    return render(request, 'ml_engine/predict.html', context)


@doctor_required
def batch_predict(request):
    """Batch prediction from CSV upload."""
    if request.method == 'POST':
        file = request.FILES.get('batch_file')
        if not file or not file.name.endswith('.csv'):
            messages.error(request, 'Please upload a valid CSV file.')
            return redirect('ml_engine:batch_predict')

        try:
            df = pd.read_csv(file)
            results = []

            skipped = 0
            for idx, row in df.iterrows():
                try:
                    patient_data = row.to_dict()
                    # Calculate comorbidity count if not present
                    if 'comorbidity_count' not in patient_data:
                        compute_comorbidity_count(patient_data)

                    cls_result = predict_single(patient_data, 'classification')
                    reg_result = predict_single(patient_data, 'regression')

                    risk = calculate_risk_score(
                        patient_data,
                        predicted_los=reg_result.get('predicted_los'),
                        predicted_category=cls_result.get('predicted_category')
                    )

                    results.append({
                        **patient_data,
                        'predicted_los': reg_result.get('predicted_los', 'N/A'),
                        'predicted_category': cls_result.get('predicted_category', 'N/A'),
                        'confidence': cls_result.get('confidence', 'N/A'),
                        'risk_score': risk['score'],
                        'risk_level': risk['risk_level'],
                    })
                except Exception:
                    skipped += 1
                    continue

            if skipped:
                messages.warning(request, f'{skipped} row(s) skipped due to invalid data.')

            results_df = pd.DataFrame(results)
            context = {
                'results': results,
                'total': len(results),
                'results_html': results_df.to_html(classes='table table-striped table-sm', index=False),
                'summary': {
                    'mean_los': round(results_df['predicted_los'].apply(
                        lambda x: float(x) if x != 'N/A' else 0).mean(), 1),
                    'mean_risk': round(results_df['risk_score'].mean(), 1),
                    'category_counts': results_df['predicted_category'].value_counts().to_dict()
                        if 'predicted_category' in results_df else {},
                }
            }

            # Store for CSV download
            request.session['batch_results'] = results_df.to_csv(index=False)

            return render(request, 'ml_engine/batch_results.html', context)

        except Exception as e:
            messages.error(request, f'Batch prediction failed: {str(e)}')
            return redirect('ml_engine:batch_predict')

    # GET context: check for production model
    has_model = _has_any_model()
    return render(request, 'ml_engine/batch_predict.html', {'has_model': has_model})


@doctor_required
def download_batch_results(request):
    """Download batch prediction results as CSV."""
    csv_data = request.session.get('batch_results', '')
    if not csv_data:
        messages.error(request, 'No batch results available.')
        return redirect('ml_engine:batch_predict')

    response = HttpResponse(csv_data, content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="batch_predictions.csv"'
    return response


@login_required
def prediction_history(request):
    """View prediction history."""
    prediction_qs = PredictionLog.objects.filter(created_by=request.user).order_by('-created_at')
    paginator = Paginator(prediction_qs, 20)
    page = request.GET.get('page')
    predictions = paginator.get_page(page)
    return render(request, 'ml_engine/prediction_history.html', {'predictions': predictions})
