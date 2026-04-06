from rest_framework import status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from ml_engine.prediction import predict_single
from ml_engine.risk_score import calculate_risk_score
from ml_engine.models import TrainingRun, PredictionLog
from ml_engine.utils import compute_comorbidity_count
from .serializers import (
    PatientInputSerializer, PredictionOutputSerializer,
    TrainingRunSerializer
)


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def api_predict(request):
    """API endpoint for single patient prediction."""
    serializer = PatientInputSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    patient_data = serializer.validated_data

    # Calculate comorbidity count
    compute_comorbidity_count(patient_data)

    # Run predictions
    cls_result = predict_single(patient_data, 'classification')
    reg_result = predict_single(patient_data, 'regression')

    result = {}
    if 'error' not in cls_result:
        result['predicted_category'] = cls_result.get('predicted_category')
        result['confidence'] = cls_result.get('confidence')
        result['class_probabilities'] = cls_result.get('class_probabilities')
    if 'error' not in reg_result:
        result['predicted_los_days'] = reg_result.get('predicted_los')

    if 'error' in cls_result and 'error' in reg_result:
        return Response(
            {'error': 'No trained model available. Please train a model first.'},
            status=status.HTTP_503_SERVICE_UNAVAILABLE
        )

    # Risk score
    risk = calculate_risk_score(
        patient_data,
        predicted_los=result.get('predicted_los_days'),
        predicted_category=result.get('predicted_category')
    )
    result['risk_score'] = risk['score']
    result['risk_level'] = risk['risk_level']

    # AI Modules
    from ai_modules.views import get_all_recommendations
    ai_data = get_all_recommendations(patient_data, result, risk)
    # Strip chart JSON from API response (not useful for API consumers)
    ai_data.pop('charts', None)
    result['ai_recommendations'] = ai_data

    # Log
    PredictionLog.objects.create(
        input_data=patient_data,
        predicted_los=result.get('predicted_los_days'),
        predicted_category=result.get('predicted_category', ''),
        risk_score=risk['score'],
        created_by=request.user,
    )

    return Response(result, status=status.HTTP_200_OK)


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def api_models(request):
    """List available trained models."""
    runs = TrainingRun.objects.filter(status='completed')
    serializer = TrainingRunSerializer(runs, many=True)
    return Response(serializer.data)


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def api_metrics(request, run_id):
    """Get metrics for a specific training run."""
    try:
        run = TrainingRun.objects.get(pk=run_id)
    except TrainingRun.DoesNotExist:
        return Response({'error': 'Training run not found'}, status=status.HTTP_404_NOT_FOUND)

    return Response({
        'model': run.get_model_type_display(),
        'task_type': run.task_type,
        'metrics': run.metrics,
        'is_production': run.is_production,
        'training_time': run.training_time,
    })
