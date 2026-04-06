from rest_framework import serializers


class PatientInputSerializer(serializers.Serializer):
    """Validates patient input data for prediction."""
    age = serializers.IntegerField(min_value=0, max_value=120)
    gender = serializers.ChoiceField(choices=['Male', 'Female'])
    insurance = serializers.ChoiceField(
        choices=['Medicare', 'Medicaid', 'Private', 'Self-Pay'],
        required=False, default='Private'
    )
    admission_type = serializers.ChoiceField(choices=['Emergency', 'Elective', 'Urgent'])
    diagnosis = serializers.CharField(max_length=100)
    prev_hospitalizations = serializers.IntegerField(min_value=0, default=0)
    icu_admission = serializers.IntegerField(min_value=0, max_value=1, default=0)
    diabetes = serializers.IntegerField(min_value=0, max_value=1, default=0)
    heart_disease = serializers.IntegerField(min_value=0, max_value=1, default=0)
    hypertension = serializers.IntegerField(min_value=0, max_value=1, default=0)
    copd = serializers.IntegerField(min_value=0, max_value=1, default=0)
    kidney_disease = serializers.IntegerField(min_value=0, max_value=1, default=0)
    obesity = serializers.IntegerField(min_value=0, max_value=1, default=0)
    wbc_count = serializers.FloatField(min_value=0, default=9.0)
    hemoglobin = serializers.FloatField(min_value=0, default=13.0)
    creatinine = serializers.FloatField(min_value=0, default=1.0)
    blood_glucose = serializers.FloatField(min_value=0, default=120)
    heart_rate = serializers.IntegerField(min_value=0, default=80)
    systolic_bp = serializers.IntegerField(min_value=0, default=120)
    temperature = serializers.FloatField(default=37.0)
    respiratory_rate = serializers.IntegerField(min_value=0, default=18)


class PredictionOutputSerializer(serializers.Serializer):
    predicted_los_days = serializers.FloatField(required=False)
    predicted_category = serializers.CharField(required=False)
    confidence = serializers.FloatField(required=False)
    risk_score = serializers.FloatField()
    risk_level = serializers.CharField()
    class_probabilities = serializers.DictField(required=False)


class TrainingRunSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    model_type = serializers.CharField()
    task_type = serializers.CharField()
    status = serializers.CharField()
    metrics = serializers.DictField()
    is_production = serializers.BooleanField()
    training_time = serializers.FloatField()
    created_at = serializers.DateTimeField()
