from django.db import models
from django.conf import settings


class TrainingRun(models.Model):
    """Record of a model training run."""
    TASK_CHOICES = (
        ('classification', 'Classification'),
        ('regression', 'Regression'),
    )
    MODEL_CHOICES = (
        ('logistic_regression', 'Logistic Regression'),
        ('linear_regression', 'Linear Regression'),
        ('random_forest', 'Random Forest'),
        ('xgboost', 'XGBoost'),
        ('lstm', 'LSTM'),
        ('ensemble', 'Ensemble (Stacking)'),
    )
    STATUS_CHOICES = (
        ('pending', 'Pending'),
        ('training', 'Training'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    )

    dataset = models.ForeignKey('data_manager.Dataset', on_delete=models.CASCADE)
    model_type = models.CharField(max_length=30, choices=MODEL_CHOICES)
    task_type = models.CharField(max_length=20, choices=TASK_CHOICES)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    hyperparameters = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    feature_names = models.JSONField(default=list, blank=True)
    training_time = models.FloatField(default=0.0)  # seconds
    model_file = models.CharField(max_length=500, blank=True)
    is_production = models.BooleanField(default=False)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.get_model_type_display()} - {self.get_task_type_display()} ({self.status})"

    def get_accuracy(self):
        if self.task_type == 'classification':
            return self.metrics.get('accuracy', 0)
        return self.metrics.get('r2_score', 0)


class PredictionLog(models.Model):
    """Log of predictions made by the system."""
    training_run = models.ForeignKey(TrainingRun, on_delete=models.SET_NULL, null=True)
    input_data = models.JSONField(default=dict)
    predicted_los = models.FloatField(null=True)
    predicted_category = models.CharField(max_length=50, blank=True)
    risk_score = models.FloatField(default=0.0)
    shap_values = models.JSONField(default=dict, blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"Prediction: {self.predicted_los} days ({self.predicted_category}) - {self.created_at.strftime('%Y-%m-%d %H:%M')}"
