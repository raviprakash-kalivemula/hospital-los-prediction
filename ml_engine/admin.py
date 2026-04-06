from django.contrib import admin
from .models import TrainingRun, PredictionLog


@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ('model_type', 'task_type', 'status', 'is_production', 'training_time', 'created_at')
    list_filter = ('model_type', 'task_type', 'status', 'is_production')
    search_fields = ('notes',)


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = ('predicted_los', 'predicted_category', 'risk_score', 'created_by', 'created_at')
    list_filter = ('predicted_category',)
    readonly_fields = ('input_data', 'shap_values')
