from django.urls import path
from . import views

app_name = 'ml_engine'

urlpatterns = [
    # Training
    path('train/', views.train_model, name='train'),
    path('comparison/', views.model_comparison, name='comparison'),
    path('set-production/<int:pk>/', views.set_production, name='set_production'),
    path('delete-run/<int:pk>/', views.delete_run, name='delete_run'),
    path('run/<int:pk>/', views.run_detail, name='run_detail'),
    # Prediction
    path('predict/', views.predict_view, name='predict'),
    path('batch-predict/', views.batch_predict, name='batch_predict'),
    path('download-batch/', views.download_batch_results, name='download_batch'),
    path('history/', views.prediction_history, name='history'),
]
