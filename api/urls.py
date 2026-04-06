from django.urls import path
from . import views

app_name = 'api'

urlpatterns = [
    path('predict/', views.api_predict, name='predict'),
    path('models/', views.api_models, name='models'),
    path('metrics/<int:run_id>/', views.api_metrics, name='metrics'),
]
