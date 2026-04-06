from django.urls import path
from . import views

app_name = 'visualizations'

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('shap/', views.shap_dashboard, name='shap_dashboard'),
    path('report/<int:prediction_id>/', views.download_report, name='download_report'),
]
