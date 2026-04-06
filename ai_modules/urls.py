from django.urls import path
from . import views

app_name = 'ai_modules'

urlpatterns = [
    path('recommendations/<int:prediction_id>/', views.recommendations, name='recommendations'),
]
