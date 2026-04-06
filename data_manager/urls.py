from django.urls import path
from . import views

app_name = 'data_manager'

urlpatterns = [
    path('', views.dataset_list, name='dataset_list'),
    path('upload/', views.upload_dataset, name='upload'),
    path('preview/<int:pk>/', views.preview_dataset, name='preview'),
    path('preprocess/<int:pk>/', views.preprocess_view, name='preprocess'),
    path('quality/<int:pk>/', views.quality_dashboard, name='quality'),
    path('generate/', views.generate_synthetic, name='generate_synthetic'),
    path('delete/<int:pk>/', views.delete_dataset, name='delete'),
]
