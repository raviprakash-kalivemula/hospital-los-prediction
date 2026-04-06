"""hospital_los URL Configuration"""
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.contrib.auth.mixins import LoginRequiredMixin
from django.views.generic import TemplateView


class HomeView(LoginRequiredMixin, TemplateView):
    template_name = 'home.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        if self.request.user.is_authenticated:
            from ml_engine.models import TrainingRun, PredictionLog
            from data_manager.models import Dataset
            context['total_datasets'] = Dataset.objects.count()
            context['total_training_runs'] = TrainingRun.objects.count()
            context['production_models'] = TrainingRun.objects.filter(is_production=True).count()
            context['total_predictions'] = PredictionLog.objects.count()
            context['recent_runs'] = TrainingRun.objects.order_by('-created_at')[:5]
            context['recent_predictions'] = PredictionLog.objects.order_by('-created_at')[:5]
        return context


urlpatterns = [
    path('admin/', admin.site.urls),
    path('', HomeView.as_view(), name='home'),
    path('accounts/', include('accounts.urls')),
    path('data/', include('data_manager.urls')),
    path('ml/', include('ml_engine.urls')),
    path('viz/', include('visualizations.urls')),
    path('api/', include('api.urls')),
    path('ai/', include('ai_modules.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
