"""Unit tests for visualizations app."""
from django.test import TestCase, Client
from django.urls import reverse
from accounts.models import CustomUser


class VisualizationViewTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.user = CustomUser.objects.create_user(
            username='testuser', password='TestPass123!', role='doctor'
        )
        self.client.login(username='testuser', password='TestPass123!')

    def test_dashboard_loads(self):
        resp = self.client.get(reverse('visualizations:dashboard'))
        self.assertEqual(resp.status_code, 200)

    def test_shap_dashboard_loads(self):
        resp = self.client.get(reverse('visualizations:shap_dashboard'))
        self.assertEqual(resp.status_code, 200)
