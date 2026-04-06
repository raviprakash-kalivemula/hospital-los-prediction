"""
API Tests
Covers authentication, prediction endpoint, and model listing.
"""
from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient
from rest_framework import status
from accounts.models import CustomUser
from rest_framework.authtoken.models import Token


class APIAuthTests(TestCase):
    """Ensure all endpoints require authentication."""

    def setUp(self):
        self.client = APIClient()

    def test_predict_requires_auth(self):
        resp = self.client.post(reverse('api:predict'), {}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_models_requires_auth(self):
        resp = self.client.get(reverse('api:models'))
        self.assertEqual(resp.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_metrics_requires_auth(self):
        resp = self.client.get(reverse('api:metrics', args=[1]))
        self.assertEqual(resp.status_code, status.HTTP_401_UNAUTHORIZED)


class APIPredictTests(TestCase):
    """Test /api/predict/ endpoint."""

    def setUp(self):
        self.user = CustomUser.objects.create_user(
            username='apidoc', password='testpass123', role='doctor'
        )
        self.token = Token.objects.create(user=self.user)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION='Token ' + self.token.key)

        self.valid_payload = {
            'age': 65,
            'gender': 'Male',
            'admission_type': 'Emergency',
            'diagnosis': 'Pneumonia',
            'prev_hospitalizations': 2,
            'icu_admission': 0,
            'diabetes': 1,
            'heart_disease': 0,
            'hypertension': 1,
            'copd': 0,
            'kidney_disease': 0,
            'obesity': 0,
            'temperature': 38.2,
            'heart_rate': 95,
            'systolic_bp': 135,
            'respiratory_rate': 22,
            'wbc_count': 12.5,
            'hemoglobin': 11.0,
            'creatinine': 1.4,
            'blood_glucose': 180,
        }

    def test_predict_no_model_returns_503(self):
        """Without a trained model the endpoint should return 503."""
        resp = self.client.post(
            reverse('api:predict'), self.valid_payload, format='json'
        )
        self.assertEqual(resp.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_predict_invalid_payload(self):
        """Missing required fields should return 400."""
        resp = self.client.post(
            reverse('api:predict'), {'age': 65}, format='json'
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)


class APIModelListTests(TestCase):
    """Test /api/models/ endpoint."""

    def setUp(self):
        self.user = CustomUser.objects.create_user(
            username='apidoc2', password='testpass123', role='doctor'
        )
        self.token = Token.objects.create(user=self.user)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION='Token ' + self.token.key)

    def test_models_empty(self):
        resp = self.client.get(reverse('api:models'))
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data, [])
