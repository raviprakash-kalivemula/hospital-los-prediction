"""Unit tests for ml_engine app."""
from django.test import TestCase, Client
from django.urls import reverse
from accounts.models import CustomUser
from ml_engine.models import TrainingRun, PredictionLog
from ml_engine.risk_score import calculate_risk_score
from ml_engine.prediction import LOS_CATEGORIES, CATEGORY_MAPPINGS


class PredictViewTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.doctor = CustomUser.objects.create_user(
            username='doctor', password='TestPass123!', role='doctor'
        )
        self.client.login(username='doctor', password='TestPass123!')

    def test_predict_form_loads(self):
        resp = self.client.get(reverse('ml_engine:predict'))
        self.assertEqual(resp.status_code, 200)

    def test_train_page_loads(self):
        self.admin = CustomUser.objects.create_user(
            username='admin', password='TestPass123!', role='admin'
        )
        self.client.login(username='admin', password='TestPass123!')
        resp = self.client.get(reverse('ml_engine:train'))
        self.assertEqual(resp.status_code, 200)

    def test_comparison_page_loads(self):
        resp = self.client.get(reverse('ml_engine:comparison'))
        self.assertEqual(resp.status_code, 200)

    def test_prediction_history_loads(self):
        resp = self.client.get(reverse('ml_engine:history'))
        self.assertEqual(resp.status_code, 200)


class RiskScoreTests(TestCase):
    def test_low_risk(self):
        patient = {
            'age': 30, 'icu_admission': 0, 'comorbidity_count': 0,
            'temperature': 37.0, 'heart_rate': 75, 'respiratory_rate': 16,
            'systolic_bp': 120,
        }
        risk = calculate_risk_score(patient, predicted_los=2, predicted_category='Short')
        self.assertLess(risk['score'], 25)
        self.assertEqual(risk['risk_level'], 'Low')

    def test_high_risk(self):
        patient = {
            'age': 85, 'icu_admission': 1, 'comorbidity_count': 4,
            'temperature': 39.5, 'heart_rate': 120, 'respiratory_rate': 28,
            'systolic_bp': 170,
        }
        risk = calculate_risk_score(patient, predicted_los=15, predicted_category='Critical')
        self.assertGreaterEqual(risk['score'], 50)
        self.assertIn(risk['risk_level'], ['High', 'Critical'])

    def test_risk_has_breakdown(self):
        patient = {
            'age': 50, 'icu_admission': 0, 'comorbidity_count': 1,
            'temperature': 37.2, 'heart_rate': 80, 'respiratory_rate': 18,
            'systolic_bp': 130,
        }
        risk = calculate_risk_score(patient, predicted_los=5, predicted_category='Medium')
        self.assertIn('breakdown', risk)
        self.assertIn('los_severity', risk['breakdown'])


class CategoryMappingTests(TestCase):
    def test_los_categories_exist(self):
        self.assertEqual(len(LOS_CATEGORIES), 4)

    def test_diagnosis_mappings(self):
        self.assertIn('Pneumonia', CATEGORY_MAPPINGS['diagnosis'])
        self.assertIn('Sepsis', CATEGORY_MAPPINGS['diagnosis'])

    def test_gender_mappings(self):
        self.assertIn('Male', CATEGORY_MAPPINGS['gender'])
        self.assertIn('Female', CATEGORY_MAPPINGS['gender'])
