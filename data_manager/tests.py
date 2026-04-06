"""Unit tests for data_manager app."""
from django.test import TestCase, Client
from django.urls import reverse
from accounts.models import CustomUser
from data_manager.models import Dataset


class DatasetViewTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.admin = CustomUser.objects.create_user(
            username='admin', password='TestPass123!', role='admin'
        )
        self.client.login(username='admin', password='TestPass123!')

    def test_dataset_list_loads(self):
        resp = self.client.get(reverse('data_manager:dataset_list'))
        self.assertEqual(resp.status_code, 200)

    def test_upload_page_loads(self):
        resp = self.client.get(reverse('data_manager:upload'))
        self.assertEqual(resp.status_code, 200)

    def test_generate_synthetic_page_loads(self):
        resp = self.client.get(reverse('data_manager:generate_synthetic'))
        self.assertEqual(resp.status_code, 200)


class DatasetModelTests(TestCase):
    def test_dataset_creation(self):
        user = CustomUser.objects.create_user(
            username='testuser', password='TestPass123!', role='admin'
        )
        ds = Dataset.objects.create(name='Test Dataset', status='uploaded', uploaded_by=user)
        self.assertEqual(ds.status, 'uploaded')
        self.assertIn('Test Dataset', str(ds))
