"""
Unit tests for accounts app.
"""
from django.test import TestCase, Client
from django.urls import reverse
from accounts.models import CustomUser


class AuthenticationTests(TestCase):
    """Test authentication workflows."""

    def setUp(self):
        self.client = Client()
        self.admin = CustomUser.objects.create_user(
            username='testadmin', email='admin@test.com',
            password='TestPass123!', role='admin'
        )
        self.doctor = CustomUser.objects.create_user(
            username='testdoctor', email='doctor@test.com',
            password='TestPass123!', role='doctor'
        )

    def test_login_page_loads(self):
        resp = self.client.get(reverse('accounts:login'))
        self.assertEqual(resp.status_code, 200)

    def test_register_page_loads(self):
        resp = self.client.get(reverse('accounts:signup'))
        self.assertEqual(resp.status_code, 200)

    def test_login_valid_admin(self):
        resp = self.client.post(reverse('accounts:login'), {
            'username': 'testadmin', 'password': 'TestPass123!'
        })
        self.assertIn(resp.status_code, [200, 302])

    def test_login_invalid_credentials(self):
        resp = self.client.post(reverse('accounts:login'), {
            'username': 'testadmin', 'password': 'WrongPass'
        })
        self.assertEqual(resp.status_code, 200)  # Re-renders login page

    def test_redirect_unauthenticated(self):
        resp = self.client.get(reverse('ml_engine:predict'))
        self.assertEqual(resp.status_code, 302)

    def test_admin_role(self):
        self.assertEqual(self.admin.role, 'admin')

    def test_doctor_role(self):
        self.assertEqual(self.doctor.role, 'doctor')

    def test_signup_creates_doctor_role(self):
        resp = self.client.post(reverse('accounts:signup'), {
            'username': 'newdoctor',
            'email': 'newdoctor@test.com',
            'department': 'Cardiology',
            'password1': 'StrongPass123!',
            'password2': 'StrongPass123!',
        })
        self.assertIn(resp.status_code, [200, 302])
        user = CustomUser.objects.get(username='newdoctor')
        self.assertEqual(user.role, 'doctor')

    def test_signup_ignores_admin_role_tampering(self):
        resp = self.client.post(reverse('accounts:signup'), {
            'username': 'tampereduser',
            'email': 'tampered@test.com',
            'role': 'admin',
            'department': 'ICU',
            'password1': 'StrongPass123!',
            'password2': 'StrongPass123!',
        })
        self.assertIn(resp.status_code, [200, 302])
        user = CustomUser.objects.get(username='tampereduser')
        self.assertEqual(user.role, 'doctor')
