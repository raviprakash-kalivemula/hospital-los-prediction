from django.contrib.auth.models import AbstractUser
from django.db import models


class CustomUser(AbstractUser):
    """Custom user model with role-based access control."""
    ROLE_CHOICES = (
        ('admin', 'Administrator'),
        ('doctor', 'Doctor'),
    )
    role = models.CharField(max_length=10, choices=ROLE_CHOICES, default='doctor')
    department = models.CharField(max_length=100, blank=True)
    phone = models.CharField(max_length=20, blank=True)

    def is_admin_user(self):
        return self.role == 'admin'

    def is_doctor(self):
        return self.role == 'doctor'

    def __str__(self):
        return f"{self.username} ({self.get_role_display()})"
