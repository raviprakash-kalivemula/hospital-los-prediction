from django.db import models
from django.conf import settings


class Dataset(models.Model):
    """Uploaded dataset metadata."""
    STATUS_CHOICES = (
        ('uploaded', 'Uploaded'),
        ('preprocessing', 'Preprocessing'),
        ('ready', 'Ready for Training'),
        ('error', 'Error'),
    )
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    file = models.FileField(upload_to='datasets/')
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    upload_date = models.DateTimeField(auto_now_add=True)
    rows = models.IntegerField(default=0)
    columns = models.IntegerField(default=0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='uploaded')
    is_preprocessed = models.BooleanField(default=False)
    processed_file = models.FileField(upload_to='datasets/processed/', blank=True, null=True)
    column_info = models.JSONField(default=dict, blank=True)
    quality_report = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ['-upload_date']

    def __str__(self):
        return f"{self.name} ({self.rows} rows, {self.status})"
