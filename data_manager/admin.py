from django.contrib import admin
from .models import Dataset


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ('name', 'uploaded_by', 'rows', 'columns', 'status', 'upload_date')
    list_filter = ('status', 'is_preprocessed')
    search_fields = ('name', 'description')
