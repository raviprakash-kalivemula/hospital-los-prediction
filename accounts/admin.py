from django.contrib import admin
from django.contrib.auth.admin import UserAdmin
from .models import CustomUser


@admin.register(CustomUser)
class CustomUserAdmin(UserAdmin):
    list_display = ('username', 'email', 'role', 'department', 'is_active')
    list_filter = ('role', 'is_active', 'department')
    fieldsets = UserAdmin.fieldsets + (
        ('Role Information', {'fields': ('role', 'department', 'phone')}),
    )
