from django.shortcuts import redirect
from django.contrib import messages
from functools import wraps


def admin_required(view_func):
    """Decorator: only allow admin users."""
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect('accounts:login')
        if not request.user.is_admin_user() and not request.user.is_superuser:
            messages.error(request, 'Access denied. Administrator privileges required.')
            return redirect('home')
        return view_func(request, *args, **kwargs)
    return wrapper


def doctor_required(view_func):
    """Decorator: only allow doctor users."""
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect('accounts:login')
        if not (request.user.is_doctor() or request.user.is_admin_user() or request.user.is_superuser):
            messages.error(request, 'Access denied. Doctor privileges required.')
            return redirect('home')
        return view_func(request, *args, **kwargs)
    return wrapper
