import pandas as pd
import json
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from django.core.paginator import Paginator
from accounts.decorators import admin_required
from .models import Dataset
from .preprocessing import preprocess_dataset
from .quality_checks import generate_quality_report
from .synthetic_generator import generate_synthetic_data


@admin_required
def upload_dataset(request):
    """Upload a CSV dataset."""
    if request.method == 'POST':
        file = request.FILES.get('dataset_file')
        name = request.POST.get('name', '')
        description = request.POST.get('description', '')

        if not file:
            messages.error(request, 'Please select a file to upload.')
            return redirect('data_manager:upload')

        if not file.name.endswith('.csv'):
            messages.error(request, 'Only CSV files are supported.')
            return redirect('data_manager:upload')

        dataset = Dataset.objects.create(
            name=name or file.name,
            description=description,
            file=file,
            uploaded_by=request.user,
        )

        # Read basic info
        try:
            df = pd.read_csv(dataset.file.path)
            dataset.rows = len(df)
            dataset.columns = len(df.columns)
            dataset.column_info = {
                'columns': list(df.columns),
                'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
                'sample': df.head(5).to_dict('records'),
            }
            dataset.save()
            messages.success(request, f'Dataset "{dataset.name}" uploaded successfully ({dataset.rows} rows).')
        except Exception as e:
            dataset.status = 'error'
            dataset.save()
            messages.error(request, f'Error reading CSV: {str(e)}')

        return redirect('data_manager:preview', pk=dataset.pk)

    return render(request, 'data_manager/upload.html')


@login_required
def dataset_list(request):
    """List all datasets."""
    dataset_qs = Dataset.objects.all().order_by('-upload_date')
    paginator = Paginator(dataset_qs, 12)
    page = request.GET.get('page')
    datasets = paginator.get_page(page)
    return render(request, 'data_manager/dataset_list.html', {'datasets': datasets})


@login_required
def preview_dataset(request, pk):
    """Preview a dataset."""
    dataset = get_object_or_404(Dataset, pk=pk)
    try:
        df = pd.read_csv(dataset.file.path)
        preview_data = df.head(20).to_html(classes='table table-striped table-sm', index=False)
        stats = df.describe().to_html(classes='table table-striped table-sm')
        context = {
            'dataset': dataset,
            'preview_data': preview_data,
            'stats': stats,
            'columns': list(df.columns),
            'shape': df.shape,
            'missing': df.isnull().sum().to_dict(),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
    except Exception as e:
        context = {'dataset': dataset, 'error': str(e)}
    return render(request, 'data_manager/preview.html', context)


@admin_required
def preprocess_view(request, pk):
    """Preprocess a dataset."""
    dataset = get_object_or_404(Dataset, pk=pk)
    if request.method == 'POST':
        try:
            result = preprocess_dataset(dataset)
            messages.success(request, f'Dataset preprocessed successfully. {result["message"]}')
        except Exception as e:
            messages.error(request, f'Preprocessing failed: {str(e)}')
        return redirect('data_manager:preview', pk=pk)
    return render(request, 'data_manager/preprocess.html', {'dataset': dataset})


@login_required
def quality_dashboard(request, pk):
    """Data quality analysis dashboard."""
    dataset = get_object_or_404(Dataset, pk=pk)
    try:
        report = generate_quality_report(dataset)
        context = {'dataset': dataset, 'report': report}
    except Exception as e:
        context = {'dataset': dataset, 'error': str(e)}
    return render(request, 'data_manager/quality_dashboard.html', context)


@admin_required
def generate_synthetic(request):
    """Generate synthetic hospital data."""
    if request.method == 'POST':
        n_samples = int(request.POST.get('n_samples', 5000))
        try:
            dataset = generate_synthetic_data(n_samples, request.user)
            messages.success(request, f'Synthetic dataset generated with {n_samples} samples.')
            return redirect('data_manager:preview', pk=dataset.pk)
        except Exception as e:
            messages.error(request, f'Generation failed: {str(e)}')
    return render(request, 'data_manager/generate_synthetic.html')


@admin_required
def delete_dataset(request, pk):
    """Delete a dataset."""
    dataset = get_object_or_404(Dataset, pk=pk)
    if request.method == 'POST':
        name = dataset.name
        dataset.file.delete()
        if dataset.processed_file:
            dataset.processed_file.delete()
        dataset.delete()
        messages.success(request, f'Dataset "{name}" deleted.')
    return redirect('data_manager:dataset_list')
