"""
Data Quality Analysis Module
Generates comprehensive quality reports for uploaded datasets.
"""
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder


def generate_quality_report(dataset):
    """Generate a comprehensive data quality report."""
    df = pd.read_csv(dataset.file.path)
    report = {}

    # 1. Basic Statistics
    report['shape'] = {'rows': len(df), 'columns': len(df.columns)}
    report['columns'] = list(df.columns)

    # 2. Missing Values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report['missing_values'] = {
        col: {'count': int(missing[col]), 'percentage': float(missing_pct[col])}
        for col in df.columns if missing[col] > 0
    }
    report['total_missing'] = int(missing.sum())

    # 3. Duplicates
    report['duplicates'] = int(df.duplicated().sum())

    # 4. Numeric column stats
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    report['numeric_stats'] = {}
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        report['numeric_stats'][col] = {
            'mean': round(float(df[col].mean()), 2),
            'median': round(float(df[col].median()), 2),
            'std': round(float(df[col].std()), 2),
            'min': round(float(df[col].min()), 2),
            'max': round(float(df[col].max()), 2),
            'outliers': int(outliers),
        }

    # 5. Class distribution (for LOS category)
    if 'los_category' in df.columns:
        class_dist = df['los_category'].value_counts().to_dict()
        report['class_distribution'] = {str(k): int(v) for k, v in class_dist.items()}

    if 'length_of_stay' in df.columns:
        report['los_stats'] = {
            'mean': round(float(df['length_of_stay'].mean()), 1),
            'median': round(float(df['length_of_stay'].median()), 1),
            'min': int(df['length_of_stay'].min()),
            'max': int(df['length_of_stay'].max()),
        }

    # 6. Generate Plotly charts as JSON
    charts = {}

    # Missing value chart
    if report['missing_values']:
        missing_df = pd.DataFrame([
            {'Column': col, 'Missing %': data['percentage']}
            for col, data in report['missing_values'].items()
        ])
        fig = px.bar(missing_df, x='Column', y='Missing %',
                     title='Missing Values by Column',
                     color='Missing %', color_continuous_scale='Reds')
        charts['missing_chart'] = json.dumps(fig, cls=PlotlyJSONEncoder)

    # LOS distribution
    if 'length_of_stay' in df.columns:
        fig = px.histogram(df, x='length_of_stay', nbins=30,
                          title='Length of Stay Distribution',
                          labels={'length_of_stay': 'Days'},
                          color_discrete_sequence=['#4e73df'])
        charts['los_distribution'] = json.dumps(fig, cls=PlotlyJSONEncoder)

    # Class distribution pie chart
    if 'los_category' in df.columns:
        cat_counts = df['los_category'].value_counts()
        fig = px.pie(values=cat_counts.values, names=cat_counts.index,
                     title='LOS Category Distribution',
                     color_discrete_sequence=px.colors.qualitative.Set2)
        charts['class_pie'] = json.dumps(fig, cls=PlotlyJSONEncoder)

    # Correlation heatmap (numeric cols only)
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr().round(2)
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale='RdBu_r',
            text=corr.values.round(2),
            texttemplate='%{text}',
            textfont={'size': 8},
        ))
        fig.update_layout(title='Feature Correlation Heatmap', height=600)
        charts['correlation_heatmap'] = json.dumps(fig, cls=PlotlyJSONEncoder)

    # Age distribution
    if 'age' in df.columns:
        fig = px.histogram(df, x='age', nbins=20, title='Age Distribution',
                          color_discrete_sequence=['#1cc88a'])
        charts['age_distribution'] = json.dumps(fig, cls=PlotlyJSONEncoder)

    # Outlier summary
    outlier_data = []
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        if n_outliers > 0:
            outlier_data.append({'Column': col, 'Outliers': int(n_outliers)})

    if outlier_data:
        outlier_df = pd.DataFrame(outlier_data)
        fig = px.bar(outlier_df, x='Column', y='Outliers',
                     title='Outlier Count by Feature (IQR Method)',
                     color='Outliers', color_continuous_scale='Oranges')
        charts['outlier_chart'] = json.dumps(fig, cls=PlotlyJSONEncoder)

    report['charts'] = charts

    # Save report to dataset
    dataset.quality_report = {k: v for k, v in report.items() if k != 'charts'}
    dataset.save()

    return report
