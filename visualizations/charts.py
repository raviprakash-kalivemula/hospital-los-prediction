"""
Chart Generation Module
Creates interactive Plotly charts for the visualization dashboard.
"""
import json
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder


def create_model_comparison_chart(runs, task_type):
    """Create a grouped bar chart comparing model metrics."""
    if task_type == 'classification':
        metric_keys = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    else:
        metric_keys = ['mae', 'rmse', 'r2_score']
        metric_labels = ['MAE', 'RMSE', 'R² Score']

    model_names = []
    metric_data = {k: [] for k in metric_keys}

    for run in runs:
        model_names.append(f"{run.get_model_type_display()}")
        for key in metric_keys:
            metric_data[key].append(run.metrics.get(key, 0))

    colors = ['#4e73df', '#1cc88a', '#36b9cc', '#f6c23e', '#e74a3b']

    fig = go.Figure()
    for i, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        fig.add_trace(go.Bar(
            name=label,
            x=model_names,
            y=metric_data[key],
            text=[f'{v:.3f}' for v in metric_data[key]],
            textposition='auto',
            marker_color=colors[i % len(colors)],
        ))

    fig.update_layout(
        title=f'Model Comparison ({task_type.title()})',
        barmode='group',
        xaxis_title='Model',
        yaxis_title='Score',
        height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        plot_bgcolor='rgba(0,0,0,0)',
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_confusion_matrix_chart(cm_data):
    """Create a confusion matrix heatmap."""
    labels = ['Short', 'Medium', 'Long', 'Critical']
    cm = np.array(cm_data)

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={'size': 14},
    ))

    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400,
        yaxis=dict(autorange='reversed'),
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_feature_importance_chart(importance_dict):
    """Create a horizontal bar chart for feature importance."""
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:15]
    features = [f[0] for f in reversed(sorted_features)]
    values = [f[1] for f in reversed(sorted_features)]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation='h',
        marker_color='#4e73df',
        text=[f'{v:.4f}' for v in values],
        textposition='outside',
    ))

    fig.update_layout(
        title='Feature Importance',
        xaxis_title='Importance Score',
        height=450,
        margin=dict(l=180, r=50, t=50, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_metrics_radar_chart(runs, task_type):
    """Create a radar chart comparing model metrics."""
    if task_type == 'classification':
        categories = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        keys = ['accuracy', 'precision', 'recall', 'f1_score']
    else:
        categories = ['R² Score', '1-MAE_norm', '1-RMSE_norm']
        keys = ['r2_score', 'mae', 'rmse']

    colors = ['#4e73df', '#1cc88a', '#e74a3b', '#f6c23e', '#36b9cc']

    fig = go.Figure()
    for i, run in enumerate(runs):
        values = []
        for key in keys:
            val = run.metrics.get(key, 0)
            if task_type == 'regression' and key in ['mae', 'rmse']:
                val = max(0, 1 - val / 10)  # Normalize to 0-1
            values.append(val)
        values.append(values[0])  # Close the polygon

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill='toself',
            name=run.get_model_type_display(),
            line_color=colors[i % len(colors)],
            opacity=0.6,
        ))

    fig.update_layout(
        title='Model Metrics Comparison',
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        height=450,
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_los_distribution_chart(df):
    """Create LOS distribution histogram."""
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=df['length_of_stay'],
        nbinsx=30,
        marker_color='#4e73df',
        name='LOS Distribution',
    ))

    fig.update_layout(
        title='Length of Stay Distribution',
        xaxis_title='Days',
        yaxis_title='Count',
        height=350,
        plot_bgcolor='rgba(0,0,0,0)',
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_prediction_timeline_chart(predictions):
    """Create a timeline of predictions."""
    dates = [p.created_at.strftime('%Y-%m-%d %H:%M') for p in predictions]
    los_values = [p.predicted_los or 0 for p in predictions]
    risk_scores = [p.risk_score for p in predictions]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates, y=los_values,
        mode='lines+markers',
        name='Predicted LOS (days)',
        line=dict(color='#4e73df'),
    ))

    fig.add_trace(go.Scatter(
        x=dates, y=risk_scores,
        mode='lines+markers',
        name='Risk Score',
        line=dict(color='#e74a3b'),
        yaxis='y2',
    ))

    fig.update_layout(
        title='Recent Predictions Timeline',
        xaxis_title='Time',
        yaxis=dict(title='LOS (days)', side='left'),
        yaxis2=dict(title='Risk Score', side='right', overlaying='y'),
        height=350,
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        plot_bgcolor='rgba(0,0,0,0)',
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)
