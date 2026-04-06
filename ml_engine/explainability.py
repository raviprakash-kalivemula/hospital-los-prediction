"""
Explainability Module (SHAP)
Generate SHAP explanations for model predictions.
"""
import numpy as np
import json
import shap
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder


def get_shap_explanation(model_data, X_input, feature_names, task_type='classification'):
    """
    Compute SHAP values for a single prediction.
    Returns a dict with SHAP values and Plotly chart JSON.
    """
    model = model_data['model']
    model_type = model_data.get('model_type', '')

    try:
        if model_type == 'lstm':
            # Use KernelExplainer for LSTM (model-agnostic)
            # Create a small background dataset
            background = np.zeros((1, X_input.shape[1]))
            if task_type == 'classification':
                def predict_fn(x):
                    x_reshaped = x.reshape((x.shape[0], 1, x.shape[1]))
                    return model.predict(x_reshaped, verbose=0)
            else:
                def predict_fn(x):
                    x_reshaped = x.reshape((x.shape[0], 1, x.shape[1]))
                    return model.predict(x_reshaped, verbose=0).flatten()
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X_input, nsamples=100)
        else:
            # Use TreeExplainer for tree-based models, otherwise KernelExplainer
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_input)
            except Exception:
                background = np.zeros((1, X_input.shape[1]))
                if task_type == 'classification' and hasattr(model, 'predict_proba'):
                    explainer = shap.KernelExplainer(model.predict_proba, background)
                else:
                    explainer = shap.KernelExplainer(model.predict, background)
                shap_values = explainer.shap_values(X_input, nsamples=100)

        # Process SHAP values
        if isinstance(shap_values, list):
            # Multi-class: take the class with highest prediction
            if task_type == 'classification':
                predicted_class = int(np.argmax(model.predict_proba(X_input), axis=1)[0]) if hasattr(model, 'predict_proba') else 0
                sv = shap_values[predicted_class][0] if predicted_class < len(shap_values) else shap_values[0][0]
            else:
                sv = shap_values[0][0] if len(shap_values[0].shape) > 1 else shap_values[0]
        elif len(shap_values.shape) == 3:
            # Shape: (n_samples, n_features, n_classes)
            if task_type == 'classification':
                predicted_class = int(model.predict(X_input)[0]) if hasattr(model, 'predict') else 0
                sv = shap_values[0, :, predicted_class]
            else:
                sv = shap_values[0, :, 0]
        elif len(shap_values.shape) == 2:
            sv = shap_values[0]
        else:
            sv = shap_values

        # Build feature contribution dict
        feature_contributions = {}
        for i, fname in enumerate(feature_names):
            if i < len(sv):
                feature_contributions[fname] = round(float(sv[i]), 4)

        # Sort by absolute impact
        sorted_features = sorted(feature_contributions.items(), key=lambda x: abs(x[1]), reverse=True)
        top_features = sorted_features[:10]

        # Generate waterfall chart (Plotly)
        waterfall_chart = _create_waterfall_chart(top_features)

        # Generate horizontal bar chart
        bar_chart = _create_bar_chart(top_features)

        return {
            'shap_values': feature_contributions,
            'top_features': [{'feature': f, 'impact': v} for f, v in top_features],
            'waterfall_chart': waterfall_chart,
            'bar_chart': bar_chart,
        }

    except Exception as e:
        return {
            'error': str(e),
            'shap_values': {},
            'top_features': [],
        }


def _create_waterfall_chart(top_features):
    """Create a SHAP waterfall chart using Plotly."""
    features = [f[0] for f in reversed(top_features)]
    values = [f[1] for f in reversed(top_features)]
    colors = ['#ff6b6b' if v > 0 else '#4ecdc4' for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation='h',
        marker_color=colors,
        text=[f'{v:+.3f}' for v in values],
        textposition='outside',
    ))

    fig.update_layout(
        title='Feature Impact on Prediction (SHAP Values)',
        xaxis_title='SHAP Value (Impact on Prediction)',
        yaxis_title='Feature',
        height=400,
        margin=dict(l=150, r=50, t=50, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def _create_bar_chart(top_features):
    """Create a feature importance bar chart."""
    features = [f[0] for f in top_features]
    abs_values = [abs(f[1]) for f in top_features]
    colors = ['#ff6b6b' if f[1] > 0 else '#4ecdc4' for f in top_features]

    fig = go.Figure(go.Bar(
        x=abs_values,
        y=features,
        orientation='h',
        marker_color=colors,
        text=[f'{v:.3f}' for v in abs_values],
        textposition='outside',
    ))

    fig.update_layout(
        title='Top Features by Absolute SHAP Impact',
        xaxis_title='|SHAP Value|',
        yaxis_title='Feature',
        height=400,
        margin=dict(l=150, r=50, t=50, b=50),
        yaxis=dict(autorange='reversed'),
        plot_bgcolor='rgba(0,0,0,0)',
    )

    return json.dumps(fig, cls=PlotlyJSONEncoder)


def get_global_shap(model_data, X_data, feature_names, n_samples=200):
    """
    Compute global SHAP values from a sample of training data.
    Returns beeswarm-style data for interactive visualization.
    """
    model = model_data['model']
    model_type = model_data.get('model_type', '')

    try:
        if n_samples < len(X_data):
            indices = np.random.choice(len(X_data), n_samples, replace=False)
            X_sample = X_data[indices]
        else:
            X_sample = X_data

        if model_type == 'lstm':
            background = X_sample[:min(50, len(X_sample))]
            def predict_fn(x):
                x_reshaped = x.reshape((x.shape[0], 1, x.shape[1]))
                return model.predict(x_reshaped, verbose=0).flatten()
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X_sample, nsamples=50)
        else:
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
            except Exception:
                background = X_sample[:min(50, len(X_sample))]
                explainer = shap.KernelExplainer(model.predict, background)
                shap_values = explainer.shap_values(X_sample, nsamples=50)

        # Handle multi-class SHAP values
        if isinstance(shap_values, list):
            mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        elif len(shap_values.shape) == 3:
            mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2))
        else:
            mean_abs_shap = np.abs(shap_values).mean(axis=0)

        # Feature importance ranking
        importance = dict(zip(feature_names, [round(float(v), 4) for v in mean_abs_shap]))
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)

        # Create beeswarm-ish summary bar chart
        top_n = min(15, len(sorted_importance))
        top = sorted_importance[:top_n]

        fig = go.Figure(go.Bar(
            x=[t[1] for t in reversed(top)],
            y=[t[0] for t in reversed(top)],
            orientation='h',
            marker_color='#4e73df',
        ))
        fig.update_layout(
            title='Global Feature Importance (Mean |SHAP|)',
            xaxis_title='Mean |SHAP Value|',
            yaxis_title='Feature',
            height=500,
            margin=dict(l=150, r=50, t=50, b=50),
            plot_bgcolor='rgba(0,0,0,0)',
        )

        return {
            'feature_importance': dict(sorted_importance),
            'summary_chart': json.dumps(fig, cls=PlotlyJSONEncoder),
        }

    except Exception as e:
        return {'error': str(e)}
