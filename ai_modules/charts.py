"""
AI Modules Chart Helpers
Plotly chart generators for the 5 AI modules.
"""
import json
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder


def create_mews_gauge(mews_data):
    """Create a MEWS score gauge chart."""
    score = mews_data['total_score']
    max_score = mews_data['max_score']

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={'text': 'MEWS Score', 'font': {'size': 16}},
        gauge={
            'axis': {'range': [0, max_score], 'tickwidth': 1},
            'bar': {'color': mews_data['tier_color']},
            'steps': [
                {'range': [0, 2], 'color': '#d4edda'},
                {'range': [2, 4], 'color': '#fff3cd'},
                {'range': [4, 7], 'color': '#ffe0b2'},
                {'range': [7, max_score], 'color': '#f8d7da'},
            ],
            'threshold': {
                'line': {'color': 'red', 'width': 3},
                'thickness': 0.8,
                'value': score,
            }
        }
    ))
    fig.update_layout(
        height=250, margin=dict(l=30, r=30, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)', font={'color': '#333'}
    )
    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_readmission_gauge(readmission_data):
    """Create a readmission risk percentage gauge chart."""
    prob = readmission_data['probability']

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob,
        number={'suffix': '%'},
        title={'text': '30-Day Readmission Risk', 'font': {'size': 16}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': readmission_data['risk_color']},
            'steps': [
                {'range': [0, 25], 'color': '#d4edda'},
                {'range': [25, 40], 'color': '#fff3cd'},
                {'range': [40, 60], 'color': '#ffe0b2'},
                {'range': [60, 100], 'color': '#f8d7da'},
            ],
        }
    ))
    fig.update_layout(
        height=250, margin=dict(l=30, r=30, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)', font={'color': '#333'}
    )
    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_readmission_factors_chart(factors):
    """Horizontal bar chart of readmission contributing factors."""
    names = [f['factor'] for f in factors]
    values = [f['contribution'] for f in factors]
    colors = ['#dc3545' if v > 3 else '#ffc107' if v > 1.5 else '#28a745' for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=names, orientation='h',
        marker_color=colors,
        text=[f'{v:.1f}%' for v in values],
        textposition='auto',
    ))
    fig.update_layout(
        title={'text': 'Contributing Factors', 'font': {'size': 14}},
        xaxis_title='Contribution (%)',
        height=250, margin=dict(l=140, r=20, t=40, b=30),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#333', 'size': 11},
    )
    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_mews_components_chart(components):
    """Bar chart showing individual MEWS component scores."""
    names = [c['name'] for c in components]
    scores = [c['score'] for c in components]
    colors = ['#dc3545' if s >= 3 else '#ffc107' if s >= 2 else '#28a745' for s in scores]

    fig = go.Figure(go.Bar(
        x=names, y=scores,
        marker_color=colors,
        text=scores, textposition='auto',
    ))
    fig.update_layout(
        title={'text': 'MEWS Component Scores', 'font': {'size': 14}},
        yaxis_title='Score', yaxis={'range': [0, 4]},
        height=250, margin=dict(l=40, r=20, t=40, b=30),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#333', 'size': 11},
    )
    return json.dumps(fig, cls=PlotlyJSONEncoder)


def create_similarity_radar(current_patient, similar_patients):
    """Radar chart comparing current patient to top similar patient."""
    if not similar_patients:
        return None

    categories = ['Age', 'Heart Rate', 'Resp. Rate', 'Temperature', 'Systolic BP', 'Comorbidities']
    keys = ['age', 'heart_rate', 'respiratory_rate', 'temperature', 'systolic_bp', 'comorbidity_count']

    # Normalise to 0-1 for radar
    max_vals = [120, 200, 60, 43, 300, 10]
    current_vals = [float(current_patient.get(k, 0)) / m for k, m in zip(keys, max_vals)]
    current_vals.append(current_vals[0])  # close the polygon
    cat_closed = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=current_vals, theta=cat_closed, fill='toself',
        name='Current Patient', line_color='#4e73df',
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True, height=300,
        margin=dict(l=40, r=40, t=30, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': '#333', 'size': 11},
    )
    return json.dumps(fig, cls=PlotlyJSONEncoder)
