"""
PDF Report Generator
Generates professional PDF reports for patient predictions using ReportLab.
"""
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.units import inch


def generate_prediction_report(prediction):
    """
    Generate a PDF report for a prediction.
    Returns a BytesIO buffer containing the PDF.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    elements = []

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Title'],
        fontSize=20, spaceAfter=6, textColor=colors.HexColor('#2c3e50')
    )
    subtitle_style = ParagraphStyle(
        'CustomSubtitle', parent=styles['Heading2'],
        fontSize=14, spaceAfter=8, textColor=colors.HexColor('#4e73df')
    )
    normal_style = ParagraphStyle(
        'CustomNormal', parent=styles['Normal'],
        fontSize=10, spaceAfter=4
    )

    # === HEADER ===
    elements.append(Paragraph("Hospital Length of Stay Prediction Report", title_style))
    elements.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
        normal_style
    ))
    elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#4e73df')))
    elements.append(Spacer(1, 12))

    # === PREDICTION SUMMARY ===
    elements.append(Paragraph("Prediction Summary", subtitle_style))

    summary_data = [
        ['Metric', 'Value'],
        ['Predicted Length of Stay', f"{prediction.predicted_los or 'N/A'} days"],
        ['Predicted Category', prediction.predicted_category or 'N/A'],
        ['Risk Score', f"{prediction.risk_score}/100"],
        ['Prediction Date', prediction.created_at.strftime('%Y-%m-%d %H:%M')],
    ]

    if prediction.training_run:
        summary_data.append(['Model Used', prediction.training_run.get_model_type_display()])

    summary_table = Table(summary_data, colWidths=[2.5 * inch, 4 * inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4e73df')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fc')]),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 16))

    # === PATIENT INFORMATION ===
    elements.append(Paragraph("Patient Information", subtitle_style))

    patient_data = prediction.input_data or {}
    patient_info = [
        ['Parameter', 'Value'],
        ['Age', str(patient_data.get('age', 'N/A'))],
        ['Gender', str(patient_data.get('gender', 'N/A'))],
        ['Admission Type', str(patient_data.get('admission_type', 'N/A'))],
        ['Diagnosis', str(patient_data.get('diagnosis', 'N/A'))],
        ['Insurance', str(patient_data.get('insurance', 'N/A'))],
        ['ICU Admission', 'Yes' if int(patient_data.get('icu_admission', 0)) else 'No'],
        ['Previous Hospitalizations', str(patient_data.get('prev_hospitalizations', 0))],
    ]

    # Comorbidities
    comorbidities = []
    for c in ['diabetes', 'heart_disease', 'hypertension', 'copd', 'kidney_disease', 'obesity']:
        if int(patient_data.get(c, 0)):
            comorbidities.append(c.replace('_', ' ').title())
    patient_info.append(['Comorbidities', ', '.join(comorbidities) if comorbidities else 'None'])

    patient_table = Table(patient_info, colWidths=[2.5 * inch, 4 * inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1cc88a')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fc')]),
    ]))
    elements.append(patient_table)
    elements.append(Spacer(1, 16))

    # === VITAL SIGNS & LAB RESULTS ===
    elements.append(Paragraph("Vital Signs & Lab Results", subtitle_style))

    vitals_data = [
        ['Parameter', 'Value', 'Normal Range'],
        ['Heart Rate', f"{patient_data.get('heart_rate', 'N/A')} bpm", '60-100 bpm'],
        ['Systolic BP', f"{patient_data.get('systolic_bp', 'N/A')} mmHg", '90-140 mmHg'],
        ['Temperature', f"{patient_data.get('temperature', 'N/A')} °C", '36.1-37.2 °C'],
        ['Respiratory Rate', f"{patient_data.get('respiratory_rate', 'N/A')} /min", '12-20 /min'],
        ['WBC Count', f"{patient_data.get('wbc_count', 'N/A')} K/µL", '4.5-11.0 K/µL'],
        ['Hemoglobin', f"{patient_data.get('hemoglobin', 'N/A')} g/dL", '12.0-17.5 g/dL'],
        ['Creatinine', f"{patient_data.get('creatinine', 'N/A')} mg/dL", '0.7-1.3 mg/dL'],
        ['Blood Glucose', f"{patient_data.get('blood_glucose', 'N/A')} mg/dL", '70-140 mg/dL'],
    ]

    vitals_table = Table(vitals_data, colWidths=[2 * inch, 2.2 * inch, 2.3 * inch])
    vitals_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#36b9cc')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fc')]),
    ]))
    elements.append(vitals_table)
    elements.append(Spacer(1, 16))

    # === FEATURE CONTRIBUTIONS (SHAP) ===
    shap_values = prediction.shap_values or {}
    if shap_values:
        elements.append(Paragraph("Feature Contributions (SHAP Analysis)", subtitle_style))
        elements.append(Paragraph(
            "The following features had the most influence on this prediction. "
            "Positive values increase the predicted length of stay, negative values decrease it.",
            normal_style
        ))
        elements.append(Spacer(1, 6))

        sorted_shap = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
        shap_data = [['Feature', 'SHAP Value', 'Direction']]
        for feature, value in sorted_shap:
            direction = '↑ Increases LOS' if value > 0 else '↓ Decreases LOS'
            shap_data.append([
                feature.replace('_', ' ').title(),
                f"{value:+.4f}",
                direction,
            ])

        shap_table = Table(shap_data, colWidths=[2.5 * inch, 1.5 * inch, 2.5 * inch])
        shap_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f6c23e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fc')]),
        ]))
        elements.append(shap_table)
        elements.append(Spacer(1, 16))

    # === RISK ASSESSMENT ===
    elements.append(Paragraph("Risk Assessment", subtitle_style))
    risk_score = prediction.risk_score

    # Reuse canonical risk-level logic from risk_score module
    from ml_engine.risk_score import _risk_level as _rl, RISK_DESCRIPTIONS
    risk_level, _ = _rl(risk_score)
    risk_desc = RISK_DESCRIPTIONS.get(risk_level, '')

    elements.append(Paragraph(f"<b>Risk Level:</b> {risk_level} (Score: {risk_score}/100)", normal_style))
    elements.append(Paragraph(f"<b>Assessment:</b> {risk_desc}", normal_style))
    elements.append(Spacer(1, 16))

    # === AI CLINICAL RECOMMENDATIONS ===
    try:
        from ai_modules.bed_allocation import recommend_bed
        from ai_modules.staff_allocation import recommend_staff
        from ai_modules.early_warning import calculate_mews
        from ai_modules.readmission import predict_readmission

        predicted_category = (prediction.predicted_category or '').split('(')[0].strip()

        elements.append(Paragraph("AI Clinical Recommendations", subtitle_style))

        # Bed Allocation
        bed = recommend_bed(patient_data, predicted_category, risk_level, risk_score)
        elements.append(Paragraph(f"<b>Bed Allocation:</b> {bed['bed_type']} (Priority: {bed['priority']})", normal_style))
        for r in bed['reasoning']:
            elements.append(Paragraph(f"  &bull; {r}", normal_style))
        if bed['special_requirements']:
            elements.append(Paragraph(f"<b>Special Requirements:</b> {', '.join(bed['special_requirements'])}", normal_style))
        elements.append(Spacer(1, 6))

        # Staff Allocation
        staff = recommend_staff(patient_data, bed['bed_type'], risk_level, risk_score)
        staff_info = [
            ['Parameter', 'Recommendation'],
            ['Nurse Ratio', staff['nurse_ratio']],
            ['Doctor Rounds', staff['doctor_frequency']],
            ['Urgency', staff['urgency']],
            ['Specialists', ', '.join(staff['specialists']) if staff['specialists'] else 'None required'],
        ]
        staff_table = Table(staff_info, colWidths=[2.5 * inch, 4 * inch])
        staff_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1cc88a')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fc')]),
        ]))
        elements.append(staff_table)
        elements.append(Spacer(1, 8))

        # MEWS
        mews = calculate_mews(patient_data)
        elements.append(Paragraph(
            f"<b>Early Warning (MEWS):</b> Score {mews['total_score']}/{mews['max_score']} "
            f"- {mews['risk_tier']} Risk | Monitoring: {mews['monitoring_interval']}",
            normal_style
        ))
        elements.append(Spacer(1, 4))

        # Readmission
        readmission = predict_readmission(patient_data, predicted_category, risk_score)
        elements.append(Paragraph(
            f"<b>30-Day Readmission Risk:</b> {readmission['probability']}% "
            f"({readmission['risk_level']})",
            normal_style
        ))
        for rec in readmission['recommendations'][:3]:
            elements.append(Paragraph(f"  &bull; {rec}", normal_style))
        elements.append(Spacer(1, 16))

    except Exception:
        pass  # Skip AI section if modules unavailable

    # === DISCLAIMER ===
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 8))
    disclaimer_style = ParagraphStyle(
        'Disclaimer', parent=styles['Normal'],
        fontSize=8, textColor=colors.grey, spaceAfter=4
    )
    elements.append(Paragraph(
        "<b>Disclaimer:</b> This report is generated by an AI-powered prediction system "
        "and is intended for informational purposes only. Clinical decisions should always "
        "be made by qualified healthcare professionals. This prediction does not replace "
        "professional medical judgment.",
        disclaimer_style
    ))
    elements.append(Paragraph(
        f"Report ID: PRED-{prediction.pk:06d} | "
        f"System: Explainable ML Hospital LOS Predictor",
        disclaimer_style
    ))

    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer
