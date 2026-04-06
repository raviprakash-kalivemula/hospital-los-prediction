"""
Synthetic Hospital Data Generator
Generates realistic patient records for hospital length of stay prediction.
"""
import numpy as np
import pandas as pd
import os
from django.conf import settings
from django.core.files.base import ContentFile


DIAGNOSES = [
    'Pneumonia', 'Heart Failure', 'COPD', 'Sepsis', 'Stroke',
    'Acute MI', 'Hip Fracture', 'Appendicitis', 'UTI', 'Cellulitis',
    'Diabetes Complications', 'GI Bleeding', 'Kidney Failure',
    'Asthma Exacerbation', 'DVT/PE', 'Pancreatitis', 'Liver Disease',
    'Cancer Treatment', 'Surgical Recovery', 'Trauma'
]

ADMISSION_TYPES = ['Emergency', 'Elective', 'Urgent']
GENDERS = ['Male', 'Female']
INSURANCE_TYPES = ['Medicare', 'Medicaid', 'Private', 'Self-Pay']


def generate_synthetic_data(n_samples=5000, user=None):
    """Generate synthetic hospital data and save as dataset."""
    np.random.seed(42)

    # --- Demographics ---
    age = np.random.normal(60, 18, n_samples).clip(18, 95).astype(int)
    gender = np.random.choice(GENDERS, n_samples, p=[0.48, 0.52])
    insurance = np.random.choice(INSURANCE_TYPES, n_samples, p=[0.35, 0.20, 0.35, 0.10])

    # --- Admission Info ---
    admission_type = np.random.choice(ADMISSION_TYPES, n_samples, p=[0.50, 0.30, 0.20])
    diagnosis = np.random.choice(DIAGNOSES, n_samples)

    # --- Medical History ---
    prev_hospitalizations = np.random.poisson(1.5, n_samples).clip(0, 15)
    icu_admission = np.random.binomial(1, 0.25, n_samples)

    # --- Comorbidities ---
    # Higher probability for older patients
    age_factor = (age - 18) / (95 - 18)
    diabetes = np.random.binomial(1, 0.15 + 0.20 * age_factor)
    heart_disease = np.random.binomial(1, 0.10 + 0.25 * age_factor)
    hypertension = np.random.binomial(1, 0.20 + 0.30 * age_factor)
    copd = np.random.binomial(1, 0.08 + 0.15 * age_factor)
    kidney_disease = np.random.binomial(1, 0.05 + 0.12 * age_factor)
    obesity = np.random.binomial(1, 0.25, n_samples)
    comorbidity_count = diabetes + heart_disease + hypertension + copd + kidney_disease + obesity

    # --- Lab Results ---
    wbc_count = np.random.normal(9.0, 4.0, n_samples).clip(2.0, 30.0).round(1)
    hemoglobin = np.random.normal(13.0, 2.5, n_samples).clip(5.0, 20.0).round(1)
    creatinine = np.random.lognormal(0.0, 0.5, n_samples).clip(0.3, 15.0).round(2)
    blood_glucose = np.random.normal(120, 45, n_samples).clip(50, 500).round(0)

    # --- Vital Signs ---
    heart_rate = np.random.normal(80, 15, n_samples).clip(40, 160).astype(int)
    systolic_bp = np.random.normal(130, 22, n_samples).clip(70, 220).astype(int)
    temperature = np.random.normal(37.0, 0.6, n_samples).clip(35.0, 41.0).round(1)
    respiratory_rate = np.random.normal(18, 4, n_samples).clip(10, 40).astype(int)

    # --- Generate Length of Stay (target) ---
    # Base LOS depends on diagnosis severity
    diagnosis_severity = {
        'Pneumonia': 5, 'Heart Failure': 6, 'COPD': 4, 'Sepsis': 9,
        'Stroke': 8, 'Acute MI': 7, 'Hip Fracture': 7, 'Appendicitis': 3,
        'UTI': 3, 'Cellulitis': 4, 'Diabetes Complications': 5,
        'GI Bleeding': 5, 'Kidney Failure': 7, 'Asthma Exacerbation': 3,
        'DVT/PE': 5, 'Pancreatitis': 6, 'Liver Disease': 7,
        'Cancer Treatment': 8, 'Surgical Recovery': 5, 'Trauma': 6
    }

    base_los = np.array([diagnosis_severity[d] for d in diagnosis], dtype=float)
    los = (
        base_los
        + 0.05 * (age - 40)                      # Age effect
        + 2.5 * icu_admission                     # ICU adds days
        + 0.4 * comorbidity_count                 # Each comorbidity adds
        + 0.3 * prev_hospitalizations             # History effect
        + 0.5 * (admission_type == 'Emergency')   # Emergency adds
        + 0.02 * (wbc_count - 9)                  # Abnormal labs
        + 0.3 * (creatinine - 1.0)                # Kidney function
        + np.random.normal(0, 1.5, n_samples)     # Random noise
    )
    los = np.clip(los, 1, 45).astype(int)

    # --- LOS Category ---
    def categorize_los(days):
        if days <= 3:
            return 'Short'
        elif days <= 7:
            return 'Medium'
        elif days <= 14:
            return 'Long'
        else:
            return 'Critical'

    los_category = [categorize_los(d) for d in los]

    # Build DataFrame
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'insurance': insurance,
        'admission_type': admission_type,
        'diagnosis': diagnosis,
        'prev_hospitalizations': prev_hospitalizations,
        'icu_admission': icu_admission,
        'diabetes': diabetes,
        'heart_disease': heart_disease,
        'hypertension': hypertension,
        'copd': copd,
        'kidney_disease': kidney_disease,
        'obesity': obesity,
        'comorbidity_count': comorbidity_count,
        'wbc_count': wbc_count,
        'hemoglobin': hemoglobin,
        'creatinine': creatinine,
        'blood_glucose': blood_glucose,
        'heart_rate': heart_rate,
        'systolic_bp': systolic_bp,
        'temperature': temperature,
        'respiratory_rate': respiratory_rate,
        'length_of_stay': los,
        'los_category': los_category,
    })

    # Save to file
    csv_content = df.to_csv(index=False)
    filename = f'synthetic_hospital_data_{n_samples}.csv'

    from .models import Dataset
    dataset = Dataset(
        name=f'Synthetic Hospital Data ({n_samples} patients)',
        description=f'Auto-generated synthetic dataset with {n_samples} patient records. '
                    f'Includes demographics, admission info, comorbidities, lab results, '
                    f'vital signs, and length of stay.',
        uploaded_by=user,
        rows=n_samples,
        columns=len(df.columns),
        status='uploaded',
        is_preprocessed=False,
        column_info={
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'sample': df.head(5).to_dict('records'),
        },
    )
    dataset.file.save(filename, ContentFile(csv_content.encode()), save=True)

    return dataset
