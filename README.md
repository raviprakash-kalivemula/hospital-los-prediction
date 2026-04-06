# Explainable Machine Learning System for Predicting Hospital Length of Stay

A comprehensive Django-based web application that uses multiple ML/DL models to predict hospital Length of Stay (LOS) with full SHAP explainability, role-based access control, and interactive visualizations.

---

## Features

### Core ML Pipeline
- **5 Algorithms**: Logistic/Linear Regression, Random Forest, XGBoost, LSTM (Deep Learning), Stacking Ensemble
- **Dual Task Support**: Classification (Short/Medium/Long/Extended) and Regression (exact days)
- **SHAP Explainability**: Per-patient waterfall & bar charts, global feature importance dashboard
- **5-Fold Cross-Validation**: Robust evaluation with multiple metrics

### Standout Enhancements
1. **Patient Risk Score** — Composite 0-100 score combining LOS severity, ICU status, comorbidities, age, and vital signs
2. **PDF Reports** — Downloadable clinical prediction reports with ReportLab
3. **Model Registry** — Track and promote models to production with one click
4. **Batch Prediction** — Upload CSV to predict for multiple patients at once
5. **Interactive SHAP Dashboard** — Global explainability using Tree/KernelExplainer
6. **REST API** — Token-authenticated endpoints for external system integration
7. **Ensemble Model** — Stacking classifier/regressor combining LR + RF + XGB
8. **Data Quality Dashboard** — Automated quality checks with Plotly visualizations

### Web Application
- Role-based authentication (Admin / Doctor)
- Synthetic data generator (20 diagnoses, realistic correlations)
- Full preprocessing pipeline (missing values, encoding, scaling)
- Interactive Plotly charts (comparison, radar, confusion matrix, timeline)
- Responsive Bootstrap 5 UI with sidebar navigation

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Django 4.2, Python 3.12 |
| ML | scikit-learn, XGBoost, TensorFlow/Keras |
| Explainability | SHAP |
| Visualization | Plotly |
| PDF | ReportLab |
| API | Django REST Framework |
| Frontend | Bootstrap 5, Bootstrap Icons |
| Database | SQLite (default) |

---

## Project Structure

```
HSLENGTH/
├── hospital_los/          # Django project settings & root URLs
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── accounts/              # Custom user model, auth views, role decorators
├── data_manager/          # Dataset upload, synthetic generation, preprocessing, quality
├── ml_engine/             # Training pipeline, prediction, SHAP, risk score
│   └── trainers/          # Base, Classification, Regression, LSTM, Ensemble trainers
├── visualizations/        # Charts, PDF reports, dashboards
├── api/                   # REST API endpoints
├── templates/             # Global templates (base, sidebar, navbar, home)
├── static/                # CSS & JS
├── sample_data/           # Example CSV dataset
├── media/                 # Uploaded datasets (created at runtime)
├── saved_models/          # Saved model files (created at runtime)
├── requirements.txt
├── README.md
└── manage.py
```

---

## Quick Start

### 1. Prerequisites
- Python 3.10+ installed
- pip package manager

### 2. Clone & Install

```bash
cd HSLENGTH
pip install -r requirements.txt
```

### 3. Database Setup

```bash
python manage.py makemigrations accounts data_manager ml_engine
python manage.py migrate
```

### 4. Create Admin User

```bash
python manage.py createsuperuser
```

When prompted, enter username, email, and password.

### 5. Run Server

```bash
python manage.py runserver
```

Visit **http://127.0.0.1:8000** in your browser.

---

## Online Deployment

This project is now set up for Render.

### Recommended Render Setup

1. Create a new **Web Service** from this repository.
2. Add a **PostgreSQL** database in Render or let the blueprint create one.
3. Set `DEBUG=False` and keep `SECRET_KEY` managed by Render.
4. Deploy the app.

### Required Environment Variables

- `SECRET_KEY`
- `DEBUG=False`
- `DATABASE_URL` for PostgreSQL on the host platform

### Optional Admin Bootstrap (No Shell Needed)

On Render free tier, shell access is unavailable. You can auto-create an admin user on deploy by setting:

- `ADMIN_USERNAME`
- `ADMIN_EMAIL`
- `ADMIN_PASSWORD`

The startup command runs `python manage.py bootstrap_admin` and will create or update this account with:

- `role=admin`
- `is_staff=True`
- `is_superuser=True`

### Render Build Settings

- Build command: `pip install -r requirements.txt`
- Pre-deploy command: `python manage.py migrate && python manage.py collectstatic --noinput`
- Start command: `gunicorn hospital_los.wsgi:application`
- Blueprint file: [render.yaml](render.yaml)

### Notes

- SQLite is still the default for local development.
- For production, use PostgreSQL through `DATABASE_URL` so data persists across deploys.
- Uploaded media files are stored on the local filesystem by default; if your host uses ephemeral storage, add persistent storage or external object storage for uploads.

---

## Usage Workflow

### Step 1: Upload or Generate Data
- Navigate to **Data > Upload Dataset** to upload a CSV file, or
- Go to **Data > Generate Synthetic** to create realistic simulated data (5,000+ records)

### Step 2: Preprocess Data
- Click **Preprocess** on any uploaded dataset
- Pipeline handles: duplicate removal, missing values, categorical encoding, feature scaling
- View **Data Quality Dashboard** for comprehensive quality report

### Step 3: Train Models
- Navigate to **ML > Train Model**
- Select dataset, task type (classification/regression), and algorithm
- Training runs automatically with 5-fold cross-validation
- View results in **Model Comparison Dashboard**

### Step 4: Set Production Model
- From comparison dashboard, click ✓ to promote the best model to production

### Step 5: Make Predictions
- **Single Prediction**: Enter patient data manually → get LOS prediction + SHAP explanation + risk score
- **Batch Prediction**: Upload CSV → predict for all patients → download results

### Step 6: Analyze & Report
- **Visualizations Dashboard**: Compare models, view feature importance, confusion matrices
- **SHAP Dashboard**: Global explainability analysis
- **PDF Report**: Download clinical prediction report for any patient

---

## REST API

### Authentication
Obtain a token via Django admin or DRF token endpoint.

### Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| POST | `/api/predict/` | Single patient prediction |
| GET | `/api/models/` | List all training runs |
| GET | `/api/metrics/<id>/` | Get metrics for a training run |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Authorization: Token YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 65, "gender": 1, "admission_type": 0,
    "diagnosis_code": 5, "insurance_type": 1,
    "num_prev_admissions": 3, "icu_admission": 1,
    "diabetes": 1, "heart_disease": 0, "hypertension": 1,
    "copd": 0, "kidney_disease": 0, "obesity": 0,
    "wbc_count": 12.5, "hemoglobin": 11.0, "creatinine": 1.5,
    "blood_glucose": 180, "heart_rate": 95, "systolic_bp": 150,
    "temperature": 99.5, "respiratory_rate": 22
  }'
```

---

## Models & Metrics

### Classification Models
| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| Precision | True positives / (True + False positives) |
| Recall | True positives / (True + False negatives) |
| F1 Score | Harmonic mean of Precision & Recall |
| CV Score | 5-fold cross-validation mean ± std |

### Regression Models
| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error (days) |
| RMSE | Root Mean Squared Error (days) |
| R² | Coefficient of Determination |
| CV Score | 5-fold cross-validation mean ± std |

---

## Risk Score Algorithm

The composite risk score (0-100) is calculated from:
- **LOS Severity** (40%): Based on predicted length of stay
- **ICU Status** (20%): ICU admission significantly increases risk
- **Comorbidities** (20%): Count of chronic conditions
- **Age Factor** (10%): Higher scores for elderly patients
- **Vital Signs** (10%): Abnormal heart rate, BP, temperature, respiratory rate

---

## Key Technologies Explained

### SHAP (SHapley Additive exPlanations)
- **TreeExplainer**: Fast, exact SHAP for Random Forest & XGBoost
- **KernelExplainer**: Model-agnostic SHAP for LSTM & Ensemble
- Per-patient waterfall + bar charts show individual feature contributions
- Global summary shows average feature importance across all predictions

### Stacking Ensemble
The ensemble model uses a **Stacking** architecture:
- **Base learners**: Logistic/Linear Regression + Random Forest + XGBoost
- **Meta-learner**: Logistic/Ridge Regression
- Combines diverse model strengths for improved generalization

---

## Academic Notes

This project demonstrates:
1. **End-to-end ML pipeline**: Data → Preprocessing → Training → Evaluation → Deployment
2. **Explainable AI (XAI)**: SHAP values satisfy healthcare transparency requirements
3. **Model comparison**: Systematic evaluation of 5+ algorithms
4. **Software engineering**: Modular Django architecture, REST API, role-based access
5. **Clinical relevance**: Real-world hospital LOS prediction with actionable risk scores

---

## License

This project is developed for academic/educational purposes as a Final Year Project.
