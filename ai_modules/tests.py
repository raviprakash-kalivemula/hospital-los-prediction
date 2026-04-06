"""
Unit tests for AI Modules.
Tests all 5 modules: Bed Allocation, Staff Allocation, Early Warning,
Patient Similarity, and Readmission Risk.
"""
from django.test import TestCase

# Sample patient data used across tests
SAMPLE_PATIENT = {
    'age': 72,
    'gender': 'Male',
    'insurance': 'Medicare',
    'admission_type': 'Emergency',
    'diagnosis': 'Heart Failure',
    'prev_hospitalizations': 3,
    'icu_admission': 1,
    'diabetes': 1,
    'heart_disease': 1,
    'hypertension': 1,
    'copd': 0,
    'kidney_disease': 1,
    'obesity': 0,
    'comorbidity_count': 4,
    'wbc_count': 12.0,
    'hemoglobin': 11.5,
    'creatinine': 2.1,
    'blood_glucose': 180,
    'heart_rate': 110,
    'systolic_bp': 95,
    'temperature': 38.8,
    'respiratory_rate': 24,
}

LOW_RISK_PATIENT = {
    'age': 30,
    'gender': 'Female',
    'prev_hospitalizations': 0,
    'icu_admission': 0,
    'diabetes': 0,
    'heart_disease': 0,
    'hypertension': 0,
    'copd': 0,
    'kidney_disease': 0,
    'obesity': 0,
    'comorbidity_count': 0,
    'heart_rate': 75,
    'systolic_bp': 120,
    'temperature': 36.8,
    'respiratory_rate': 16,
}


class BedAllocationTests(TestCase):
    def test_icu_admission_gets_icu_bed(self):
        from ai_modules.bed_allocation import recommend_bed
        result = recommend_bed(SAMPLE_PATIENT, 'Critical', 'Critical', 85)
        self.assertEqual(result['bed_type'], 'ICU')
        self.assertEqual(result['priority'], 'Critical')

    def test_short_stay_gets_observation(self):
        from ai_modules.bed_allocation import recommend_bed
        result = recommend_bed(LOW_RISK_PATIENT, 'Short', 'Low', 10)
        self.assertEqual(result['bed_type'], 'Observation Bed')
        self.assertEqual(result['priority'], 'Low')

    def test_age_comorbidity_upgrade(self):
        from ai_modules.bed_allocation import recommend_bed
        elderly = {**LOW_RISK_PATIENT, 'age': 85, 'comorbidity_count': 4}
        result = recommend_bed(elderly, 'Short', 'Low', 15)
        # Should upgrade from Observation to General Ward
        self.assertEqual(result['bed_type'], 'General Ward')

    def test_special_requirements(self):
        from ai_modules.bed_allocation import recommend_bed
        result = recommend_bed(SAMPLE_PATIENT, 'Critical', 'Critical', 85)
        # Should have diabetes + kidney disease + fever requirements
        self.assertTrue(len(result['special_requirements']) >= 2)

    def test_return_structure(self):
        from ai_modules.bed_allocation import recommend_bed
        result = recommend_bed(LOW_RISK_PATIENT, 'Short', 'Low', 10)
        self.assertIn('bed_type', result)
        self.assertIn('priority', result)
        self.assertIn('priority_color', result)
        self.assertIn('reasoning', result)
        self.assertIn('estimated_stay', result)
        self.assertIn('special_requirements', result)


class StaffAllocationTests(TestCase):
    def test_icu_nurse_ratio(self):
        from ai_modules.staff_allocation import recommend_staff
        result = recommend_staff(SAMPLE_PATIENT, 'ICU', 'Critical', 85)
        self.assertEqual(result['nurse_ratio'], '1:1')
        self.assertEqual(result['urgency'], 'Immediate')

    def test_general_ward_ratio(self):
        from ai_modules.staff_allocation import recommend_staff
        result = recommend_staff(LOW_RISK_PATIENT, 'General Ward', 'Low', 10)
        self.assertEqual(result['nurse_ratio'], '1:6')
        self.assertEqual(result['urgency'], 'Routine')

    def test_specialists_from_comorbidities(self):
        from ai_modules.staff_allocation import recommend_staff
        result = recommend_staff(SAMPLE_PATIENT, 'ICU', 'Critical', 85)
        # Should include at minimum Intensivist, Endocrinologist, Cardiologist, Nephrologist
        self.assertTrue(len(result['specialists']) >= 3)
        self.assertIn('Intensivist', result['specialists'])

    def test_return_structure(self):
        from ai_modules.staff_allocation import recommend_staff
        result = recommend_staff(LOW_RISK_PATIENT, 'Observation Bed', 'Low', 10)
        self.assertIn('nurse_ratio', result)
        self.assertIn('doctor_frequency', result)
        self.assertIn('specialists', result)
        self.assertIn('support_staff', result)
        self.assertIn('urgency', result)


class EarlyWarningTests(TestCase):
    def test_normal_vitals_low_mews(self):
        from ai_modules.early_warning import calculate_mews
        result = calculate_mews(LOW_RISK_PATIENT)
        self.assertLessEqual(result['total_score'], 2)
        self.assertEqual(result['risk_tier'], 'Low')

    def test_abnormal_vitals_elevated_mews(self):
        from ai_modules.early_warning import calculate_mews
        result = calculate_mews(SAMPLE_PATIENT)
        self.assertGreater(result['total_score'], 2)

    def test_mews_components_count(self):
        from ai_modules.early_warning import calculate_mews
        result = calculate_mews(SAMPLE_PATIENT)
        self.assertEqual(len(result['components']), 5)

    def test_deterioration_probability_range(self):
        from ai_modules.early_warning import calculate_mews
        result = calculate_mews(SAMPLE_PATIENT)
        self.assertGreaterEqual(result['deterioration_probability'], 0)
        self.assertLessEqual(result['deterioration_probability'], 100)

    def test_return_structure(self):
        from ai_modules.early_warning import calculate_mews
        result = calculate_mews(LOW_RISK_PATIENT)
        for key in ['total_score', 'max_score', 'risk_tier', 'tier_color',
                     'components', 'recommended_actions', 'deterioration_probability',
                     'monitoring_interval']:
            self.assertIn(key, result)


class PatientSimilarityTests(TestCase):
    def test_no_records_returns_empty(self):
        from ai_modules.patient_similarity import find_similar_patients
        result = find_similar_patients(SAMPLE_PATIENT)
        self.assertEqual(result['similar_patients'], [])
        self.assertEqual(result['total_records'], 0)

    def test_return_structure(self):
        from ai_modules.patient_similarity import find_similar_patients
        result = find_similar_patients(LOW_RISK_PATIENT)
        self.assertIn('similar_patients', result)
        self.assertIn('total_records', result)
        self.assertIn('average_los', result)
        self.assertIn('common_category', result)


class ReadmissionRiskTests(TestCase):
    def test_high_risk_patient(self):
        from ai_modules.readmission import predict_readmission
        result = predict_readmission(SAMPLE_PATIENT, 'Critical', 85)
        self.assertGreater(result['probability'], 40)

    def test_low_risk_patient(self):
        from ai_modules.readmission import predict_readmission
        result = predict_readmission(LOW_RISK_PATIENT, 'Short', 10)
        self.assertLess(result['probability'], 40)

    def test_probability_range(self):
        from ai_modules.readmission import predict_readmission
        result = predict_readmission(SAMPLE_PATIENT, 'Critical', 100)
        self.assertGreaterEqual(result['probability'], 0)
        self.assertLessEqual(result['probability'], 100)

    def test_contributing_factors(self):
        from ai_modules.readmission import predict_readmission
        result = predict_readmission(SAMPLE_PATIENT, 'Critical', 85)
        self.assertEqual(len(result['contributing_factors']), 6)

    def test_recommendations_provided(self):
        from ai_modules.readmission import predict_readmission
        result = predict_readmission(SAMPLE_PATIENT, 'Critical', 85)
        self.assertTrue(len(result['recommendations']) >= 2)

    def test_return_structure(self):
        from ai_modules.readmission import predict_readmission
        result = predict_readmission(LOW_RISK_PATIENT, 'Short', 10)
        for key in ['probability', 'risk_level', 'risk_color',
                     'contributing_factors', 'recommendations']:
            self.assertIn(key, result)
