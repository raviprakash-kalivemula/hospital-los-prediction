"""
Base Trainer Abstract Class
All model trainers inherit from this.
"""
import os
import time
import joblib
import numpy as np
from abc import ABC, abstractmethod
from sklearn.model_selection import train_test_split
from django.conf import settings


class BaseTrainer(ABC):
    """Abstract base class for all ML trainers."""

    def __init__(self, model_type, task_type):
        self.model_type = model_type
        self.task_type = task_type
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = []
        self.metrics = {}
        self.hyperparameters = {}
        self.training_time = 0.0

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train/test."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    @abstractmethod
    def build_model(self, **kwargs):
        """Build and configure the model."""
        pass

    @abstractmethod
    def train(self):
        """Train the model."""
        pass

    @abstractmethod
    def evaluate(self):
        """Evaluate the model and return metrics."""
        pass

    def save_model(self, training_run):
        """Save the trained model to disk."""
        model_dir = settings.MODEL_DIR
        os.makedirs(model_dir, exist_ok=True)
        filename = f"{self.model_type}_{self.task_type}_{training_run.pk}.joblib"
        filepath = os.path.join(model_dir, filename)
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'task_type': self.task_type,
        }, filepath)
        return filepath

    @staticmethod
    def load_model(filepath):
        """Load a model from disk."""
        data = joblib.load(filepath)
        return data

    def run_pipeline(self, X, y, feature_names, **kwargs):
        """Full training pipeline: split → build → train → evaluate → return metrics."""
        self.feature_names = feature_names
        self.split_data(X, y)
        self.build_model(**kwargs)

        start_time = time.time()
        self.train()
        self.training_time = round(time.time() - start_time, 2)

        self.metrics = self.evaluate()
        self.metrics['training_time'] = self.training_time
        return self.metrics

    # ---- Shared metric helpers (D7: eliminates boilerplate in subclasses) ----

    def _classification_metrics(self, y_true, y_pred, cv_folds=5):
        """Compute standard classification metrics + optional CV."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, classification_report
        )
        from sklearn.model_selection import cross_val_score

        metrics = {
            'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
            'precision': round(float(precision_score(y_true, y_pred, average='weighted', zero_division=0)), 4),
            'recall': round(float(recall_score(y_true, y_pred, average='weighted', zero_division=0)), 4),
            'f1_score': round(float(f1_score(y_true, y_pred, average='weighted', zero_division=0)), 4),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(
                y_true, y_pred, output_dict=True,
                target_names=['Short', 'Medium', 'Long', 'Critical'],
                zero_division=0,
            ),
        }
        if cv_folds and self.model is not None:
            cv = cross_val_score(self.model, self.X_train, self.y_train, cv=cv_folds, scoring='accuracy')
            metrics['cv_accuracy_mean'] = round(float(cv.mean()), 4)
            metrics['cv_accuracy_std'] = round(float(cv.std()), 4)
        if hasattr(self.model, 'feature_importances_'):
            metrics['feature_importance'] = dict(zip(
                self.feature_names,
                [round(float(x), 4) for x in self.model.feature_importances_]
            ))
        return metrics

    def _regression_metrics(self, y_true, y_pred, cv_folds=5):
        """Compute standard regression metrics + optional CV."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import cross_val_score

        metrics = {
            'mae': round(float(mean_absolute_error(y_true, y_pred)), 4),
            'rmse': round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            'r2_score': round(float(r2_score(y_true, y_pred)), 4),
        }
        if cv_folds and self.model is not None:
            cv = cross_val_score(self.model, self.X_train, self.y_train, cv=cv_folds, scoring='r2')
            metrics['cv_r2_mean'] = round(float(cv.mean()), 4)
            metrics['cv_r2_std'] = round(float(cv.std()), 4)
        if hasattr(self.model, 'feature_importances_'):
            metrics['feature_importance'] = dict(zip(
                self.feature_names,
                [round(float(x), 4) for x in self.model.feature_importances_]
            ))
        return metrics
