"""
Classification Trainers
Logistic Regression, Random Forest, XGBoost for LOS category prediction.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from .base_trainer import BaseTrainer


class LogisticRegressionTrainer(BaseTrainer):
    def __init__(self):
        super().__init__('logistic_regression', 'classification')

    def build_model(self, **kwargs):
        C = kwargs.get('C', 1.0)
        self.model = LogisticRegression(
            max_iter=1000,
            solver='lbfgs',
            C=C,
            random_state=42
        )
        self.hyperparameters = {
            'max_iter': 1000,
            'solver': 'lbfgs', 'C': C, 'random_state': 42,
        }

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._classification_metrics(self.y_test, y_pred)


class RandomForestClassifierTrainer(BaseTrainer):
    def __init__(self):
        super().__init__('random_forest', 'classification')

    def build_model(self, **kwargs):
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 15),
            'min_samples_split': kwargs.get('min_samples_split', 5),
            'min_samples_leaf': kwargs.get('min_samples_leaf', 2),
            'random_state': 42,
        }
        self.model = RandomForestClassifier(**params, n_jobs=-1)
        self.hyperparameters = params

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._classification_metrics(self.y_test, y_pred)


class XGBoostClassifierTrainer(BaseTrainer):
    def __init__(self):
        super().__init__('xgboost', 'classification')

    def build_model(self, **kwargs):
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 8),
            'learning_rate': kwargs.get('learning_rate', 0.1),
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
        }
        self.model = XGBClassifier(
            **params,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        self.hyperparameters = params

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._classification_metrics(self.y_test, y_pred)
