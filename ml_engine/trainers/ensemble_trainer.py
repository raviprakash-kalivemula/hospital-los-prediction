"""
Ensemble (Stacking) Trainer
Combines multiple models using a meta-learner for superior performance.
"""
import numpy as np
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from .base_trainer import BaseTrainer


class EnsembleClassifierTrainer(BaseTrainer):
    """Stacking ensemble for classification."""

    def __init__(self):
        super().__init__('ensemble', 'classification')

    def build_model(self, **kwargs):
        estimators = [
            ('lr', LogisticRegression(max_iter=1000, random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                   random_state=42, use_label_encoder=False, eval_metric='mlogloss')),
        ]
        self.model = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            cv=5,
            n_jobs=-1
        )
        self.hyperparameters = {
            'base_estimators': ['LogisticRegression', 'RandomForest(100)', 'XGBoost(100)'],
            'meta_learner': 'LogisticRegression',
            'cv_folds': 5,
        }

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._classification_metrics(self.y_test, y_pred, cv_folds=3)


class EnsembleRegressorTrainer(BaseTrainer):
    """Stacking ensemble for regression."""

    def __init__(self):
        super().__init__('ensemble', 'regression')

    def build_model(self, **kwargs):
        estimators = [
            ('ridge', Ridge(alpha=1.0)),
            ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ('xgb', XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)),
        ]
        self.model = StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=1.0),
            cv=5,
            n_jobs=-1
        )
        self.hyperparameters = {
            'base_estimators': ['Ridge', 'RandomForest(100)', 'XGBoost(100)'],
            'meta_learner': 'Ridge(alpha=1.0)',
            'cv_folds': 5,
        }

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._regression_metrics(self.y_test, y_pred, cv_folds=3)
