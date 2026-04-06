"""
Regression Trainers
Linear Regression, Random Forest, XGBoost for LOS days prediction.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from .base_trainer import BaseTrainer


class LinearRegressionTrainer(BaseTrainer):
    def __init__(self):
        super().__init__('linear_regression', 'regression')

    def build_model(self, **kwargs):
        alpha = kwargs.get('alpha', 1.0)
        self.model = Ridge(alpha=alpha)
        self.hyperparameters = {'alpha': alpha}

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._regression_metrics(self.y_test, y_pred)


class RandomForestRegressorTrainer(BaseTrainer):
    def __init__(self):
        super().__init__('random_forest', 'regression')

    def build_model(self, **kwargs):
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 15),
            'min_samples_split': kwargs.get('min_samples_split', 5),
            'min_samples_leaf': kwargs.get('min_samples_leaf', 2),
            'random_state': 42,
        }
        self.model = RandomForestRegressor(**params, n_jobs=-1)
        self.hyperparameters = params

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._regression_metrics(self.y_test, y_pred)


class XGBoostRegressorTrainer(BaseTrainer):
    def __init__(self):
        super().__init__('xgboost', 'regression')

    def build_model(self, **kwargs):
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 8),
            'learning_rate': kwargs.get('learning_rate', 0.1),
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
        }
        self.model = XGBRegressor(**params)
        self.hyperparameters = params

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        return self._regression_metrics(self.y_test, y_pred)
