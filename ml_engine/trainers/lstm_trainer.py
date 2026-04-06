"""
LSTM Trainer
Deep learning model for sequential healthcare data.
Uses TensorFlow/Keras for both classification and regression.
"""
import os
import numpy as np
from .base_trainer import BaseTrainer

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Check TensorFlow availability (lazy – only raise from __init__)
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class LSTMTrainer(BaseTrainer):
    """LSTM trainer for both classification and regression tasks."""

    def __init__(self, task_type='classification'):
        if not TF_AVAILABLE:
            raise ImportError(
                "TensorFlow is required for LSTM training. "
                "Install it with: pip install tensorflow"
            )
        super().__init__('lstm', task_type)
        self.history = None

    def build_model(self, **kwargs):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam

        n_features = self.X_train.shape[1]
        # Reshape for LSTM: (samples, timesteps=1, features)
        self.X_train_reshaped = self.X_train.reshape((self.X_train.shape[0], 1, n_features))
        self.X_test_reshaped = self.X_test.reshape((self.X_test.shape[0], 1, n_features))

        model = Sequential([
            LSTM(128, input_shape=(1, n_features), return_sequences=True),
            Dropout(0.3),
            BatchNormalization(),
            LSTM(64, return_sequences=False),
            Dropout(0.3),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dropout(0.2),
        ])

        if self.task_type == 'classification':
            n_classes = len(np.unique(self.y_train))
            model.add(Dense(n_classes, activation='softmax'))
            model.compile(
                optimizer=Adam(learning_rate=kwargs.get('learning_rate', 0.001)),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            model.add(Dense(1, activation='linear'))
            model.compile(
                optimizer=Adam(learning_rate=kwargs.get('learning_rate', 0.001)),
                loss='mse',
                metrics=['mae']
            )

        self.model = model
        self.hyperparameters = {
            'lstm_units': [128, 64],
            'dense_units': 32,
            'dropout': [0.3, 0.3, 0.2],
            'learning_rate': kwargs.get('learning_rate', 0.001),
            'epochs': 100,
            'batch_size': 32,
            'optimizer': 'Adam',
        }

    def train(self):
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
        ]

        self.history = self.model.fit(
            self.X_train_reshaped, self.y_train,
            validation_split=0.2,
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )

    def evaluate(self):
        """Evaluate LSTM – reuses BaseTrainer metric helpers (no CV for DL)."""
        dl_extra = {
            'epochs_trained': len(self.history.history['loss']),
            'final_loss': round(float(self.history.history['loss'][-1]), 4),
        }
        if self.task_type == 'classification':
            y_pred_proba = self.model.predict(self.X_test_reshaped, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            metrics = self._classification_metrics(self.y_test, y_pred, cv_folds=0)
        else:
            y_pred = self.model.predict(self.X_test_reshaped, verbose=0).flatten()
            metrics = self._regression_metrics(self.y_test, y_pred, cv_folds=0)
        metrics.update(dl_extra)
        return metrics

    def save_model(self, training_run):
        """Save Keras model as .h5 file."""
        from django.conf import settings
        model_dir = settings.MODEL_DIR
        os.makedirs(model_dir, exist_ok=True)
        filename = f"lstm_{self.task_type}_{training_run.pk}.h5"
        filepath = os.path.join(model_dir, filename)
        self.model.save(filepath)

        # Also save metadata via joblib
        import joblib
        meta_path = os.path.join(model_dir, f"lstm_{self.task_type}_{training_run.pk}_meta.joblib")
        joblib.dump({
            'feature_names': self.feature_names,
            'model_type': 'lstm',
            'task_type': self.task_type,
            'keras_model_path': filepath,
        }, meta_path)

        return filepath

    @staticmethod
    def load_model(filepath):
        """Load a Keras LSTM model from disk."""
        import tensorflow as tf
        import joblib
        model = tf.keras.models.load_model(filepath)
        meta_path = filepath.replace('.h5', '_meta.joblib')
        meta = joblib.load(meta_path) if os.path.exists(meta_path) else {}
        return {
            'model': model,
            'feature_names': meta.get('feature_names', []),
            'model_type': 'lstm',
            'task_type': meta.get('task_type', ''),
        }
