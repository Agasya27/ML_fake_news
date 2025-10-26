# ---------------------------------------------------------------
# PRACTICAL 6 — Neural Network (Backpropagation with Keras)
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import constants as C
from .utils import ensure_dir


def build_ffnn(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_nn(
    X_train,
    y_train,
    X_val: Optional[object] = None,
    y_val: Optional[object] = None,
    save_path: Path | str = C.SAVED_MODELS_DIR / 'nn_model.keras'
) -> Tuple[keras.Model, keras.callbacks.History]:
    """
    Convert sparse matrices to dense if needed and train feedforward NN with early stopping.
    If X_val/y_val are None, use validation_split=0.2 as a tiny-data fallback.
    """
    ensure_dir(Path(save_path).parent)

    if hasattr(X_train, 'toarray'):
        X_train = X_train.toarray()
    if hasattr(X_val, 'toarray'):
        X_val = X_val.toarray()

    model = build_ffnn(X_train.shape[1])
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    if X_val is None or y_val is None:
        # Tiny-data mode: rely on validation_split
        hist = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=20, batch_size=32, callbacks=[es], verbose=0
        )
    else:
        hist = model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=20, batch_size=64, callbacks=[es], verbose=0
        )
    model.save(save_path)
    return model, hist
