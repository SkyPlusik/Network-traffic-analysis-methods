"""Утилиты для сохранения/загрузки параметров модели.

Формат файла: numpy .npz с ключами:
- coef: коэффициенты (1D или 2D)
- intercept: смещение (float)
- scaler_mean: mean (или None)
- scaler_scale: scale (или None)
"""
from typing import Optional, Tuple
import numpy as np

def save_weights(path: str, coef: np.ndarray, intercept: float,
                 scaler_mean: Optional[np.ndarray] = None,
                 scaler_scale: Optional[np.ndarray] = None) -> None:
    np.savez(path, coef=coef, intercept=intercept,
             scaler_mean=scaler_mean, scaler_scale=scaler_scale)


def load_weights(path: str) -> Tuple[np.ndarray, float, Optional[np.ndarray], Optional[np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    coef = data['coef']
    intercept = float(data['intercept'])
    scaler_mean = data['scaler_mean'] if 'scaler_mean' in data else None
    scaler_scale = data['scaler_scale'] if 'scaler_scale' in data else None
    return coef, intercept, scaler_mean, scaler_scale


def apply_model(X: np.ndarray, coef: np.ndarray, intercept: float,
                scaler_mean: Optional[np.ndarray] = None,
                scaler_scale: Optional[np.ndarray] = None) -> np.ndarray:
    """Применить обученную линейную модель к X.

    X: ndarray shape (n_samples, n_features)
    coef: ndarray shape (n_features,) (или (1, n_features))
    intercept: float
    scaler_mean/scale: опционально — параметры StandardScaler
    """
    if scaler_mean is not None and scaler_scale is not None:
        # делаем стандартизацию по элементам
        X = (X - scaler_mean) / scaler_scale
    # уверимся, что coef имеет форму (n_features,)
    coef = coef.reshape(-1)
    preds = X.dot(coef) + float(intercept)
    return preds