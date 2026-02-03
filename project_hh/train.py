"""Скрипт тренировки модели.

Поддерживает два режима входных данных:
- пара npy файлов: --x X.npy --y y.npy (y должны быть реальные зарплаты в рублях, float)
- распаршенный CSV: --parsed-csv path (CSV, который читает csv_importer.CSVImporter и который содержит колонку monthly_pay)

Результат: создаётся файл `resources/weights.npz`.
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from model_utils import save_weights

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_from_npy(x_path: Path, y_path: Path) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(x_path)
    y = np.load(y_path)
    return X, y


def load_from_parsed_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    # импортируем csv_importer из вашего репозитория
    from csv_importer import CSVImporter
    df = CSVImporter(str(csv_path)).read_and_parse()
    if 'monthly_pay' not in df.columns:
        raise ValueError("В CSV отсутствует колонка 'monthly_pay'. Нужен распаршенный датасет с зарплатой.")
    # Берём только числовые признаки
    X = df.drop(columns=['monthly_pay'], errors='ignore').select_dtypes(include=[np.number]).values
    y = df['monthly_pay'].values.astype(float)
    return X, y


def main():
    parser = argparse.ArgumentParser(description='Train linear regression for salary prediction')
    parser.add_argument('--x', type=Path, help='Path to X .npy (matrix of numeric features)')
    parser.add_argument('--y', type=Path, help='Path to y .npy (salary values in rubles)')
    parser.add_argument('--parsed-csv', type=Path, help='Path to parsed CSV (readable by csv_importer.CSVImporter)')
    parser.add_argument('--out', type=Path, default=Path('resources/weights.npz'), help='Where to save weights')
    args = parser.parse_args()

    if not args.parsed_csv and not (args.x and args.y):
        parser.error('Укажите либо --parsed-csv, либо оба --x и --y')

    if args.parsed_csv:
        logger.info('Загрузка данных из распаршенного CSV: %s', args.parsed_csv)
        X, y = load_from_parsed_csv(args.parsed_csv)
    else:
        logger.info('Загрузка данных из npy: X=%s y=%s', args.x, args.y)
        X, y = load_from_npy(args.x, args.y)

    logger.info('Размер выборки: %d примеров, %d признаков', X.shape[0], X.shape[1])

    # Простейшая модель: StandardScaler + LinearRegression
    scaler = StandardScaler()
    reg = LinearRegression()

    # тренируем
    X_scaled = scaler.fit_transform(X)
    reg.fit(X_scaled, y)

    coef = reg.coef_.astype(float)
    intercept = float(reg.intercept_)

    # сохраняем: коэффициенты по оригинально стандартизованным признакам
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_weights(str(args.out), coef=coef, intercept=intercept,
                 scaler_mean=scaler.mean_.astype(float), scaler_scale=scaler.scale_.astype(float))

    logger.info('Модель сохранена: %s', args.out)
    logger.info('Коэффициентов: %d', coef.size)


if __name__ == '__main__':
    main()