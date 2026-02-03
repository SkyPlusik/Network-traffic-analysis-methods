from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import sys

import numpy as np

from model_utils import load_weights, apply_model

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Predict salaries from x_data.npy using stored weights')
    parser.add_argument('x_path', type=Path, help='Path to X .npy')
    parser.add_argument('--weights', type=Path, default=Path('resources/weights.npz'), help='Path to saved model weights')
    args = parser.parse_args()

    if not args.x_path.exists():
        logger.error('Файл не найден: %s', args.x_path)
        sys.exit(2)
    if not args.weights.exists():
        logger.error('Файл весов не найден: %s', args.weights)
        sys.exit(2)

    X = np.load(args.x_path)
    coef, intercept, scaler_mean, scaler_scale = load_weights(str(args.weights))

    preds = apply_model(X, coef, intercept, scaler_mean=scaler_mean, scaler_scale=scaler_scale)

    # Приводим к простому списку float
    preds_list = [float(x) for x in preds]

    # Выводим JSON в stdout
    json_output = json.dumps(preds_list, ensure_ascii=False)
    print(json_output)


if __name__ == '__main__':
    main()