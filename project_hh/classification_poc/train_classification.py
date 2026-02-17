# classification_poc/train_classification.py
from __future__ import annotations
import argparse
from pathlib import Path
import logging
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from joblib import dump

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data'), help='Folder with X_class.npy and y_class.npy')
    parser.add_argument('--out', type=Path, default=Path('models/classifier.pkl'), help='Where to save trained model')
    args = parser.parse_args()

    data_dir = args.data_dir
    X = np.load(data_dir / 'X_class.npy')
    y = np.load(data_dir / 'y_class.npy')

    logger.info("Loaded X shape=%s y shape=%s", X.shape, y.shape)

    # split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    logger.info("Train size=%d, Test size=%d", X_train.shape[0], X_test.shape[0])

    # pipeline: scaler + classifier (RandomForest)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)),
    ])

    logger.info("Training RandomForest...")
    pipe.fit(X_train, y_train)

    # evaluate on test
    preds = pipe.predict(X_test)
    report = classification_report(y_test, preds, digits=4)
    logger.info("Classification report:\n%s", report)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dump({'pipeline': pipe, 'features_shape': X.shape[1]}, args.out)
    # save test split and preds for evaluation script
    np.save(data_dir / 'X_test.npy', X_test)
    np.save(data_dir / 'y_test.npy', y_test)
    np.save(data_dir / 'y_pred.npy', preds)

    logger.info("Saved model to %s, and test arrays to %s", args.out, data_dir)


if __name__ == "__main__":
    main()
