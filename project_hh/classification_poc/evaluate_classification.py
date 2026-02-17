# classification_poc/evaluate_classification.py
from __future__ import annotations
import argparse
from pathlib import Path
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load
from sklearn.metrics import classification_report, confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def plot_class_balance(y, out_path: Path):
    counts = {}
    for c in y:
        counts[c] = counts.get(c, 0) + 1
    labels = list(counts.keys())
    vals = [counts[k] for k in labels]
    plt.figure(figsize=(6,4))
    sns.barplot(x=labels, y=vals)
    plt.title("Class balance")
    plt.ylabel("Count")
    plt.xlabel("Level")
    plt.tight_layout()
    plt.savefig(out_path / 'class_balance.png')
    plt.close()


def plot_confusion(y_true, y_pred, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=np.unique(np.concatenate([y_true, y_pred])))
    labels = np.unique(np.concatenate([y_true, y_pred]))
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(out_path / 'confusion_matrix.png')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data'), help='Folder with test arrays and preds')
    parser.add_argument('--model', type=Path, default=Path('models/classifier.pkl'))
    parser.add_argument('--out', type=Path, default=Path('reports'))
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    X_test = np.load(args.data_dir / 'X_test.npy')
    y_test = np.load(args.data_dir / 'y_test.npy')
    y_pred = np.load(args.data_dir / 'y_pred.npy')

    # classification report
    report = classification_report(y_test, y_pred, digits=4)
    with open(out / 'classification_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info("Saved classification report to %s", out / 'classification_report.txt')

    # plots
    plot_class_balance(y_test, out)
    plot_confusion(y_test, y_pred, out)
    logger.info("Saved plots to %s", out)

    # feature importances if available
    try:
        obj = load(args.model)
        pipeline = obj['pipeline']
        clf = pipeline.named_steps['clf']
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
            # top 20
            idx = importances.argsort()[::-1][:20]
            plt.figure(figsize=(8,6))
            sns.barplot(x=importances[idx], y=[f'feat_{i}' for i in idx])
            plt.title("Top feature importances")
            plt.tight_layout()
            plt.savefig(out / 'feature_importances.png')
            plt.close()
            logger.info("Saved feature importances")
    except Exception as e:
        logger.warning("Не удалось построить важности признаков: %s", e)


if __name__ == "__main__":
    main()
