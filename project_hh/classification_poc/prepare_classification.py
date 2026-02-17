# classification_poc/prepare_classification.py
"""
Подготовка датасета для классификации (X_class.npy, y_class.npy).
Принимает исходный CSV (raw hh.csv). Пытается использовать csv_importer.CSVImporter
для получения числовых признаков, а также читает оригинальный CSV для извлечения title/skills.
"""
import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


# =========================
# IT ROLE FILTER
# =========================
IT_KEYWORDS = [
    'python', 'java', 'c++', 'c#', 'developer', 'разработчик', 'программист',
    'data', 'ml', 'machine learning', 'аналитик', 'backend', 'frontend',
    'fullstack', 'qa', 'tester', 'devops', 'инженер', 'software'
]


def is_it_role(title: str) -> bool:
    t = title.lower()
    return any(k in t for k in IT_KEYWORDS)


# =========================
# SALARY PARSER
# =========================
def detect_and_parse_salary(raw_df: pd.DataFrame, mask: pd.Series):
    """
    Ищем колонку с зарплатой и парсим значения в рублях.
    Возвращает pd.Series или None
    """
    candidates = [
        'monthly_pay', 'salary', 'зарплата', 'зп', 'оклад',
        'salary_from', 'salary_to', 'salary_min', 'salary_max'
    ]

    chosen = None
    lower_cols = {c.lower(): c for c in raw_df.columns}

    # exact match
    for c in candidates:
        if c.lower() in lower_cols:
            chosen = lower_cols[c.lower()]
            break

    # substring fallback
    if not chosen:
        for c in raw_df.columns:
            lc = c.lower()
            if 'salary' in lc or 'зарп' in lc or 'оклад' in lc:
                chosen = c
                break

    if not chosen:
        return None

    logger.info("Salary column detected: %s", chosen)

    values = raw_df.loc[mask, chosen].astype(str).fillna('')

    def parse_one(s: str):
        s = s.replace('\xa0', ' ').strip().lower()
        if not s or s in {'nan', '-', 'none'}:
            return np.nan

        # range: 50-100 тыс
        m = re.search(
            r'(\d[\d\s,.]*)\s*(тыс|k)?\s*[-–—to]+\s*(\d[\d\s,.]*)\s*(тыс|k)?',
            s
        )
        if m:
            try:
                a = float(m.group(1).replace(' ', '').replace(',', '.'))
                b = float(m.group(3).replace(' ', '').replace(',', '.'))
                if m.group(2):
                    a *= 1000
                if m.group(4):
                    b *= 1000
                return (a + b) / 2
            except Exception:
                pass

        # single value
        m = re.search(r'(\d[\d\s,.]*)\s*(тыс|k)?', s)
        if m:
            try:
                v = float(m.group(1).replace(' ', '').replace(',', '.'))
                if m.group(2):
                    v *= 1000
                return v
            except Exception:
                pass

        return np.nan

    return values.apply(parse_one)


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to hh.csv')
    parser.add_argument('--out', default='data', help='Output directory')
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # =========================
    # LOAD CSV
    # =========================
    try:
        from csv_importer import CSVImporter
        raw = CSVImporter(args.csv).load()
        logger.info("CSV loaded via CSVImporter")
    except Exception as e:
        logger.warning("Не удалось импортировать CSVImporter (%s). Читаем CSV напрямую.", e)
        raw = pd.read_csv(args.csv)

    logger.info("Raw CSV loaded: %d rows, %d cols", *raw.shape)

    # =========================
    # TITLE COLUMN
    # =========================
    title_col = None
    for c in raw.columns:
        if 'должн' in c.lower() or 'title' in c.lower():
            title_col = c
            break

    if not title_col:
        raise RuntimeError("Не найдена колонка с названием должности")

    logger.info("Title column detected: %s", title_col)

    df = pd.DataFrame()
    df['title'] = raw[title_col].astype(str)

    # =========================
    # IT FILTER
    # =========================
    mask_it = df['title'].apply(is_it_role)
    df_it = df[mask_it].copy()
    raw_it = raw.loc[mask_it].copy()

    logger.info("Filtered IT roles: %d -> %d", len(df), len(df_it))

    if df_it.empty:
        raise RuntimeError("После фильтрации IT-ролей данных не осталось")

    # =========================
    # LEVEL (TARGET)
    # =========================
    def infer_level(title: str):
        t = title.lower()
        if 'senior' in t or 'lead' in t:
            return 'senior'
        if 'middle' in t or 'mid' in t:
            return 'middle'
        if 'junior' in t or 'trainee' in t or 'intern' in t:
            return 'junior'
        return 'middle'

    df_it['level'] = df_it['title'].apply(infer_level)
    logger.info("Class counts:\n%s", df_it['level'].value_counts())

    # =========================
    # CAREER YEARS
    # =========================
    df_it['career_years'] = (
        df_it['title']
        .str.extract(r'(\d+)\s*(?:лет|years|year)', expand=False)
        .astype(float)
        .fillna(0.0)
    )

    logger.info("Numeric features used: ['career_years']")

    # =========================
    # SALARY
    # =========================
    salary_series = detect_and_parse_salary(raw, mask_it)
    if salary_series is not None:
        df_it['monthly_pay'] = salary_series
        logger.info("Salary parsed (non-null): %d", df_it['monthly_pay'].notna().sum())
    else:
        logger.warning("Колонка зарплаты не найдена — monthly_pay не заполнен")

    # =========================
    # TEXT FEATURES
    # =========================
    tfidf = TfidfVectorizer(
        max_features=100,
        ngram_range=(1, 2),
        stop_words=None
    )
    X_text = tfidf.fit_transform(df_it['title'])
    logger.info("Text features shape: %s", X_text.shape)

    # =========================
    # FINAL FEATURES
    # =========================
    X_num = df_it[['career_years']].values
    X = np.hstack([X_num, X_text.toarray()])

    le = LabelEncoder()
    y = le.fit_transform(df_it['level'])

    np.save(out / 'X_class.npy', X)
    np.save(out / 'y_class.npy', y)

    # =========================
    # SAMPLE CSV
    # =========================
    cols = [c for c in ['title', 'career_years', 'monthly_pay'] if c in df_it.columns]
    if cols:
        df_it[cols].head(50).to_csv(out / 'sample_it_rows.csv', index=False)

    logger.info("Saved X_class.npy (%s) and y_class.npy (%s) to %s", X.shape, y.shape, out)


if __name__ == '__main__':
    main()
