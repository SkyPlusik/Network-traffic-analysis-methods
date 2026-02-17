# classification_poc/utils.py
from typing import Optional, Tuple, List
import re
import numpy as np
import pandas as pd


IT_KEYWORDS = [
    'developer', 'dev', 'engineer', 'программист', 'разработчик',
    'backend', 'frontend', 'fullstack', 'full-stack', 'software',
    'data scientist', 'data-engineer', 'ml engineer', 'machine learning'
]

SENIOR_KEYWORDS = ['senior', 'lead', 'principal', 'sr', 'старший', 'ведущий']
JUNIOR_KEYWORDS = ['junior', 'джун', 'jun', 'младший']
MIDDLE_KEYWORDS = ['middle', 'мидл', 'mid']


def find_title_column(df: pd.DataFrame) -> Optional[str]:
    """Пытаемся угадать колонку с названием должности/вакансии."""
    candidates = []
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in ['должн', 'ваканс', 'position', 'title', 'role', 'vacancy']):
            candidates.append(col)
    return candidates[0] if candidates else None


def is_it_role(title: str) -> bool:
    if not title or pd.isna(title):
        return False
    t = title.lower()
    return any(k in t for k in IT_KEYWORDS)


def label_level(title: Optional[str], career_years: Optional[float]) -> str:
    """Возвращаем str: 'junior'|'middle'|'senior'."""
    t = (title or '').lower()

    # 1) Явные подсказки в названии
    if any(k in t for k in SENIOR_KEYWORDS):
        return 'senior'
    if any(k in t for k in JUNIOR_KEYWORDS):
        return 'junior'
    if any(k in t for k in MIDDLE_KEYWORDS):
        return 'middle'

    # 2) По опыту
    try:
        yrs = float(career_years) if career_years is not None and not np.isnan(career_years) else None
    except Exception:
        yrs = None

    if yrs is None:
        # дефолт — middle (почти нейтрально)
        return 'middle'

    if yrs < 2:
        return 'junior'
    if yrs < 5:
        return 'middle'
    return 'senior'
