# Classification PoC — junior / middle / senior

Кратко: proof-of-concept классификации уровня разработчика (junior / middle / senior) по данным hh.ru.
Проект показывает, что по заголовку вакансии + базовым числовым признакам можно достичь разумного качества классификации.

---

## Структура папки

```
classification_poc/
├── README.md
├── requirements.txt
├── prepare_classification.py      # подготовка X_class.npy, y_class.npy
├── train_classification.py       # обучение модели и сохранение models/classifier.pkl
├── evaluate_classification.py    # генерация отчетов и графиков (reports/)
├── utils.py                      # вспомогательные функции
├── data/                         # output: X/y, class_counts.csv, sample_it_rows.csv
├── models/                       # output: classifier.pkl
└── reports/                      # output: отчеты и графики
```

---

## Установка

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

---

## Быстрый запуск

### 1. Подготовка данных
```bash
python prepare_classification.py --csv ../hh.csv --out data
```

### 2. Обучение модели
```bash
python train_classification.py --data-dir data --out models/classifier.pkl
```

### 3. Оценка качества
```bash
python evaluate_classification.py --data-dir data --model models/classifier.pkl --out reports
```

---

## Используемые признаки
- Заголовок вакансии (TF-IDF)
- Опыт работы (career_years)
- Зарплата (распаршенная из текста)

---

## Результаты (пример)
- Accuracy: ~0.98
- Macro F1-score: ~0.91
- Лучшее качество на классе `middle`
- Основные ошибки — путаница `middle` ↔ `senior`

---

## Вывод
PoC показывает, что автоматическая классификация уровня IT-специалиста по данным hh.ru возможна и дает хорошее качество даже при простых признаках. Для production-решения требуется улучшение разметки и расширение feature engineering.
