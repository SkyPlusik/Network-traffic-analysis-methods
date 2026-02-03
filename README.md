# Network Traffic Analysis Methods — HH Salary Regression Project

## project_hh

Проект обучает линейную регрессию на распаршенном датасете hh.ru и позволяет предсказывать зарплаты по числовым признакам.

---

## Структура проекта

```
project_hh/
│
├── csv_importer.py        # Парсер CSV hh.ru → DataFrame
├── processors.py          # Цепочка обработки данных (Chain of Responsibility)
├── main.py                # Запуск пайплайна: CSV → X/y .npy
├── train.py               # Обучение модели линейной регрессии
├── app.py                 # CLI для предсказания зарплат
├── model_utils.py         # Сохранение / загрузка весов, инференс
├── requirements.txt       # Зависимости Python
├── x_data.npy             # (опционально) матрица признаков
├── y_data.npy             # (опционально) реальные зарплаты
├── resources/             # Папка для хранения весов модели
│   ├── weights.npz        # обученные коэффициенты и параметры скейлера
│   └── .gitkeep
└── .gitignore
```

---

## Установка

1. Создаём виртуальное окружение:

```bash
cd project_hh
python -m venv .venv
```

2. Активируем окружение:

- **PowerShell (Windows)**

```powershell
.venv\Scripts\Activate.ps1
```

- **cmd (Windows)**

```cmd
.venv\Scripts\activate.bat
```

- **Linux / macOS**

```bash
source .venv/bin/activate
```

3. Устанавливаем зависимости:

```bash
pip install -r requirements.txt
```

---

## Quickstart

### 1. Запуск пайплайна CSV → X/y

Поместите ваш исходный файл `hh.csv` в папку проекта и выполните:

```bash
python main.py hh.csv
```

После выполнения появятся:

```
resources/x_data.npy
resources/y_data.npy
```

- `x_data.npy` — матрица числовых признаков  
- `y_data.npy` — реальные зарплаты в рублях

---

### 2. Обучение модели

```bash
python train.py --x resources/x_data.npy --y resources/y_data.npy
```

- Результат: `resources/weights.npz` — сохранённые коэффициенты линейной регрессии и параметры StandardScaler

---

### 3. CLI для предсказаний

```bash
python app.py resources/x_data.npy
```

- Вывод: JSON-список чисел (float, рубли), соответствующих строкам `x_data.npy`  
- Можно указать путь к кастомному файлу весов:

```bash
python app.py resources/x_data.npy --weights resources/weights.npz
```

Пример вывода:

```json
[31300.46, 130482.85, 30815.82, 126100.50, 112608.05, 118181.28, 47305.68]
```

---

## Особенности и примечания

- Использован паттерн **Chain of Responsibility** для обработки данных  
- Модель: **StandardScaler + LinearRegression**  
- Пайплайн и модель полностью разделены:
  - `main.py` → подготовка данных  
  - `train.py` → обучение  
  - `app.py` → предсказание  
- Веса модели хранятся в папке `resources/`  

---



