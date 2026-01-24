import pandas as pd
import numpy as np
import re


class CSVImporter:
    def __init__(self, csv_file):
        self.csv_file = csv_file
    
    def read_and_parse(self):
        # Читаем CSV с исходными названиями колонок
        df = pd.read_csv(self.csv_file, encoding='utf-8')
        print(f"Найдено колонок: {list(df.columns)}")
        
        records = []
        
        for _, row in df.iterrows():
            rec = {}
            
            # 1. Пол и возраст (колонка 'Пол, возраст')
            if 'Пол, возраст' in df.columns and pd.notna(row['Пол, возраст']):
                text = str(row['Пол, возраст'])
                rec['gender_code'] = 1 if 'Мужчина' in text else 0
                
                # Извлекаем возраст
                age_search = re.search(r'(\d+)\s*год', text)
                if age_search:
                    rec['years_old'] = int(age_search.group(1))
                else:
                    # Попробуем другой паттерн
                    age_search2 = re.search(r'(\d+)\s*лет', text)
                    rec['years_old'] = int(age_search2.group(1)) if age_search2 else None
            
            # 2. Зарплата (колонка 'ЗП')
            if 'ЗП' in df.columns and pd.notna(row['ЗП']):
                money = str(row['ЗП'])
                # Убираем пробелы и неразрывные пробелы
                money_clean = money.replace(' ', '').replace('\xa0', '')
                digits = re.findall(r'[\d,\.]+', money_clean)
                if digits:
                    try:
                        rec['monthly_pay'] = float(digits[0].replace(',', '.'))
                    except:
                        rec['monthly_pay'] = None
                else:
                    rec['monthly_pay'] = None
            
            # 3. Опыт работы (колонка с опытом)
            exp_col = None
            for col in df.columns:
                if 'Опыт' in col:
                    exp_col = col
                    break
            
            if exp_col and pd.notna(row[exp_col]):
                exp = str(row[exp_col])
                yr = re.search(r'(\d+)\s*лет', exp)
                rec['career_years'] = int(yr.group(1)) if yr else 0
            
            # 4. Образование
            edu_col = None
            for col in df.columns:
                if 'Образование' in col:
                    edu_col = col
                    break
            
            if edu_col and pd.notna(row[edu_col]):
                study = str(row[edu_col])
                if 'Высшее' in study:
                    rec['study_level'] = 3
                elif 'Среднее специальное' in study:
                    rec['study_level'] = 2
                elif 'Среднее' in study:
                    rec['study_level'] = 1
                else:
                    rec['study_level'] = 0
            
            # 5. Автомобиль
            if 'Авто' in df.columns and pd.notna(row['Авто']):
                vehicle = str(row['Авто'])
                rec['vehicle_flag'] = 1 if 'автомобиль' in vehicle.lower() else 0
            
            # 6. Готовность к переезду (из колонки 'Город')
            if 'Город' in df.columns and pd.notna(row['Город']):
                city = str(row['Город']).lower()
                rec['can_relocate'] = 1 if 'готов к переезду' in city else 0
                rec['can_travel'] = 1 if 'готов к командировкам' in city else 0
            
            records.append(rec)
        
        result_df = pd.DataFrame(records)
        
        # Удаляем строки без ключевых данных
        required_cols = []
        if 'years_old' in result_df.columns:
            required_cols.append('years_old')
        if 'monthly_pay' in result_df.columns:
            required_cols.append('monthly_pay')
        
        if required_cols:
            initial_len = len(result_df)
            result_df = result_df.dropna(subset=required_cols)
            print(f"Удалено строк с пропусками: {initial_len - len(result_df)}")
        
        print(f"Осталось записей: {len(result_df)}")
        return result_df