import numpy as np
import pandas as pd
from abc import ABC, abstractmethod


class DataProcessor(ABC):
    def __init__(self):
        self.next_processor = None
    
    def link_to(self, processor):
        self.next_processor = processor
        return processor
    
    def execute(self, data_input):
        processed = self._process_data(data_input)
        if self.next_processor:
            return self.next_processor.execute(processed)
        return processed
    
    @abstractmethod
    def _process_data(self, data_input):
        pass


class ImportProcessor(DataProcessor):
    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path
    
    def _process_data(self, _):
        from csv_importer import CSVImporter
        return CSVImporter(self.file_path).read_and_parse()


class FeatureProcessor(DataProcessor):
    def _process_data(self, dataframe):
        df = dataframe.copy()
        
        # Создаём целевую переменную
        if 'monthly_pay' in df.columns:
            median_income = df['monthly_pay'].median()
            df['target_label'] = (df['monthly_pay'] > median_income).astype(int)
            print(f"Медианная зарплата: {median_income:.0f} руб.")
            print(f"Целевая переменная: {df['target_label'].sum()} высоких зарплат")
        
        return df


class ExportProcessor(DataProcessor):
    def _process_data(self, dataframe):
        if 'monthly_pay' not in dataframe.columns:
            raise ValueError("В данных нет колонки 'monthly_pay' — невозможно обучать регрессию")

        # y — реальные зарплаты
        y_vector = dataframe['monthly_pay'].values.astype(float)

        # X — только числовые признаки, без monthly_pay
        X_df = dataframe.drop(columns=['monthly_pay'], errors='ignore')
        X_matrix = X_df.select_dtypes(include=[np.number]).values

        # сохраняем в resources/
        import os
        os.makedirs('resources', exist_ok=True)
        np.save('resources/x_data.npy', X_matrix)
        np.save('resources/y_data.npy', y_vector)

        print(f"Размер X: {X_matrix.shape}")
        print(f"Размер y: {y_vector.shape}")
        print("Сохранены resources/x_data.npy и resources/y_data.npy")

        return X_matrix, y_vector