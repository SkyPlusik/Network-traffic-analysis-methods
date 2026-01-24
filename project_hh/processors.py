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
        # Отделяем признаки от цели
        if 'target_label' in dataframe.columns:
            y_vector = dataframe['target_label'].values
            # Удаляем целевую переменную и исходную зарплату
            cols_to_drop = ['target_label', 'monthly_pay']
            X_df = dataframe.drop([c for c in cols_to_drop if c in dataframe.columns], axis=1)
            X_matrix = X_df.select_dtypes(include=[np.number]).values
        else:
            X_matrix = dataframe.select_dtypes(include=[np.number]).values
            y_vector = np.zeros(len(dataframe))
        
        print(f"Размер матрицы признаков: {X_matrix.shape}")
        return X_matrix, y_vector