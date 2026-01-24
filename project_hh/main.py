import sys
import numpy as np
from pathlib import Path
from processors import ImportProcessor, FeatureProcessor, ExportProcessor


def build_processing_chain(input_file):
    """Строит цепочку обработки данных"""
    first = ImportProcessor(input_file)
    second = FeatureProcessor()
    third = ExportProcessor()
    
    first.link_to(second).link_to(third)
    return first


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Использование: python main.py <csv-файл>")
        sys.exit(1)
    
    source_file = Path(sys.argv[1])
    
    if not source_file.exists():
        print(f"Не найден файл: {source_file}")
        sys.exit(1)
    
    try:
        print("Начало обработки данных...")
        
        # Запускаем обработку
        processing_chain = build_processing_chain(str(source_file))
        X_data, y_data = processing_chain.execute(None)
        
        # Сохраняем с требуемыми именами
        np.save('x_data.npy', X_data)
        np.save('y_data.npy', y_data)
        
        print(f"\nОбработано записей: {X_data.shape[0]}")
        print(f"Количество признаков: {X_data.shape[1]}")
        print(f"Файлы созданы: x_data.npy, y_data.npy")
        
    except Exception as error:
        print(f"Ошибка обработки: {error}")
        import traceback
        traceback.print_exc()
        sys.exit(1)