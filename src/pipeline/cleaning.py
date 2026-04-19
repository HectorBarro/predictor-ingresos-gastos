import pandas as pd
from pathlib import Path
from src.utils import load_config

def clean_movements(df_raw):
    """
    Limpieza del archivo MOVIMIENTOS_CUENTA.txt.
    """
    df = df_raw.copy()
    # ToDo: Realizar las tareas de limpieza necesarias
    pass

def clean_clients(df_raw):
    """
    Limpieza el archivo DATOS_CLIENTE_USUARIO.txt.
    """
    df = df_raw.copy()
    # ToDo: Realizar las tareas de limpieza necesarias
    pass

def create_abt(df_clients, df_movements):
    """
    Union de ambos dataframe en Tablón Analítico Único
    """
    # ToDo: Realizar la unión de ambos dataframes y generar el ABT
    pass

def run_cleaning_pipeline():
    """
    Ejecuta la pipeline de limpieza para ambos archivos.
    """
    config = load_config()
    raw_path = config['paths']['raw_data']
    processed_path = config['paths']['processed_data']
    
    # Nota: Asegúrate de que el separador (sep) coincida con tus ficheros .txt
    sep = config.get('data_format', {}).get('separator', ';')

    # Carga y limpieza individual
    df_movs = pd.read_csv(Path(raw_path) / config['paths']['files']['movements'], sep=sep)
    df_clean_movs = clean_movements(df_movs)

    df_clients = pd.read_csv(Path(raw_path) / config['paths']['files']['clients'], sep=sep)
    df_clean_clients = clean_clients(df_clients)

    # Unión (Creación del ABT)
    df_abt = create_abt(df_clean_clients, df_clean_movs)

    # Persistencia (Guardado)
    output_file = Path(processed_path) / config['paths']['files']['cleaned']
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_abt.to_csv(output_file, index=False)

if __name__ == "__main__":
    run_cleaning_pipeline()