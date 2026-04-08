import pandas as pd
import os
from src.utils import load_config

'''
Crear las funciones necesarias para crear las caracteristicas que se consideren necesarias 
Importante hacer la agrupación por cliente y mes
'''

def aggregate_monthly(df):
    """
    Agrupa los movimientos por cliente y mes.
    Calcula ingresos, gastos y balance neto mensual (RF-01, RF-02).
    """
    # ToDo: Convertir fechas a periodos mensuales y agrupar por id_cliente
    # ToDo: Sumar ingresos vs gastos para obtener el cash flow
    pass

def create_time_features(df):
    """
    Genera variables de estacionalidad y tendencias (RF-03).
    Ejemplo: día de cobro de nómina, proximidad a festivos, etc.
    """
    # ToDo: Extraer características temporales (mes, trimestre)
    # ToDo: Crear indicadores de variabilidad del gasto
    pass

def create_lag_features(df):
    """
    Implementa la lógica de ventanado temporal (Windowing).
    Usa meses previos (T-1, T-2, T-3) para predecir el futuro (T_0).
    """
    # ToDo: Crear columnas desplazadas (lags) para que el modelo vea el pasado
    pass

def run_features_pipeline():
    """
    Pipeline principal para transformar el ABT limpio en el tablón final para ML.
    """
    config = load_config()
    processed_path = config['paths']['processed_data']
    
    # Cargar el ABT generado en la fase de limpieza
    input_file = os.path.join(processed_path, config['paths']['files']['cleaned'])
    df_abt = pd.read_csv(input_file)

    # Transformación: De transacciones a resumen mensual
    df_monthly = aggregate_monthly(df_abt)

    # Ingeniería de variables: Estacionalidad y Lags
    df_with_time = create_time_features(df_monthly)
    df_final = create_lag_features(df_with_time)

    # Persistencia del Tablón Analítico Final (ABT_featured)
    output_file = os.path.join(processed_path, config['paths']['files']['featured'])
    df_final.to_csv(output_file, index=False)


if __name__ == "__main__":
    run_features_pipeline()