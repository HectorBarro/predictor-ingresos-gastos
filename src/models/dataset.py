import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

class LSTMBankDataset(Dataset):
    """
    Dataset personalizado para PyTorch que genera secuencias (ventanas temporales)
    a partir de los datos mensuales de cada cliente.
    """
    def __init__(self, df: pd.DataFrame, feature_cols: list[str], 
                 target_cols: list[str], seq_length: int = 6):
        """
        Args:
            df: DataFrame ordenado por CLIENTE_ID, ANIO, MES.
            feature_cols: Columnas a usar como entrada (features).
            target_cols: Columnas a predecir (ej. Ingresos y Gastos).
            seq_length: Numero de meses historicos a introducir a la red (ventana).
        """
        self.seq_length = seq_length
        self.features = []
        self.targets = []
        
        # Debug: contar clientes procesados
        clientes_procesados = 0
        clientes_sin_secuencias = 0
        secuencias_generadas = 0
        secuencias_descartadas_nan = 0
        
        # Agrupamos por cliente para no mezclar el historial del cliente A con el B
        for cliente_id, group in df.groupby('CLIENTE_ID', sort=False):
            X = group[feature_cols].values
            Y = group[target_cols].values
            
            clientes_procesados += 1

            # Necesitamos seq_length meses para formar la ventana
            if len(X) < seq_length:
                clientes_sin_secuencias += 1
                continue

            # Desplazamos una ventana deslizante sobre los meses del cliente.
            # Cada ventana X contiene seq_length meses y el target corresponde
            # al último mes de la propia ventana (el ABT ya contiene el target del mes siguiente).
            for i in range(len(X) - seq_length + 1):
                window_x = X[i : i + seq_length]

                # Target es el valor asociado al último mes de la ventana
                target_y = Y[i + seq_length - 1]

                # Si el target es NaN, lo descartamos
                if np.isnan(target_y).any():
                    secuencias_descartadas_nan += 1
                    continue

                self.features.append(window_x)
                self.targets.append(target_y)
                secuencias_generadas += 1
        
        print(f"[Dataset] Clientes procesados: {clientes_procesados}")
        print(f"[Dataset] Clientes sin suficientes meses: {clientes_sin_secuencias}")
        print(f"[Dataset] Secuencias generadas: {secuencias_generadas}")
        print(f"[Dataset] Secuencias descartadas (NaN targets): {secuencias_descartadas_nan}")
        
        # Convertimos a tensores (Float para la red neuronal)
        if secuencias_generadas == 0:
            print("[!] ADVERTENCIA: No se generaron secuencias. Revisa los datos de targets y la longitud histórica por cliente.")
            self.features = torch.tensor(np.empty((0, seq_length, len(feature_cols)), dtype=np.float32))
            self.targets = torch.tensor(np.empty((0, len(target_cols)), dtype=np.float32))
        else:
            self.features = torch.tensor(np.array(self.features), dtype=torch.float32)
            self.targets = torch.tensor(np.array(self.targets), dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def prepare_dataloaders(df: pd.DataFrame, target_cols: list[str], exclude_cols: list[str], 
                        seq_length: int = 6, test_size: float = 0.2, batch_size: int = 128, 
                        random_state: int = 42):
    """
    Prepara los DataLoaders de Train y Validación y el Scaler.
    Dataset esperado: formato "largo" (una fila por cliente-mes-año)
    Asegura que los clientes de validación son distintos a los de entrenamiento 
    (no hay data leakage).
    """
    feature_cols = [c for c in df.columns if c not in exclude_cols and c not in target_cols]
    
    # Asegurar ordenamiento por cliente y tiempo
    if 'ANIO' in df.columns and 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)
    elif 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'MES']).reset_index(drop=True)
    
    print(f"[>] Dataset en formato LARGO: {df.shape[0]} registros cliente-mes-año")
    print(f"    Clientes únicos: {df['CLIENTE_ID'].nunique()}")
    
    # 1. SPLIT POR CLIENTES (Data Leakage Prevention)
    clientes_unicos = df['CLIENTE_ID'].unique()
    clientes_train, clientes_val = train_test_split(
        clientes_unicos, test_size=test_size, random_state=random_state
    )
    
    df_train = df[df['CLIENTE_ID'].isin(clientes_train)].copy()
    df_val   = df[df['CLIENTE_ID'].isin(clientes_val)].copy()
    
    print(f"    Train clientes: {len(clientes_train)}, Val clientes: {len(clientes_val)}")
    
    # 2. ESCALADO DE DATOS (StandardScaler)
    scaler = StandardScaler()
    
    # Convertir features a float primero para evitar incompatibilidad dtype
    df_train[feature_cols] = df_train[feature_cols].astype(float)
    df_val[feature_cols] = df_val[feature_cols].astype(float)
    
    # Entrenar el scaler y transformar df_train
    df_train.loc[:, feature_cols] = scaler.fit_transform(df_train[feature_cols])
    
    # Transformar df_val usando la media/std aprendida en Train
    df_val.loc[:, feature_cols] = scaler.transform(df_val[feature_cols])
    
    # 3. CREAR DATASETS (Generacion de Secuencias 3D)
    train_dataset = LSTMBankDataset(df_train, feature_cols, target_cols, seq_length)
    val_dataset   = LSTMBankDataset(df_val, feature_cols, target_cols, seq_length)
    
    # Verificar que hay datos suficientes
    if len(train_dataset) == 0:
        raise ValueError(
            f"[!] No se generaron secuencias de entrenamiento.\n"
            f"    Probables causas:\n"
            f"    - Los clientes no tienen {seq_length} meses de histórico\n"
            f"    - Los targets tienen demasiados NaN\n"
            f"    Intenta reducir seq_length en config.yaml (ej: 3 ó 2)"
        )
    
    if len(val_dataset) == 0:
        raise ValueError(
            f"[!] No se generaron secuencias de validación.\n"
            f"    Probables causas:\n"
            f"    - Los clientes no tienen {seq_length} meses de histórico\n"
            f"    - Los targets tienen demasiados NaN"
        )
    
    # 4. CREAR DATALOADERS (Para inyectar batches durante el entreno)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, val_loader, scaler, feature_cols
