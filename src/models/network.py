import torch
import torch.nn as nn

class LSTMForecaster(nn.Module):
    """
    Modelo LSTM Multi-Output para predecir Ingresos y Gastos simultáneamente.
    """
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 1, dropout: float = 0.2):
        super(LSTMForecaster, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Capa densa intermedia para procesar la representación del LSTM
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
        # Salida: 2 neuronas (Ingresos y Gastos)
        self.out = nn.Linear(32, 2)
        
    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)
        
        # lstm_out shape: (batch_size, seq_length, hidden_size)
        lstm_out, _ = self.lstm(x)
        
        # Solo nos interesa el último estado oculto de la secuencia para la predicción
        last_step_out = lstm_out[:, -1, :]
        
        # Feedforward
        x = self.fc1(last_step_out)
        x = self.relu(x)
        x = self.dropout(x)
        
        preds = self.out(x)
        
        # Aplicamos ReLU final porque ni ingresos ni gastos pueden ser negativos
        preds = torch.relu(preds)
        
        return preds
