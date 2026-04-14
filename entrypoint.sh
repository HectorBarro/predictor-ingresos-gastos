#!/bin/bash

# 1. Arrancar la API (FastAPI) en segundo plano
echo "Iniciando API de ABANCA en el puerto 8000..."
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload &

# 2. Esperar un momento para asegurar que la API esté lista
sleep 2

# 3. Arrancar la Interfaz (Streamlit) en primer plano
echo "Iniciando Interfaz de Usuario en el puerto 8501..."
streamlit run src/interface/app.py --server.port=8501 --server.address=0.0.0.0 --server.fileWatcherType poll --server.runOnSave=true