# Proyecto Banca IA

Estructura base para un sistema de prediccion de gastos e ingresos bancarios con pipeline de datos, entrenamiento de modelos, API y capa LLM.

## Estructura

```
Predictor Gastos-Ingresos/
├── datos/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_exploracion.ipynb
│   └── 02_entrenamiento_xgboost.ipynb
├── src/
│   ├── __init__.py
│   ├── pipeline/
│   │   ├── cleaning.py
│   │   └── features.py
│   ├── models/
│   │   ├── train.py
│   │   └── predict.py
│   ├── llm/
│   │   ├── chains.py
│   │   └── prompts.py
│   └── api/
│       └── main.py
├── config/
│   └── config.yaml
├── requirements.txt
├── Dockerfile
└── README.md
```

## Uso rapido

1. Crear y activar un entorno virtual de Python.
2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

3. Entrenar modelo:

```bash
python -m src.models.train --input datos/processed/train.csv --target target --output models/model.joblib
```

4. Ejecutar API:

```bash
uvicorn src.api.main:app --reload
```
