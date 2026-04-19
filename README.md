# Proyecto Banca IA

Estructura base para un sistema de prediccion de gastos e ingresos bancarios con pipeline de datos, entrenamiento de modelos, API y capa LLM.

## Estructura

```
Predictor Gastos-Ingresos/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_exploracion.ipynb
│   └── 02_entrenamiento_xgboost.ipynb
├── src/
│   ├── __init__.py
│   ├── advisor_engine.py    ← orquestador LLM + ML
│   ├── utils.py             ← carga de config centralizada
│   ├── pipeline/
│   │   ├── cleaning.py
│   │   └── features.py
│   ├── models/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── model.joblib     ← modelo entrenado (generado al entrenar)
│   ├── llm/
│   │   ├── chains.py
│   │   └── prompts.py
│   ├── interface/
│   │   └── app.py           ← interfaz Streamlit
│   └── api/
│       └── main.py          ← backend FastAPI
├── config/
│   └── config.yaml
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── entrypoint.sh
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
python -m src.models.train --input data/processed/ABT_featured.csv --target balance_neto --output src/models/model.joblib
```

4. Ejecutar API:

```bash
uvicorn src.api.main:app --reload
```
