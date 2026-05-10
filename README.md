# Predictor de Gastos e Ingresos — ABANCA

Sistema de predicción financiera que combina modelos XGBoost con un LLM (Google Gemini) para ofrecer asesoramiento personalizado a clientes bancarios.

## Estructura

```
Predictor Gastos-Ingresos/
├── data/
│   ├── raw/                         ← Ficheros brutos (.txt)
│   └── processed/                   ← CSVs generados por el pipeline
├── notebooks/
│   ├── 01_exploracion.ipynb
│   └── 02_entrenamiento_xgboost.ipynb
├── src/
│   ├── advisor_engine.py            ← Orquestador: conecta ML + LLM
│   ├── utils.py                     ← Config centralizada + helpers
│   ├── pipeline/
│   │   ├── cleaning.py              ← Limpieza de datos brutos
│   │   └── features.py              ← Feature engineering + ventana deslizante
│   ├── models/
│   │   ├── train.py                 ← Entrenamiento XGBoost (ingresos + gastos)
│   │   ├── predict.py               ← Inferencia batch
│   │   ├── model_ingresos.joblib    ← Modelo entrenado (generado)
│   │   ├── model_gastos.joblib      ← Modelo entrenado (generado)
│   │   └── metricas_entrenamiento.json
│   ├── llm/
│   │   ├── chains.py                ← Llamadas al LLM
│   │   └── prompts.py               ← Plantillas de prompts
│   ├── interface/
│   │   └── app.py                   ← Dashboard Streamlit
│   └── api/
│       └── main.py                  ← Backend FastAPI
├── config/
│   └── config.yaml                  ← Configuración centralizada
├── Dockerfile
├── docker-compose.yml
├── entrypoint.sh
└── requirements.txt
```

## Pipeline de datos

```
cleaning.py → features.py → train.py
                  │
                  ├── ABT_featured_train.csv  (80% clientes, ventana [Sep,Oct,Nov] → target Dic)
                  ├── ABT_featured_test.csv   (20% clientes, misma ventana)
                  └── ABT_featured_futuro.csv (100% clientes, ventana [Oct,Nov,Dic] → predice Ene)
```

## Uso con Docker (recomendado)

```bash
docker compose up --build -d

# Ejecutar pipeline completo
docker exec -it predictor_app python src/pipeline/cleaning.py
docker exec -it predictor_app python src/pipeline/features.py
docker exec -it predictor_app python src/models/train.py
```

La interfaz queda disponible en `http://localhost:8501` y la API en `http://localhost:8000`.

## Uso local (sin Docker)

```bash
pip install -r requirements.txt

python -m src.pipeline.cleaning
python -m src.pipeline.features
python -m src.models.train

# Arrancar API + interfaz
uvicorn src.api.main:app --port 8000 &
streamlit run src/interface/app.py
```
