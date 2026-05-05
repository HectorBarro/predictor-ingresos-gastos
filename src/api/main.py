from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.advisor_engine import process_user_request
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="Asesor Patrimonial ABANCA",
    description="API para la clasificación y asesoría financiera basada en predicciones de gasto/ingreso.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConsultaUsuario(BaseModel):
    user_id: str
    query: str

@app.get("/")
def health_check():
    """Verifica si la API está viva."""
    return {"status": "running", "service": "ABANCA Advisor Engine"}

@app.post("/preguntar")
def preguntar_asesor(datos: ConsultaUsuario):
    """
    Endpoint principal que recibe el ID del usuario y su consulta.
    Retorna respuesta del asesor + predicciones LSTM (ingresos, gastos, balance).
    """
    try:
        respuesta, data = process_user_request(user_id=datos.user_id, query=datos.query)

        if not data:
            predicciones = None
        else:
            balance = data.get("ingresos_proyectado", 0) - data.get("gastos_proyectado", 0)
            predicciones = {
                "ingresos_proyectado": data.get("ingresos_proyectado", 0),
                "gastos_proyectado": data.get("gastos_proyectado", 0),
                "balance_proyectado": balance,
                "alerta_deficit": balance < 0,
                "detalles_ingresos": data.get("resultados_ingresos", ""),
                "detalles_gastos": data.get("resultados_gastos", "")
            }

        return {
            "user_id": datos.user_id,
            "query": datos.query,
            "respuesta_asesor": respuesta,
            "predicciones": predicciones
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno en el motor: {str(e)}")