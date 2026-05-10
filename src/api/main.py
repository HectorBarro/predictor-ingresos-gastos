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
    """Endpoint de ping para verificar que el servidor está activo."""
    return {"status": "running", "service": "ABANCA Advisor Engine"}

@app.post("/preguntar")
def preguntar_asesor(datos: ConsultaUsuario):
    """
    Endpoint principal. Recibe el ID del cliente y su consulta en lenguaje natural,
    la clasifica y devuelve la respuesta del asesor junto con los datos financieros.
    """
    try:
        respuesta, data = process_user_request(user_id=datos.user_id, query=datos.query)

        return {
            "user_id": datos.user_id,
            "query": datos.query,
            "respuesta_asesor": respuesta,
            "data": data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno en el motor: {str(e)}")