from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.advisor_engine import process_user_request # Importamos tu orquestador
from fastapi.middleware.cors import CORSMiddleware

# Inicializamos la aplicación
app = FastAPI(
    title="Asesor Patrimonial ABANCA",
    description="API para la clasificación y asesoría financiera basada en predicciones de gasto/ingreso.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Permite peticiones desde cualquier lugar (puedes limitarlo luego)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Definimos el modelo de datos de entrada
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
    """
    try:
        # Llamamos al orquestador que ya tienes configurado
        respuesta, data = process_user_request(user_id=datos.user_id, query=datos.query)
        
        # Devolvemos la respuesta final del LLM
        return {
            "user_id": datos.user_id,
            "query": datos.query,
            "respuesta_asesor": respuesta,
            "data": data
        }
    except Exception as e:
        # Si algo falla en el motor, lanzamos un error 500
        raise HTTPException(status_code=500, detail=f"Error interno en el motor: {str(e)}")