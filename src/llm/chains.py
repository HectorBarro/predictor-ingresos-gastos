"""
Orquestación de la lógica de lenguaje natural (LangChain).
Conecta el modelo Llama 3 con las plantillas de prompts y los datos del predictor.
"""

import os
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from src.utils import load_config
from src.llm.prompts import SYSTEM_PROMPT, PREDICCIÓN_SALDO_TEMPLATE

def get_llm():
    """Configura y devuelve la conexión con Llama 3 vía Ollama."""
    config = load_config()
    
    # Según RNF-01, la latencia debe ser baja 
    return ChatOllama(
        model=config['llm']['model_name'],
        base_url = os.environ.get('LLM_BASE_URL', config['llm']['base_url']),
        temperature=config['llm']['temperature']
    )

def create_financial_advisor_chain():
    """Crea la cadena para consultas de saldo y consejos generales."""
    llm = get_llm()
    
    # Creamos la estructura del mensaje: Sistema + Usuario
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("user", PREDICCIÓN_SALDO_TEMPLATE)
    ])
    
    # La "Cadena" une el prompt, el modelo y limpia la salida (RF-06)
    return prompt_template | llm | StrOutputParser()

# ToDo: Crear una función específica para la cadena de "Viabilidad de Compra" (CU-02)