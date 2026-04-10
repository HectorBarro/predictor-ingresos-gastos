import os
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from src.utils import load_config
from src.llm.prompts import SYSTEM_PROMPT, PREDICCIÓN_SALDO_TEMPLATE

def get_llm():
    """Configura la conexión con Ollama detectando el entorno (Docker o Local)."""
    config = load_config()
    
    # Prioridad 1: Variable de entorno de Docker (ollama_service)
    # Prioridad 2: Valor del config.yaml (localhost)
    base_url = os.environ.get('LLM_BASE_URL', config['llm']['base_url'])
    
    return ChatOllama(
        model=config['llm']['model_name'],
        base_url=base_url,
        temperature=config['llm']['temperature']
    )

def create_financial_advisor_chain():
    """
    Crea la cadena LangChain: 
    Prompt (Plantilla) -> LLM (Procesamiento) -> Parser (Limpieza de texto)
    """
    llm = get_llm()
    
    # Definimos la estructura del chat
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("user", PREDICCIÓN_SALDO_TEMPLATE)
    ])
    
    # Usamos LCEL (LangChain Expression Language) para unir las piezas con el operador pipe |
    chain = prompt_template | llm | StrOutputParser()
    
    return chain