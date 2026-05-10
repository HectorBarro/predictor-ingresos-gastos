import os
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.utils import load_config
from src.llm.prompts import SYSTEM_PROMPT, CLASSIFICATION_TEMPLATE, PREDICCION_SALDO_TEMPLATE, VIABILIDAD_COMPRA_TEMPLATE

_llm_instances = {
    "ollama": None,
    "google": None
}

def get_llm(google=True):
    """
    Devuelve la instancia singleton correspondiente.
    """
    global _llm_instances
    
    key = "google" if google else "ollama"
    
    if _llm_instances[key] is None:
        config = load_config()
        
        if google:
            # Instanciar el cliente de Google Generative AI
            api_key = config['llm'].get('google_api_key')
            if not api_key:
                raise ValueError("No se encontró google_api_key en el config.yaml")
            
            model_name = config['llm'].get('google_model_name', 'gemini-1.5-flash')
            _llm_instances["google"] = ChatGoogleGenerativeAI(
                google_api_key=api_key,
                model=model_name,
                temperature=config['llm'].get('temperature', 0.1)
            )
        else:
            # Instanciar el cliente de Ollama (entorno local)
            base_url = os.environ.get('LLM_BASE_URL', config['llm']['base_url'])
            _llm_instances["ollama"] = ChatOllama(
                model=config['llm']['model_name'],
                base_url=base_url,
                temperature=config['llm']['temperature']
            )
            
    return _llm_instances[key]

def extract_text(response_content):
    """Extrae el texto de la respuesta; Gemini puede devolver una lista de fragmentos en lugar de un string."""
    if isinstance(response_content, list):
        return "".join(part.get("text", "") for part in response_content if isinstance(part, dict) and "text" in part)
    return str(response_content)

def classify_request(pregunta_usuario):
    """Paso 1: clasifica la intención de la consulta (PREDICCION, SIMULACION o DESCONOCIDO)."""
    llm = get_llm()
    prompt = CLASSIFICATION_TEMPLATE.format(pregunta_usuario=pregunta_usuario)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages).content
    return extract_text(response)

def predict_balance(pregunta_usuario, ingresos_proyectado, resultados_ingresos, gastos_proyectado, resultados_gastos):
    """Invoca la cadena de previsión de saldo con los datos predichos por XGBoost."""
    llm = get_llm()
    prompt = PREDICCION_SALDO_TEMPLATE.format(
        pregunta_usuario=pregunta_usuario,
        ingresos_proyectado=ingresos_proyectado,
        resultados_ingresos=resultados_ingresos,
        gastos_proyectado=gastos_proyectado,
        resultados_gastos=resultados_gastos
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages).content
    return extract_text(response)

def viability_purchase(pregunta_usuario, monto_compra, plazo_meses, cuota_mensual, ingresos_proyectado, resultados_ingresos, gastos_proyectado, resultados_gastos, saldo_proyectado):
    """Invoca la cadena de viabilidad de compra con los datos predichos y el desglose financiero."""
    llm = get_llm()
    prompt = VIABILIDAD_COMPRA_TEMPLATE.format(
        pregunta_usuario=pregunta_usuario,
        monto_compra=monto_compra,
        plazo_meses=plazo_meses,
        cuota_mensual=cuota_mensual,
        ingresos_proyectado=ingresos_proyectado,
        resultados_ingresos=resultados_ingresos,
        gastos_proyectado=gastos_proyectado,
        resultados_gastos=resultados_gastos,
        saldo_proyectado=saldo_proyectado
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages).content
    return extract_text(response)

if __name__ == "__main__":
    # Casos de prueba para verificar la clasificación de intenciones
    casos_prueba = [
        "¿Cuál es mi previsión de gastos para mayo?",
        "Préstamo de 2000 euros a 24 meses para una reforma",
        "Hola, ¿qué tal?",
        "Quiero comprar una TV de 500 euros" # Falta el plazo
    ]
    
    for prueba in casos_prueba:
        print(f"\nQUERY: {prueba}")
        print(f"RESULTADO: {classify_request(prueba)}")

    # Ejemplo de previsión de saldo
    print("\nPREDICCIÓN DE SALDO")
    print(predict_balance(
        pregunta_usuario="¿Tendré suficiente saldo para cubrir mis gastos el próximo mes?",
        ingresos_proyectado=3000,
        resultados_ingresos={"salario": 2500, "freelance": 500},
        gastos_proyectado=2800,
        resultados_gastos={"alquiler": 1000, "comida": 800, "ocio": 500, "otros": 500}
    ))

    # Ejemplo de viabilidad de compra
    print("\nVIABILIDAD DE COMPRA")
    print(viability_purchase(
        pregunta_usuario="¿Será viable comprar una TV de 500 euros a 24 meses?",
        monto_compra=500,
        plazo_meses=24,
        cuota_mensual=500 // 24,
        ingresos_proyectado=3000,
        resultados_ingresos={"salario": 2500, "freelance": 500},
        gastos_proyectado=2800,
        resultados_gastos={"alquiler": 1000, "comida": 800, "ocio": 500, "otros": 500},
        saldo_proyectado=200
    ))