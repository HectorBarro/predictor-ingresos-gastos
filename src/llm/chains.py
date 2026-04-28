import os
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from src.utils import load_config
from src.llm.prompts import SYSTEM_PROMPT, CLASSIFICATION_TEMPLATE, PREDICCION_SALDO_TEMPLATE, VIABILIDAD_COMPRA_TEMPLATE

_llm_instances = {
    "ollama": None,
    "groq": None
}

def get_llm(groq=True):
    """
    Devuelve la instancia singleton correspondiente.
    """
    global _llm_instances  # <--- SIEMPRE AL PRINCIPIO DE LA FUNCIÓN
    
    key = "groq" if groq else "ollama"
    
    if _llm_instances[key] is None:
        config = load_config()
        
        if groq:
            # Configuración para GROQ
            api_key = config['llm'].get('groq_api_key')
            if not api_key:
                raise ValueError("No se encontró GROQ_API_KEY en el config.yaml")
            
            model_name = config['llm'].get('groq_model_name', 'llama-3.3-70b-versatile')
            _llm_instances["groq"] = ChatGroq(
                groq_api_key=api_key,
                model_name=model_name,
                temperature=config['llm'].get('temperature', 0.1)
            )
        else:
            # Configuración para OLLAMA
            base_url = os.environ.get('LLM_BASE_URL', config['llm']['base_url'])
            _llm_instances["ollama"] = ChatOllama(
                model=config['llm']['model_name'],
                base_url=base_url,
                temperature=config['llm']['temperature']
            )
            
    return _llm_instances[key]

def classify_request(pregunta_usuario):
    """Primer paso: Clasificar la intención del usuario."""
    llm = get_llm()
    prompt = CLASSIFICATION_TEMPLATE.format(pregunta_usuario=pregunta_usuario)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", prompt)
    ]
    response = llm.invoke(messages).content
    return response

def predict_balance(pregunta_usuario, ingresos_proyectado, resultados_ingresos, gastos_proyectado, resultados_gastos):
    """Previsión de saldo usando la plantilla específica."""
    llm = get_llm()
    prompt = PREDICCION_SALDO_TEMPLATE.format(
        pregunta_usuario=pregunta_usuario,
        ingresos_proyectado=ingresos_proyectado,
        resultados_ingresos=resultados_ingresos,
        gastos_proyectado=gastos_proyectado,
        resultados_gastos=resultados_gastos
    )
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", prompt)
    ]
    response = llm.invoke(messages).content
    return response

def viability_purchase(pregunta_usuario, monto_compra, plazo_meses, cuota_mensual, ingresos_proyectado, resultados_ingresos, gastos_proyectado, resultados_gastos, saldo_proyectado):
    """Viabilidad de compra usando la plantilla específica."""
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
        ("system", SYSTEM_PROMPT),
        ("human", prompt)
    ]
    response = llm.invoke(messages).content
    return response

if __name__ == "__main__":
    # Ejemplo de clasificación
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
    print("\n--- PREDICCIÓN DE SALDO ---")
    print(predict_balance(
        pregunta_usuario="¿Tendré suficiente saldo para cubrir mis gastos el próximo mes?",
        ingresos_proyectado=3000,
        resultados_ingresos={"salario": 2500, "freelance": 500},
        gastos_proyectado=2800,
        resultados_gastos={"alquiler": 1000, "comida": 800, "ocio": 500, "otros": 500}
    ))

    # Ejemplo de viabilidad de compra
    print("\n--- VIABILIDAD DE COMPRA ---")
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