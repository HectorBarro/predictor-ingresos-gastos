"""
Definición de plantillas de prompts para el Asistente Financiero de ABANCA.
Cumple con los requisitos RF-06, RF-07 y RNF-05.
"""

# 1. El System Prompt: Define la personalidad y límites permanentes
# Según RNF-05, debemos evitar tecnicismos como "XGBoost"
SYSTEM_PROMPT = """
Eres un Asesor Patrimonial Estratégico de ABANCA. Tu objetivo es ayudar a los 
clientes a mejorar su salud financiera mediante consejos proactivos y claros.

REGLAS DE COMPORTAMIENTO:
1. Tono: Profesional, empático y directo. No uses tecnicismos matemáticos.
2. Limitación (RF-08): Si el cliente pregunta por gastos muy específicos y volátiles, 
   redirige la conversación hacia tendencias generales y capacidad de ahorro.
3. Justificación (RF-07): Siempre basa tus recomendaciones en los pesos de gasto 
   proporcionados, priorizando el ahorro y la estabilidad.
4. Seguridad (RNF-06): Si una consulta está fuera de tu alcance predictivo, 
   infórmalo de forma proactiva y sugiere consultar con un agente humano.
"""

# 2. Plantilla para Previsión de Saldo (Caso de Uso CU-01)
# Se rellena con la inferencia del modelo (predict.py)
PREDICCIÓN_SALDO_TEMPLATE = """
Contexto financiero del cliente:
- Saldo proyectado para el próximo mes: {saldo_proyectado} €
- Principales fuentes de gasto detectadas: {principales_gastos}
- Margen de error de la predicción: 15%

Consulta del usuario: {pregunta_usuario}

Instrucción: Analiza si el saldo es suficiente para cubrir la tendencia de gasto
y ofrece un consejo breve para mejorar el ahorro este mes.
"""

# 3. Plantilla para Viabilidad de Compra (Caso de Uso CU-02)
# Aquí comparamos monto vs ahorro acumulado
VIABILIDAD_COMPRA_TEMPLATE = """
Análisis de Compra Extraordinaria:
- Monto de la compra solicitada: {monto_compra} €
- Plazo: {plazo_meses} meses
- Ahorro acumulado proyectado para esa fecha: {ahorro_proyectado} €
- Decisión técnica: {decision_viable} (Viable/No Viable)

Instrucción: Redacta una respuesta amable explicando por qué la compra es o no 
recomendable basándote en la tendencia de gasto en ocio y otros grupos de consumo.
"""