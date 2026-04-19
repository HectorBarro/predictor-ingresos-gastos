# Imagen base: Python 3.11 estable y ligero
FROM python:3.11-slim

# Evitar que Python genere archivos .pyc y asegurar logs en tiempo real
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Directorio de trabajo dentro del contenedor
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copiar e instalar las librerías de Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar todo el contenido del proyecto al contenedor
COPY . .

# Exponer el puerto de Streamlit y el de FastAPI
EXPOSE 8501
EXPOSE 8000

# Dar permisos de ejecución al script de arranque
RUN chmod +x entrypoint.sh

# Comando para arrancar la aplicación
CMD ["./entrypoint.sh"]