import yaml
from pathlib import Path

def load_config():
    """Carga la configuración centralizada para tener las rutas"""
    raiz_proyecto = Path(__file__).resolve().parent.parent
    config_path=raiz_proyecto / "config" / "config.yaml"
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
