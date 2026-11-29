"""Lectura de config.yaml, compartida por la aplicación y los scripts."""

from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CONFIGURACION = RAIZ / "config.yaml"


def cargar_configuracion(ruta=RUTA_CONFIGURACION) -> dict:
    """Devuelve el contenido del archivo de configuración como diccionario."""
    with open(ruta, encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)


def ruta_proyecto(ruta) -> Path:
    """Convierte una ruta relativa a la raíz del proyecto en una ruta absoluta."""
    ruta = Path(ruta)
    return ruta if ruta.is_absolute() else RAIZ / ruta
