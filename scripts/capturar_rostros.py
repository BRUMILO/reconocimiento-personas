"""Extracción de rostros desde un video para armar el dataset.

Cada video es una sesión de grabación y va completo a una sola partición
(train, val o test), para no mezclar cuadros casi idénticos entre ellas.

Ejemplo:
    python scripts/capturar_rostros.py --video data/videos/ana_sesion1.mp4 --persona ana --sesion 1 --particion train
"""

import argparse


def leer_argumentos():
    """Define y lee los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Extrae rostros de un video.")
    parser.add_argument("--video", required=True, help="Ruta del video de entrada")
    parser.add_argument("--persona", required=True, help="Nombre de la persona (carpeta de clase)")
    parser.add_argument("--sesion", required=True, help="Identificador de la sesión de grabación")
    parser.add_argument("--particion", required=True, choices=["train", "val", "test"])
    parser.add_argument("--salida", default="data/dataset", help="Carpeta raíz del dataset")
    parser.add_argument("--cada", type=int, default=10, help="Guardar 1 de cada N cuadros")
    return parser.parse_args()


def main():
    """Recorre el video y guarda los rostros en salida/particion/persona/."""
    leer_argumentos()
    raise NotImplementedError("Pendiente de implementar")


if __name__ == "__main__":
    main()
