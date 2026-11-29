"""Aplicación OpenCV: captura de video, visualización y FPS.

Ejecutar desde la raíz del proyecto:
    python src/app.py

Salir con la tecla "q", con Esc o cerrando la ventana.
Si todavía no hay un modelo entrenado, solo detecta los rostros.
"""

import argparse
import sys
import time
import unicodedata
from collections import deque

import cv2

from configuracion import cargar_configuracion, ruta_proyecto
from detector import DetectorRostros
from reconocedor import DESCONOCIDO, Reconocedor

VENTANA = "Reconocimiento de personas"

# Colores en formato BGR
VERDE = (0, 160, 0)
ROJO = (0, 0, 220)
NARANJA = (0, 140, 255)
BLANCO = (255, 255, 255)
NEGRO = (0, 0, 0)


def leer_argumentos(argumentos=None):
    """Opciones de línea de comandos; lo que no se indique sale de config.yaml."""
    parser = argparse.ArgumentParser(description="Reconocimiento de personas en video en vivo.")
    parser.add_argument("--modelo", help="Ruta del modelo .pt")
    parser.add_argument("--umbral", type=float, help="Confianza mínima (0 a 1) para aceptar una identidad")
    parser.add_argument("--camara", type=int, help="Índice de la cámara")
    parser.add_argument("--video", help="Usar un archivo de video en lugar de la cámara")
    return parser.parse_args(argumentos)


def cargar_reconocedor(args, config):
    """Carga el modelo. Devuelve None si todavía no existe el modelo por defecto."""
    ruta = ruta_proyecto(args.modelo or config["modelo"]["ruta"])
    umbral = args.umbral if args.umbral is not None else config["modelo"]["umbral"]
    if not ruta.is_file() and not args.modelo:
        print(f"AVISO: no existe {ruta}. Se ejecuta solo la detección de rostros.")
        return None

    reconocedor = Reconocedor(ruta, umbral)
    if reconocedor.margen is not None and reconocedor.margen != config["detector"]["margen"]:
        print(f"AVISO: el modelo se entrenó con margen {reconocedor.margen} y config.yaml "
              f"usa {config['detector']['margen']}. Deben coincidir.")
    print(f"Modelo: {ruta.name} | personas: {', '.join(reconocedor.clases)} | "
          f"umbral: {reconocedor.umbral:.2f} | dispositivo: {reconocedor.dispositivo}")
    return reconocedor


def abrir_fuente(args, config) -> cv2.VideoCapture:
    """Abre el archivo de video indicado o, si no hay, la cámara."""
    if args.video:
        captura = cv2.VideoCapture(args.video)
        descripcion = f"el video {args.video}"
    else:
        camara = config["camara"]
        indice = args.camara if args.camara is not None else camara["indice"]
        # En Windows, DirectShow abre la cámara bastante más rápido
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        captura = cv2.VideoCapture(indice, backend)
        # MJPG permite que muchas cámaras web den 30 FPS en alta resolución
        captura.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        captura.set(cv2.CAP_PROP_FRAME_WIDTH, camara["ancho"])
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, camara["alto"])
        descripcion = f"la cámara {indice}"
    if not captura.isOpened():
        raise SystemExit(f"No se pudo abrir {descripcion}.")
    return captura


def texto_ascii(texto: str) -> str:
    """Quita las tildes: cv2.putText no sabe dibujarlas."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def dibujar_texto(imagen, texto, posicion, color_fondo, escala=0.7):
    """Escribe texto blanco sobre un fondo de color, sin salirse de la imagen."""
    texto = texto_ascii(texto)
    (ancho, alto), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x = max(min(posicion[0], imagen.shape[1] - ancho - 8), 0)
    y = max(posicion[1], alto + base + 8)
    cv2.rectangle(imagen, (x, y - alto - base - 8), (x + ancho + 8, y), color_fondo, cv2.FILLED)
    cv2.putText(imagen, texto, (x + 4, y - base - 4), cv2.FONT_HERSHEY_SIMPLEX, escala,
                BLANCO, 2, cv2.LINE_AA)


def procesar_fotograma(fotograma, detector, reconocedor) -> list[tuple[str, float | None]]:
    """Detecta, reconoce y dibuja los rostros sobre el fotograma.

    Devuelve la lista de (nombre, confianza) encontrada.
    """
    cajas = detector.detectar(fotograma)
    if reconocedor is None:
        resultados = [("Rostro", None)] * len(cajas)
    else:
        # Todos los recortes se toman antes de dibujar, para no ensuciarlos
        resultados = reconocedor.predecir_varios([detector.recortar(fotograma, c) for c in cajas])

    for (x, y, ancho, alto), (nombre, confianza) in zip(cajas, resultados):
        if confianza is None:
            color, etiqueta = NARANJA, nombre
        else:
            color = ROJO if nombre == DESCONOCIDO else VERDE
            etiqueta = f"{nombre} {confianza:.0%}"
        cv2.rectangle(fotograma, (x, y), (x + ancho, y + alto), color, 2)
        dibujar_texto(fotograma, etiqueta, (x, y), color)
    return resultados


def main(argumentos=None):
    args = leer_argumentos(argumentos)
    config = cargar_configuracion()
    reconocedor = cargar_reconocedor(args, config)
    detector = DetectorRostros.desde_configuracion(config)
    captura = abrir_fuente(args, config)
    estado = "SIN MODELO: solo deteccion" if reconocedor is None else str(reconocedor.dispositivo).upper()

    tiempos = deque(maxlen=30)   # para promediar los FPS de los últimos cuadros
    total, inicio = 0, time.perf_counter()
    try:
        cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
        while True:
            correcto, fotograma = captura.read()
            if not correcto:
                if not args.video:
                    print("Se perdió la señal de la cámara.")
                break

            procesar_fotograma(fotograma, detector, reconocedor)
            total += 1
            tiempos.append(time.perf_counter())
            fps = (len(tiempos) - 1) / (tiempos[-1] - tiempos[0]) if len(tiempos) > 1 else 0.0
            dibujar_texto(fotograma, f"FPS: {fps:.1f} | {estado}", (10, 40), NEGRO)

            cv2.imshow(VENTANA, fotograma)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        captura.release()
        cv2.destroyAllWindows()
        detector.cerrar()

    if total:
        print(f"Cuadros: {total} | FPS promedio: {total / (time.perf_counter() - inicio):.1f}")


if __name__ == "__main__":
    main()
