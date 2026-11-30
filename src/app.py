"""Aplicación OpenCV: captura de video, visualización y FPS.

Ejecutar desde la raíz del proyecto:
    python src/app.py

Se cambia de cámara con un clic en su botón o con la tecla de su número.
Se cambia de modelo con un clic en su botón o con la tecla "m". Aparecen todos los
archivos .pt de la carpeta models/.
Salir con la tecla "q", con Esc o cerrando la ventana.
Si todavía no hay un modelo entrenado, solo detecta los rostros.
"""

import argparse
import sys
import time
import unicodedata
from collections import deque
from pathlib import Path

import cv2
import numpy as np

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
GRIS = (90, 90, 90)

MAXIMO_CAMARAS = 5    # índices de cámara que se revisan (0 a 4)


def leer_argumentos(argumentos=None):
    """Opciones de línea de comandos; lo que no se indique sale de config.yaml."""
    parser = argparse.ArgumentParser(description="Reconocimiento de personas en video en vivo.")
    parser.add_argument("--modelo", help="Ruta del modelo .pt")
    parser.add_argument("--umbral", type=float, help="Confianza mínima (0 a 1) para aceptar una identidad")
    parser.add_argument("--camara", type=int, help="Índice de la cámara")
    parser.add_argument("--video", help="Usar un archivo de video en lugar de la cámara")
    return parser.parse_args(argumentos)


def nombre_modelo(ruta: Path, carpeta: Path) -> str:
    """Nombre corto de un modelo: su ruta dentro de la carpeta, sin extensión."""
    relativa = ruta.relative_to(carpeta) if ruta.is_relative_to(carpeta) else Path(ruta.name)
    # En models/primer_modelo/modelo.pt basta con el nombre de la carpeta
    if relativa.stem == "modelo" and relativa.parent != Path("."):
        return relativa.parent.as_posix()
    return relativa.with_suffix("").as_posix()


def buscar_modelos(args, config) -> tuple[dict[str, Path], str | None]:
    """Busca los modelos disponibles y elige con cuál empezar.

    Devuelve ({nombre: ruta}, nombre inicial). El inicial es el de --modelo, si no
    el de config.yaml y, si ese no existe, el primero que se encuentre.
    """
    por_defecto = ruta_proyecto(config["modelo"]["ruta"])
    carpeta = por_defecto.parent
    rutas = sorted(carpeta.rglob("*.pt"))
    pedida = ruta_proyecto(args.modelo) if args.modelo else None
    if pedida and pedida not in rutas:
        if not pedida.is_file():
            raise SystemExit(f"No existe el modelo: {pedida}")
        rutas.append(pedida)
    modelos = {nombre_modelo(ruta, carpeta): ruta for ruta in rutas}

    inicial = pedida or (por_defecto if por_defecto in rutas else next(iter(rutas), None))
    if inicial is None:
        print(f"AVISO: no hay modelos en {carpeta}. Se ejecuta solo la detección de rostros.")
        return modelos, None
    return modelos, next(nombre for nombre, ruta in modelos.items() if ruta == inicial)


def cargar_reconocedor(ruta: Path, args, config) -> Reconocedor:
    """Carga un modelo. El umbral de --umbral o config.yaml, si existe, tiene prioridad."""
    umbral = args.umbral if args.umbral is not None else config["modelo"]["umbral"]
    reconocedor = Reconocedor(ruta, umbral)
    if reconocedor.margen is not None and reconocedor.margen != config["detector"]["margen"]:
        print(f"AVISO: el modelo se entrenó con margen {reconocedor.margen} y config.yaml "
              f"usa {config['detector']['margen']}. Deben coincidir.")
    print(f"Modelo: {ruta} | personas: {', '.join(reconocedor.clases)} | "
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
        captura.set(cv2.CAP_PROP_FRAME_WIDTH, camara["ancho"])
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, camara["alto"])
        # MJPG permite más FPS en alta resolución. Va después del tamaño porque algunas
        # cámaras vuelven al formato sin comprimir al cambiarlo
        captura.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        descripcion = f"la cámara {indice}"
    if not captura.isOpened():
        raise SystemExit(f"No se pudo abrir {descripcion}.")
    return captura


def buscar_camaras() -> list[int]:
    """Devuelve los índices de las cámaras que se pueden abrir."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    encontradas = []
    for indice in range(MAXIMO_CAMARAS):
        captura = cv2.VideoCapture(indice, backend)
        if captura.isOpened():
            encontradas.append(indice)
        captura.release()
    return encontradas


def abrir_camara(indice: int, config) -> cv2.VideoCapture:
    """Abre la cámara indicada con la resolución de config.yaml."""
    return abrir_fuente(argparse.Namespace(video=None, camara=indice), config)


def dibujar_boton(imagen, caja, texto: str, color):
    """Dibuja un botón con el texto centrado."""
    x, y, ancho, alto = caja
    cv2.rectangle(imagen, (x, y), (x + ancho, y + alto), color, cv2.FILLED)
    cv2.rectangle(imagen, (x, y), (x + ancho, y + alto), BLANCO, 2)
    (ancho_texto, alto_texto), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    posicion = (x + (ancho - ancho_texto) // 2, y + (alto + alto_texto) // 2)
    cv2.putText(imagen, texto, posicion, cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLANCO, 2, cv2.LINE_AA)


def contiene(caja, punto) -> bool:
    """Indica si el punto está dentro de la caja (x, y, ancho, alto)."""
    x, y, ancho, alto = caja
    return x <= punto[0] <= x + ancho and y <= punto[1] <= y + alto


def botones_camara(camaras: list[int], alto: int) -> dict[int, tuple[int, int, int, int]]:
    """Caja de cada botón de cámara, en fila en la parte inferior de la imagen."""
    return {camara: (10 + posicion * 124, alto - 55, 114, 40)
            for posicion, camara in enumerate(camaras)}


def cambiar_camara(captura, indice: int, elegida: int, config):
    """Pasa a la cámara elegida. Si no entrega imagen, se mantiene la actual.

    Devuelve (captura, índice) de la cámara que queda en uso.
    """
    try:
        nueva = abrir_camara(elegida, config)
    except SystemExit as error:
        print(error)
        return captura, indice
    if not nueva.read()[0]:
        nueva.release()
        print(f"La cámara {elegida} no entrega imagen.")
        return captura, indice
    captura.release()
    print(f"Cámara seleccionada: {elegida}")
    return nueva, elegida


def botones_modelo(nombres: list[str], alto: int) -> dict[str, tuple[int, int, int, int]]:
    """Caja de cada botón de modelo, en fila sobre los botones de cámara."""
    cajas, x = {}, 10
    for nombre in nombres:
        (ancho, _), _ = cv2.getTextSize(texto_ascii(nombre), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cajas[nombre] = (x, alto - 105, ancho + 24, 40)
        x += ancho + 34
    return cajas


def cambiar_modelo(reconocedor, actual: str, elegido: str, modelos: dict, args, config):
    """Pasa al modelo elegido. Si no se puede cargar, se mantiene el actual.

    Devuelve (reconocedor, nombre) del modelo que queda en uso.
    """
    try:
        nuevo = cargar_reconocedor(modelos[elegido], args, config)
    except Exception as error:   # archivo dañado o que no es un modelo de este proyecto
        print(f"No se pudo cargar el modelo {elegido}: {error}")
        return reconocedor, actual
    return nuevo, elegido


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
    modelos, modelo = buscar_modelos(args, config)
    reconocedor = None if modelo is None else cargar_reconocedor(modelos[modelo], args, config)
    detector = DetectorRostros.desde_configuracion(config)
    camaras, indice = [], None
    if args.video:
        captura = abrir_fuente(args, config)
    else:
        print("Buscando cámaras...")
        camaras = buscar_camaras()
        if not camaras:
            raise SystemExit("No se encontró ninguna cámara.")
        pedida = args.camara if args.camara is not None else config["camara"]["indice"]
        indice = pedida if pedida in camaras else camaras[0]
        if indice != pedida:
            print(f"AVISO: no se encontró la cámara {pedida}, se usa la {indice}.")
        captura = abrir_camara(indice, config)
        print(f"Cámaras disponibles: {', '.join(map(str, camaras))} | en uso: {indice}")
    estado = "SIN MODELO: solo deteccion" if reconocedor is None else str(reconocedor.dispositivo).upper()

    tiempos = deque(maxlen=30)   # para promediar los FPS de los últimos cuadros
    total, inicio = 0, time.perf_counter()
    clics = []

    def al_hacer_clic(evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN:
            clics.append((x, y))

    try:
        cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(VENTANA, al_hacer_clic)
        while True:
            correcto, fotograma = captura.read()
            if correcto:
                procesar_fotograma(fotograma, detector, reconocedor)
                total += 1
                tiempos.append(time.perf_counter())
                fps = (len(tiempos) - 1) / (tiempos[-1] - tiempos[0]) if len(tiempos) > 1 else 0.0
                dibujar_texto(fotograma, f"FPS: {fps:.1f} | {estado}", (10, 40), NEGRO)
                if reconocedor is not None:
                    dibujar_texto(fotograma, f"Modelo: {modelo} | umbral {reconocedor.umbral:.2f}",
                                  (10, 75), NEGRO)
            elif args.video:
                break
            else:
                fotograma = np.zeros((480, 640, 3), np.uint8)
                dibujar_texto(fotograma, "Sin senal, elige otra camara", (10, 40), NARANJA)

            # Los botones se dibujan al final para que no salgan en los recortes
            cajas = botones_camara(camaras, fotograma.shape[0])
            for camara, caja in cajas.items():
                dibujar_boton(fotograma, caja, f"Camara {camara}", NARANJA if camara == indice else GRIS)
            cajas_modelo = botones_modelo(list(modelos), fotograma.shape[0])
            for nombre, caja in cajas_modelo.items():
                dibujar_boton(fotograma, caja, texto_ascii(nombre), NARANJA if nombre == modelo else GRIS)

            cv2.imshow(VENTANA, fotograma)
            tecla = cv2.waitKey(1 if correcto else 30) & 0xFF
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break

            elegida = next((c for c in camaras if tecla == ord(str(c))), None)
            elegido = None
            if tecla == ord("m") and modelos:   # pasa al siguiente modelo de la lista
                nombres = list(modelos)
                elegido = nombres[(nombres.index(modelo) + 1) % len(nombres)]
            while clics:
                punto = clics.pop(0)
                elegida = next((c for c, caja in cajas.items() if contiene(caja, punto)), elegida)
                elegido = next((n for n, caja in cajas_modelo.items() if contiene(caja, punto)), elegido)
            if elegida is not None and elegida != indice:
                captura, indice = cambiar_camara(captura, indice, elegida, config)
                tiempos.clear()   # el tiempo del cambio no cuenta en los FPS
            if elegido is not None and elegido != modelo:
                reconocedor, modelo = cambiar_modelo(reconocedor, modelo, elegido, modelos, args, config)
                tiempos.clear()
    finally:
        captura.release()
        cv2.destroyAllWindows()
        detector.cerrar()

    if total:
        print(f"Cuadros: {total} | FPS promedio: {total / (time.perf_counter() - inicio):.1f}")


if __name__ == "__main__":
    main()
