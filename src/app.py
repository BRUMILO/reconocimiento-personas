"""Aplicación OpenCV: captura de video, visualización y FPS.

Ejecutar desde la raíz del proyecto:
    python src/app.py

En el panel lateral se elige el modelo y la cámara con un clic. Aparecen todos los
archivos .pt de la carpeta models/.
Teclas: número de la cámara, "m" cambia de modelo, "h" oculta el panel, "f" pantalla
completa. Salir con "q", cerrando la ventana o con Esc (que antes sale de pantalla completa).
Si todavía no hay un modelo entrenado, solo detecta los rostros.
"""

import argparse
import sys
import time
import unicodedata
from collections import deque
from pathlib import Path

import cv2

from configuracion import cargar_configuracion, ruta_proyecto
from detector import DetectorRostros
from interfaz import Estado, Interfaz
from reconocedor import Reconocedor

VENTANA = "Reconocimiento de personas"

# Colores en formato BGR para la ventana de captura de fotos
VERDE = (0, 160, 0)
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


def procesar_fotograma(fotograma, detector, reconocedor) -> list[tuple]:
    """Detecta y reconoce los rostros, sin dibujar sobre el fotograma.

    Devuelve una lista de ((x, y, ancho, alto), nombre, confianza). Sin modelo,
    la confianza es None.
    """
    cajas = detector.detectar(fotograma)
    if reconocedor is None:
        resultados = [("Rostro", None)] * len(cajas)
    else:
        resultados = reconocedor.predecir_varios([detector.recortar(fotograma, c) for c in cajas])
    return [(caja, nombre, confianza) for caja, (nombre, confianza) in zip(cajas, resultados)]


def tamano_ventana(anterior: tuple[int, int]) -> tuple[int, int]:
    """Tamaño actual del área de dibujo. Si la ventana está minimizada, se conserva el anterior."""
    try:
        _, _, ancho, alto = cv2.getWindowImageRect(VENTANA)
    except cv2.error:
        return anterior
    return (ancho, alto) if ancho >= 320 and alto >= 240 else anterior


def poner_pantalla_completa(activar: bool):
    cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if activar else cv2.WINDOW_NORMAL)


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

    interfaz = Interfaz()
    tiempos = deque(maxlen=30)   # para promediar los FPS de los últimos cuadros
    total, inicio = 0, time.perf_counter()
    clics = []
    tamano, completa = (1280, 720), False

    def al_usar_raton(evento, x, y, banderas, *_):
        if evento == cv2.EVENT_LBUTTONDOWN:
            clics.append((x, y))
        elif evento == cv2.EVENT_MOUSEMOVE:
            interfaz.mover_raton((x, y))
        elif evento == cv2.EVENT_MOUSEWHEEL:
            interfaz.desplazar(-1 if banderas > 0 else 1)

    try:
        # Ventana de tamaño libre: el contenido se compone a su medida
        cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        cv2.resizeWindow(VENTANA, *tamano)
        cv2.setMouseCallback(VENTANA, al_usar_raton)
        while True:
            correcto, fotograma = captura.read()
            rostros, fps = [], 0.0
            if correcto:
                rostros = procesar_fotograma(fotograma, detector, reconocedor)
                total += 1
                tiempos.append(time.perf_counter())
                if len(tiempos) > 1:
                    fps = (len(tiempos) - 1) / (tiempos[-1] - tiempos[0])
            elif args.video:
                break

            estado = Estado(
                fps=fps,
                dispositivo="Sin modelo" if reconocedor is None else str(reconocedor.dispositivo).upper(),
                modelos=tuple(modelos), modelo=modelo,
                umbral=None if reconocedor is None else reconocedor.umbral,
                camaras=tuple(camaras), camara=indice, pantalla_completa=completa)
            tamano = tamano_ventana(tamano)
            cv2.imshow(VENTANA, interfaz.componer(*tamano, fotograma if correcto else None, rostros, estado))

            tecla = cv2.waitKey(1 if correcto else 30) & 0xFF
            if tecla == ord("q") or (tecla == 27 and not completa):
                break
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break

            acciones = []
            if tecla == ord("m") and modelos:   # pasa al siguiente modelo de la lista
                nombres = list(modelos)
                acciones.append(("modelo", nombres[(nombres.index(modelo) + 1) % len(nombres)]))
            elif tecla == ord("h"):
                acciones.append(("panel", None))
            elif tecla == ord("f") or tecla == 27:
                acciones.append(("pantalla", None))
            else:
                acciones += [("camara", c) for c in camaras if tecla == ord(str(c))]
            while clics:
                pulsado = interfaz.accion(clics.pop(0))
                if pulsado:
                    acciones.append(pulsado)

            for accion, valor in acciones:
                if accion == "camara" and valor != indice:
                    captura, indice = cambiar_camara(captura, indice, valor, config)
                    if indice != valor:
                        interfaz.avisar(f"La cámara {valor} no entrega imagen")
                    tiempos.clear()   # el tiempo del cambio no cuenta en los FPS
                elif accion == "modelo" and valor != modelo:
                    reconocedor, modelo = cambiar_modelo(reconocedor, modelo, valor, modelos, args, config)
                    if modelo != valor:
                        interfaz.avisar(f"No se pudo cargar el modelo {valor}")
                    tiempos.clear()
                elif accion == "panel":
                    interfaz.alternar_panel()
                elif accion == "pantalla":
                    completa = not completa
                    poner_pantalla_completa(completa)
                elif accion == "desplazar":
                    interfaz.desplazar(valor)
    finally:
        captura.release()
        cv2.destroyAllWindows()
        detector.cerrar()

    if total:
        print(f"Cuadros: {total} | FPS promedio: {total / (time.perf_counter() - inicio):.1f}")


if __name__ == "__main__":
    main()
