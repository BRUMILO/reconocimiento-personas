"""Toma fotos con la cámara, una por segundo, y las guarda en data/fotos/.

Ejemplos (desde la raíz del proyecto):
    python scripts/tomar_fotos.py --persona ana --sesion 1
    python scripts/tomar_fotos.py --persona ana --sesion 2 --cantidad 20

En la ventana se elige la cámara (clic o tecla con su número) y se empieza con el
botón EMPEZAR, Enter o la barra espaciadora.
Cancelar con la tecla "q", con Esc o cerrando la ventana.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app import (GRIS, NARANJA, NEGRO, VERDE, abrir_camara, buscar_camaras, contiene,  # noqa: E402
                 dibujar_boton, dibujar_texto)
from capturar_rostros import guardar_jpg  # noqa: E402
from configuracion import cargar_configuracion, ruta_proyecto  # noqa: E402

VENTANA = "Tomar fotos"
INTERVALO = 1.0       # segundos entre fotos
CUENTA_REGRESIVA = 3  # segundos de preparación antes de la primera foto
AVISO_FOTO = 0.3      # segundos que se resalta cada foto tomada
AVISO_FINAL = 3       # segundos que se muestra el mensaje final


def leer_argumentos(argumentos=None):
    """Define, lee y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Toma una foto por segundo con la cámara.")
    parser.add_argument("--persona", required=True, help="Nombre de la persona")
    parser.add_argument("--sesion", required=True, help="Identificador de la sesión")
    parser.add_argument("--cantidad", type=int, default=80,
                        help="Número de fotos a tomar (por defecto 80)")
    parser.add_argument("--camara", type=int, help="Índice de la cámara seleccionada al abrir")
    args = parser.parse_args(argumentos)

    for etiqueta, valor in (("persona", args.persona), ("sesion", args.sesion)):
        if not re.fullmatch(r"[A-Za-z0-9-]+(_[A-Za-z0-9-]+)*", valor):
            parser.error(f"--{etiqueta} '{valor}' no es válido: usa letras sin tildes ni ñ, "
                         "números, guiones o un guion bajo entre palabras (ej.: joaquin_b)")
    if args.cantidad < 1:
        parser.error("--cantidad debe ser 1 o mayor")
    return args


def elegir_camara(captura, indice: int, camaras: list[int], config):
    """Muestra la vista previa hasta que se pulse EMPEZAR.

    Devuelve (captura elegida, True) para empezar o (captura, False) para cancelar.
    """
    clics = []

    def al_hacer_clic(evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN:
            clics.append((x, y))

    cv2.setMouseCallback(VENTANA, al_hacer_clic)
    while True:
        correcto, cuadro = captura.read()
        if not correcto:
            cuadro = np.zeros((480, 640, 3), np.uint8)
        vista = cuadro.copy()
        alto, ancho = vista.shape[:2]
        empezar = ((ancho - 220) // 2, alto - 120, 220, 50)
        cajas = {camara: (10 + posicion * 124, alto - 55, 114, 40)
                 for posicion, camara in enumerate(camaras)}

        mensaje = "Elige la camara y pulsa EMPEZAR" if correcto else "Sin senal, elige otra camara"
        dibujar_texto(vista, mensaje, (10, 50), NEGRO if correcto else NARANJA)
        dibujar_boton(vista, empezar, "EMPEZAR", VERDE if correcto else GRIS)
        for camara, caja in cajas.items():
            dibujar_boton(vista, caja, f"Camara {camara}", NARANJA if camara == indice else GRIS)

        cv2.imshow(VENTANA, vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
            return captura, False

        elegida = next((c for c in camaras if tecla == ord(str(c))), None)
        pedir_inicio = tecla in (13, 32)
        while clics:
            punto = clics.pop(0)
            pedir_inicio = pedir_inicio or contiene(empezar, punto)
            elegida = next((c for c, caja in cajas.items() if contiene(caja, punto)), elegida)

        if elegida is not None and elegida != indice:
            try:
                nueva = abrir_camara(elegida, config)
            except SystemExit as error:
                print(error)
                continue
            captura.release()
            captura, indice = nueva, elegida
            print(f"Cámara seleccionada: {indice}")
        elif pedir_inicio and correcto:
            return captura, True


def mostrar(cuadro, mensaje: str, color) -> bool:
    """Muestra el cuadro con un mensaje. Devuelve False si se pide cancelar."""
    vista = cuadro.copy()   # el texto no debe quedar en la foto guardada
    dibujar_texto(vista, mensaje, (10, 50), color, escala=1.0)
    if color == VERDE:
        cv2.rectangle(vista, (0, 0), (vista.shape[1] - 1, vista.shape[0] - 1), VERDE, 12)
    cv2.imshow(VENTANA, vista)
    tecla = cv2.waitKey(1) & 0xFF
    return tecla not in (ord("q"), 27) and cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) >= 1


def leer_cuadro(captura):
    """Lee un cuadro de la cámara o termina si se pierde la señal."""
    correcto, cuadro = captura.read()
    if not correcto:
        raise SystemExit("Se perdió la señal de la cámara.")
    return cuadro


def main(argumentos=None):
    args = leer_argumentos(argumentos)
    config = cargar_configuracion()
    destino = ruta_proyecto("data/fotos") / f"{args.persona}_{args.sesion}_fotos"
    if any(destino.glob("*.jpg")):
        raise SystemExit(f"Ya hay fotos en {destino}. Usa otro --sesion, o borra esos archivos.")

    print("Buscando cámaras...")
    camaras = buscar_camaras()
    if not camaras:
        raise SystemExit("No se encontró ninguna cámara.")
    pedida = args.camara if args.camara is not None else config["camara"]["indice"]
    indice = pedida if pedida in camaras else camaras[0]
    captura = abrir_camara(indice, config)
    tomadas = 0
    try:
        cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
        print("Elige la cámara en la ventana y pulsa EMPEZAR.")
        captura, empezar = elegir_camara(captura, indice, camaras, config)
        if not empezar:
            return
        destino.mkdir(parents=True, exist_ok=True)

        print(f"Preparate. Empezamos en {CUENTA_REGRESIVA} segundos.")
        inicio = time.monotonic() + CUENTA_REGRESIVA
        while (falta := inicio - time.monotonic()) > 0:
            if not mostrar(leer_cuadro(captura), f"Empezamos en {int(falta) + 1}", NARANJA):
                return
        print(f"EMPEZANDO: {args.cantidad} fotos, una por segundo.")

        siguiente = time.monotonic()
        fin_aviso = 0.0
        while tomadas < args.cantidad or time.monotonic() < fin_aviso:
            cuadro = leer_cuadro(captura)
            ahora = time.monotonic()
            if tomadas < args.cantidad and ahora >= siguiente:
                guardar_jpg(destino / f"{args.persona}_{args.sesion}_{tomadas:04d}.jpg", cuadro)
                tomadas += 1
                siguiente += INTERVALO
                fin_aviso = ahora + AVISO_FOTO
                print(f"Foto {tomadas} de {args.cantidad} tomada")
            if ahora < fin_aviso:
                seguir = mostrar(cuadro, f"FOTO {tomadas} de {args.cantidad} tomada", VERDE)
            else:
                seguir = mostrar(cuadro, f"Fotos: {tomadas} de {args.cantidad}", NEGRO)
            if not seguir:
                return

        print("TERMINADO.")
        fin = time.monotonic() + AVISO_FINAL
        while time.monotonic() < fin:
            if not mostrar(leer_cuadro(captura), f"TERMINADO: {tomadas} fotos", VERDE):
                break
    finally:
        captura.release()
        cv2.destroyAllWindows()
        if tomadas < args.cantidad:
            print("Captura interrumpida.")
        print(f"Fotos guardadas: {tomadas}")
        print(f"Carpeta: {destino}")


if __name__ == "__main__":
    main()
