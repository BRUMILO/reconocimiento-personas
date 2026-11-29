"""Extracción de rostros desde un video (o una carpeta de fotos) para armar el dataset.

Cada video es una sesión de grabación y va completo a una sola partición
(train, val o test), para no mezclar cuadros casi idénticos entre ellas.

Ejemplos (desde la raíz del proyecto):
    python scripts/capturar_rostros.py --video data/videos/ana_1.mp4 --persona ana --sesion 1 --particion train
    python scripts/capturar_rostros.py --fotos data/videos/ana_fotos --persona ana --sesion 2 --particion val
    python scripts/capturar_rostros.py --video data/videos/visitas.mp4 --desconocido --sesion 1
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from configuracion import cargar_configuracion, ruta_proyecto  # noqa: E402
from detector import DetectorRostros  # noqa: E402

PARTICIONES = ("train", "val", "test")
EXTENSIONES_FOTO = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def leer_argumentos(argumentos=None):
    """Define, lee y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Extrae rostros de un video o de fotos.")
    fuente = parser.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--video", type=Path, help="Video de entrada")
    fuente.add_argument("--fotos", type=Path, help="Carpeta con fotos de entrada")
    quien = parser.add_mutually_exclusive_group(required=True)
    quien.add_argument("--persona", help="Nombre de la persona registrada (carpeta de clase)")
    quien.add_argument("--desconocido", action="store_true",
                       help="Rostros de personas NO registradas (para calibrar el umbral)")
    parser.add_argument("--sesion", required=True, help="Identificador de la sesión de grabación")
    parser.add_argument("--particion", choices=PARTICIONES, help="Obligatoria con --persona")
    parser.add_argument("--cada", type=int, default=10,
                        help="En videos, analizar 1 de cada N cuadros (por defecto 10)")
    parser.add_argument("--maximo", type=int, help="Número máximo de rostros a guardar")
    args = parser.parse_args(argumentos)

    # Solo letras sin tilde, números y guiones: OpenCV falla con rutas no ASCII en Windows
    for etiqueta, valor in (("persona", args.persona), ("sesion", args.sesion)):
        if valor is not None and not re.fullmatch(r"[A-Za-z0-9-]+(_[A-Za-z0-9-]+)*", valor):
            parser.error(f"--{etiqueta} '{valor}' no es válido: usa letras sin tildes ni ñ, "
                         "números, guiones o un guion bajo entre palabras (ej.: joaquin_b)")
    if args.persona and not args.particion:
        parser.error("--particion es obligatoria con --persona")
    if args.desconocido and args.particion:
        parser.error("--particion no se usa con --desconocido")
    if args.cada < 1:
        parser.error("--cada debe ser 1 o mayor")
    return args


def cuadros_de_video(ruta: Path, cada: int):
    """Genera 1 de cada 'cada' cuadros de un video."""
    video = cv2.VideoCapture(str(ruta))
    if not video.isOpened():
        raise SystemExit(f"No se pudo abrir el video: {ruta}")
    try:
        indice = 0
        while True:
            correcto, cuadro = video.read()
            if not correcto:
                break
            if indice % cada == 0:
                yield cuadro
            indice += 1
    finally:
        video.release()


def cuadros_de_fotos(carpeta: Path):
    """Genera las fotos de una carpeta en formato BGR, respetando su orientación."""
    if not carpeta.is_dir():
        raise SystemExit(f"No existe la carpeta de fotos: {carpeta}")
    rutas = sorted(r for r in carpeta.iterdir() if r.suffix.lower() in EXTENSIONES_FOTO)
    if not rutas:
        raise SystemExit(f"No hay fotos {sorted(EXTENSIONES_FOTO)} en {carpeta}")
    for ruta in rutas:
        with Image.open(ruta) as foto:
            # Las fotos de celular guardan la rotación en sus metadatos (EXIF)
            rgb = ImageOps.exif_transpose(foto).convert("RGB")
        yield cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def comprobar_sesion(dataset: Path, persona: str, sesion: str, particion: str):
    """Impide que una misma sesión de una persona quede en dos particiones."""
    for otra in PARTICIONES:
        if otra != particion and any((dataset / otra / persona).glob(f"{persona}__{sesion}__*.jpg")):
            raise SystemExit(
                f"La sesión '{sesion}' de '{persona}' ya está en '{otra}'. Una sesión de grabación "
                "solo puede ir a una partición; usa otra grabación para esta.")


def guardar_jpg(ruta: Path, imagen):
    """Guarda una imagen BGR como JPG (funciona también con rutas con tildes)."""
    correcto, datos = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not correcto:
        raise SystemExit(f"No se pudo codificar la imagen: {ruta}")
    ruta.write_bytes(datos.tobytes())


def main(argumentos=None):
    """Recorre la fuente y guarda los rostros encontrados."""
    args = leer_argumentos(argumentos)
    config = cargar_configuracion()

    if args.desconocido:
        nombre = "desconocido"
        destino = ruta_proyecto(config["datos"]["desconocidos"])
    else:
        nombre = args.persona
        dataset = ruta_proyecto(config["datos"]["dataset"])
        comprobar_sesion(dataset, nombre, args.sesion, args.particion)
        destino = dataset / args.particion / nombre

    prefijo = f"{nombre}__{args.sesion}__"
    if any(destino.glob(f"{prefijo}*.jpg")):
        raise SystemExit(f"Ya hay rostros de la sesión '{args.sesion}' en {destino}. "
                         "Usa otro --sesion, o borra esos archivos si quieres repetirla.")

    cuadros = cuadros_de_video(args.video, args.cada) if args.video else cuadros_de_fotos(args.fotos)
    detector = DetectorRostros.desde_configuracion(config)
    guardados = revisados = sin_rostro = con_varios = 0
    try:
        for cuadro in cuadros:
            revisados += 1
            cajas = detector.detectar(cuadro)
            if not cajas:
                sin_rostro += 1
                continue
            # Si hay varias caras no se sabe cuál es la persona: se descarta el cuadro
            if len(cajas) > 1 and not args.desconocido:
                con_varios += 1
                continue
            for caja in cajas:
                if args.maximo is not None and guardados >= args.maximo:
                    break
                destino.mkdir(parents=True, exist_ok=True)
                guardar_jpg(destino / f"{prefijo}{guardados:05d}.jpg", detector.recortar(cuadro, caja))
                guardados += 1
            if args.maximo is not None and guardados >= args.maximo:
                break
    finally:
        detector.cerrar()

    print(f"Cuadros revisados:        {revisados}")
    print(f"Sin rostro:               {sin_rostro}")
    if not args.desconocido:
        print(f"Descartados (2+ rostros): {con_varios}")
    print(f"Rostros guardados:        {guardados}")
    print(f"Carpeta:                  {destino}")
    if guardados:
        print(f"Total en la carpeta:      {len(list(destino.glob('*.jpg')))}")
        print("Revisa las imágenes y borra las que no correspondan a un rostro correcto.")


if __name__ == "__main__":
    main()
