"""Divide las fotos de UNA sola sesión en bloques seguidos para train, val y test.

Ejemplo (desde la raíz del proyecto):
    python scripts/dividir_fotos.py --fotos data/fotos/ana_1_fotos --persona ana --sesion 1
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capturar_rostros import EXTENSIONES_FOTO, PARTICIONES, cuadros_de_fotos, guardar_jpg  # noqa: E402
from configuracion import cargar_configuracion, ruta_proyecto  # noqa: E402
from detector import DetectorRostros  # noqa: E402

PROPORCIONES = (0.70, 0.15, 0.15)   # train, val, test
LADO_MAXIMO = 512                   # los recortes más grandes se reducen


def calcular_bloques(total: int, separacion: int) -> list[range]:
    """Devuelve los índices de cada partición, en orden y con un tramo libre entre ellas."""
    utiles = total - 2 * separacion
    if utiles < 10:
        raise SystemExit(f"Hay muy pocas fotos ({total}) para dividirlas en tres bloques.")
    n_val = round(utiles * PROPORCIONES[1])
    n_test = round(utiles * PROPORCIONES[2])
    n_train = utiles - n_val - n_test
    inicio_val = n_train + separacion
    inicio_test = inicio_val + n_val + separacion
    return [range(n_train), range(inicio_val, inicio_val + n_val), range(inicio_test, total)]


def main(argumentos=None):
    parser = argparse.ArgumentParser(description="Divide las fotos de una sesión en tres bloques.")
    parser.add_argument("--fotos", type=Path, required=True, help="Carpeta con las fotos")
    parser.add_argument("--persona", required=True, help="Nombre de la persona")
    parser.add_argument("--sesion", required=True, help="Identificador de la sesión")
    parser.add_argument("--separacion", type=int, default=10, help="Fotos descartadas entre bloques")
    args = parser.parse_args(argumentos)

    config = cargar_configuracion()
    dataset = ruta_proyecto(config["datos"]["dataset"])
    existentes = [p for p in PARTICIONES if any((dataset / p / args.persona).glob("*.jpg"))]
    if existentes:
        raise SystemExit(f"'{args.persona}' ya tiene rostros en {', '.join(existentes)}. "
                         "Bórralos antes de volver a dividir.")

    if not args.fotos.is_dir():
        raise SystemExit(f"No existe la carpeta de fotos: {args.fotos}")
    total = sum(r.suffix.lower() in EXTENSIONES_FOTO for r in args.fotos.iterdir())
    bloques = calcular_bloques(total, args.separacion)
    guardados = [0, 0, 0]

    detector = DetectorRostros.desde_configuracion(config)
    try:
        # Las fotos llegan ordenadas por nombre, es decir, en orden de captura
        for i, foto in enumerate(cuadros_de_fotos(args.fotos)):
            n = next((k for k, bloque in enumerate(bloques) if i in bloque), None)
            if n is None:
                continue   # tramo descartado entre bloques
            cajas = detector.detectar(foto)
            if len(cajas) != 1:
                continue
            rostro = detector.recortar(foto, cajas[0])
            if rostro.shape[0] > LADO_MAXIMO:
                rostro = cv2.resize(rostro, (LADO_MAXIMO, LADO_MAXIMO), interpolation=cv2.INTER_AREA)
            destino = dataset / PARTICIONES[n] / args.persona
            destino.mkdir(parents=True, exist_ok=True)
            nombre = f"{args.persona}__{args.sesion}-bloque{n + 1}__{guardados[n]:05d}.jpg"
            guardar_jpg(destino / nombre, rostro)
            guardados[n] += 1
    finally:
        detector.cerrar()

    for particion, bloque, cantidad in zip(PARTICIONES, bloques, guardados):
        print(f"{args.persona:<12}{particion:<6}{cantidad:>4} rostros de {len(bloque)} fotos")


if __name__ == "__main__":
    main()
