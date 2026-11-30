"""Entrenamiento local del modelo de reconocimiento, con la GPU si está disponible.

Antes de empezar muestra el hardware detectado y pide confirmación.

Ejemplos (desde la raíz del proyecto):
    python scripts/entrenar.py
    python scripts/entrenar.py --arquitectura efficientnet_b0 --salida models/exp_efficientnet.pt

Los valores por defecto están en la sección 'entrenamiento' de config.yaml.
El conjunto de prueba (data/dataset/test) no se usa aquí: se evalúa una sola vez
en el notebook.
"""

import argparse
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from configuracion import cargar_configuracion, ruta_proyecto  # noqa: E402
from hardware import confirmar_entrenamiento, detectar_hardware, mostrar_hardware  # noqa: E402
from modelo import (ARQUITECTURAS, ESTRATEGIAS, configurar_entrenables,  # noqa: E402
                    construir_modelo, contar_parametros, obtener_cabeza)
from reconocedor import construir_transformaciones  # noqa: E402

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MINIMO_PERSONAS = 4
MINIMO_IMAGENES = 80
MINIMO_DESCONOCIDOS = 30


# ---------------------------------------------------------------- argumentos

def leer_argumentos(config: dict, argumentos=None):
    """Argumentos de línea de comandos; lo que no se indique sale de config.yaml."""
    base = config["entrenamiento"]
    parser = argparse.ArgumentParser(description="Entrena el modelo de reconocimiento.")
    parser.add_argument("--arquitectura", choices=ARQUITECTURAS, default=base["arquitectura"])
    parser.add_argument("--estrategia", choices=ESTRATEGIAS, default=base["estrategia"])
    parser.add_argument("--epocas", type=int, default=base["epocas"])
    parser.add_argument("--paciencia", type=int, default=base["paciencia"])
    parser.add_argument("--tamano-lote", type=int, default=base["tamano_lote"])
    parser.add_argument("--lr-cabeza", type=float, default=base["lr_cabeza"])
    parser.add_argument("--lr-backbone", type=float, default=base["lr_backbone"])
    parser.add_argument("--dropout", type=float, default=base["dropout"])
    parser.add_argument("--suavizado-etiquetas", type=float, default=base["suavizado_etiquetas"])
    parser.add_argument("--sin-aumentos", dest="aumentos", action="store_false", default=base["aumentos"])
    parser.add_argument("--brillo", type=float, default=base["brillo"],
                        help="Variación de brillo en el aumento de datos")
    parser.add_argument("--contraste", type=float, default=base["contraste"],
                        help="Variación de contraste en el aumento de datos")
    parser.add_argument("--datos", default=config["datos"]["dataset"], help="Carpeta con train/ y val/")
    parser.add_argument("--salida", default=config["modelo"]["ruta"], help="Archivo .pt a guardar")

    args = parser.parse_args(argumentos)
    # Parámetros que solo se cambian desde config.yaml
    for clave in ("tamano_imagen", "optimizador", "weight_decay", "scheduler", "momento_batchnorm",
                  "semilla", "trabajadores", "umbral_por_defecto"):
        setattr(args, clave, base[clave])
    return args


# ---------------------------------------------------------------- dataset

def listar_imagenes(carpeta: Path) -> list[Path]:
    """Todas las imágenes de una carpeta y sus subcarpetas."""
    return sorted(r for r in carpeta.rglob("*") if r.suffix.lower() in EXTENSIONES)


def contar_dataset(dataset: Path) -> dict:
    """Devuelve {particion: {persona: número de imágenes}}."""
    conteo = {}
    for particion in ("train", "val", "test"):
        carpeta = dataset / particion
        personas = sorted(c for c in carpeta.iterdir() if c.is_dir()) if carpeta.is_dir() else []
        conteo[particion] = {p.name: len(listar_imagenes(p)) for p in personas}
    return conteo


def sesiones_repetidas(dataset: Path) -> list[str]:
    """Busca sesiones de una persona presentes en más de una partición (fuga de datos)."""
    vistas = {}
    for particion in ("train", "val", "test"):
        for ruta in listar_imagenes(dataset / particion):
            partes = ruta.stem.split("__")   # persona__sesion__numero (capturar_rostros.py)
            if len(partes) == 3:
                vistas.setdefault((partes[0], partes[1]), set()).add(particion)
    return [f"{persona}, sesión {sesion}: {', '.join(sorted(p))}"
            for (persona, sesion), p in sorted(vistas.items()) if len(p) > 1]


def revisar_dataset(dataset: Path):
    """Muestra la tabla de imágenes y detiene el entrenamiento si el dataset no sirve."""
    conteo = contar_dataset(dataset)
    entrenamiento, validacion = conteo["train"], conteo["val"]
    personas = sorted(set().union(*conteo.values()))

    if not personas:
        raise SystemExit(f"\nTodavía no hay imágenes en {dataset}.\n"
                         "Primero extrae los rostros con scripts/capturar_rostros.py.")

    print(f"\nDataset: {dataset}")
    print(f"  {'persona':<20}{'train':>8}{'val':>8}{'test':>8}{'total':>8}")
    for persona in personas:
        cifras = [conteo[p].get(persona, 0) for p in ("train", "val", "test")]
        print(f"  {persona:<20}{cifras[0]:>8}{cifras[1]:>8}{cifras[2]:>8}{sum(cifras):>8}")

    problemas = []
    if len(entrenamiento) < 2:
        problemas.append("Se necesitan al menos 2 personas en train/.")
    for persona in personas:
        for nombre, particion in (("train", entrenamiento), ("val", validacion)):
            if not particion.get(persona):
                problemas.append(f"'{persona}' no tiene imágenes en {nombre}/.")
    problemas += [f"Sesión repetida entre particiones -> {s}" for s in sesiones_repetidas(dataset)]
    if problemas:
        raise SystemExit("\nNo se puede entrenar:\n  - " + "\n  - ".join(problemas))

    # Requisitos de la tarea: no impiden entrenar, pero conviene saberlo
    if any("-bloque" in ruta.stem for ruta in listar_imagenes(dataset)):
        print("  AVISO: hay particiones tomadas de bloques de una misma grabación; "
              "las métricas pueden ser optimistas.")
    if len(personas) < MINIMO_PERSONAS:
        print(f"  AVISO: la tarea pide al menos {MINIMO_PERSONAS} personas.")
    for persona in personas:
        total = sum(conteo[p].get(persona, 0) for p in conteo)
        if total < MINIMO_IMAGENES:
            print(f"  AVISO: '{persona}' tiene {total} imágenes; la tarea pide {MINIMO_IMAGENES}.")
        if not conteo["test"].get(persona):
            print(f"  AVISO: '{persona}' no tiene imágenes de prueba (test/).")


class ImagenesSueltas(Dataset):
    """Imágenes sin etiqueta (los rostros de personas desconocidas)."""

    def __init__(self, rutas, transformacion):
        self.rutas, self.transformacion = rutas, transformacion

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as imagen:
            return self.transformacion(imagen.convert("RGB")), -1


# ---------------------------------------------------------------- entrenamiento

def fijar_semilla(semilla: int):
    """Fija las fuentes de aleatoriedad para que los experimentos sean comparables."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def crear_optimizador(modelo, args):
    """Learning rate discriminativo: uno para la cabeza y otro menor para el backbone."""
    cabeza = [p for p in obtener_cabeza(modelo, args.arquitectura).parameters() if p.requires_grad]
    ids_cabeza = {id(p) for p in cabeza}
    backbone = [p for p in modelo.parameters() if p.requires_grad and id(p) not in ids_cabeza]

    grupos = [{"params": cabeza, "lr": args.lr_cabeza}]
    if backbone:
        grupos.append({"params": backbone, "lr": args.lr_backbone})

    if args.optimizador == "adamw":
        return torch.optim.AdamW(grupos, weight_decay=args.weight_decay)
    if args.optimizador == "sgd":
        return torch.optim.SGD(grupos, momentum=0.9, nesterov=True, weight_decay=args.weight_decay)
    raise ValueError(f"Optimizador desconocido: {args.optimizador}")


def crear_scheduler(optimizador, nombre: str, pasos: int):
    """Programa la evolución del learning rate."""
    if nombre == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizador, max_lr=[g["lr"] for g in optimizador.param_groups],
            total_steps=pasos, pct_start=0.2)
    if nombre == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=pasos)
    if nombre == "none":
        return None
    raise ValueError(f"Scheduler desconocido: {nombre}")


def ajustar_momento_batchnorm(modelo, momento: float | None):
    """Cambia el momento de las capas BatchNorm (None deja el del modelo original)."""
    if momento is None:
        return
    for modulo in modelo.modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
            modulo.momentum = momento


def congelar_batchnorm(modelo):
    """Las capas BatchNorm congeladas no deben actualizar sus estadísticas."""
    for modulo in modelo.modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in modulo.parameters()):
                modulo.eval()


def ejecutar_epoca(modelo, loader, criterio, dispositivo, optimizador=None, scheduler=None, escalador=None):
    """Recorre el loader una vez. Con optimizador entrena; sin él solo evalúa.

    Devuelve (pérdida media, exactitud).
    """
    entrenando = optimizador is not None
    modelo.train(entrenando)
    if entrenando:
        congelar_batchnorm(modelo)

    usar_gpu = dispositivo.type == "cuda"
    perdida_total, aciertos, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrenando):
        for x, y in loader:
            x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
            with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=usar_gpu):
                salida = modelo(x)
                perdida = criterio(salida, y)
            if entrenando:
                optimizador.zero_grad(set_to_none=True)
                escalador.scale(perdida).backward()
                escalador.step(optimizador)
                escalador.update()
                if scheduler is not None:
                    scheduler.step()
            perdida_total += perdida.item() * y.size(0)
            aciertos += (salida.argmax(1) == y).sum().item()
            total += y.size(0)
    return perdida_total / total, aciertos / total


def entrenar(modelo, loader_train, loader_val, args, dispositivo) -> dict:
    """Entrena con early stopping y deja cargados en el modelo los mejores pesos."""
    optimizador = crear_optimizador(modelo, args)
    scheduler = crear_scheduler(optimizador, args.scheduler, args.epocas * len(loader_train))
    criterio = nn.CrossEntropyLoss(label_smoothing=args.suavizado_etiquetas)
    escalador = torch.amp.GradScaler("cuda", enabled=dispositivo.type == "cuda")

    historial = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    mejor, mejores_pesos, sin_mejora = None, None, 0
    inicio = time.time()
    for epoca in range(1, args.epocas + 1):
        tl, ta = ejecutar_epoca(modelo, loader_train, criterio, dispositivo, optimizador, scheduler, escalador)
        vl, va = ejecutar_epoca(modelo, loader_val, criterio, dispositivo)
        for clave, valor in zip(historial, (tl, ta, vl, va)):
            historial[clave].append(valor)

        # Mejor = mayor exactitud en validación; si empatan, menor pérdida
        marca = (va, -vl)
        if mejor is None or marca > mejor:
            mejor, mejores_pesos, sin_mejora = marca, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
        print(f"  Época {epoca}/{args.epocas} | train loss {tl:.3f} acc {ta:.1%} | "
              f"val loss {vl:.3f} acc {va:.1%} | {time.time() - inicio:.0f}s")
        if args.paciencia and sin_mejora >= args.paciencia:
            print(f"  Early stopping: {args.paciencia} épocas sin mejorar")
            break

    modelo.load_state_dict(mejores_pesos)
    return historial


# ---------------------------------------------------------------- umbral

@torch.inference_mode()
def confianzas_maximas(modelo, loader, dispositivo) -> np.ndarray:
    """Probabilidad de la clase más probable para cada imagen."""
    modelo.eval()
    valores = [modelo(x.to(dispositivo)).softmax(1).max(1).values.cpu() for x, _ in loader]
    return torch.cat(valores).numpy()


def calibrar_umbral(registrados: np.ndarray, desconocidos: np.ndarray) -> tuple[float, float, float]:
    """Elige el umbral que minimiza el promedio de los dos tipos de error.

    Devuelve (umbral, registrados rechazados, desconocidos aceptados).
    """
    candidatos = np.round(np.arange(0.0, 1.0, 0.01), 2)
    rechazados = np.array([(registrados < u).mean() for u in candidatos])
    aceptados = np.array([(desconocidos >= u).mean() for u in candidatos])
    error = (rechazados + aceptados) / 2
    mejores = np.flatnonzero(np.isclose(error, error.min()))
    i = mejores[len(mejores) // 2]   # el centro de la zona óptima deja margen a ambos lados
    return float(candidatos[i]), float(rechazados[i]), float(aceptados[i])


# ---------------------------------------------------------------- principal

def main(argumentos=None):
    config = cargar_configuracion()
    args = leer_argumentos(config, argumentos)
    dataset = ruta_proyecto(args.datos)
    salida = ruta_proyecto(args.salida)

    info = detectar_hardware()
    mostrar_hardware(info)
    print(f"  Modelo: {args.arquitectura} | {args.estrategia} | máx. {args.epocas} épocas")
    print(f"  Se guardará en: {salida}" + (" (reemplaza el existente)" if salida.exists() else ""))
    print("-" * 62)
    if not confirmar_entrenamiento():
        print("Entrenamiento cancelado.")
        return

    revisar_dataset(dataset)
    fijar_semilla(args.semilla)
    dispositivo = info["dispositivo"]

    tf_train, tf_eval = construir_transformaciones(args.tamano_imagen, args.aumentos,
                                                   args.brillo, args.contraste)
    datos_train = datasets.ImageFolder(dataset / "train", transform=tf_train)
    datos_val = datasets.ImageFolder(dataset / "val", transform=tf_eval)
    opciones = dict(num_workers=args.trabajadores, pin_memory=dispositivo.type == "cuda",
                    persistent_workers=args.trabajadores > 0)
    loader_train = DataLoader(
        datos_train, batch_size=args.tamano_lote, shuffle=True,
        drop_last=len(datos_train) > 2 * args.tamano_lote, **opciones)
    loader_val = DataLoader(datos_val, batch_size=args.tamano_lote, shuffle=False, **opciones)

    modelo = construir_modelo(args.arquitectura, len(datos_train.classes), dropout=args.dropout)
    configurar_entrenables(modelo, args.arquitectura, args.estrategia)
    ajustar_momento_batchnorm(modelo, args.momento_batchnorm)
    modelo = modelo.to(dispositivo)
    total, entrenables = contar_parametros(modelo)
    print(f"\nParámetros: {total:,} en total, {entrenables:,} entrenables")
    print(f"Entrenando en: {dispositivo}\n")
    historial = entrenar(modelo, loader_train, loader_val, args, dispositivo)

    # Umbral de "Desconocido", calibrado con validación y rostros no registrados
    umbral = args.umbral_por_defecto
    rutas = listar_imagenes(ruta_proyecto(config["datos"]["desconocidos"]))
    if rutas:
        loader_desc = DataLoader(ImagenesSueltas(rutas, tf_eval), batch_size=args.tamano_lote)
        umbral, rechazados, aceptados = calibrar_umbral(
            confianzas_maximas(modelo, loader_val, dispositivo),
            confianzas_maximas(modelo, loader_desc, dispositivo))
        print(f"\nUmbral calibrado: {umbral:.2f} ({len(rutas)} rostros desconocidos)")
        print(f"  Registrados rechazados (validación): {rechazados:.1%}")
        print(f"  Desconocidos aceptados:              {aceptados:.1%}")
        if max(rechazados, aceptados) > 0.1:
            print("  AVISO: el umbral no separa bien registrados de desconocidos; revisa el dataset.")
        if len(rutas) < MINIMO_DESCONOCIDOS:
            print(f"  AVISO: la tarea pide al menos {MINIMO_DESCONOCIDOS} rostros desconocidos.")
    else:
        print(f"\nAVISO: no hay rostros desconocidos; se guarda el umbral por defecto {umbral:.2f}.")

    salida.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": args.arquitectura,
        "classes": datos_train.classes,
        "img_size": args.tamano_imagen,
        "dropout": args.dropout,
        "umbral": umbral,
        "margen": config["detector"]["margen"],
        "state_dict": {k: v.cpu() for k, v in modelo.state_dict().items()},
        "configuracion": dict(vars(args)),
        "historial": historial,
    }, salida)
    print(f"\nModelo guardado en {salida} ({salida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
