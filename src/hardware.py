"""Detección del hardware y menú de confirmación previo al entrenamiento."""

import os
import platform
import shutil
import subprocess

import torch

ANCHO = 62


def nombre_procesador() -> str:
    """Nombre comercial del procesador."""
    if platform.system() == "Windows":
        import winreg
        clave = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, clave) as registro:
            return winreg.QueryValueEx(registro, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def gpu_nvidia_del_sistema() -> str | None:
    """Nombre de la GPU NVIDIA según el controlador, aunque PyTorch no pueda usarla."""
    ejecutable = shutil.which("nvidia-smi")
    if ejecutable is None:
        return None
    try:
        salida = subprocess.run(
            [ejecutable, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return salida.splitlines()[0] if salida else None


def detectar_hardware() -> dict:
    """Reúne los datos del equipo y decide con qué dispositivo se entrenará."""
    info = {
        "procesador": nombre_procesador(),
        "hilos": os.cpu_count(),
        "pytorch": torch.__version__,
        "cuda_compilada": torch.version.cuda,   # None si PyTorch es la versión solo CPU
        "dispositivo": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    }
    if info["dispositivo"].type == "cuda":
        propiedades = torch.cuda.get_device_properties(0)
        info["gpu"] = propiedades.name
        info["memoria_gb"] = propiedades.total_memory / 1024 ** 3
        info["unidades"] = propiedades.multi_processor_count
        # En la arquitectura Ampere/Ada (capacidad 8.x) cada unidad tiene 128 núcleos CUDA
        info["nucleos"] = propiedades.multi_processor_count * 128 if propiedades.major == 8 else None
    else:
        info["gpu_sin_usar"] = gpu_nvidia_del_sistema()
    return info


def mostrar_hardware(info: dict):
    """Imprime el resumen del hardware detectado."""
    def fila(etiqueta, valor):
        print(f"  {etiqueta:<16}{valor}")

    print("\n" + "=" * ANCHO)
    print("  HARDWARE DE ENTRENAMIENTO")
    print("=" * ANCHO)
    fila("Procesador:", info["procesador"])
    fila("Hilos CPU:", info["hilos"])
    fila("PyTorch:", info["pytorch"])

    if info["dispositivo"].type == "cuda":
        fila("GPU detectada:", info["gpu"])
        fila("Memoria GPU:", f"{info['memoria_gb']:.1f} GB")
        fila("CUDA:", info["cuda_compilada"])
        if info["nucleos"]:
            fila("Núcleos CUDA:", f"{info['nucleos']} ({info['unidades']} unidades de cómputo)")
        else:
            fila("Unidades GPU:", info["unidades"])
        print("-" * ANCHO)
        print("  SE USARÁ: la GPU (CUDA) con precisión mixta")
    else:
        fila("GPU con CUDA:", "no disponible")
        print("-" * ANCHO)
        print("  SE USARÁ: solo el procesador (el entrenamiento será más lento)")
        if info["gpu_sin_usar"]:
            print(f"\n  Hay una {info['gpu_sin_usar']} que no se está usando.")
            if info["cuda_compilada"] is None:
                print("  PyTorch instalado es la versión sin CUDA. Para corregirlo:")
                print("  pip install -r requirements-cuda.txt")
            else:
                print("  Revisa o actualiza el controlador de NVIDIA.")
    print("=" * ANCHO)


def confirmar_entrenamiento() -> bool:
    """Muestra el menú y devuelve True si se elige continuar."""
    print("  [1] Continuar y entrenar con este hardware")
    print("  [2] Cancelar")
    while True:
        try:
            opcion = input("\nElige una opción (1/2): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if opcion in ("1", "2"):
            return opcion == "1"
        print("Opción no válida. Escribe 1 para continuar o 2 para cancelar.")
