"""Carga del modelo, preprocesamiento y predicción con umbral.

El preprocesamiento (tamaño, recorte y normalización) se define aquí una sola
vez y lo usan tanto el entrenamiento como la aplicación.
"""

from pathlib import Path

import cv2
import torch
import torchvision.transforms as T
from PIL import Image

from modelo import construir_modelo

DESCONOCIDO = "Desconocido"

# Media y desviación de ImageNet, con las que se preentrenaron los modelos
MEDIA = [0.485, 0.456, 0.406]
DESVIACION = [0.229, 0.224, 0.225]


def construir_transformaciones(tamano: int = 224, aumentos: bool = True,
                               brillo: float = 0.3, contraste: float = 0.3):
    """Devuelve las transformaciones (entrenamiento, evaluación).

    La de evaluación es determinista: se usa en validación, prueba y en la aplicación.
    """
    redimension = int(round(tamano * 256 / 224))
    evaluacion = T.Compose([
        T.Resize(redimension),
        T.CenterCrop(tamano),
        T.ToTensor(),
        T.Normalize(MEDIA, DESVIACION),
    ])
    if not aumentos:
        return evaluacion, evaluacion
    entrenamiento = T.Compose([
        T.RandomResizedCrop(tamano, scale=(0.6, 1.0)),  # distintos encuadres del detector
        T.RandomHorizontalFlip(),                       # un rostro en espejo sigue siendo válido
        T.ColorJitter(brillo, contraste, 0.3),          # cambios de iluminación y de cámara
        T.RandomRotation(10),                           # inclinaciones leves de la cabeza
        T.ToTensor(),
        T.Normalize(MEDIA, DESVIACION),
    ])
    return entrenamiento, evaluacion


def elegir_dispositivo() -> torch.device:
    """Usa la GPU NVIDIA (CUDA) si está disponible; si no, el procesador."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Reconocedor:
    """Identifica a qué persona pertenece un recorte de rostro."""

    def __init__(self, ruta_modelo, umbral: float | None = None, dispositivo: torch.device | None = None):
        self.ruta_modelo = Path(ruta_modelo)
        self.umbral = umbral
        self.dispositivo = dispositivo or elegir_dispositivo()
        self.modelo = None
        self.clases: list[str] = []
        self.margen = None
        self._transformacion = None
        self.cargar_modelo()

    def cargar_modelo(self):
        """Carga el state_dict, la arquitectura, las clases, el tamaño de entrada y el umbral."""
        if not self.ruta_modelo.is_file():
            raise FileNotFoundError(f"No existe el modelo: {self.ruta_modelo}")
        # weights_only=True impide que el archivo ejecute código al cargarse
        guardado = torch.load(self.ruta_modelo, map_location=self.dispositivo, weights_only=True)

        self.clases = list(guardado["classes"])
        self.margen = guardado.get("margen")
        if self.umbral is None:
            self.umbral = guardado.get("umbral")
        if self.umbral is None:
            raise ValueError("El modelo no incluye un umbral: defínelo en config.yaml o con --umbral")

        modelo = construir_modelo(guardado["arch"], len(self.clases), preentrenado=False,
                                  dropout=guardado.get("dropout", 0.0))
        modelo.load_state_dict(guardado["state_dict"])
        self.modelo = modelo.to(self.dispositivo).eval()
        _, self._transformacion = construir_transformaciones(guardado["img_size"], aumentos=False)

    def preprocesar(self, rostro):
        """Convierte un recorte de rostro BGR (OpenCV) en el tensor de entrada del modelo."""
        imagen = Image.fromarray(cv2.cvtColor(rostro, cv2.COLOR_BGR2RGB))
        return self._transformacion(imagen)

    def predecir(self, rostro) -> tuple[str, float]:
        """Devuelve (nombre, confianza); el nombre es DESCONOCIDO si no supera el umbral."""
        return self.predecir_varios([rostro])[0]

    @torch.inference_mode()
    def predecir_varios(self, rostros) -> list[tuple[str, float]]:
        """Clasifica todos los rostros de un fotograma en un solo lote (más rápido)."""
        if not rostros:
            return []
        lote = torch.stack([self.preprocesar(r) for r in rostros]).to(self.dispositivo)
        confianzas, indices = self.modelo(lote).softmax(dim=1).max(dim=1)
        return [
            (self.clases[i] if c >= self.umbral else DESCONOCIDO, c)
            for c, i in zip(confianzas.tolist(), indices.tolist())
        ]
