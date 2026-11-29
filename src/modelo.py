"""Arquitecturas preentrenadas y su ajuste para fine-tuning.

Sigue las secciones 6.1 y 6.2 del notebook de clase. Lo comparten el
entrenamiento y la aplicación, para reconstruir exactamente el mismo modelo.
"""

from torch import nn
from torchvision import models

ARQUITECTURAS = {
    # nombre: (constructor, pesos de ImageNet, atributo de la cabeza)
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, "fc"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT, "fc"),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT, "classifier"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT, "classifier"),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT, "classifier"),
}

# Últimos bloques convolucionales (se descongelan en fine-tuning parcial)
BLOQUE_FINAL = {
    "resnet18": lambda m: m.layer4,
    "resnet50": lambda m: m.layer4,
    "mobilenet_v3_large": lambda m: m.features[-4:],
    "efficientnet_b0": lambda m: m.features[-3:],
    "convnext_tiny": lambda m: m.features[-2:],
}

ESTRATEGIAS = ("feature_extraction", "partial", "full")


def construir_modelo(arch: str, num_clases: int, preentrenado: bool = True, dropout: float = 0.0):
    """Crea la arquitectura y reemplaza su cabeza por una de 'num_clases' salidas."""
    constructor, pesos, nombre_cabeza = ARQUITECTURAS[arch]
    modelo = constructor(weights=pesos if preentrenado else None)
    if nombre_cabeza == "fc":
        modelo.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(modelo.fc.in_features, num_clases))
    else:
        ultima = modelo.classifier[-1]
        modelo.classifier[-1] = nn.Linear(ultima.in_features, num_clases)
        if dropout > 0:
            modelo.classifier.insert(len(modelo.classifier) - 1, nn.Dropout(dropout))
    return modelo


def obtener_cabeza(modelo, arch: str):
    """Devuelve el módulo clasificador (la cabeza) del modelo."""
    return getattr(modelo, ARQUITECTURAS[arch][2])


def configurar_entrenables(modelo, arch: str, estrategia: str):
    """Congela o descongela parámetros según la estrategia elegida."""
    if estrategia not in ESTRATEGIAS:
        raise ValueError(f"Estrategia desconocida: {estrategia}. Opciones: {ESTRATEGIAS}")

    for parametro in modelo.parameters():
        parametro.requires_grad = estrategia == "full"

    if estrategia == "partial":
        for parametro in BLOQUE_FINAL[arch](modelo).parameters():
            parametro.requires_grad = True

    # La cabeza nueva siempre se entrena: sus pesos son aleatorios
    for parametro in obtener_cabeza(modelo, arch).parameters():
        parametro.requires_grad = True


def contar_parametros(modelo) -> tuple[int, int]:
    """Devuelve (parámetros totales, parámetros entrenables)."""
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables
