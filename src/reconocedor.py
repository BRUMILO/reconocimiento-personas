"""Carga del modelo, preprocesamiento y predicción con umbral.

El preprocesamiento (tamaño, recorte y normalización) debe ser exactamente el
mismo que el de evaluación en notebooks/entrenamiento.ipynb.
"""

DESCONOCIDO = "Desconocido"


class Reconocedor:
    """Identifica a qué persona pertenece un recorte de rostro."""

    def __init__(self, ruta_modelo: str, umbral: float | None = None):
        self.ruta_modelo = ruta_modelo
        self.umbral = umbral

    def cargar_modelo(self):
        """Carga el state_dict, la arquitectura, las clases, el tamaño de entrada y el umbral."""
        raise NotImplementedError("Pendiente de implementar")

    def preprocesar(self, rostro):
        """Convierte un recorte de rostro en el tensor de entrada del modelo."""
        raise NotImplementedError("Pendiente de implementar")

    def predecir(self, rostro):
        """Devuelve (nombre, confianza); el nombre es DESCONOCIDO si no supera el umbral."""
        raise NotImplementedError("Pendiente de implementar")
