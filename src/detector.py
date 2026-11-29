"""Detección y recorte de rostros.

Lo usan tanto la aplicación (app.py) como el script de captura del dataset
(scripts/capturar_rostros.py), para que el recorte sea idéntico en ambos casos.
"""


class DetectorRostros:
    """Localiza los rostros de un fotograma y devuelve sus recortes."""

    def __init__(self, confianza_minima: float = 0.5, margen: float = 0.2):
        self.confianza_minima = confianza_minima
        self.margen = margen

    def detectar(self, fotograma):
        """Devuelve la lista de cajas (x, y, ancho, alto) de los rostros del fotograma."""
        raise NotImplementedError("Pendiente de implementar")

    def recortar(self, fotograma, caja):
        """Recorta un rostro del fotograma aplicando el margen configurado."""
        raise NotImplementedError("Pendiente de implementar")
