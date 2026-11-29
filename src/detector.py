"""Detección y recorte de rostros con MediaPipe Face Detection.

Lo usan tanto la aplicación (app.py) como el script de captura del dataset
(scripts/capturar_rostros.py), para que el recorte sea idéntico en ambos casos.
"""

import cv2
import mediapipe as mp


class DetectorRostros:
    """Localiza los rostros de un fotograma y devuelve sus recortes."""

    def __init__(self, confianza_minima: float = 0.5, margen: float = 0.2,
                 alcance: int = 1, tamano_minimo: int = 40):
        self.margen = margen
        self.tamano_minimo = tamano_minimo
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=alcance, min_detection_confidence=confianza_minima)

    def detectar(self, fotograma) -> list[tuple[int, int, int, int]]:
        """Devuelve las cajas (x, y, ancho, alto) de los rostros de un fotograma BGR."""
        alto_img, ancho_img = fotograma.shape[:2]
        resultado = self._detector.process(cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB))

        cajas = []
        for deteccion in resultado.detections or []:
            relativa = deteccion.location_data.relative_bounding_box
            # MediaPipe da coordenadas entre 0 y 1; pueden salirse un poco de la imagen
            x0 = max(int(relativa.xmin * ancho_img), 0)
            y0 = max(int(relativa.ymin * alto_img), 0)
            x1 = min(int((relativa.xmin + relativa.width) * ancho_img), ancho_img)
            y1 = min(int((relativa.ymin + relativa.height) * alto_img), alto_img)
            ancho, alto = x1 - x0, y1 - y0
            if min(ancho, alto) >= self.tamano_minimo:
                cajas.append((x0, y0, ancho, alto))
        return cajas

    def recortar(self, fotograma, caja):
        """Recorta un rostro en un cuadrado centrado en la caja, con el margen configurado.

        El recorte es cuadrado para que el redimensionado no deforme el rostro.
        Si el cuadrado se sale de la imagen, se rellena repitiendo el borde.
        """
        x, y, ancho, alto = caja
        lado = int(round(max(ancho, alto) * (1 + 2 * self.margen)))
        x0 = x + ancho // 2 - lado // 2
        y0 = y + alto // 2 - lado // 2
        x1, y1 = x0 + lado, y0 + lado

        alto_img, ancho_img = fotograma.shape[:2]
        recorte = fotograma[max(y0, 0):min(y1, alto_img), max(x0, 0):min(x1, ancho_img)]
        return cv2.copyMakeBorder(
            recorte,
            top=max(-y0, 0), bottom=max(y1 - alto_img, 0),
            left=max(-x0, 0), right=max(x1 - ancho_img, 0),
            borderType=cv2.BORDER_REPLICATE)

    def cerrar(self):
        """Libera los recursos de MediaPipe."""
        self._detector.close()

    @classmethod
    def desde_configuracion(cls, config: dict) -> "DetectorRostros":
        """Crea el detector con los parámetros de la sección 'detector' de config.yaml."""
        return cls(**config["detector"])
