"""Interfaz de la aplicación: video ajustado a la ventana, panel lateral y etiquetas.

Cada cuadro se compone sobre un lienzo del mismo tamaño que la ventana, así se ve
completo al maximizarla. El texto se genera con Pillow para poder usar tildes.
"""

import time
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reconocedor import DESCONOCIDO

# Colores en formato RGB
FONDO = (12, 14, 18)
PANEL = (22, 25, 31)
TARJETA = (32, 36, 45)
ENCIMA = (46, 52, 64)
BORDE = (45, 50, 62)
TEXTO = (236, 238, 242)
TENUE = (138, 146, 162)
ACENTO = (59, 130, 246)
ACENTO_TEXTO = (219, 234, 254)
VERDE = (22, 163, 74)
ROJO = (220, 38, 38)
AMBAR = (217, 119, 6)

# La primera fuente que exista en el equipo
FUENTES = {False: ("segoeui.ttf", "DejaVuSans.ttf"),
           True: ("seguisb.ttf", "DejaVuSans-Bold.ttf")}

ANCHO_PANEL = 300   # píxeles en una ventana de 720 de alto


@dataclass(frozen=True)
class Estado:
    """Datos que la interfaz muestra en cada cuadro."""

    fps: float
    dispositivo: str
    modelos: tuple[str, ...]
    modelo: str | None
    umbral: float | None
    camaras: tuple[int, ...]
    camara: int | None
    pantalla_completa: bool = False


@lru_cache(maxsize=None)
def fuente(tamano: int, negrita: bool = False):
    for nombre in FUENTES[negrita]:
        try:
            return ImageFont.truetype(nombre, tamano)
        except OSError:
            continue
    return ImageFont.load_default(tamano)


def bgr(color):
    return color[::-1]


def recortar_texto(texto: str, letra, ancho: int) -> str:
    """Acorta el texto con puntos suspensivos hasta que quepa en el ancho."""
    if letra.getlength(texto) <= ancho:
        return texto
    while texto and letra.getlength(texto + "…") > ancho:
        texto = texto[:-1]
    return texto + "…"


@lru_cache(maxsize=512)
def pastilla(texto: str, fondo, tamano: int, opacidad: int = 255) -> np.ndarray:
    """Etiqueta redondeada con texto, como imagen BGRA lista para pegar."""
    letra = fuente(tamano, True)
    margen = round(tamano * 0.6)
    ancho, alto = round(letra.getlength(texto)) + 2 * margen, round(tamano * 1.75)
    imagen = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    dibujo = ImageDraw.Draw(imagen)
    dibujo.rounded_rectangle((0, 0, ancho - 1, alto - 1), radius=alto // 4, fill=(*fondo, opacidad))
    dibujo.text((margen, alto / 2), texto, font=letra, fill=(*TEXTO, 255), anchor="lm")
    return np.array(imagen)[:, :, [2, 1, 0, 3]]


def pegar(lienzo: np.ndarray, imagen: np.ndarray, x: int, y: int):
    """Pega una imagen BGRA sobre el lienzo respetando la transparencia y los bordes."""
    alto, ancho = imagen.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + ancho, lienzo.shape[1]), min(y + alto, lienzo.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    parte = imagen[y0 - y:y1 - y, x0 - x:x1 - x]
    alfa = parte[:, :, 3:].astype(np.uint16)
    zona = lienzo[y0:y1, x0:x1]
    zona[:] = ((parte[:, :, :3] * alfa + zona * (255 - alfa) + 127) // 255).astype(np.uint8)


def dibujar_rostro(lienzo, caja, texto: str, color, escala: float, limite_superior: int):
    """Caja del rostro con las esquinas resaltadas y su etiqueta."""
    x0, y0, x1, y1 = caja
    tono = bgr(color)
    grosor = max(round(4 * escala), 3)
    largo = max(min(x1 - x0, y1 - y0) // 5, 8)
    cv2.rectangle(lienzo, (x0, y0), (x1, y1), tono, 1, cv2.LINE_AA)
    for x, dx in ((x0, 1), (x1, -1)):
        for y, dy in ((y0, 1), (y1, -1)):
            cv2.line(lienzo, (x, y), (x + dx * largo, y), tono, grosor, cv2.LINE_AA)
            cv2.line(lienzo, (x, y), (x, y + dy * largo), tono, grosor, cv2.LINE_AA)

    etiqueta = pastilla(texto, color, round(18 * escala))
    arriba = y0 - etiqueta.shape[0] - grosor
    if arriba < limite_superior:
        arriba = y0 + grosor   # sin espacio encima: va dentro de la caja
    pegar(lienzo, etiqueta, min(x0, lienzo.shape[1] - etiqueta.shape[1]), arriba)


class Interfaz:
    """Compone la ventana y traduce los clics en acciones."""

    def __init__(self):
        self.panel_visible = True
        self._primera_fila = 0        # desplazamiento de la lista de modelos
        self._modelo_visto = None
        self._zonas = []              # (x0, y0, x1, y1, acción, valor)
        self._raton = (-1, -1)
        self._aviso = ("", 0.0)
        self._fps = (0.0, 0.0)        # (valor mostrado, momento en que cambió)
        self._panel_guardado = None   # (clave, imagen, zonas)

    # ------------------------------------------------------------ eventos

    def alternar_panel(self):
        self.panel_visible = not self.panel_visible

    def avisar(self, texto: str, segundos: float = 3.0):
        """Muestra un mensaje temporal sobre el video."""
        self._aviso = (texto, time.monotonic() + segundos)

    def mover_raton(self, punto):
        self._raton = punto

    def desplazar(self, filas: int):
        """Recorre la lista de modelos cuando no cabe completa."""
        self._primera_fila = max(self._primera_fila + filas, 0)

    def accion(self, punto):
        """Devuelve (acción, valor) del botón que está en el punto, o None."""
        for x0, y0, x1, y1, accion, valor in self._zonas:
            if x0 <= punto[0] < x1 and y0 <= punto[1] < y1:
                return accion, valor
        return None

    # ------------------------------------------------------------ composición

    def componer(self, ancho: int, alto: int, fotograma, rostros, estado: Estado) -> np.ndarray:
        """Devuelve la imagen completa de la ventana.

        'rostros' es una lista de ((x, y, ancho, alto), nombre, confianza) en las
        coordenadas del fotograma. Sin fotograma se avisa de que no hay señal.
        """
        ahora = time.monotonic()
        if ahora - self._fps[1] >= 0.5 or self._fps[0] == 0:
            self._fps = (estado.fps, ahora)   # un número que cambia sin parar no se lee

        escala = max(0.75, min(alto / 720, ancho / 1200, 1.6))
        ancho_panel = min(round(ANCHO_PANEL * escala), ancho * 45 // 100) if self.panel_visible else 0
        ancho_video = ancho - ancho_panel
        lienzo = np.full((alto, ancho, 3), bgr(FONDO), np.uint8)
        self._zonas = []

        self._dibujar_video(lienzo, ancho_video, fotograma, rostros, estado, escala)
        if self.panel_visible:
            imagen, zonas = self._panel(ancho_panel, alto, estado, escala, ancho_video)
            lienzo[:, ancho_video:] = imagen
            self._zonas += [(x0 + ancho_video, y0, x1 + ancho_video, y1, a, v)
                            for x0, y0, x1, y1, a, v in zonas]
        else:
            boton = pastilla("Mostrar panel (H)", TARJETA, round(16 * escala), 220)
            x, y = ancho - boton.shape[1] - round(16 * escala), round(16 * escala)
            pegar(lienzo, boton, x, y)
            self._zonas.append((x, y, x + boton.shape[1], y + boton.shape[0], "panel", None))

        texto, hasta = self._aviso
        if ahora < hasta:
            mensaje = pastilla(texto, AMBAR, round(18 * escala), 235)
            pegar(lienzo, mensaje, (ancho_video - mensaje.shape[1]) // 2,
                  alto - mensaje.shape[0] - round(28 * escala))
        return lienzo

    def _dibujar_video(self, lienzo, ancho_video, fotograma, rostros, estado, escala):
        alto = lienzo.shape[0]
        if fotograma is None:
            for texto, desfase, color in (("Sin señal de la cámara", -24, TARJETA),
                                          ("Elige otra cámara", 24, ACENTO)):
                mensaje = pastilla(texto, color, round(20 * escala))
                pegar(lienzo, mensaje, (ancho_video - mensaje.shape[1]) // 2,
                      alto // 2 + round(desfase * escala) - mensaje.shape[0] // 2)
            return

        # El video ocupa todo el espacio posible sin deformarse
        margen = round(10 * escala)
        alto_cuadro, ancho_cuadro = fotograma.shape[:2]
        factor = min((ancho_video - 2 * margen) / ancho_cuadro, (alto - 2 * margen) / alto_cuadro)
        nuevo = (max(int(ancho_cuadro * factor), 1), max(int(alto_cuadro * factor), 1))
        x0, y0 = (ancho_video - nuevo[0]) // 2, (alto - nuevo[1]) // 2
        metodo = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
        lienzo[y0:y0 + nuevo[1], x0:x0 + nuevo[0]] = cv2.resize(fotograma, nuevo, interpolation=metodo)

        for (x, y, w, h), nombre, confianza in rostros:
            caja = (x0 + int(x * factor), y0 + int(y * factor),
                    x0 + int((x + w) * factor), y0 + int((y + h) * factor))
            if confianza is None:
                texto, color = nombre, AMBAR
            else:
                texto = f"{nombre.capitalize()}  {confianza:.0%}"
                color = ROJO if nombre == DESCONOCIDO else VERDE
            dibujar_rostro(lienzo, caja, texto, color, escala, y0)

        # Los FPS siempre se ven sobre el video, con o sin panel
        marca = f"{self._fps[0]:.1f} FPS"
        if not self.panel_visible and estado.modelo is not None:
            marca += f"   ·   {estado.modelo.replace('_', ' ')}   ·   umbral {estado.umbral:.2f}"
        pegar(lienzo, pastilla(marca, FONDO, round(16 * escala), 190), x0 + margen, y0 + margen)

    # ------------------------------------------------------------ panel

    def _panel(self, ancho, alto, estado, escala, origen_x):
        """Dibuja el panel lateral. Solo se vuelve a generar cuando algo cambia."""
        if estado.modelo != self._modelo_visto:
            mostrar_activo = True
            self._modelo_visto = estado.modelo
        else:
            mostrar_activo = False
        raton = (self._raton[0] - origen_x, self._raton[1])
        encima = None
        if self._panel_guardado:
            encima = next((i for i, (x0, y0, x1, y1, *_) in enumerate(self._panel_guardado[2])
                           if x0 <= raton[0] < x1 and y0 <= raton[1] < y1), None)
        clave = (ancho, alto, round(self._fps[0], 1), estado.dispositivo, estado.modelos, estado.modelo,
                 estado.umbral, estado.camaras, estado.camara, estado.pantalla_completa,
                 self._primera_fila, encima)
        if self._panel_guardado and self._panel_guardado[0] == clave and not mostrar_activo:
            return self._panel_guardado[1], self._panel_guardado[2]

        def e(valor):
            return round(valor * escala)

        imagen = Image.new("RGB", (ancho, alto), PANEL)
        dibujo = ImageDraw.Draw(imagen)
        zonas = []
        margen = e(18)
        derecha = ancho - margen
        util = derecha - margen

        def texto(x, y, contenido, tamano, color=TEXTO, negrita=False, ancla="la"):
            dibujo.text((x, y), contenido, font=fuente(e(tamano), negrita), fill=color, anchor=ancla)

        def boton(caja, contenido, accion, valor=None, activo=False, tamano=14, ancla="mm"):
            x0, y0, x1, y1 = caja
            sobre = x0 <= raton[0] < x1 and y0 <= raton[1] < y1
            color = ACENTO if activo else ENCIMA if sobre else TARJETA
            dibujo.rounded_rectangle((x0, y0, x1 - 1, y1 - 1), radius=e(8), fill=color)
            letra = fuente(e(tamano), activo)
            espacio = x1 - x0 - e(20)
            if ancla == "mm":
                punto = ((x0 + x1) / 2, (y0 + y1) / 2)
            else:
                punto = (x0 + e(12), (y0 + y1) / 2)
                espacio -= e(44) if activo else 0
            dibujo.text(punto, recortar_texto(contenido, letra, espacio), font=letra, fill=TEXTO, anchor=ancla)
            zonas.append((x0, y0, x1, y1, accion, valor))

        dibujo.line((0, 0, 0, alto), fill=BORDE)
        y = margen
        titulo = fuente(e(18), True)
        dibujo.text((margen, y), recortar_texto("Reconocimiento facial", titulo, util),
                    font=titulo, fill=TEXTO)
        y += e(36)

        # Tarjeta de rendimiento
        dibujo.rounded_rectangle((margen, y, derecha, y + e(62)), radius=e(10), fill=TARJETA)
        texto(margen + e(14), y + e(31), f"{self._fps[0]:.1f}", 30, negrita=True, ancla="lm")
        ancho_numero = fuente(e(30), True).getlength(f"{self._fps[0]:.1f}")
        texto(margen + e(20) + ancho_numero, y + e(35), "FPS", 13, TENUE, ancla="lm")
        texto(derecha - e(14), y + e(31), estado.dispositivo, 14, ACENTO_TEXTO, True, "rm")
        y += e(62) + e(18)

        # Alto que se reserva abajo para las cámaras y los botones de la ventana
        filas_camara = max((len(estado.camaras) + 2) // 3, 1)
        alto_pie = e(24) + filas_camara * e(42) + e(14) + 2 * e(42) + e(26) + margen

        texto(margen, y, "MODELO", 12, TENUE, True)
        y += e(22)
        alto_fila = e(40)
        disponible = alto - alto_pie - y
        total = len(estado.modelos)
        visibles = max(disponible // alto_fila, 1)
        if total > visibles:
            visibles = max((disponible - e(26)) // alto_fila, 1)   # sitio para las flechas
        if mostrar_activo and estado.modelo in estado.modelos:
            posicion = estado.modelos.index(estado.modelo)
            self._primera_fila = min(max(self._primera_fila, posicion - visibles + 1), posicion)
        self._primera_fila = min(self._primera_fila, max(total - visibles, 0))
        primera = self._primera_fila

        if not total:
            texto(margen, y + e(8), "No hay modelos en models/", 14, TENUE)
        for nombre in estado.modelos[primera:primera + visibles]:
            activo = nombre == estado.modelo
            caja = (margen, y, derecha, y + alto_fila - e(6))
            boton(caja, nombre.replace("_", " "), "modelo", nombre, activo, 14, "lm")
            if activo and estado.umbral is not None:
                texto(derecha - e(12), (caja[1] + caja[3]) / 2, f"{estado.umbral:.2f}", 13,
                      ACENTO_TEXTO, True, "rm")
            y += alto_fila
        if total > visibles:
            mitad = margen + util // 2
            ocultos_arriba, ocultos_abajo = primera, total - primera - visibles
            boton((margen, y, mitad - e(3), y + e(24)), f"▲  {ocultos_arriba}", "desplazar", -1, tamano=12)
            boton((mitad + e(3), y, derecha, y + e(24)), f"▼  {ocultos_abajo}", "desplazar", 1, tamano=12)

        # Pie: cámaras y opciones de la ventana
        y = alto - alto_pie
        texto(margen, y, "CÁMARA", 12, TENUE, True)
        y += e(24)
        if estado.camaras:
            separacion = e(6)
            ancho_chip = (util - 2 * separacion) // 3
            for i, camara in enumerate(estado.camaras):
                x = margen + (i % 3) * (ancho_chip + separacion)
                arriba = y + (i // 3) * e(42)
                boton((x, arriba, x + ancho_chip, arriba + e(36)), f"Cámara {camara}", "camara", camara,
                      camara == estado.camara, 13)
        else:
            texto(margen, y + e(8), "Archivo de video", 14, TENUE)
        y += filas_camara * e(42) + e(14)

        completa = "Salir de pantalla completa" if estado.pantalla_completa else "Pantalla completa"
        boton((margen, y, derecha, y + e(36)), f"{completa}  (F)", "pantalla", tamano=13)
        y += e(42)
        boton((margen, y, derecha, y + e(36)), "Ocultar panel  (H)", "panel", tamano=13)
        y += e(42)
        texto(ancho / 2, y + e(10), "M  cambia de modelo   ·   Q  salir", 12, TENUE, ancla="mm")

        resultado = np.array(imagen)[:, :, ::-1]
        self._panel_guardado = (clave, resultado, zonas)
        return resultado, zonas
