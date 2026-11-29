# Reconocimiento de personas en video en vivo

> Proyecto en construcción.

## Descripción

Aplicación que detecta los rostros del video de una cámara e identifica a qué integrante del equipo pertenece cada uno, o indica «Desconocido» si no está registrado. Usa un modelo preentrenado ajustado mediante fine-tuning y una ventana de OpenCV que muestra el video en vivo.

Asignatura: Análisis, Procesamiento y Aplicación de IA · Séptimo A · PUCE Sede Ambato  
Docente: Ing. Alex Mora Parra, Mgtr.

## Integrantes

- Emilio Jiménez
- Joaaquín Bermeo

## Arquitectura del sistema

Por cada fotograma del video:

1. **Captura:** lectura continua de la cámara web (OpenCV).
2. **Detección de rostros:** localización y recorte de cada cara (`src/detector.py`).
3. **Reconocimiento:** clasificación de cada recorte con el modelo ajustado (`src/reconocedor.py`).
4. **Visualización:** caja, nombre, confianza y FPS en una ventana de OpenCV (`src/app.py`).

## Estructura del proyecto

```
reconocimiento-personas/
├── README.md
├── requirements.txt
├── config.yaml             # parámetros configurables
├── .gitignore
├── notebooks/
│   └── entrenamiento.ipynb
├── src/
│   ├── detector.py         # detección y recorte de rostros
│   ├── reconocedor.py      # carga del modelo, preprocesamiento y predicción con umbral
│   └── app.py              # captura de video, visualización y FPS
├── scripts/
│   └── capturar_rostros.py # extracción de rostros desde video
├── models/                 # aquí se coloca el modelo descargado (no se sube)
└── data/                   # dataset local (no se sube)
    ├── videos/
    ├── dataset/            # train/ val/ test/, una carpeta por persona
    └── desconocidos/
```

## Modelo y resultados principales

_pendiente_

## Instalación y ejecución

Requisitos: Python 3.12 y una cámara web. Comandos para PowerShell, desde la raíz del proyecto:

1. Crear el entorno virtual:

   ```powershell
   py -3.12 -m venv .venv
   ```

2. Activarlo:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Instalar las dependencias:

   ```powershell
   pip install -r requirements.txt
   ```

4. Descargar el modelo (ver la siguiente sección).

5. Ejecutar la aplicación:

   ```powershell
   python src/app.py
   ```

## Modelo entrenado

El modelo no está en el repositorio. Descargar `modelo.pt` desde la carpeta de Drive compartida con el docente (_enlace pendiente_) y colocarlo en `models/modelo.pt`.

## Configuración

La ruta del modelo, el umbral, el índice de la cámara y los parámetros del detector se cambian en `config.yaml`.

## Video demostrativo

_enlace pendiente_

## Limitaciones conocidas

_pendiente_

## Nota de privacidad

Los rostros son datos biométricos, considerados datos sensibles por la Ley Orgánica de Protección de Datos Personales del Ecuador. Las imágenes se usan únicamente con fines académicos, con el consentimiento informado de cada persona, y se eliminarán al cierre del periodo. El dataset, el modelo entrenado y los consentimientos no se publican en este repositorio.
