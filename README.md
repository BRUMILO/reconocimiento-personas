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
├── requirements-cuda.txt   # PyTorch para tarjetas NVIDIA (opcional)
├── config.yaml             # parámetros configurables
├── .gitignore
├── notebooks/
│   ├── entrenamiento.ipynb
│   └── TL_CNN_Vision_Clase_1.ipynb  # notebook de clase usado como base
├── src/
│   ├── detector.py         # detección y recorte de rostros
│   ├── reconocedor.py      # carga del modelo, preprocesamiento y predicción con umbral
│   ├── app.py              # captura de video, FPS y controles
│   ├── interfaz.py         # panel lateral, etiquetas y ajuste a la ventana
│   ├── modelo.py           # arquitecturas y estrategias de congelado
│   ├── hardware.py         # detección de GPU y menú de entrenamiento
│   └── configuracion.py    # lectura de config.yaml
├── scripts/
│   ├── capturar_rostros.py # extracción de rostros desde video o fotos
│   └── entrenar.py         # entrenamiento local con GPU o CPU
├── models/                 # aquí se coloca el modelo (no se sube)
└── data/                   # dataset local (no se sube)
    ├── videos/
    ├── fotos/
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

3. Solo con tarjeta NVIDIA: instalar primero PyTorch con CUDA (descarga de unos 3,3 GB):

   ```powershell
   pip install -r requirements-cuda.txt
   ```

4. Instalar las dependencias:

   ```powershell
   pip install -r requirements.txt
   ```

5. Descargar el modelo (ver [Modelo entrenado](#modelo-entrenado)).

6. Ejecutar la aplicación (se cierra con la tecla `q` o `Esc`):

   ```powershell
   python src/app.py
   ```

   El panel lateral permite elegir el modelo y la cámara con un clic. También se puede usar la tecla del número de la cámara, `m` para cambiar de modelo, `h` para ocultar el panel y `f` para pantalla completa. Todos los archivos `.pt` de `models/` aparecen en la lista de modelos. Empieza con `models/modelo.pt` y, si no existe, con el primero de la lista. Sin ningún modelo, la aplicación solo detecta los rostros.

## Crear el dataset

Cada grabación es una sesión y va completa a una sola partición (`train`, `val` o `test`). Los videos se guardan en `data/videos/` y las fotos en `data/fotos/`.

Rostros de una persona registrada, desde un video:

```powershell
python scripts/capturar_rostros.py --video data/videos/ana_1.mp4 --persona ana --sesion 1 --particion train
```

Desde una carpeta de fotos:

```powershell
python scripts/capturar_rostros.py --fotos data/fotos/ana_fotos --persona ana --sesion 2 --particion val
```

Rostros de personas no registradas, para calibrar el umbral:

```powershell
python scripts/capturar_rostros.py --video data/videos/visitas.mp4 --desconocido --sesion 1
```

Los nombres se escriben sin tildes ni `ñ`. Con `--cada N` se analiza 1 de cada N cuadros (10 por defecto). Conviene revisar las imágenes y borrar las que no sean un rostro correcto.

### Dividir fotos

```powershell
python scripts/dividir_fotos.py --fotos data/fotos/ana_1_fotos --persona ana --sesion 1
```

## Entrenar

```powershell
python scripts/entrenar.py
```

El programa muestra el hardware detectado (GPU o procesador) y pregunta si continuar o cancelar. Usa las carpetas `train/` y `val/`, calibra el umbral con `data/desconocidos/` y guarda el modelo en `models/modelo.pt`. El conjunto `test/` no se usa en este paso.

Los parámetros están en la sección `entrenamiento` de `config.yaml` y varios se pueden cambiar al ejecutar:

```powershell
python scripts/entrenar.py --arquitectura efficientnet_b0 --salida models/exp_efficientnet.pt
```

### En Google Colab

1. Subir a Google Drive una carpeta `reconocimiento_personas` que contenga `dataset_combinado2/` (con `train/`, `val/` y `test/`) y `desconocidos/`.
2. Abrir `notebooks/entrenamiento.ipynb` en Colab y activar la GPU en "Entorno de ejecución", "Cambiar tipo de entorno de ejecución".
3. Ejecutar todas las celdas. El modelo queda en la misma carpeta de Drive como `modelo.pt`.

## Modelo entrenado

El modelo no está en el repositorio. Descargar `modelo.pt` desde la carpeta de Drive compartida con el docente (_enlace pendiente_) y colocarlo en `models/modelo.pt`.

## Configuración

La ruta del modelo, el umbral, la cámara, el detector y el entrenamiento se cambian en `config.yaml`. La aplicación también acepta `--modelo`, `--umbral`, `--camara` y `--video`.

## Video demostrativo

_enlace pendiente_

## Limitaciones conocidas

- Cada persona tiene una sola grabación, dividida en bloques consecutivos. Entrenamiento, validación y prueba comparten luz, fondo y ropa, así que las métricas pueden ser optimistas y el reconocimiento puede empeorar en otras condiciones.

## Nota de privacidad

Los rostros son datos biométricos, considerados datos sensibles por la Ley Orgánica de Protección de Datos Personales del Ecuador. Las imágenes se usan únicamente con fines académicos, con el consentimiento informado de cada persona, y se eliminarán al cierre del periodo. El dataset, el modelo entrenado y los consentimientos no se publican en este repositorio.
