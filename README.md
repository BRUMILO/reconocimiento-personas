# Reconocimiento de personas en video en vivo

## Descripción

Aplicación que detecta los rostros del video de una cámara e identifica a qué persona registrada pertenece cada uno, o indica "Desconocido" si no está registrada. Usa un modelo preentrenado ajustado mediante fine-tuning y una ventana de OpenCV que muestra el video en vivo.

Asignatura: Análisis, Procesamiento y Aplicación de IA · Séptimo A · PUCE Sede Ambato
Docente: Ing. Alex Mora Parra, Mgtr.

## Integrantes

- Emilio Jiménez
- Joaquín Bermeo

## Arquitectura del sistema

Por cada fotograma del video:

1. **Captura:** lectura continua de la cámara web (OpenCV).
2. **Detección de rostros:** localización y recorte de cada cara (`src/detector.py`).
3. **Reconocimiento:** clasificación de cada recorte con el modelo ajustado (`src/reconocedor.py`).
4. **Visualización:** caja, nombre, confianza y FPS en una ventana de OpenCV (`src/app.py` y `src/interfaz.py`).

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
│   ├── tomar_fotos.py      # captura de fotos con la cámara
│   ├── capturar_rostros.py # extracción de rostros desde video o fotos
│   ├── dividir_fotos.py    # división de una grabación en bloques
│   └── entrenar.py         # entrenamiento local con GPU o CPU
├── models/                 # aquí se coloca el modelo
└── data/                   # dataset local
    ├── videos/
    ├── fotos/
    ├── dataset/            # train/ val/ test/, una carpeta por persona
    └── desconocidos/
```

## Modelo y resultados principales

El modelo final es MobileNetV3-Large preentrenado en ImageNet, con fine-tuning parcial y una cabeza nueva de 4 salidas (4 207 156 parámetros, de los cuales 3 414 668 se entrenan). Se eligió por su bajo costo, porque cada rostro de cada fotograma pasa por el modelo.

| Parámetro                     | Valor                                                                 |
| ------------------------------ | --------------------------------------------------------------------- |
| Entrada                        | 224 x 224 con la normalización de ImageNet                           |
| Aumento, solo en entrenamiento | Recorte aleatorio, espejo, brillo, contraste, saturación y rotación |
| Épocas                        | Máximo 20, con early stopping de paciencia 8                         |
| Learning rate                  | 0.0005 en la cabeza y 0.0003 en el backbone                           |
| Optimizador y scheduler        | AdamW (weight decay 0.0001) y OneCycle                                |
| Regularización                | Dropout 0.3 y label smoothing 0.1                                     |
| Tamaño de lote                | 32                                                                    |

Se usaron 4 personas registradas (613 imágenes de entrenamiento, 229 de validación y 231 de prueba) y 33 rostros de 6 personas no registradas.

### Experimentos en validación

| Experimento  | Qué cambia                                      | Exactitud | Pérdida |
| ------------ | ------------------------------------------------ | --------- | -------- |
| Base         | Línea base                                      | 99.6 %    | 0.368    |
| E1           | Solo se entrena la cabeza                        | 99.1 %    | 0.382    |
| E2           | Learning rate del backbone 0.001                 | 100 %     | 0.356    |
| E3           | Sin aumento de datos                             | 99.6 %    | 0.373    |
| E4           | EfficientNet-B0                                  | 100 %     | 0.368    |
| C1, el final | Más épocas, otros learning rate y más dropout | 100 %     | 0.356    |

C1 y E2 empatan en validación. Se eligió C1 por su comportamiento en las pruebas en vivo.

### Resultado final

| Medida                         | Valor                                                  |
| ------------------------------ | ------------------------------------------------------ |
| Personas confundidas en prueba | Ninguna en 231 imágenes                               |
| Umbral de "Desconocido"        | 0.80                                                   |
| Registrados rechazados         | 0.4 % en validación y 0.9 % en prueba                 |
| Desconocidos aceptados         | 0 de 33                                                |
| Velocidad de la aplicación    | Entre 25 y 30 FPS a 1280 x 720 con una RTX 3070 Laptop |

Estas cifras son optimistas por las razones descritas en [Limitaciones conocidas](#limitaciones-conocidas).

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
5. Descargar o entrenar un modelo.
6. Ejecutar la aplicación (se cierra con la tecla `q` o `Esc`):

   ```powershell
   python src/app.py
   ```

   El panel lateral permite elegir el modelo y la cámara con un clic. También se puede usar la tecla del número de la cámara, `m` para cambiar de modelo, `h` para ocultar el panel y `f` para pantalla completa. Todos los archivos `.pt` de `models/` aparecen en la lista de modelos. Empieza con `models/modelo.pt` y, si no existe, con el primero de la lista. Sin ningún modelo, la aplicación solo detecta los rostros.

## Crear el dataset

Los videos se guardan en `data/videos/` y las fotos en `data/fotos/`. Lo recomendado es que cada grabación sea una sesión y vaya completa a una sola partición (`train`, `val` o `test`).

Tomar fotos con la cámara, una por segundo:

```powershell
python scripts/tomar_fotos.py --persona ana --sesion 1 --cantidad 80
```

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

Cuando una sola grabación debe repartirse entre las tres particiones, sus fotos se dividen en bloques consecutivos (cerca de 70 %, 15 % y 15 %), dejando algunas fotos sin usar entre bloques.

```powershell
python scripts/dividir_fotos.py --fotos data/fotos/ana_1_fotos --persona ana --sesion 1
```

### Dataset del modelo final

Tres personas tienen dos grabaciones y una persona tiene una sola. Cada grabación se dividió en bloques y las particiones se reunieron en `data/dataset_combinado/`. En `train/` se tomó una de cada dos fotos de quienes tienen dos grabaciones, para que las cuatro personas tengan una cantidad parecida.

## Entrenar

El modelo final se entrena y evalúa en `notebooks/entrenamiento.ipynb`, que lo guarda en `models/modelo.pt`. También se puede entrenar desde un script:

```powershell
python scripts/entrenar.py
```

El programa muestra el hardware detectado (GPU o procesador) y pregunta si continuar o cancelar. Usa las carpetas `train/` y `val/` de `data/dataset/` (u otra indicada con `--datos`), calibra el umbral con `data/desconocidos/` y guarda el modelo en `models/modelo.pt`, reemplazando el que exista. El conjunto `test/` no se usa en este paso.

Los parámetros están en la sección `entrenamiento` de `config.yaml` y varios se pueden cambiar al ejecutar:

```powershell
python scripts/entrenar.py --arquitectura efficientnet_b0 --salida models/exp_efficientnet.pt
```

Para repetir la configuración final sin reemplazar el modelo del notebook:

```powershell
python scripts/entrenar.py --datos data/dataset_combinado2 --epocas 20 --paciencia 8 --lr-cabeza 0.0005 --lr-backbone 0.0003 --dropout 0.3 --salida models/prueba/modelo.pt
```

### En Google Colab

1. Subir a Google Drive una carpeta `reconocimiento_personas` que contenga `dataset_combinado2/` (con `train/`, `val/` y `test/`) y `desconocidos/`.
2. Abrir `notebooks/entrenamiento.ipynb` en Colab y activar la GPU en "Entorno de ejecución", "Cambiar tipo de entorno de ejecución".
3. Ejecutar todas las celdas. El modelo queda en la misma carpeta de Drive como `modelo.pt`.

## Configuración

La ruta del modelo, el umbral, la cámara, el detector y el entrenamiento se cambian en `config.yaml`. La aplicación también acepta `--modelo`, `--umbral`, `--camara` y `--video`.

## Limitaciones conocidas

- La división es por bloques dentro de cada grabación y no por sesiones distintas. Entrenamiento, validación y prueba comparten luz, fondo y ropa, así que las métricas son optimistas.
- El reconocimiento depende de que las condiciones se parezcan a las grabadas. En pruebas fuera del notebook, los modelos entrenados con una sola grabación por persona reconocieron entre 0 % y 6 % de las imágenes de una grabación nueva de la misma persona.
- Los datos tienen poca variedad. Las fotos de cada grabación se tomaron seguidas y comparten ropa, fondo y luz, así que muchas son casi iguales.
- Una persona tiene una sola grabación, y las grabaciones nuevas de las demás se hicieron en un mismo lugar.
- Grad-CAM muestra que en algunos casos el modelo se apoya en la ropa más que en el rostro.
- Las inclinaciones fuertes de la cabeza y la poca luz pueden hacer que una persona registrada aparezca como "Desconocido".
- El umbral se calibró y se evaluó con los mismos 33 rostros desconocidos, tomados con celular.
- No distingue un rostro real de una foto mostrada a la cámara.
- Para registrar a una persona nueva hay que entrenar de nuevo.

## Nota de privacidad

Los rostros son datos biométricos, considerados datos sensibles por la Ley Orgánica de Protección de Datos Personales del Ecuador. Las imágenes se usan únicamente con fines académicos, con el consentimiento informado de cada persona. El dataset, el modelo entrenado y los consentimientos no se publican en este repositorio.

## Declaración de uso de IA

Se utilizó el asistente de inteligencia artificial Claude Code (Anthropic, 2026) como herramienta de apoyo en el desarrollo del proyecto.

**Alcance de uso**

- **Código:** generación y revisión de la estructura del proyecto, los scripts, la aplicación (interfaz) y diseño base notebook notebook (con scripts).
- **Documentación:** README con corrección ortográfica y de estilo.
- **Sugerencias de mejora:** claridad, organización y calidad técnica del trabajo.

**Responsabilidad del equipo**

El equipo planteó el proyecto a partir de la tarea, recolectó las imágenes, probó la aplicación en vivo, decidió qué modelo usar y asume la responsabilidad del contenido presentado.
