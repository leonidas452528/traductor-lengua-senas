# Traductor de lengua de señas (alfabeto ASL) en tiempo real

Proyecto final de **Introducción a la Inteligencia Artificial** (Ingeniería de Sistemas, Universidad Libre, Cali). Reconoce el alfabeto dactilológico con la cámara web usando dos enfoques:

- **Ruta A: CNN sobre imágenes** (dataset Sign Language MNIST), exportada a TensorFlow Lite.
- **Ruta B: MLP sobre puntos de la mano**: MediaPipe Hands extrae 21 landmarks y una red densa los clasifica.

| Curvas de entrenamiento (CNN) | Matriz de confusión |
|---|---|
| ![curvas](figuras/04_curvas_cnn.png) | ![confusión](figuras/05_matriz_confusion.png) |

## Contenido
- `laboratorio_senas.ipynb`: preparación de datos, aumento, entrenamiento y evaluación (basado en la guía del curso).
- `app_traductor_senas.py`: aplicación con ventana de OpenCV que traduce en vivo desde la cámara.
- `modelos/`: modelos entrenados (`.keras` y `.tflite`) y sus clases.
- `environment.yml`: entorno de Anaconda con **versiones fijadas**. Durante el proyecto encontré y documenté 3 incompatibilidades reales: mediapipe ≥ 1.0 eliminó `mp.solutions.hands`, numpy 2 y protobuf no son compatibles con TensorFlow, y TF 2.16.1 falla al exportar a TFLite con BatchNormalization.
- `evidencia_validacion/`: *smoke tests* de las dos rutas.

## Cómo correrlo
```bash
conda env create -f environment.yml
conda activate senas
python app_traductor_senas.py
```
Los datasets no se incluyen por tamaño; se descargan de Kaggle (`sign-language-mnist` y `asl-alphabet`).

**Tecnologías:** Python, TensorFlow/Keras, TensorFlow Lite, MediaPipe, OpenCV, pandas, Jupyter, Anaconda.
