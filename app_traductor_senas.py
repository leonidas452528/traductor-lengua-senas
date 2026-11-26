"""
app_traductor_senas.py
-----------------------
Aplicacion final del laboratorio "Traductor de Lenguaje de Senas".

Toma el modelo de produccion (MLP sobre puntos clave de la mano, Parte B del
notebook laboratorio_senas.ipynb), lo conecta a la camara web y traduce el
deletreo dactilologico del alfabeto ASL a texto y voz en tiempo real.

Este script es la version "de terminal" de las celdas 28, 40, 42 y 44 del
notebook: se extrajo para poder ejecutarse fuera de Jupyter, porque en
Jupyter la ventana de OpenCV puede quedarse congelada al cerrarla (ver
seccion 11, "Problemas frecuentes", de la guia del proyecto).

Uso (con el entorno de Anaconda activado):

    conda activate senas
    python app_traductor_senas.py                    # camara por defecto (0)
    python app_traductor_senas.py --camara 1 --umbral 0.85
    python app_traductor_senas.py --capturar          # modo captura de datos propios (seccion 18)

Teclas durante la traduccion en vivo:
    q o ESC   salir
    c         limpiar el texto acumulado
    v         leer el texto en voz alta
    espacio   insertar un espacio manualmente

Requiere que ya existan (generados por el notebook, seccion 14/15):
    modelos/mlp_puntos.keras
    modelos/clases_puntos.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter, deque

import cv2
import numpy as np
import pandas as pd

DIR_SAL = pathlib.Path("modelos")
RAIZ = pathlib.Path("datos")

RUTA_TASK = DIR_SAL / "hand_landmarker.task"
URL_TASK = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


# ---------------------------------------------------------------------------
# Deteccion y normalizacion de puntos clave de la mano (celda 28 del notebook)
# ---------------------------------------------------------------------------
class DetectorManos:
    """Envoltorio que funciona con la API nueva (mediapipe.tasks) y con la
    antigua (mp.solutions.hands), porque las versiones recientes de MediaPipe
    eliminaron la segunda."""

    def __init__(self, max_manos=1, confianza=0.6, modo_video=False):
        import mediapipe as mp

        self._mp = mp
        self.api = None
        try:  # --- Intento 1: API antigua ---
            self._sol = mp.solutions.hands
            self._det = self._sol.Hands(
                static_image_mode=not modo_video,
                max_num_hands=max_manos,
                min_detection_confidence=confianza,
                min_tracking_confidence=confianza,
            )
            self.api = "solutions"
        except AttributeError:  # --- Intento 2: API nueva ---
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision
            import urllib.request

            if not RUTA_TASK.exists():
                print("Descargando hand_landmarker.task ...")
                RUTA_TASK.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(URL_TASK, RUTA_TASK)
            opciones = vision.HandLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(RUTA_TASK)),
                running_mode=vision.RunningMode.VIDEO if modo_video else vision.RunningMode.IMAGE,
                num_hands=max_manos,
                min_hand_detection_confidence=confianza,
            )
            self._det = vision.HandLandmarker.create_from_options(opciones)
            self._modo_video = modo_video
            self.api = "tasks"
        print(f"DetectorManos usando la API: {self.api}")

    def detectar(self, imagen_bgr, marca_tiempo_ms=0):
        """Devuelve (lista_de_21_puntos_xy, es_mano_izquierda) o (None, None)."""
        rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

        if self.api == "solutions":
            res = self._det.process(rgb)
            if not res.multi_hand_landmarks:
                return None, None
            puntos = [(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark]
            izquierda = res.multi_handedness[0].classification[0].label == "Left"
            return puntos, izquierda

        imagen_mp = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = (
            self._det.detect_for_video(imagen_mp, int(marca_tiempo_ms))
            if self._modo_video
            else self._det.detect(imagen_mp)
        )
        if not res.hand_landmarks:
            return None, None
        puntos = [(p.x, p.y) for p in res.hand_landmarks[0]]
        izquierda = res.handedness[0][0].category_name == "Left"
        return puntos, izquierda


def normalizar_puntos(puntos, es_izquierda=False):
    """21 puntos (x,y) -> vector de 42 numeros invariante a posicion, escala y mano."""
    a = np.array(puntos, dtype="float32")  # (21, 2)
    a = a - a[0]  # 1) origen en la muneca
    maximo = np.abs(a).max()
    if maximo > 0:
        a = a / maximo  # 2) escala unitaria
    if es_izquierda:
        a[:, 0] = -a[:, 0]  # 3) espejo para la mano izquierda
    return a.flatten()  # (42,)


# ---------------------------------------------------------------------------
# Interfaz y voz en espanol
# ---------------------------------------------------------------------------
# El modelo se entrena con las clases en ingles (A-Z, SPACE, DELETE, NOTHING)
# porque asi vienen las carpetas del dataset ASL Alphabet de Kaggle (seccion 4
# de la guia): el alfabeto que se reconoce sigue siendo el deletreo
# dactilologico ASL, tal como pide el laboratorio. Lo unico que cambia aqui es
# lo que el USUARIO ve y escucha: la etiqueta en pantalla y la voz hablan en
# espanol, sin tocar las clases con las que se entreno el modelo.
ETIQUETAS_VISIBLES = {
    "SPACE": "ESPACIO",
    "DELETE": "BORRAR",
    "NOTHING": "(nada)",
    None: "-",
}


def etiqueta_visible(letra):
    """Traduce la clase cruda del modelo (en ingles) a lo que se muestra en pantalla."""
    return ETIQUETAS_VISIBLES.get(letra, letra)


def _iniciar_voz_en_espanol(velocidad=150):
    """Inicializa pyttsx3 e intenta seleccionar una voz en espanol instalada
    en el sistema operativo (Windows/macOS suelen traer una; en Linux depende
    de las voces de espeak-ng instaladas). Si no encuentra ninguna, sigue
    funcionando con la voz por defecto."""
    try:
        import pyttsx3
    except Exception:
        print("pyttsx3 no disponible: la sintesis de voz quedara desactivada.")
        return None

    try:
        voz = pyttsx3.init()
        voz.setProperty("rate", velocidad)
    except Exception as e:
        print(f"No se pudo iniciar pyttsx3 ({e}): la sintesis de voz quedara desactivada.")
        return None

    try:
        for v in voz.getProperty("voices"):
            idioma = " ".join(str(x) for x in (getattr(v, "languages", None) or [])).lower()
            nombre = (v.name or "").lower()
            if "es" in idioma or "spanish" in nombre or "español" in nombre or "espanol" in nombre:
                voz.setProperty("voice", v.id)
                print(f"Voz en espanol seleccionada: {v.name}")
                break
        else:
            print(
                "No se encontro una voz en espanol instalada en el sistema; "
                "se usara la voz por defecto (revisa la configuracion de voces "
                "de Windows/macOS/espeak-ng si quieres una en espanol)."
            )
    except Exception:
        pass  # si la lista de voces falla, seguimos con la voz por defecto

    return voz


# ---------------------------------------------------------------------------
# Estabilizacion temporal: de letras sueltas a palabras (celda 40 del notebook)
# ---------------------------------------------------------------------------
class ConstructorTexto:
    """Convierte un flujo de predicciones por fotograma en palabras estables."""

    def __init__(self, ventana=12, minimo_estable=8, umbral=0.80, espera=15):
        self.buffer = deque(maxlen=ventana)
        self.minimo_estable = minimo_estable
        self.umbral = umbral
        self.espera = espera
        self.contador_espera = 0
        self.texto = ""
        self.ultima = None

    def actualizar(self, letra, confianza):
        if self.contador_espera > 0:
            self.contador_espera -= 1

        if letra is None or confianza < self.umbral:
            self.buffer.append(None)
            return None

        self.buffer.append(letra)
        conteo = Counter(x for x in self.buffer if x is not None)
        if not conteo:
            return None

        candidata, veces = conteo.most_common(1)[0]
        if veces >= self.minimo_estable:
            if candidata != self.ultima or self.contador_espera == 0:
                self._escribir(candidata)
                self.contador_espera = self.espera
                self.buffer.clear()
        return candidata

    def _escribir(self, letra):
        if letra == "SPACE":
            self.texto += " "
        elif letra == "DELETE":
            self.texto = self.texto[:-1]
        elif letra == "NOTHING":
            pass
        else:
            self.texto += letra
        self.ultima = letra

    def limpiar(self):
        self.texto = ""
        self.buffer.clear()


# ---------------------------------------------------------------------------
# Aplicacion en vivo (celda 42 del notebook)
# ---------------------------------------------------------------------------
def ejecutar_traductor(
    ruta_modelo=DIR_SAL / "mlp_puntos.keras",
    ruta_clases=DIR_SAL / "clases_puntos.json",
    camara=0,
    umbral=0.80,
):
    from tensorflow import keras

    if not pathlib.Path(ruta_modelo).exists():
        raise FileNotFoundError(
            f"No se encontro '{ruta_modelo}'. Ejecuta primero el notebook "
            "laboratorio_senas.ipynb (Parte B) para entrenar y guardar el modelo."
        )

    modelo = keras.models.load_model(ruta_modelo)
    with open(ruta_clases, encoding="utf-8") as f:
        clases = json.load(f)

    detector = DetectorManos(max_manos=1, confianza=0.6, modo_video=False)
    constructor = ConstructorTexto(umbral=umbral)
    voz = _iniciar_voz_en_espanol()

    cap = cv2.VideoCapture(camara)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la camara. Prueba con --camara 1.")

    print("Traductor en marcha. Teclas: q/ESC salir | c limpiar | v leer en voz alta | espacio insertar espacio")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # efecto espejo

        puntos, izquierda = detector.detectar(frame)
        letra, confianza = None, 0.0

        if puntos is not None:
            vector = normalizar_puntos(puntos, izquierda)[None, :]
            probas = modelo.predict(vector, verbose=0)[0]
            indice = int(probas.argmax())
            letra, confianza = clases[indice], float(probas[indice])

            h, w = frame.shape[:2]
            for (x, y) in puntos:
                cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 200, 0), -1)

        constructor.actualizar(letra, confianza)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (30, 30, 30), -1)
        cv2.putText(
            frame,
            f"{etiqueta_visible(letra)}  ({confianza:.2f})",
            (15, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 120),
            2,
        )
        cv2.rectangle(frame, (0, frame.shape[0] - 60), (frame.shape[1], frame.shape[0]), (30, 30, 30), -1)
        cv2.putText(
            frame,
            constructor.texto[-40:],
            (15, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Traductor de lengua de senas  |  q salir  c limpiar  v voz", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla == ord("c"):
            constructor.limpiar()
        if tecla == ord(" "):
            constructor.texto += " "
        if tecla == ord("v") and voz and constructor.texto.strip():
            voz.say(constructor.texto)
            voz.runAndWait()

    cap.release()
    cv2.destroyAllWindows()
    print("Texto final:", repr(constructor.texto))


# ---------------------------------------------------------------------------
# Captura de datos propios (celda 44 del notebook, seccion 18 de la guia)
# ---------------------------------------------------------------------------
def capturar_muestras(salida=RAIZ / "puntos_propios.csv", camara=0):
    detector = DetectorManos(max_manos=1, confianza=0.6)
    filas, etiquetas = [], []
    cap = cv2.VideoCapture(camara)

    print("Haz la sena y pulsa la tecla de la letra correspondiente. ESC para terminar.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        puntos, izquierda = detector.detectar(frame)

        if puntos is not None:
            h, w = frame.shape[:2]
            for (x, y) in puntos:
                cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 200, 0), -1)

        cv2.putText(
            frame, f"Muestras: {len(filas)}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 120), 2
        )
        cv2.imshow("Captura de muestras propias", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == 27:  # ESC
            break
        if puntos is not None and 97 <= tecla <= 122:  # a-z
            filas.append(normalizar_puntos(puntos, izquierda))
            etiquetas.append(chr(tecla).upper())

    cap.release()
    cv2.destroyAllWindows()

    if filas:
        df = pd.DataFrame(filas, columns=[f"{e}{i}" for i in range(21) for e in ("x", "y")])
        df.insert(0, "etiqueta", etiquetas)
        salida = pathlib.Path(salida)
        salida.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(salida, index=False)
        print(f"Guardadas {len(df)} muestras en {salida}")
        return df
    print("No se capturo ninguna muestra.")
    return None


def main():
    parser = argparse.ArgumentParser(description="Traductor de lenguaje de senas (ASL) en tiempo real.")
    parser.add_argument("--camara", type=int, default=0, help="Indice de la camara web (0 por defecto).")
    parser.add_argument(
        "--umbral", type=float, default=0.80, help="Confianza minima para aceptar una prediccion (0-1)."
    )
    parser.add_argument(
        "--capturar",
        action="store_true",
        help="En vez de traducir, abre el modo de captura de datos propios (seccion 18 de la guia).",
    )
    args = parser.parse_args()

    if args.capturar:
        capturar_muestras(camara=args.camara)
    else:
        ejecutar_traductor(camara=args.camara, umbral=args.umbral)


if __name__ == "__main__":
    main()
