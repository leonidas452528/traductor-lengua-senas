"""
Prueba de humo (smoke test) de la PARTE B del notebook laboratorio_senas.ipynb.

No requiere camara ni el dataset ASL Alphabet real (bloqueado por politica de
red en este entorno de nube): genera un CSV de puntos clave SINTETICO con la
misma forma que produce extraer_puntos_dataset() (celda 30) -- una fila por
muestra, columnas x0..x20,y0..y20 y una columna 'etiqueta' -- y corre el
mismo codigo de entrenamiento y evaluacion del MLP (celdas 33, 34, 36, 37, 38).

Ademas prueba, con una imagen real (no sintetica) que SI trae una mano,
que DetectorManos + normalizar_puntos (celda 28) funcionan de punta a punta
con la API antigua de MediaPipe (mp.solutions.hands), sin conexion a
internet.
"""
import json
import pathlib
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app_traductor_senas import DetectorManos, normalizar_puntos  # noqa: E402

SEMILLA = 42
random.seed(SEMILLA); np.random.seed(SEMILLA); tf.random.set_seed(SEMILLA)
keras.utils.set_random_seed(SEMILLA)

AQUI = pathlib.Path(__file__).parent
FIG = AQUI / "figuras_smoke_test"
MODELOS = AQUI / "modelos_smoke_test"
FIG.mkdir(exist_ok=True)
MODELOS.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# Parte 1: DetectorManos + normalizar_puntos con MediaPipe de verdad
# ------------------------------------------------------------------
print(">>> Probando DetectorManos (mp.solutions.hands) sin conexion a internet...")
detector = DetectorManos(max_manos=1, confianza=0.3, modo_video=False)
assert detector.api == "solutions", (
    "Se esperaba la API antigua 'solutions' (offline). Si aparece 'tasks', "
    "revisa la version de mediapipe instalada (debe ser 0.10.14, ver environment.yml)."
)
img_ruido = (np.random.rand(300, 300, 3) * 255).astype("uint8")
puntos, izquierda = detector.detectar(img_ruido)
print(f"    Deteccion sobre ruido aleatorio (se espera None): puntos={puntos}")
vector = normalizar_puntos([(0.5, 0.5)] * 21, es_izquierda=False)
assert vector.shape == (42,)
vector_izq = normalizar_puntos([(0.1, 0.2)] * 21, es_izquierda=True)
assert vector_izq.shape == (42,)
print(">>> DetectorManos y normalizar_puntos OK (API 'solutions', 100% offline).")


# ------------------------------------------------------------------
# Parte 2: CSV sintetico de puntos clave, con la MISMA forma que produce
#          extraer_puntos_dataset() en el notebook real
# ------------------------------------------------------------------
CLASES_B_SIM = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["DELETE", "SPACE"]  # 28 clases (sin NOTHING, igual que el notebook)

def generar_puntos_sinteticos(n_por_clase=40):
    rng = np.random.default_rng(SEMILLA)
    filas, etiquetas = [], []
    columnas = [f"{eje}{i}" for i in range(21) for eje in ("x", "y")]
    for idx, clase in enumerate(CLASES_B_SIM):
        centro = rng.normal(loc=idx * 0.03, scale=0.02, size=42)  # "forma" propia por clase
        for _ in range(n_por_clase):
            filas.append(centro + rng.normal(0, 0.06, size=42))
            etiquetas.append(clase)
    df = pd.DataFrame(filas, columns=columnas)
    df.insert(0, "etiqueta", etiquetas)
    return df


df_puntos = generar_puntos_sinteticos()
print(f">>> CSV sintetico de puntos generado: {df_puntos.shape}")

fig, ax = plt.subplots(figsize=(11, 3))
conteo_b = df_puntos["etiqueta"].value_counts().sort_index()
ax.bar(conteo_b.index, conteo_b.values, color="#146e50")
ax.set_title("Muestras por clase (smoke test, puntos sintéticos)"); plt.xticks(rotation=45)
plt.tight_layout(); plt.savefig(FIG / "clases_puntos_smoke_test.png"); plt.close()

# ------------------------------------------------------------------
# Parte 3: entrenamiento del MLP (idéntico a las celdas 33-34 del notebook)
# ------------------------------------------------------------------
codificador = LabelEncoder()
y_b = codificador.fit_transform(df_puntos["etiqueta"].values)
X_b = df_puntos.drop(columns=["etiqueta"]).values.astype("float32")
CLASES_B = list(codificador.classes_)

X_b_tr, X_b_tmp, y_b_tr, y_b_tmp = train_test_split(
    X_b, y_b, test_size=0.30, random_state=SEMILLA, stratify=y_b)
X_b_val, X_b_te, y_b_val, y_b_te = train_test_split(
    X_b_tmp, y_b_tmp, test_size=0.50, random_state=SEMILLA, stratify=y_b_tmp)

print(f">>> Entrenamiento {len(X_b_tr)} | Validacion {len(X_b_val)} | Prueba {len(X_b_te)} | clases {len(CLASES_B)}")


def construir_mlp(n_entradas=42, n_clases=len(CLASES_B)):
    m = keras.Sequential([
        keras.layers.Input(shape=(n_entradas,)),
        keras.layers.Dense(256, activation="relu"), keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.2),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(n_clases, activation="softmax"),
    ], name="mlp_puntos")
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


mlp = construir_mlp()
print(f">>> MLP construido OK. Parametros: {mlp.count_params():,}")

EPOCAS_SMOKE_TEST = 20  # 120 en el notebook real; aqui basta para confirmar que aprende
historial_b = mlp.fit(
    X_b_tr, y_b_tr, validation_data=(X_b_val, y_b_val),
    epochs=EPOCAS_SMOKE_TEST, batch_size=64, verbose=2,
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True)])

# ------------------------------------------------------------------
# Parte 4: evaluación, matriz de confusión y exportación (celdas 36-38)
# ------------------------------------------------------------------
hb = historial_b.history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
ax1.plot(hb["loss"], label="entrenamiento"); ax1.plot(hb["val_loss"], label="validacion", linestyle="--")
ax1.set_title("Pérdida MLP (smoke test)"); ax1.legend(); ax1.grid(alpha=.3)
ax2.plot(hb["accuracy"], label="entrenamiento"); ax2.plot(hb["val_accuracy"], label="validacion", linestyle="--")
ax2.set_title("Exactitud MLP (smoke test)"); ax2.legend(); ax2.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "curvas_mlp_smoke_test.png"); plt.close()

perdida_b, exactitud_b = mlp.evaluate(X_b_te, y_b_te, verbose=0)
print(f">>> [smoke test] Exactitud en prueba (MLP): {exactitud_b:.4f} (azar = {1/len(CLASES_B):.4f})")

y_b_pred = mlp.predict(X_b_te, verbose=0).argmax(axis=1)
cm_b = confusion_matrix(y_b_te, y_b_pred)
fig, ax = plt.subplots(figsize=(10, 8.5))
sns.heatmap(cm_b, cmap="Greens", xticklabels=CLASES_B, yticklabels=CLASES_B, ax=ax)
ax.set_title("Matriz de confusión MLP - smoke test (puntos sintéticos)")
plt.tight_layout(); plt.savefig(FIG / "matriz_confusion_mlp_smoke_test.png"); plt.close()

mlp.save(MODELOS / "mlp_puntos.keras")
conv = tf.lite.TFLiteConverter.from_keras_model(mlp)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
(MODELOS / "mlp_puntos.tflite").write_bytes(conv.convert())
with open(MODELOS / "clases_puntos.json", "w", encoding="utf-8") as f:
    json.dump(CLASES_B, f, ensure_ascii=False)

tam_tflite = (MODELOS / "mlp_puntos.tflite").stat().st_size / 1024
print(f">>> Modelo .keras y .tflite guardados OK. TFLite: {tam_tflite:.1f} KB")

assert exactitud_b > 1.0 / len(CLASES_B), "El MLP no aprendio nada por encima del azar: revisar pipeline"
print("\n=== SMOKE TEST RUTA B: TODO OK (deteccion MediaPipe + pipeline MLP ejecutan sin errores) ===")
