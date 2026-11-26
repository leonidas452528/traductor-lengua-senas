"""
Prueba de humo (smoke test) de la PARTE A del notebook laboratorio_senas.ipynb.

Copia literal de las funciones clave de las celdas 4, 8, 12, 15, 17, 21, 22, 25
del notebook (cargar_mnist_senas, construir_ds, construir_cnn, callbacks,
evaluacion, matriz de confusion, exportacion a TFLite), pero:
  - usa el CSV SINTETICO generado por generar_datos_sinteticos_rutaA.py
    (formas geometricas, no letras reales) en vez del dataset real de Kaggle
    (bloqueado por politica de red en este entorno de nube),
  - entrena solo 5 epocas en vez de 30, para que corra en segundos.

El objetivo NO es medir exactitud real del laboratorio: es confirmar que el
codigo de la guia se ejecuta de principio a fin sin errores de sintaxis, de
formas de arreglos (shapes) ni de API de Keras/TensorFlow, antes de que el
estudiante invierta 10-20 minutos descargando el dataset real.
"""
import pathlib
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SEMILLA = 42
random.seed(SEMILLA); np.random.seed(SEMILLA); tf.random.set_seed(SEMILLA)
keras.utils.set_random_seed(SEMILLA)

AQUI = pathlib.Path(__file__).parent
DATOS = AQUI / "datos_sinteticos"
FIG = AQUI / "figuras_smoke_test"
FIG.mkdir(exist_ok=True)

CLASES_MNIST = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # idéntico al notebook, 24 clases


# ---- celda 8: carga y remapeo de etiquetas (código idéntico al notebook) ----
def cargar_mnist_senas(ruta_csv):
    df = pd.read_csv(ruta_csv)
    y_original = df["label"].values
    X = df.drop(columns=["label"]).values.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    etiquetas_validas = sorted(set(range(26)) - {9, 25})
    remapeo = {viejo: nuevo for nuevo, viejo in enumerate(etiquetas_validas)}
    y = np.array([remapeo[v] for v in y_original], dtype="int32")
    return X, y


print(">>> Cargando CSV sintético...")
X_train, y_train = cargar_mnist_senas(DATOS / "sign_mnist_train.csv")
X_test, y_test = cargar_mnist_senas(DATOS / "sign_mnist_test.csv")
print("Entrenamiento:", X_train.shape, "| Prueba:", X_test.shape)
assert X_train.shape[1:] == (28, 28, 1)
assert len(np.unique(y_train)) == 24

# ---- celda 12: partición y tf.data (código idéntico al notebook) ----
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=SEMILLA, stratify=y_train)

LOTE = 128
aumento = keras.Sequential([
    keras.layers.RandomRotation(0.08),
    keras.layers.RandomZoom(0.10),
    keras.layers.RandomTranslation(0.10, 0.10),
    keras.layers.RandomContrast(0.10),
], name="aumento_de_datos")


def construir_ds(X, y, entrenamiento=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if entrenamiento:
        ds = ds.shuffle(4096, seed=SEMILLA).batch(LOTE)
        ds = ds.map(lambda a, b: (aumento(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(LOTE)
    return ds.prefetch(tf.data.AUTOTUNE)


ds_tr = construir_ds(X_tr, y_tr, entrenamiento=True)
ds_val = construir_ds(X_val, y_val)
ds_te = construir_ds(X_test, y_test)
print(">>> tf.data pipelines construidos OK (con aumento de datos, sin volteo horizontal)")


# ---- celda 15: arquitectura CNN (código idéntico al notebook) ----
def construir_cnn(n_clases=24):
    modelo = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1), name="entrada"),
        keras.layers.Conv2D(32, 3, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.Conv2D(32, 3, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.MaxPooling2D(), keras.layers.Dropout(0.25),
        keras.layers.Conv2D(64, 3, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.Conv2D(64, 3, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.MaxPooling2D(), keras.layers.Dropout(0.25),
        keras.layers.Conv2D(128, 3, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.40),
        keras.layers.Dense(n_clases, activation="softmax", name="salida"),
    ], name="cnn_senas")
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                    loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo


cnn = construir_cnn()
print(f">>> CNN construida OK. Parametros: {cnn.count_params():,}")

# ---- celda 17: entrenamiento (5 epocas en vez de 30, solo para la prueba) ----
EPOCAS_SMOKE_TEST = 5
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
]
historial = cnn.fit(ds_tr, validation_data=ds_val, epochs=EPOCAS_SMOKE_TEST, callbacks=callbacks, verbose=2)

# ---- celda 19: curvas ----
h = historial.history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
ax1.plot(h["loss"], label="entrenamiento"); ax1.plot(h["val_loss"], label="validacion", linestyle="--")
ax1.set_title("Perdida (smoke test, datos sintéticos)"); ax1.legend(); ax1.grid(alpha=.3)
ax2.plot(h["accuracy"], label="entrenamiento"); ax2.plot(h["val_accuracy"], label="validacion", linestyle="--")
ax2.set_title("Exactitud (smoke test, datos sintéticos)"); ax2.legend(); ax2.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "curvas_cnn_smoke_test.png"); plt.close()

# ---- celda 21-22: evaluación y matriz de confusión ----
perdida_te, exactitud_te = cnn.evaluate(ds_te, verbose=0)
probabilidades = cnn.predict(X_test, verbose=0)
y_pred = probabilidades.argmax(axis=1)
f1 = f1_score(y_test, y_pred, average="macro")
print(f">>> [smoke test] Perdida prueba: {perdida_te:.4f} | Exactitud prueba: {exactitud_te:.4f} | F1 macro: {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(cm, cmap="Blues", xticklabels=CLASES_MNIST, yticklabels=CLASES_MNIST, ax=ax)
ax.set_title("Matriz de confusión CNN - smoke test (datos sintéticos)")
plt.tight_layout(); plt.savefig(FIG / "matriz_confusion_cnn_smoke_test.png"); plt.close()

# ---- celda 25: guardado y exportación TFLite ----
MODELOS = AQUI / "modelos_smoke_test"
MODELOS.mkdir(exist_ok=True)
cnn.save(MODELOS / "cnn_senas.keras")
convertidor = tf.lite.TFLiteConverter.from_keras_model(cnn)
convertidor.optimizations = [tf.lite.Optimize.DEFAULT]
(MODELOS / "cnn_senas.tflite").write_bytes(convertidor.convert())

tam_keras = (MODELOS / "cnn_senas.keras").stat().st_size / 1024
tam_tflite = (MODELOS / "cnn_senas.tflite").stat().st_size / 1024
print(f">>> Modelo .keras: {tam_keras:.1f} KB | .tflite: {tam_tflite:.1f} KB")

assert exactitud_te > 1.0 / 24, "La CNN no aprendio nada por encima del azar: revisar pipeline"
print("\n=== SMOKE TEST RUTA A: TODO OK (pipeline de la Parte A ejecuta sin errores) ===")
