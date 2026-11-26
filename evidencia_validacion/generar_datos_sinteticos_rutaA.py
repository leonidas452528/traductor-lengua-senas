"""Genera un CSV sintetico con la MISMA forma que sign_mnist (columna 'label'
con valores 0-25 sin 9 ni 25, y 784 columnas de pixeles 0-255), solo para
validar que el codigo de la Parte A del notebook se ejecuta sin errores.
NO reemplaza al dataset real de Kaggle: los patrones son formas geometricas
simples, no letras reales, por eso la exactitud obtenida con este archivo
no tiene ningun valor como resultado del laboratorio.
"""
import numpy as np
import pandas as pd
import pathlib

rng = np.random.default_rng(42)
ETIQUETAS_VALIDAS = sorted(set(range(26)) - {9, 25})  # 24 clases, igual que el dataset real

def generar_split(n_por_clase):
    filas = []
    for label in ETIQUETAS_VALIDAS:
        base = np.zeros((28, 28), dtype="float32")
        cy, cx = (label % 5) * 5 + 3, (label // 5) * 5 + 3
        base[max(cy-3,0):cy+3, max(cx-3,0):cx+3] = 180 + 3 * label  # "forma" propia de cada clase
        for _ in range(n_por_clase):
            img = base + rng.normal(0, 15, size=(28, 28))
            img = np.clip(img, 0, 255).astype("uint8")
            filas.append([label] + img.flatten().tolist())
    columnas = ["label"] + [f"pixel{i}" for i in range(784)]
    return pd.DataFrame(filas, columns=columnas)

destino = pathlib.Path(__file__).parent / "datos_sinteticos"
destino.mkdir(exist_ok=True)

df_train = generar_split(60)   # 60 * 24 = 1440 filas de "entrenamiento"
df_test  = generar_split(15)   # 15 * 24 =  360 filas de "prueba"

df_train.to_csv(destino / "sign_mnist_train.csv", index=False)
df_test.to_csv(destino / "sign_mnist_test.csv", index=False)
print("Generado:", df_train.shape, df_test.shape)
