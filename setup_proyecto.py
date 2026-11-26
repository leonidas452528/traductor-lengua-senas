"""
setup_proyecto.py
------------------
Script de arranque para ejecutar el laboratorio "Traductor de Lenguaje de
Senas" en TU equipo, con Anaconda. Automatiza lo que la guia describe en la
seccion 3 (creacion del entorno) y deja listas las carpetas de la seccion
3.4. No hace magia: sigue exactamente los mismos comandos que usarias a
mano desde Anaconda Prompt / una terminal.

Uso (con Anaconda ya instalado: https://www.anaconda.com/download):

    conda activate base
    python setup_proyecto.py                 # crea el entorno y las carpetas
    python setup_proyecto.py --datos          # ademas intenta descargar los datasets de Kaggle
    python setup_proyecto.py --jupyter        # al final, abre JupyterLab

Requisitos para --datos: haber colocado tu kaggle.json en ~/.kaggle/kaggle.json
(Linux/macOS) o C:\\Users\\TU_USUARIO\\.kaggle\\kaggle.json (Windows).
Ver seccion 4.4 de la guia ("Configurar las credenciales de Kaggle").

Este script solo usa la biblioteca estandar de Python: puedes ejecutarlo con
el Python base de Anaconda, sin instalar nada mas de antemano.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

RAIZ = pathlib.Path(__file__).resolve().parent
NOMBRE_ENTORNO = "senas"


def ejecutar(comando, **kwargs):
    print(f"\n$ {' '.join(comando)}")
    return subprocess.run(comando, check=True, **kwargs)


def verificar_conda():
    if shutil.which("conda") is None:
        sys.exit(
            "No se encontro el comando 'conda' en el PATH.\n"
            "Instala Anaconda o Miniconda desde https://www.anaconda.com/download,\n"
            "abre 'Anaconda Prompt' (Windows) o una terminal nueva (Linux/macOS)\n"
            "y vuelve a ejecutar este script desde ahi."
        )
    print("[OK] conda encontrado en el PATH.")


def crear_estructura_carpetas():
    for carpeta in ("datos/sign_mnist", "datos/asl_alphabet_train", "modelos", "figuras"):
        (RAIZ / carpeta).mkdir(parents=True, exist_ok=True)
    print("[OK] Estructura de carpetas creada (datos/, modelos/, figuras/).")


def entorno_existe():
    resultado = subprocess.run(["conda", "env", "list"], capture_output=True, text=True, check=True)
    return any(line.split()[0] == NOMBRE_ENTORNO for line in resultado.stdout.splitlines() if line and not line.startswith("#"))


def crear_o_actualizar_entorno():
    ruta_yml = RAIZ / "environment.yml"
    if not ruta_yml.exists():
        sys.exit(f"No se encontro {ruta_yml}. Ejecuta este script desde la carpeta del proyecto.")

    if entorno_existe():
        print(f"[INFO] El entorno '{NOMBRE_ENTORNO}' ya existe: se actualiza con environment.yml.")
        ejecutar(["conda", "env", "update", "-n", NOMBRE_ENTORNO, "-f", str(ruta_yml), "--prune"])
    else:
        ejecutar(["conda", "env", "create", "-f", str(ruta_yml)])

    # registra el kernel de Jupyter, igual que la seccion 3.2 de la guia
    ejecutar([
        "conda", "run", "-n", NOMBRE_ENTORNO,
        "python", "-m", "ipykernel", "install", "--user",
        "--name", NOMBRE_ENTORNO, "--display-name", "Python 3 (senas)",
    ])
    print(f"[OK] Entorno '{NOMBRE_ENTORNO}' listo y registrado como kernel de Jupyter.")


def verificar_instalacion():
    script = (
        "import sys, tensorflow as tf, cv2, mediapipe as mp; "
        "print('Python', sys.version.split()[0]); "
        "print('TensorFlow', tf.__version__); "
        "print('OpenCV', cv2.__version__); "
        "print('MediaPipe', mp.__version__, "
        "'(offline OK)' if hasattr(mp, 'solutions') else '(FALTA mp.solutions: revisa la version)')"
    )
    ejecutar(["conda", "run", "-n", NOMBRE_ENTORNO, "python", "-c", script])


def descargar_datasets():
    print(
        "\n[INFO] Intentando descargar los datasets de Kaggle con kagglehub.\n"
        "       Si no tienes credenciales configuradas (seccion 4.4 de la guia),\n"
        "       este paso fallara: configuralas y vuelve a intentarlo, o descarga\n"
        "       los datasets a mano (opcion 3 de la seccion 3 del notebook)."
    )
    script = f"""
import kagglehub, shutil, pathlib
raiz = pathlib.Path(r"{RAIZ}")

ruta_mnist = kagglehub.dataset_download("datamunge/sign-language-mnist")
destino_mnist = raiz / "datos" / "sign_mnist"
destino_mnist.mkdir(parents=True, exist_ok=True)
for f in pathlib.Path(ruta_mnist).rglob("*.csv"):
    shutil.copy(f, destino_mnist / f.name)
print("Sign Language MNIST copiado a", destino_mnist)

ruta_asl = kagglehub.dataset_download("grassknoted/asl-alphabet")
destino_asl = raiz / "datos"
origen_asl = pathlib.Path(ruta_asl)
# a veces el dataset trae una carpeta anidada asl_alphabet_train/asl_alphabet_train
posibles = list(origen_asl.rglob("asl_alphabet_train"))
carpeta_asl = posibles[-1] if posibles else origen_asl
for sub in carpeta_asl.iterdir():
    if sub.is_dir():
        shutil.copytree(sub, destino_asl / "asl_alphabet_train" / sub.name, dirs_exist_ok=True)
print("ASL Alphabet copiado a", destino_asl / "asl_alphabet_train")
"""
    ejecutar(["conda", "run", "-n", NOMBRE_ENTORNO, "python", "-c", script])


def abrir_jupyter():
    print("\n[INFO] Abriendo JupyterLab (ciérralo con Ctrl+C cuando termines)...")
    subprocess.run(["conda", "run", "--no-capture-output", "-n", NOMBRE_ENTORNO, "jupyter", "lab"])


def main():
    parser = argparse.ArgumentParser(description="Prepara el entorno de Anaconda del proyecto de señas.")
    parser.add_argument("--datos", action="store_true", help="Intenta descargar los datasets de Kaggle automáticamente.")
    parser.add_argument("--jupyter", action="store_true", help="Al terminar, abre JupyterLab.")
    args = parser.parse_args()

    print("=== Preparando el proyecto 'Traductor de Lenguaje de Señas' ===")
    verificar_conda()
    crear_estructura_carpetas()
    crear_o_actualizar_entorno()
    verificar_instalacion()

    if args.datos:
        descargar_datasets()

    print(
        "\n=== Listo ===\n"
        f"Activa el entorno con:  conda activate {NOMBRE_ENTORNO}\n"
        "Y abre el notebook con: jupyter lab\n"
        "(o vuelve a ejecutar este script con --jupyter para abrirlo de una vez)\n"
    )

    if args.jupyter:
        abrir_jupyter()


if __name__ == "__main__":
    main()
