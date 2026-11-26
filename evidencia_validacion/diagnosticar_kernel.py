"""
Ejecuta laboratorio_senas.ipynb celda por celda (con el mismo kernel 'senas')
imprimiendo el indice de cada celda ANTES de ejecutarla, para poder ver
exactamente en cual celda muere el kernel (nbconvert normal no muestra esto).
"""
import sys
import pathlib
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import DeadKernelError

RAIZ = pathlib.Path(__file__).resolve().parents[1]
ruta_nb = RAIZ / "laboratorio_senas.ipynb"

nb = nbformat.read(ruta_nb, as_version=4)
client = NotebookClient(nb, kernel_name="senas", timeout=1800, resources={"metadata": {"path": str(RAIZ)}})

client.km = None
with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        tipo = cell.get("cell_type")
        primera = (cell.get("source") or "").strip().split("\n")[0][:70]
        print(f">>> CELDA {i} [{tipo}] {primera}", flush=True)
        if tipo != "code":
            continue
        try:
            client.execute_cell(cell, i)
        except DeadKernelError:
            print(f"\n!!! EL KERNEL MURIO EJECUTANDO LA CELDA {i} !!!", flush=True)
            sys.exit(2)
        except Exception as e:
            print(f"\n!!! ERROR (no fatal para el kernel) EN LA CELDA {i}: {type(e).__name__}: {e}", flush=True)
            sys.exit(3)

print("\n=== TODAS LAS CELDAS SE EJECUTARON SIN MATAR EL KERNEL ===", flush=True)
nbformat.write(nb, ruta_nb)
