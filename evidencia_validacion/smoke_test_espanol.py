import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app_traductor_senas import etiqueta_visible, ETIQUETAS_VISIBLES, _iniciar_voz_en_espanol

print("etiqueta_visible('SPACE') ->", etiqueta_visible("SPACE"))
print("etiqueta_visible('DELETE') ->", etiqueta_visible("DELETE"))
print("etiqueta_visible('A') ->", etiqueta_visible("A"))
print("etiqueta_visible(None) ->", etiqueta_visible(None))
print()
print("Voces instaladas en el sistema (pyttsx3):")
import pyttsx3
voz = pyttsx3.init()
for v in voz.getProperty("voices"):
    print(" -", v.id, "|", v.name, "|", getattr(v, "languages", None))
print()
voz2 = _iniciar_voz_en_espanol()
print("voz2 es None?", voz2 is None)
print("SMOKE_TEST_ESPANOL_OK")
