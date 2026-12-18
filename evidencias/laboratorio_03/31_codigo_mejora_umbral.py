import csv
import numpy as np
from src.laboratorios import keras, MODELS, scores, metricas
from src.datos import cargar, ROOT

data, _ = cargar()
x, y = data["validacion"]

modelo = keras.models.load_model(
    MODELS / "cnn_dropout.keras", compile=False
)

assert len(y) == 128
assert sum(y == 1) == 48
assert any(
    isinstance(c, keras.layers.Dropout) and c.rate == 0.25
    for c in modelo.layers
)

prob = scores(modelo, x)
cupo = 45
resultados = []

umbrales = np.unique(
    np.r_[np.linspace(0, 1, 101), prob]
)

for umbral in umbrales:
    m = metricas(y, prob, umbral)
    vn, fp = m["matriz"][0]
    fn, vp = m["matriz"][1]
    alertas = vp + fp

    resultados.append({
        "Umbral": float(umbral),
        "VN": vn,
        "FP": fp,
        "FN": fn,
        "VP": vp,
        "Recall": m["recall"],
        "F1": m["f1"],
        "Alertas": alertas,
        "Cumple_Cupo": alertas <= cupo
    })

ruta = ROOT / "evidencias" / "laboratorio_03"
archivo = ruta / "30_optimizacion_umbral.csv"

with archivo.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f, fieldnames=resultados[0].keys()
    )
    writer.writeheader()
    writer.writerows(resultados)

factibles = [
    r for r in resultados if r["Cumple_Cupo"]
]

mejor = min(
    factibles,
    key=lambda r: (r["FN"], r["FP"], -r["F1"])
)

print("MEJOR CONFIGURACION DENTRO DEL CUPO")
for clave, valor in mejor.items():
    print(f"{clave}: {valor}")

print("Archivo CSV generado:", archivo)
