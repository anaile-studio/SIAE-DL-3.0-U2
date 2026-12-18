"""Generación reproducible de superficies de inspección, íntegramente sintéticas."""
from pathlib import Path
import csv

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIDE = 24
PARTICIONES = {"entrenamiento": 12, "validacion": 4, "prueba": 4, "fuente": 8}


def generar(seed=42):
    rng = np.random.default_rng(seed)
    grid_y, grid_x = np.mgrid[:SIDE, :SIDE]
    images, labels, metadata = [], [], []
    for split, lots in PARTICIONES.items():
        for lot in range(lots):
            lot_id = f"{split}-{lot:02d}"
            light = rng.uniform(0.32, 0.64)
            slope = rng.uniform(-0.13, 0.13)
            classes = rng.permutation([0] * 20 + [1] * 12)
            for label in classes:
                phase = rng.uniform(0, 2 * np.pi)
                texture_x = grid_y if split == "fuente" else grid_x
                image = light + slope * grid_y / SIDE
                image = image + 0.05 * np.sin(texture_x / 2 + phase)
                image = image + rng.normal(0, 0.05, (SIDE, SIDE))
                if label:
                    center_x, center_y = rng.integers(5, 19, size=2)
                    offset_x, offset_y = grid_x - center_x, grid_y - center_y
                    if split == "fuente":
                        defect = (abs(offset_x) <= 1) & (abs(offset_y) <= 4)
                    else:
                        angle = rng.choice([-1, 0, 1])
                        defect = (abs(offset_y - angle * offset_x) <= 1) & (abs(offset_x) <= 4)
                    image[defect] -= rng.uniform(0.21, 0.49)
                index = len(images)
                images.append(np.clip(image, 0, 1).astype("float32")[..., None])
                labels.append(label)
                metadata.append((index, lot_id, split, round(light, 4), int(label)))
    path = ROOT / "data"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path / "superficies.npz", x=images, y=labels)
    with (path / "metadatos.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["imagen_id", "lote_id", "particion", "iluminacion_lote", "defecto"])
        writer.writerows(metadata)


def cargar():
    with np.load(ROOT / "data/superficies.npz") as data:
        x, y = data["x"], data["y"]
    with (ROOT / "data/metadatos.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(x) == len(y)
    assert all(int(row["imagen_id"]) == i and int(row["defecto"]) == y[i]
               for i, row in enumerate(rows))
    indices = {split: np.array([i for i, row in enumerate(rows) if row["particion"] == split])
               for split in PARTICIONES}
    lot_sets = [{rows[i]["lote_id"] for i in ids} for ids in indices.values()]
    assert sum(map(len, lot_sets)) == len(set.union(*lot_sets))
    return {split: (x[ids], y[ids]) for split, ids in indices.items()}, rows


if __name__ == "__main__":
    generar()
