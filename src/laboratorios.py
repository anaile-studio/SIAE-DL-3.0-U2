"""Laboratorios 3 a 6. Ejecutar como módulos desde la raíz del repositorio."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import keras
from keras import layers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)

from src.datos import ROOT, SIDE, cargar

RESULTS = ROOT / "resultados"
MODELS = ROOT / "models"
SHAPE = (SIDE, SIDE, 1)
SEED = 42


def escribir(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def arquitectura(tipo, dropout=0):
    entrada = keras.Input(SHAPE)
    if tipo == "mlp":
        features = layers.Dense(48, activation="relu")(layers.Flatten()(entrada))
    else:
        features = layers.Conv2D(8, 3, padding="same", activation="relu", name="filtro_inicial")(entrada)
        features = layers.MaxPooling2D()(features)
        features = layers.Conv2D(16, 3, padding="same", activation="relu", name="filtro_final")(features)
        features = layers.MaxPooling2D()(features)
        features = layers.Dense(24, activation="relu", name="representacion")(layers.Flatten()(features))
    features = layers.Dropout(dropout)(features)
    output = layers.Dense(1, activation="sigmoid", name="clasificador")(features)
    return keras.Model(entrada, output)


def entrenar(model, train, validation, name, epochs, lr=0.002, reconstruction=False):
    loss = "mse" if reconstruction else "binary_crossentropy"
    metrics = [] if reconstruction else ["binary_accuracy"]
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=metrics)
    x, y = train
    start = perf_counter()
    history = model.fit(x, y, validation_data=validation, epochs=epochs, batch_size=32,
                        callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
                        verbose=0).history
    elapsed = perf_counter() - start
    escribir(RESULTS / f"{name}_historial.json",
             {"segundos": round(elapsed, 2), "epocas": len(history["loss"]), "lr": lr, **history})
    fig, axes = plt.subplots(1, 2 if metrics else 1, figsize=(8, 3), squeeze=False)
    for ax, key in zip(axes[0], ["loss", "binary_accuracy"]):
        ax.plot(range(1, len(history[key]) + 1), history[key], label="Entrenamiento")
        ax.plot(range(1, len(history[key]) + 1), history[f"val_{key}"], label="Validación")
        ax.set(xlabel="Época", ylabel="Pérdida" if key == "loss" else "Exactitud")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}_curvas.png", dpi=130)
    plt.close(fig)
    model.save(MODELS / f"{name}.keras")


def scores(model, x):
    return model.predict(x, verbose=0).ravel()


def metricas(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"umbral": float(threshold), "exactitud": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "especificidad": float(tn / (tn + fp)),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score),
            "precision_promedio": average_precision_score(y, score),
            "matriz": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def graficar_datos(train, rows):
    x, y = train
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for label, title, ax in zip([0, 1], ["Conforme", "Defecto"], axes[:2]):
        ax.imshow(x[y == label][0, ..., 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    train_rows = [row for row in rows if row["particion"] == "entrenamiento"]
    for label in [0, 1]:
        values = [float(row["iluminacion_lote"]) for row in train_rows if int(row["defecto"]) == label]
        axes[2].hist(values, bins=np.linspace(.3, .7, 9), alpha=.5, label=str(label))
    axes[2].set(xlabel="Iluminación del lote", ylabel="Número de piezas")
    axes[2].legend(title="Defecto")
    fig.tight_layout()
    fig.savefig(RESULTS / "lab3_eda.png", dpi=150)
    plt.close(fig)


def lab3(train, val, rows, args):
    graficar_datos(train, rows)
    records = {}
    for name, kind, dropout in [("mlp", "mlp", 0), ("cnn", "cnn", 0),
                                ("cnn_dropout", "cnn", args.dropout)]:
        keras.utils.set_random_seed(SEED)
        model = arquitectura(kind, dropout)
        entrenar(model, train, val, name, args.epochs)
        records[name] = metricas(val[1], scores(model, val[0]), .5)
    escribir(RESULTS / "lab3_validacion.json", records)


def lab4(train, val, args):
    entrada = keras.Input(SHAPE)
    z = layers.Dense(12, activation="relu")(layers.Flatten()(entrada))
    out = layers.Dense(SIDE * SIDE, activation="sigmoid")(z)
    model = keras.Model(entrada, layers.Reshape(SHAPE)(out))
    normal, val_normal = train[0][train[1] == 0], val[0][val[1] == 0]
    entrenar(model, (normal, normal), (val_normal, val_normal), "autoencoder",
             args.epochs, reconstruction=True)
    rec = model.predict(val[0], verbose=0)
    err = np.mean((rec - val[0]) ** 2, axis=(1, 2, 3))
    measured = {}
    for q in [.90, .97]:
        threshold = np.quantile(err[val[1] == 0], q)
        measured[str(q)] = metricas(val[1], err, threshold)
    escribir(RESULTS / "lab4_validacion.json", measured)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for label in [0, 1]:
        axes[0].hist(err[val[1] == label], bins=14, alpha=.55, label=str(label))
    for value in measured.values():
        axes[0].axvline(value["umbral"], color="black", linestyle="--")
    axes[0].set(xlabel="Error de reconstrucción", ylabel="Número de piezas")
    axes[0].legend(title="Defecto")
    i = int(np.argmax(err))
    for ax, image, title in zip(axes[1:], [val[0][i], rec[i]], ["Entrada", "Reconstrucción"]):
        ax.imshow(image[..., 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "lab4_reconstruccion.png", dpi=150)
    plt.close(fig)


def lab5(train, val, source, args):
    source_x, source_y = source
    # El último lote fuente sirve para validar el preentrenamiento.
    base = arquitectura("cnn")
    entrenar(base, (source_x[:-32], source_y[:-32]), (source_x[-32:], source_y[-32:]),
             "preentrenada", args.epochs)
    features = keras.Model(base.input, base.get_layer("representacion").output)
    features.trainable = False
    entrada = keras.Input(SHAPE)
    adapted = keras.Model(entrada, layers.Dense(1, activation="sigmoid")(features(entrada)))
    records = {}
    for stage, lr in [("congelada", .003), ("ajuste_fino", args.fine_lr)]:
        if stage == "ajuste_fino":
            features.trainable = True
            features.get_layer("filtro_inicial").trainable = False
        entrenar(adapted, train, val, stage, args.epochs, lr)
        records[stage] = {**metricas(val[1], scores(adapted, val[0]), .5),
                          "parametros_entrenables": sum(np.prod(w.shape).item() for w in adapted.trainable_weights)}
    escribir(RESULTS / "lab5_validacion.json", records)


def graficos_finales(model, test, chosen):
    x, y = test
    probabilities = scores(model, x)
    report = metricas(y, probabilities, chosen["umbral"])
    escribir(RESULTS / "lab6_prueba.json", {"seleccion": chosen, "prueba": report})
    fpr, tpr, _ = roc_curve(y, probabilities)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    axes[0].plot(fpr, tpr, label=f"AUC {report['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--")
    axes[0].set(xlabel="Tasa falsos positivos", ylabel="Recall", title="ROC en prueba")
    axes[0].legend()
    axes[1].imshow(report["matriz"], cmap="Blues", alpha=.4)
    for row in range(2):
        for col in range(2):
            axes[1].text(col, row, report["matriz"][row][col], ha="center", va="center")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicción", ylabel="Etiqueta real")
    fig.tight_layout()
    fig.savefig(RESULTS / "lab6_desempeno.png", dpi=150)
    plt.close(fig)


def oclusion(model, x):
    image = x[0]
    copies = np.repeat(image[None, ...], 16, axis=0)
    for i, sample in enumerate(copies):
        row, col = divmod(i, 4)
        sample[row * 6:(row + 1) * 6, col * 6:(col + 1) * 6, :] = np.median(image)
    delta = scores(model, image[None, ...])[0] - scores(model, copies)
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(image[..., 0], cmap="gray", vmin=0, vmax=1)
    max_abs = max(abs(delta).max(), 1e-6)
    heatmap = axes[1].imshow(delta.reshape(4, 4), cmap="coolwarm", vmin=-max_abs, vmax=max_abs)
    fig.colorbar(heatmap, ax=axes[1], label="P original − P con oclusión")
    axes[0].set_title("Primer defecto de validación")
    axes[1].set_title("Sensibilidad por región")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "lab6_oclusion.png", dpi=150)
    plt.close(fig)


def lab6(train, val, test, args):
    lock = RESULTS / "lab6_seleccion.json"
    if args.prueba:
        if not lock.exists():
            raise SystemExit("Primero ejecuta el Lab. 6 sin --prueba y revisa la selección.")
        chosen = json.loads(lock.read_text(encoding="utf-8"))
        model = keras.models.load_model(MODELS / "final_bloqueado.keras", compile=False)
        graficos_finales(model, test, chosen)
        return
    if (RESULTS / "lab6_prueba.json").exists():
        raise SystemExit("Prueba ya consultada. Conserva el informe y trabaja una nueva comparación con validación.")
    x, y = train
    augmented = (np.concatenate([x, x[:, :, ::-1, :]]), np.tile(y, 2))
    for name, data in [("control_aumento", train), ("cnn_aumentada", augmented)]:
        keras.utils.set_random_seed(SEED)
        entrenar(arquitectura("cnn"), data, val, name, args.epochs)
    names = ["mlp", "cnn", "cnn_dropout", "congelada", "ajuste_fino",
             "control_aumento", "cnn_aumentada"]
    records = []
    for name in names:
        model = keras.models.load_model(MODELS / f"{name}.keras", compile=False)
        prob = scores(model, val[0])
        for threshold in [.3, .4, .5, .6, .7]:
            records.append({"modelo": name, **metricas(val[1], prob, threshold)})
    chosen = max(records, key=lambda row: (row["f1"], row["recall"], row["especificidad"]))
    escribir(RESULTS / "lab6_validacion.json", records)
    model = keras.models.load_model(MODELS / f"{chosen['modelo']}.keras", compile=False)
    oclusion(model, val[0][val[1] == 1])
    model.save(MODELS / "final_bloqueado.keras")
    escribir(lock, chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("laboratorio", choices=["3", "4", "5", "6"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=.25)
    parser.add_argument("--fine-lr", type=float, default=.0004)
    parser.add_argument("--prueba", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.dropout < 1 or args.fine_lr <= 0:
        parser.error("Revisa épocas, dropout y tasa de ajuste fino.")
    if args.prueba and args.laboratorio != "6":
        parser.error("--prueba corresponde al laboratorio 6.")
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    keras.utils.set_random_seed(SEED)
    data, rows = cargar()
    train, val = data["entrenamiento"], data["validacion"]
    if args.laboratorio == "3":
        lab3(train, val, rows, args)
    elif args.laboratorio == "4":
        lab4(train, val, args)
    elif args.laboratorio == "5":
        lab5(train, val, data["fuente"], args)
    else:
        lab6(train, val, data["prueba"] if args.prueba else None, args)


if __name__ == "__main__":
    main()
