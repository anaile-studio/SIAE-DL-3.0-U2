# SIAE-DL 3.0 – Inspección visual

Material docente complementario para el Módulo 5, Unidad 2. Este ZIP incorpora los laboratorios 3–6 del proyecto. Los scripts de la Unidad 1 se conservan en su repositorio original. La operación logística, las superficies y los defectos de esta unidad son sintéticos.

## Ejecutar en VS Code (Python 3.12 recomendado)

Descomprime el ZIP, abre la carpeta SIAE-DL-3.0-U2 y selecciona el intérprete de tu entorno virtual con *Python: Select Interpreter*. Desde la terminal integrada:

```sh
python -m venv .venv
```

Activa el entorno con `.venv\Scripts\Activate.ps1` en PowerShell o `source .venv/bin/activate` en Linux/macOS. En Windows o Linux instala PyTorch CPU antes de las demás dependencias:

```sh
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

En macOS ejecuta solo la segunda instalación, que resuelve PyTorch desde PyPI. La primera instalación requiere internet. Los laboratorios funcionan localmente tras instalar las dependencias.

```sh
python -m src.datos
python -m src.laboratorios 3
python -m src.laboratorios 4
python -m src.laboratorios 5
python -m src.laboratorios 6
```

Revisa `resultados/lab6_validacion.json` y documenta la arquitectura, la métrica y el umbral elegidos. Después ejecuta la evaluación final una vez:

```sh
python -m src.laboratorios 6 --prueba
```

F1 de validación selecciona modelo y umbral. Los desempates usan recall y especificidad. La selección y una copia del modelo quedan fijadas antes de consultar métricas de prueba. Para una corrida desde cero usa una nueva extracción del ZIP. Los resultados incluidos de referencia están en `referencia_cpu/`, separados de las salidas del estudiante.

El notebook `notebooks/SIAE_DL_U2.ipynb` ejecuta los mismos módulos. En Colab sube y extrae el repositorio, usa la carpeta raíz como directorio de trabajo e instala `requirements.txt` si faltan dependencias. Ejecuta el notebook en orden con CPU. El entorno Colab puede tener otras versiones y requiere una sesión con acceso a internet para instalar dependencias.

## Estructura

- `src/datos.py` genera datos y manifiesto con semilla 42. `src/laboratorios.py` contiene cada experimento.
- `data/` contiene los datos precalculados y su diccionario. `models/` y `resultados/` se crean y actualizan al entrenar.
- `referencia_cpu/` contiene una ejecución completa de referencia. Las cifras son mediciones de entrenamiento sobre un dataset sintético.
- `notebooks/` incluye celdas guiadas con el mismo código que ejecuta el manual.

## Comparaciones

- Lab. 3 compara MLP, CNN y CNN con dropout. `--dropout 0.4` permite modificar la regularización. `--epochs` cambia el máximo de épocas.
- Lab. 4 aprende con piezas conformes. El umbral se calcula con percentiles del error de reconstrucción de conformes en validación.
- Lab. 5 preentrena una CNN con 7 lotes fuente y valida ese preentrenamiento con un octavo lote. El origen de pesos es local. No se descargan checkpoints externos. El conjunto objetivo usa lotes distintos. `--fine-lr 0.0002` permite variar la tasa del ajuste.
- Lab. 6 compara un control con su versión aumentada mediante reflexión horizontal en entrenamiento. La semilla, las épocas máximas y la arquitectura son las mismas. Con el doble de ejemplos por época también cambia el número de pasos, lo que limita la atribución del cambio al aumento por sí solo. La oclusión se ejecuta sobre un defecto de validación. Mide sensibilidad a una perturbación local, sin atribuir causalidad.
