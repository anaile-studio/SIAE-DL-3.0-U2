# DOCUMENTACION TECNICA DE LA MEJORA
## Laboratorio 3 - Deep Learning
Autora: Anaile Varas Rojas

### 1. Programa original
src/laboratorios.py

### 2. Programa complementario
src/mejora_lab03_umbral.py

### 3. Limitacion identificada
El laboratorio original utiliza un umbral fijo de 0.50.
La CNN con Dropout de 0.25 genera 48 alertas,
superando la capacidad operacional de 45 revisiones.

### 4. Objetivo de la mejora
Optimizar el umbral de clasificacion considerando
los recursos operacionales disponibles.

### 5. Funciones originales reutilizadas
- cargar: recuperacion de los datos.
- scores: obtencion de probabilidades.
- metricas: evaluacion del rendimiento.
- keras.models.load_model: recuperacion del modelo.

### 6. Funcionalidades incorporadas
- Evaluacion automatizada de multiples umbrales.
- Restriccion de capacidad maxima de 45 revisiones.
- Seleccion de configuraciones factibles.
- Priorizacion de la reduccion de falsos negativos.
- Exportacion de resultados en formato CSV.

### 7. Resultados comprobados
Indicador             Original    Optimizado
Umbral                0.50        0.71
Verdaderos negativos  80          80
Falsos positivos      0           0
Falsos negativos      0           3
Verdaderos positivos  48          45
Recall                1.0000      0.9375
F1                    1.0000      0.9677
Alertas               48          45
Cumple capacidad      NO          SI

### 8. Instrucciones de ejecucion
Desde la carpeta principal del proyecto,
con el entorno virtual activado:

python -m src.mejora_lab03_umbral

### 9. Evidencias
30_optimizacion_umbral.csv
31_codigo_mejora_umbral.py

### 10. Beneficios
- Optimizacion de recursos operacionales.
- Reutilizacion del modelo entrenado.
- Reduccion de entrenamientos innecesarios.
- Automatizacion del analisis de umbrales.
- Trazabilidad de los resultados.

### 11. Limitaciones
La mejora es operacional, no predictiva.
Permanecen tres defectos sin detectar.
El umbral fue seleccionado mediante validacion.
No se ha evaluado el conjunto de prueba.
Los datos utilizados son sinteticos.

### 12. Integridad del programa original
No se modifico el codigo fuente del profesor.
La mejora se implemento mediante un modulo
complementario e independiente.
