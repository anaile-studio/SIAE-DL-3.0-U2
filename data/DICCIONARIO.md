# Datos del caso didáctico

`superficies.npz` contiene `x` (896 × 24 × 24 × 1, float32 en [0,1]) e `y` (896 etiquetas). Cada lote contiene 20 piezas conformes y 12 defectuosas. La división objetivo es 384/128/128 imágenes y la fuente distinta aporta 256. Las imágenes se generan mediante textura, iluminación, ruido y, cuando corresponde, una marca oscura. La orientación de la textura y de las marcas cambia en la fuente.

| Campo CSV | Interpretación |
|---|---|
| imagen_id | Índice de la imagen en ambos arrays |
| lote_id | Unidad de agrupación de la partición y nivel compartido de iluminación |
| particion | entrenamiento, validacion, prueba o fuente |
| iluminacion_lote | Componente base de intensidad en ambos grupos |
| defecto | 0 conforme y 1 defecto |

Lote, partición y etiqueta quedan fuera de las entradas de los modelos. Los píxeles se generan directamente en la escala [0,1]. Toda modificación del pipeline que aprenda un parámetro debe ajustarlo solo con entrenamiento. Este conjunto simula diversidad limitada en texturas y defectos y no representa una línea de producción real.
