# Entrenamiento piloto v10: segmentación de Au@SiO2

Métodos del primer entrenamiento con el conjunto `union_v10`, lanzado el 25 de diciembre de 2026.
Los valores salen de `args.yaml`, `full.log` y `manifest.csv` de esta ejecución, no de los valores por defecto documentados.

## Plataforma

| | |
|---|---|
| Servicio | Google Colab, controlado con `google-colab-cli` 0.8.1 |
| GPU | NVIDIA Tesla T4, 1 unidad, 14 913 MiB visibles para PyTorch |
| CPU y memoria | 2 núcleos, 12 GB |
| Coste | 1,32 unidades de cálculo por hora |
| Software | Python 3.13.18, PyTorch 2.14.1 (CUDA 13.0), Ultralytics 8.4.255 |
| Script | `training/colab_run_training.py --full --epochs 75 --imgsz 1024 --batch 4` |
| Paquete de datos | SHA-256 `4ecfd8ab20f30c0d48c2ba2fcc81c844166868e0cf6158f22f2f9f559cf38cfc` |

## Datos

181 imágenes TEM de 63 artículos, con 2140 núcleos (`Au_core`) y 2126 contornos exteriores (`SiO2_outer`).

- **Origen:** 171 imágenes con licencia CC BY verificada y 10 del conjunto EMPS con la licencia pendiente de verificar.
- **Etiquetado:** propuestas automáticas (SAM y umbral de gris guiado por el núcleo), revisadas por una persona imagen por imagen.
- **Criterio:** se marca toda partícula con núcleo y corteza visibles, también si está solapada o cortada por el borde. No se marcan bordes sin núcleo, oro suelto ni el oscurecimiento gradual por grosor.
- **`SiO2_outer`** es el contorno completo de la partícula, núcleo incluido, porque de él sale el diámetro total.

## Reparto

| Grupo | Imágenes | Artículos | `Au_core` | `SiO2_outer` |
|---|---|---|---|---|
| Entrenamiento | 128 | 45 | 1624 | 1610 |
| Validación | 26 | 9 | 267 | 267 |
| Prueba | 27 | 9 | 249 | 249 |

| Material | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| Au@SiO2 (`real_exact`) | 44 | 11 | 13 |
| Nanobarras de oro con sílice (`real_near_rods`) | 41 | 15 | 14 |
| Nanoestrellas de oro con sílice (`real_near_stars`) | 13 | – | – |
| Otros materiales (`real_near`, `real_near_emps`) | 30 | – | – |

- **Se reparten artículos enteros,** nunca imágenes sueltas: ninguno aparece en dos grupos. Así la nota no se infla con partículas de la misma muestra.
- **Se reparte dentro de cada material,** con un 20 % de los artículos para validación y otro 20 % para prueba. El orden depende de un hash del DOI, así que es reproducible.
- **Los otros materiales y las nanoestrellas** solo se usan para entrenar.
- **El grupo de prueba** no interviene en el entrenamiento ni en la parada temprana. Se evalúa una vez, al final, con los mejores pesos.

```bash
python training/prepare_yolo_seg.py --coco coco.json --split-by-layer \
  --train-only-layers real_near,real_near_emps,real_near_stars
```

## Modelo y optimización

| | |
|---|---|
| Modelo | YOLO11s-seg, 10,1 millones de parámetros, 33,2 GFLOPs |
| Punto de partida | Pesos preentrenados `yolo11s-seg.pt` (555 de 561 bloques transferidos) |
| Capas congeladas | Ninguna |
| Tamaño de imagen y lote | 1024 px, 4 imágenes |
| Optimizador | AdamW, elegido por `optimizer=auto` |
| Tasa de aprendizaje | 0,001667 inicial; baja linealmente hacia el 1 % de ese valor |
| Calentamiento | 3 vueltas |
| Precisión mixta (AMP) | Sí |
| Semilla | 0, modo determinista |
| `overlap_mask` | **`False`** |

`optimizer=auto` ignora el `lr0=0.01` y el `momentum=0.937` que figuran en `args.yaml`; los valores reales son los de la tabla.

**Por qué `overlap_mask=False`:** el valor por defecto de Ultralytics funde todas las máscaras en una y dibuja las pequeñas encima. Cada núcleo habría recortado su hueco en la corteza, el modelo habría aprendido anillos y el diámetro total saldría mal.

## Control del sobreajuste

| Medida | Valor | Efecto |
|---|---|---|
| **Parada temprana** | `patience=20` | Se detiene si la nota de validación no mejora en 20 vueltas seguidas |
| **Mejores pesos** | `best.pt` | Se conserva la mejor vuelta, no la última |
| Límite de vueltas | 75 | Tope aunque siga mejorando |
| Reparto por artículo | – | La validación mide muestras no vistas |
| Pesos preentrenados | – | Necesita menos datos propios |
| Regularización L2 | `weight_decay=0.0005` | Frena pesos demasiado grandes |
| Mosaico | 1,0; se apaga en las últimas 10 vueltas | Combina 4 imágenes |
| Volteo horizontal | 0,5 | |
| Escala y traslación | ±50 % y ±10 % | |
| Brillo, saturación y tono | 0,4, 0,7 y 0,015 | |
| `dropout`, `mixup`, `copy_paste` | 0 | No se usaron |

La nota que vigila la parada temprana combina cajas y máscaras de las dos clases, sobre las 26 imágenes de validación.

## Control del estancamiento

**Cuando la nota deja de mejorar (meseta):** lo cubre `patience=20`, junto con la bajada gradual de la tasa de aprendizaje. No se usó una reducción automática al detectar la meseta (`ReduceLROnPlateau`), porque Ultralytics no la trae de serie.

**Cuando el proceso se cuelga:** no hubo protección automática.
- La orden se lanzó con `--timeout 0`, es decir, sin límite de espera.
- No se fijó un tiempo máximo (`time`) ni guardado periódico (`save_period=-1`). `last.pt` sí se actualiza en cada vuelta, pero queda en la máquina temporal.
- Si Colab cortara la sesión, se perdería lo que no se hubiera descargado.

Para entrenamientos más largos conviene guardar `last.pt` fuera de la máquina cada pocas vueltas y poner un tiempo máximo.

## Resultados

Se completaron las 75 vueltas en 17 minutos, con un gasto de 0,40 unidades de cálculo en toda la sesión.

| Grupo (mejores pesos) | Precisión | Cobertura | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validación, máscaras | 0,942 | 0,916 | 0,944 | 0,623 |
| **Prueba, máscaras** | **0,929** | **0,957** | **0,965** | **0,686** |
| Prueba, cajas | 0,919 | 0,952 | 0,963 | 0,736 |

### Prueba por material

Confianza mínima 0,25; un acierto exige un solapamiento (IoU) de al menos 0,5.

| Material y clase | Reales | Propuestas | Aciertos | Precisión | Cobertura | IoU medio |
|---|---|---|---|---|---|---|
| Au@SiO2, núcleo | 160 | 169 | 158 | 0,935 | 0,988 | 0,858 |
| Au@SiO2, contorno exterior | 160 | 168 | 156 | 0,929 | 0,975 | 0,864 |
| Nanobarras, núcleo | 89 | 96 | 87 | 0,906 | 0,978 | 0,904 |
| Nanobarras, contorno exterior | 89 | 98 | 86 | 0,878 | 0,966 | 0,850 |

### Error de diámetro

Diámetro del círculo de igual área, comparado con la etiqueta. Solo cuenta partículas acertadas que no tocan el borde.

| Material y clase | Partículas | Sesgo medio | Error absoluto mediano | Percentil 90 |
|---|---|---|---|---|
| Au@SiO2, núcleo | 140 | +2,8 % | 5,6 % | 13,1 % |
| Au@SiO2, contorno exterior | 125 | +1,7 % | 3,5 % | 12,2 % |
| Nanobarras, núcleo | 75 | −1,1 % | 2,2 % | 5,3 % |
| Nanobarras, contorno exterior | 66 | +5,6 % | 3,9 % | 16,8 % |

### Sobreajuste y parada temprana

- **La parada temprana no llegó a activarse.** La mejor vuelta fue la 72 de 75.
- **No hay señales de sobreajuste:** la pérdida de máscaras en validación siguió bajando (1,81 en la vuelta 20, 1,53 en la 50 y 1,32 en la 75).
- **La mejora ya era lenta:** el mAP50-95 de máscaras pasó de 0,594 en la vuelta 50 a 0,617 en la 75. Más vueltas podrían aportar algo, pero poco.

### Fallos vistos en los ejemplos

- **Núcleos muy juntos** que se funden en uno solo.
- **Contornos de corteza irregulares** entre partículas en contacto: tramos rectos, esquinas y trozos sueltos en la partícula vecina.
- **Núcleo inventado** en una partícula sin núcleo claro.
- **Cortezas de poco contraste** en nanobarras, dibujadas más pequeñas de lo que son.

### Limpieza de contornos, sin reentrenar

`corpus.segmentation.clean_instance_mask` se aplica a cada máscara antes de medir: conserva el trozo principal, rellena huecos y corta puentes finos con una apertura circular del 20 % del diámetro. De las 531 máscaras de prueba, 97 tenían trozos sueltos.

El 20 % se eligió con las imágenes de validación. Con un 30 % el error bajaba algo más, pero se perdían 4 núcleos de nanobarras finas. El grupo de prueba no intervino en la elección.

| Prueba | Sesgo medio | Error mediano | Percentil 90 |
|---|---|---|---|
| Au@SiO2, núcleo | +2,8 → +2,3 % | 5,6 → 5,6 % | 13,1 → 14,1 % |
| Au@SiO2, contorno exterior | +1,7 → +1,3 % | 3,5 → 3,6 % | 12,2 → 12,2 % |
| Nanobarras, núcleo | −1,1 → −1,4 % | 2,2 → 2,4 % | 5,3 → 5,6 % |
| Nanobarras, contorno exterior | +5,5 → +5,0 % | 3,9 → 3,7 % | 16,8 → 16,4 % |

Error absoluto medio por partícula, con intervalo del 95 % remuestreando imágenes:

- **Contorno exterior:** de 5,84 a 5,60 %. Mejora pequeña (entre 0,01 y 0,46 puntos).
- **Núcleo:** de 5,59 a 5,54 %. Sin cambio demostrable (entre −0,22 y +0,18 puntos).

**Conclusión:** los contornos quedan mucho más limpios, pero los trozos sueltos no eran la causa principal del error de tamaño, porque ocupan muy poca área.

**De dónde viene el error que queda:** buena parte es un desvío común a toda una imagen. En Au@SiO2, el sesgo del núcleo va de −8,6 % a +10,3 % según la imagen. Además, en los ejemplos hay lados rectos en núcleos y cortezas; una causa posible, sin comprobar, es que Ultralytics recorta cada máscara con su caja, y una caja algo pequeña le quita un borde.

### Tamaño de la imagen al medir, sin reentrenar

Con partículas grandes, el modelo corta los bordes en línea recta. Se probó a reducir la imagen antes de pasarla, siempre con la limpieza de contornos.

- **Regla fijada antes de medir:** menor error medio de diámetro en validación, con cada imagen contando igual, sin perder más de 1 punto de F1.
- **Probado en validación:** seis tamaños fijos (de 1024 a 320) y un modo automático con ocho límites (de 150 a 700 px).
- **Elegido:** modo automático con límite de 400 px. Se pasa la imagen a 1024; si el diámetro exterior mediano supera 400 px a esa escala, se repite con el primer tamaño de 832, 640, 512, 416 o 320 que lo deje por debajo.
- **Reducir todas las imágenes empeora:** a 640, el F1 de validación baja de 93,1 a 89,2 porque se pierden partículas pequeñas.

Medida única en prueba (error medio por imagen):

| Prueba | Siempre 1024 | Automático | F1 |
|---|---|---|---|
| Todo (27 imágenes) | 5,0 % | 4,6 % | 94,8 → 94,7 |
| Au@SiO2 (13) | 5,4 % | 4,4 % | 95,9 → 95,7 |
| Nanobarras (14) | 4,7 % | 4,8 % | 93,0 → 93,0 |

Solo cambian 7 de las 27 imágenes; en ellas el error medio baja de 4,5 a 2,8 %, con 4 mejores y 3 algo peores. El intervalo del 95 % del cambio total va de −1,00 a +0,03 puntos, así que la mejora es probable, pero no está demostrada. El error mediano por partícula no cambia.

**Dónde está puesto:** en `YOLOSegBackend` como `auto_imgsz`. Viene encendido en la app (casilla «Tamaño automático», o `--no-auto-image-size` para apagarlo) y en el botón «Proponer con YOLO» del revisor. Está apagado por defecto en el resto, para no alterar las comparativas ni la validación en nanómetros. El tamaño usado queda en `backend_metadata.imgsz`.

## Limitaciones

- **Validación pequeña para el objetivo:** solo 41 núcleos de Au@SiO2. La parada temprana depende sobre todo de las nanobarras (226 núcleos).
- **Escala:** a 171 imágenes les falta el dato de nm por píxel. Las notas miden segmentación, no la exactitud de los tamaños.
- **Etiquetas asistidas:** parte de los contornos parte de un umbral o de un grosor de corteza uniforme por imagen, aunque una persona los revisó.
- **Prueba pequeña:** 27 imágenes de 9 artículos, y solo 4 de ellos de Au@SiO2. Las notas pueden cambiar bastante con otros artículos.
- **Una sola ejecución** con una semilla: no se conoce la variación entre repeticiones.
- **Volteo vertical y giros desactivados:** en TEM la orientación no importa, así que activarlos (`flipud`, `degrees`) es una mejora pendiente.

## Comparación con otros modelos (2026-12-25)

Mismo reparto que la v10, una sola semilla. Medido solo en las 26 imágenes de validación (9 artículos); la prueba no se usó.

| Modelo | F1 | Error de diámetro | mAP50 / mAP50-95 de máscara |
|---|---|---|---|
| **v10 (YOLO11s-seg)** | **93,0** | **4,29 %** | 0,944 / 0,623 |
| Mask R-CNN ResNet50-FPN v2 | 89,1 | 5,36 % | no medido |
| YOLO11s-seg desde pesos EMPS | no medido | no medido | 0,937 / 0,610 |
| YOLO11m-seg, parado en la época 59 de 75 | no medido | no medido | 0,918 / 0,574 |

- Mask R-CNN frente a v10, remuestreando artículos (IC 95 %): error +1,07 puntos (−0,25 a +3,40); F1 −4,0 (−9,1 a +2,2). No demuestra que sea peor, pero no hay señal de mejora. Subir su umbral de confianza hasta 0,7 deja el F1 en 89,9 como mucho.
- Mask R-CNN paró en la época 24 por parada temprana; se usa la 12 (pérdida de validación 0,4691).
- La primera versión del entrenador cambiaba la normalización del modelo al validar. Está corregido y lo cubre `tests/test_maskrcnn_baseline.py`.
- Los pesos de los otros dos YOLO no se bajaron antes de cerrar la máquina.
- Archivos: `/mnt/datos/CORPUS/colab/maskrcnn/` (`v10_maskrcnn_bn_s0/`, `compara.py`, `comparacion_val.txt`).

## Detecciones repetidas: solape 0,65 (2026-12-26)

Cuando dos detecciones de la misma clase se solapan más que este valor, se queda una. Antes era 0,70. Se eligió con las 26 imágenes de validación y una regla escrita antes de medir (`/mnt/datos/CORPUS/colab/solape/REGLA.md`); no se entrenó nada.

| Solape | Validación: aciertos / detecciones | F1 | Error | Prueba: aciertos / detecciones | F1 | Error |
|---|---|---|---|---|---|---|
| 0,70 | 500 / 541 | 93,0 | 4,29 % | 487 / 544 | 93,5 | 4,45 % |
| **0,65** | 499 / 537 | 93,2 | 4,32 % | 487 / 538 | 94,0 | 4,46 % |

- La mejora es pequeña: 4 detecciones menos en validación (1 era un acierto) y 6 menos en prueba.
- 0,55 y 0,50 dan F1 93,35 en validación, a menos de 0,2 puntos; la regla prefería entonces el cambio menor. 0,45 sube el error más de 0,1 puntos; 0,40 y 0,30 pierden 3 y 5 aciertos.
- El problema se detectó mirando tres imágenes de prueba, así que la cifra de prueba no es del todo independiente.
- Está en `DEFAULT_OVERLAP_IOU` (`corpus/segmentation/backends.py`), que usan la app, el revisor y los programas de medida. Las tablas anteriores de este documento se midieron con 0,70.
