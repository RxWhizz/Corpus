# Conjunto v11: unión vigente

Aprobado el 25 de diciembre de 2026. Es la v10 sin cambios más 65 micrografías de las tandas 4 a 7.

| Grupo | Imágenes | Artículos | `Au_core` | `SiO2_outer` |
|---|---|---|---|---|
| Entrenamiento | 193 | 73 | 2150 | 2120 |
| Validación | 26 | 9 | 267 | 267 |
| Prueba | 27 | 9 | 249 | 249 |

| Material | v10 | v11 |
|---|---|---|
| Au@SiO2 (`real_exact`) | 68 | 72 |
| Nanobarras y bipirámides de oro con sílice (`real_near_rods`) | 70 | 76 |
| Nanoestrellas de oro con sílice (`real_near_stars`) | 13 | 14 |
| Otros materiales (`real_near`, `real_near_emps`) | 30 | 84 |

## Reparto fijo

La validación y la prueba son las mismas de la v10, archivo por archivo, y todo lo nuevo va a entrenamiento. Así las notas de los modelos v10 y v11 se pueden comparar. Los grupos están en `configs/splits_v10.csv`.

```bash
python training/prepare_yolo_seg.py --coco coco.json --fixed-splits configs/splits_v10.csv
```

El reparto automático (`--split-by-layer`) habría movido dos artículos de la v10, uno de ellos de validación a prueba.

## Cómo se limpiaron las tandas 4 a 7

- Eran 172 figuras, casi todas compuestas y con micrografías repetidas. Se recortó cada micrografía desde el PDF y se descartaron SEM, gráficas, dibujos y partículas sin corteza visible.
- `source_id` es el DOI y el material sale del pie de figura, cuando lo indica.
- Una persona revisó las 68 micrografías resultantes: aprobó 65 y rechazó 3.

## Entrenamientos con la v11

Dos entrenamientos el 25 de diciembre de 2026 en una Tesla T4 de Colab, con las mismas versiones que la v10 y semilla 0. Gasto: 0,86 unidades.

| | Receta | Vueltas | Mejor vuelta | Duración |
|---|---|---|---|---|
| A | La de la v10 | 52, parada temprana | 32 | 17 min |
| B | Con volteo vertical (0,5) y giros (±180°) | 75 | 65 | 25 min |

**Regla de elección, fijada antes de entrenar:** menor error medio de diámetro en validación, sin perder más de 1 punto de F1 frente al otro. La prueba se quitó de la máquina de Colab. Todas las medidas usan limpieza de contornos y tamaño automático.

| Validación (26 imágenes) | F1 | Error de diámetro |
|---|---|---|
| Modelo v10 | 93,5 | 4,7 % |
| A | 91,7 | 5,1 % |
| B | 93,0 | 5,4 % |

A quedó descartado por F1 (1,3 puntos menos que B), así que se eligió B y se midió una sola vez en prueba:

| Prueba (27 imágenes) | F1 | Precisión | Cobertura | Error de diámetro | Error en Au@SiO2 |
|---|---|---|---|---|---|
| Modelo v10 | 94,7 | 91,9 | 97,8 | 4,6 % | 4,4 % |
| B | 93,6 | 89,4 | 98,2 | 3,8 % | 3,7 % |

**Conclusión: no está demostrado que la v11 mejore el modelo.** En prueba, B baja el error 0,8 puntos (intervalo del 95 %: −1,55 a −0,10), pero en validación lo sube 0,5 (−0,13 a +1,27). Sumando las 53 imágenes, los dos modelos quedan prácticamente empatados. B propone además más partículas que no están en las etiquetas.

Cada receta se entrenó una sola vez, así que tampoco se conoce cuánto cambia el resultado al repetir. **El modelo v10 sigue siendo el que usan la app y el revisor.**

Modelos y registros: `/mnt/datos/CORPUS/colab/resultados_v11/`. Scripts de medida: `/mnt/datos/CORPUS/colab/tamano/compara.py`.

## Validación cruzada: con y sin giros

Diez entrenamientos el 25 de diciembre de 2026 en una Tesla T4 de Colab (unas 4 horas, 5 unidades). Las 148 imágenes de Au@SiO2 y nanobarras se repartieron en 5 grupos sin artículos compartidos. En cada vuelta, 3 grupos entrenan, 1 valida y 1 mide, así que cada imagen se mide una vez con un modelo que no la ha visto. Los demás materiales solo entrenan.

**Regla, fijada antes de entrenar:** los giros ganan solo si el intervalo del 95 % del cambio de error queda entero por debajo de 0 y el F1 no baja más de 1 punto. El intervalo se calcula remuestreando artículos.

| | Imágenes | Error A, sin giros | Error B, con giros | Cambio (puntos) | Intervalo del 95 % | F1 A | F1 B |
|---|---|---|---|---|---|---|---|
| Todo | 148 | 4,50 % | 4,79 % | +0,29 | −0,09 a +0,80 | 91,4 | 91,6 |
| Au@SiO2 | 72 | 4,14 % | 4,77 % | +0,63 | +0,02 a +1,62 | 89,4 | 89,3 |
| Nanobarras | 76 | 4,84 % | 4,82 % | −0,02 | −0,38 a +0,44 | 92,9 | 93,4 |

El error se calcula sobre 146 imágenes; en las otras dos, al menos una receta no acertó ninguna partícula medible.

**Conclusión: los giros no mejoran la medida. Se queda la receta A** (`--flipud 0 --degrees 0`). Ojo: `training/colab_run_training.py` y `configs/training/au_sio2_v1.yaml` todavía traen los giros activados por defecto.

- La diferencia en Au@SiO2 depende de un solo artículo (10.3390/ma17102213). Sin él queda en +0,26 (−0,07 a +0,62). Esta comprobación se decidió después de ver los resultados.
- Estos modelos entrenan con menos imágenes que el modelo v10, y cada uno se entrenó una vez. Sirven para comparar recetas y estimar el error en artículos nuevos, no para sustituir al modelo v10.

Imágenes por corregir, todas de ese artículo: `core_shell_review_v2_800_0001`, `_0024` y `_0553` muestran **la misma partícula**. La `_0553` es además una figura con tres paneles y solo está marcado uno, y la `_0024` tiene partículas sin marcar arriba.

Datos, modelos y análisis: `/mnt/datos/CORPUS/colab/cruzada/` (`REGLA.md`, `analiza.py`, `analisis.txt`, `sensibilidad.txt`).

## Limitaciones

- Solo 4 de las 65 imágenes nuevas son de Au@SiO2.
- Ninguna imagen nueva tiene escala en nm por píxel.
- `au_sio2_b47_002` marca cada grupo de oros con un solo contorno; `au_sio2_b47_001` y `au_sio2_b47_054` marcan cada oro por separado.
- La licencia de las 10 imágenes de EMPS sigue pendiente de verificar.

## Versión pública (2026-12-26)

El conjunto interno tiene 246 imágenes; el público, 214 de 76 artículos. Se quitan 32, todas de entrenamiento: 10 de EMPS (Elsevier, sin CC BY registrada), 2 repetidas (`core_shell_review_v2_800_0024` y `_0553`) y 20 figuras que seis artículos de revisión reprodujeron de otras editoriales con permiso, que la licencia CC BY de la revisión no cubre:

- `10.1007/s40820-018-0194-4` (12), `10.3390/nano13081342` (2), `10.3390/jfb15060158` (2), `10.3390/nano10040675` (2), `10.1088/1468-6996/16/3/034610` (1), `10.3390/ma14061339` (1).

Al buscar imágenes nuevas hay que mirar también el pie de figura, no solo la licencia del artículo.
