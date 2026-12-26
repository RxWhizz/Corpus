# Protocolo de Validación Científica Au@SiO2 (nm reales vs. ImageJ/Fiji y Ablaciones)

Este documento define el protocolo reproducible para validar los modelos de segmentación de Corpus en nanómetros reales ($D_{\text{core}}$, $D_{\text{total}}$, $t_{\text{shell}}$) y reportar ablaciones con varianza estadística.

## 1. Conjunto de prueba externo sin sesgo de pre-etiquetado

Para evitar que la evaluación herede el sesgo de propuestas automáticas previas:

1. Seleccionar **8–15 artículos o muestras independientes** de `Au@SiO2` con barra de escala visible que nunca hayan intervenido en `train` ni `val`.
2. Abrir el paquete en modo **manual puro** (`--blind`):
   ```bash
   python training/review_proposals.py --package data/annotations/external_test_au_sio2 --blind
   ```
3. En cada imagen:
   - Calibrar la barra de escala con la tecla **`C`** (2 puntos + longitud impresa en nm) → se guarda `nm_per_px` en `scales.csv` y `result.json`.
   - Trazar manualmente `Au_core` (`1`) y `SiO2_outer` (`2`), alternando visibilidad con **`H`** para verificar el borde físico real.
   - Registrar el tiempo manual por imagen (para comparar frente a Corpus asistido).
4. Importar a COCO maestro conservando `nm_per_px` y `annotation_origin=manual_from_scratch`:
   ```bash
   python training/import_label_studio.py \
     --export data/annotations/external_test_au_sio2/result.json \
     --out data/annotations/external_test_au_sio2_coco.json \
     --image-root data/annotations/external_test_au_sio2/images
   ```

## 2. Validación metrológica en nm reales (Bland-Altman e identidad)

Ejecutar el puente hacia `corpus.validation` tanto para el método clásico como para el modelo IA (con y sin `clean_instance_mask`):

```bash
python training/evaluate_metrology_validation.py \
  --reference-coco data/annotations/external_test_au_sio2_coco.json \
  --backend classical \
  --out reports/validation_external_classical

python training/evaluate_metrology_validation.py \
  --reference-coco data/annotations/external_test_au_sio2_coco.json \
  --backend ai --model data/models/best.pt \
  --out reports/validation_external_ai_clean

python training/evaluate_metrology_validation.py \
  --reference-coco data/annotations/external_test_au_sio2_coco.json \
  --backend ai --model data/models/best.pt --no-cleanup \
  --out reports/validation_external_ai_raw
```

Salidas generadas en cada carpeta:
- `report.md`, `report.json`, `metrics.csv`: MAE, RMSE, sesgo medio, límites Bland-Altman (95 %), $R^2$ respecto a la identidad ($y = x$), Pearson $r$, `precision` y `recall` para `core_nm`, `outer_nm` y `shell_nm`.
- `per_image_bias.csv`: sesgo relativo medio por imagen/artículo para diagnosticar desvíos sistemáticos entre muestras.
- Gráficos PNG de identidad y Bland-Altman para publicación.

## 3. Matriz de ablaciones y reproducibilidad (Colab / GPU)

Empaquetar el bundle con splits estratificados y balanceados por instancias (o 5-fold por artículo):

```bash
python training/package_colab_bundle.py \
  --coco data/annotations/union_v10_coco.json \
  --split-by-layer --balance-by-instances \
  --train-only-layers real_near,real_near_emps,real_near_stars --clean
```

| Experimento | Comando clave (`training/colab_run_training.py`) | Semillas / Folds | Métricas a reportar |
|---|---|---|---|
| Clásico (OpenCV) | `benchmark_segmentation_backends.py --backend classical` | Test fijo | IoU, $D_{\text{core}}$, $D_{\text{total}}$, $t_{\text{shell}}$ |
| COCO baseline (v10) | `--full --flipud 0 --degrees 0 --seed {0,1,2}` | 3 semillas | Media ± DE de mAP50-95, error mediano y P90 |
| COCO + augments TEM | `--full --flipud 0.5 --degrees 180 --seed {0,1,2}` | 3 semillas | Ganancia de invariancia rotacional |
| Pretraining EM + TEM | `--full --weights emps_particle_best.pt --flipud 0.5 --degrees 180 --seed {0,1,2}` | 3 semillas | Efecto del transfer learning en EM |
| 5-Fold por artículo | `--folds 5 --fold {0..4}` con la mejor receta | 5 folds | IC 95 % en `real_exact`, `bbox_clip_fraction` y sesgo por imagen |
