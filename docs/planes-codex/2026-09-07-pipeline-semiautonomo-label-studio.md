# Plan: Pipeline Semi-Autónomo de Ingesta, Extracción y Labeling con Label Studio

## Summary

Construir un flujo local-first donde Corpus/Codex hace el trabajo repetitivo: buscar fuentes legales, descargar PDFs permitidos, extraer figuras, separar TEM/gráficas/abstracts, deduplicar, pre-etiquetar candidatos y crear un paquete de Label Studio. Label Studio queda como estación de revisión y anotación asistida con SAM; las máscaras finales siguen siendo humanas/SAM-corregidas y exportables a COCO/YOLO-seg.

Defaults elegidos: **Label Studio local + SAM**, anotación principal con **polígonos**, clases `Au_core` y `SiO2_outer`.

## Key Changes

- **Ingesta legal y trazable**
  - Mantener un registro de fuentes con DOI/URL/licencia/publisher/fecha de acceso/checksum.
  - Descargar solo desde páginas oficiales, PMC, MDPI, Frontiers, Springer OA, Zenodo/Figshare/Dryad u otra fuente con licencia verificable.
  - Rechazar o aislar fuentes con licencia incierta, `NC`, `ND`, paywall, ResearchGate, Academia, Anna’s Archive o mirrors no oficiales.
  - Generar `source_manifest.csv`, `download_manifest.csv` y `license_audit.md`.

- **Extracción + triage**
  - Reusar el extractor de PDFs para generar imágenes bajo `data/interim/figures/...`.
  - Correr triage automático en categorías: `tem`, `graph`, `abstract_or_scheme`, `mixed_figure`, `needs_review`.
  - Separar multipaneles, crear tiles para TEM aglomeradas y conservar procedencia PDF/página/panel.
  - Generar contact sheets para revisión rápida.

- **Deduplicado y prelabel**
  - Deduplicar por SHA256 y por hash perceptual para detectar copias exactas y casi duplicadas.
  - Crear un lote único `core_shell_review_vN` con manifest editable.
  - Prelabel automático de revisión:
    - `core_shell_candidate`
    - `needs_review`
    - `decorated_or_other`
    - `not_core_shell`
  - Las prelabels no son ground truth; solo deciden qué entra a Label Studio.

- **Label Studio + SAM**
  - Generar paquete Label Studio con:
    - `tasks.json`
    - `label_config.xml`
    - `manifest.csv`
    - `annotation_policy.md`
    - `contact_sheet.png`
  - Configuración de labeling:
    - clasificación de imagen: `core_shell_candidate`, `decorated_or_other`, `not_core_shell`, `needs_review`
    - polígonos de instancia: `Au_core`, `SiO2_outer`
  - Usar SAM/ML backend como asistente local para acelerar máscaras, pero guardar polígonos revisados como salida principal.
  - Exportar desde Label Studio en JSON; Corpus convierte a COCO maestro y luego YOLO-seg.

- **Auditoría y entrenamiento-ready**
  - Importar Label Studio JSON y normalizar a COCO con categorías fijas.
  - Validar que cada imagen entrenable tenga ambas clases cuando aplique.
  - Excluir imágenes sin polígonos, sin licencia aceptable, gráficas, esquemas y objetos `needs_review`.
  - Crear splits por fuente/figura, no por crop aleatorio.
  - Generar `training_dataset_audit.md`, `metadata_audit.md` y paquete Colab.

## Implementation Interfaces

- Comandos principales:
  - `python training/ingest_sources.py --sources sources.csv --out data/external/papers`
  - `python training/extract_paper_figures.py --batch data/external/papers --out data/interim/figures/pdf_extracted`
  - `python training/triage_pdf_figures.py --input data/interim/figures/pdf_extracted --out data/interim/figures/triaged --clean`
  - `python training/build_review_batch.py --triage data/interim/figures/triaged --out data/annotations/core_shell_review_v0`
  - `python training/apply_review_prelabels.py --manifest ... --prelabels ... --cvat-out ...`
  - `python training/export_label_studio_package.py --review-batch data/annotations/core_shell_review_v0 --out data/annotations/label_studio_core_shell_v0`
  - `python training/import_label_studio.py --export result.json --out data/annotations/coco_master.json`
  - `python training/prepare_yolo_seg.py --coco data/annotations/coco_master.json`
  - `python training/package_colab_bundle.py --yolo-dir data/training/yolo_seg`

- Label Studio local:
  - Usar Local Storage porque el backend SAM de Label Studio funciona mejor con archivos locales.
  - Proyecto recomendado: `Corpus Au@SiO2 Core-Shell v0`.
  - Labels fijos: `Au_core`, `SiO2_outer`.
  - Formato preferido: `PolygonLabels`; si SAM produce brush/RLE, convertir a polígonos antes de COCO.

- GUI Corpus:
  - Agregar botón `Build Label Studio Package`.
  - Agregar vista `Review Batch` con conteos por prelabel, duplicados, licencia y estado.
  - Agregar botón `Import Label Studio Export`.
  - Mostrar bloqueo suave si faltan máscaras, licencia o metadata.

## Test Plan

- **Ingesta**
  - Fuente CC BY descarga correctamente y genera checksum.
  - Fuente 403/paywall/mirror queda como `manual_or_blocked`, no como descargada.
  - Licencia `NC` o `ND` no entra a `public_demo`.

- **Extracción/triage**
  - PDF fixture produce imágenes y manifest con página/fuente.
  - Gráfica se clasifica como `graph`.
  - Abstract/esquema se clasifica como `abstract_or_scheme`.
  - TEM multipanel se separa en crops.
  - TEM densa genera tiles revisables.

- **Dedup/prelabel**
  - Copias exactas colapsan a una imagen única.
  - Duplicados visuales quedan marcados.
  - Prelabels inválidas fallan con error claro.
  - Paquete Label Studio excluye `not_core_shell`.

- **Label Studio import/export**
  - `tasks.json` carga imágenes locales.
  - Export con polígonos se convierte a COCO.
  - Export con una sola clase queda bloqueado para entrenamiento core-shell.
  - Imágenes sin `Au_core` + `SiO2_outer` quedan fuera de YOLO-seg.

- **Training-ready**
  - `data.yaml` contiene exactamente `Au_core` y `SiO2_outer`.
  - Labels YOLO son polígonos normalizados `[0,1]`.
  - No hay imágenes sin labels.
  - No hay fuga de fuente entre train/val/test.

## Assumptions

- Corpus seguirá siendo la fuente de verdad para metadata, licencia, dedup y auditoría.
- Label Studio será la herramienta principal de revisión/anotación; CVAT queda como alternativa compatible.
- SAM acelera máscaras, pero no reemplaza revisión humana.
- El primer objetivo no es volumen, sino un lote pequeño y limpio de `Au_core` + `SiO2_outer`.
- Referencias usadas: [Label Studio export docs](https://labelstud.io/guide/export), [Label Studio ML backend](https://labelstud.io/guide/ml), [Label Studio SAM](https://labelstud.io/guide/ml_tutorials/segment_anything_model), [Label Studio SAM2](https://labelstud.io/guide/ml_tutorials/segment_anything_2_image).
