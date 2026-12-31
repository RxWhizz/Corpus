// Texts of the application in Spanish and English. Only what people read is here: the
// values stored in measurements.json, the CSV columns and the command options never change.
const TRANSLATIONS = {
    es: {
        'app.language': 'Idioma',
        'panel.title': 'Medición de partículas',
        'step.image': '1. Imagen',
        'step.sample': '2. Tipo de muestra',
        'step.scale': '3. Escala',
        'step.process': '4. Procesar y revisar',

        'field.uiMode': 'Flujo de trabajo',
        'option.easy': 'Fácil: básico y guiado',
        'option.advanced': 'Avanzado: todos los ajustes',
        'field.image': 'Imagen',
        'image.choose': 'Elegir imagen…',
        'image.none': 'Ninguna imagen elegida',
        'field.shape': '1. Forma',
        'option.spheres': 'Esferas núcleo-corteza',
        'option.pellets': 'Pellets o varillas núcleo-corteza',
        'option.decorated': 'Nanopartículas decoradas',
        'option.generic': 'Partículas genéricas',
        'field.measure': '2. Qué medir',
        'option.both': 'Medir ambos por separado',
        'option.au': 'Medir decoraciones de Au',
        'option.sio2': 'Medir portadores de SiO2',
        'field.scale': '3. Longitud de escala (nm)',
        'help.scale': 'Número impreso junto a la barra de escala, p. ej. 50.',
        'field.binDecoration': 'Ancho de barra, decoración (nm)',
        'field.binCarrier': 'Ancho de barra, portador (nm)',
        'field.manualScalePx': 'Longitud manual de la barra de escala (px)',
        'placeholder.optional': 'opcional',
        'help.manualScalePx': 'Déjalo vacío si la detección automática es correcta.',
        'field.excludeEdges': 'Excluir partículas en el borde',
        'field.backend': 'Motor de segmentación',
        'option.classical': 'Clásico (OpenCV)',
        'option.ai': 'IA (YOLO-seg · requiere revisión)',
        'option.hybrid': 'Híbrido (YOLO + respaldo clásico)',
        'field.modelSelect': 'Pesos YOLO-seg detectados (.pt)',
        'option.noModel': '(Seleccionar o buscar archivo .pt)',
        'field.modelPath': 'Ruta de pesos (.pt)',
        'button.browseModel': 'Buscar .pt…',
        'help.aiLimits': 'Los límites de tamaño y forma que trae cada tipo de muestra no se aplican a la IA. Solo cuentan los que cambies tú en el modo avanzado.',

        'group.filters': 'Filtros de partículas',
        'field.auMin': 'Radio mín. Au/Núcleo (nm)',
        'field.auMax': 'Radio máx. Au/Núcleo (nm)',
        'field.sio2Min': 'Radio mín. SiO2/Exterior (nm)',
        'field.sio2Max': 'Radio máx. SiO2/Exterior (nm)',
        'field.watershed': 'Separar partículas redondas en contacto',
        'field.includeHoles': 'Incluir huecos internos',
        'field.minCircularity': 'Circularidad mínima',
        'field.maxCircularity': 'Circularidad máxima',
        'field.minElongation': 'Elongación mínima',
        'field.maxElongation': 'Elongación máxima',

        'group.segmentation': 'Ayudas de segmentación',
        'field.contrast': 'Estrategia de contraste',
        'option.darkParticles': 'Partículas oscuras sobre fondo claro',
        'option.brightShells': 'Cortezas claras o portador con poco contraste',
        'option.manualGray': 'Rango de gris manual',
        'field.grayMin': 'Gris mínimo',
        'field.grayMax': 'Gris máximo',
        'field.reviewView': 'Vista de revisión',
        'option.overlay': 'Contornos superpuestos',
        'option.numbered': 'Objetos numerados',
        'field.aiConfidence': 'Confianza mínima de la IA',
        'field.cleanupOpening': 'Apertura de limpieza (fracción del diámetro)',
        'field.maskCleanup': 'Limpiar las máscaras (quitar fragmentos y puentes)',
        'field.autoImageSize': 'Tamaño automático (evita bordes cortados en partículas grandes)',

        'button.process': 'Procesar imagen',
        'button.processing': 'Procesando…',
        'button.restore': 'Restaurar configuración',

        'scaleLine.title': 'Línea de escala manual',
        'scaleLine.help': 'Haz clic en los dos extremos de la barra de escala impresa. La longitud en px se rellena sola.',
        'scaleLine.mark': 'Marcar barra de escala',
        'scaleLine.clear': 'Limpiar barra de escala',
        'scaleLine.none': 'Sin línea de escala marcada.',
        'scaleLine.first': 'Haz clic en el primer extremo de la barra de escala impresa.',
        'scaleLine.second': 'Primer punto marcado. Haz clic en el otro extremo de la barra.',
        'scaleLine.length': 'Escala manual: {px} px',
        'scaleLine.typed': 'Se usa la longitud de barra escrita a mano.',
        'scaleLine.previewFailed': 'No se pudo cargar la vista previa de escala.',

        'manual.start': 'Medición manual',
        'manual.cancel': 'Cancelar',
        'manual.clickCenter': '1. Haz clic en el centro de la partícula.',
        'manual.clickEdge': '2. Haz clic en el borde de la partícula.',
        'manual.estimate': 'Diámetro estimado: {nm} nm',
        'manual.ready': 'Listo. Agrégala al histograma o mide de nuevo.',
        'manual.noScale': 'Sin escala disponible. Procesa la imagen primero.',
        'manual.add': 'Agregar',
        'manual.clear': 'Limpiar',
        'manual.added': 'Añadida: {nm} nm',
        'manual.again': 'Pulsa «Medición manual» para medir otra.',
        'manual.classAu': 'Decoración de Au',
        'manual.classSio2': 'Portador de SiO2',

        'action.edit': 'Editar',
        'action.reject': 'Rechazar',
        'action.close': 'Cerrar',
        'action.save': 'Guardar',
        'action.cancel': 'Cancelar',

        'hint.spheres': 'Para esferas núcleo-corteza. Empareja los núcleos de Au (rojo) con los portadores de SiO2 (cian) y da el diámetro interno, el externo y el espesor de corteza.',
        'hint.pellets': 'Para varillas o pellets. Mide el eje largo del núcleo oscuro de Au y el del portador de SiO2 que lo rodea.',
        'hint.decorated': 'Para nanopartículas de SiO2 decoradas con Au. Detecta las decoraciones oscuras pequeñas y el portador externo para estimar tamaño, número de decoraciones y densidad aproximada.',
        'hint.generic': 'Detector de contornos general para partículas mezcladas. Úsalo cuando la muestra no sea claramente esférica ni alargada.',

        'class.au': 'Decoraciones de Au',
        'class.sio2': 'Portadores de SiO2',
        'status.ready': 'listo',
        'status.needs_review': 'revisar',
        'pair.paired': 'emparejado',
        'pair.partial': 'parcial',
        'pair.decorated_carrier': 'portador decorado',
        'pair.manual': 'manual',

        'summary.none': 'Sin mediciones encontradas',
        'summary.processing': 'Procesando imagen…',
        'summary.mean': 'Media: {value}',
        'summary.decorationsPerCarrier': 'decoraciones por portador',
        'summary.decorationDensity': 'decoraciones / 1000 nm²',
        'summary.aiProposal': 'Propuesta de IA · requiere revisión',
        'summary.localModel': 'modelo local',
        'summary.paired': 'objetos emparejados',
        'summary.meanInner': 'eje mayor interno medio',
        'summary.meanOuter': 'eje mayor externo medio',
        'summary.watershed': 'separaciones watershed',
        'summary.nmPerPx': 'nm por px',
        'summary.scaleBar': 'barra de escala (px)',
        'summary.candidates': 'candidatos: {count}',

        'quantity.Au_decorations_diameter': 'Diámetro de Au',
        'quantity.SiO2_carrier_diameter': 'Diámetro de SiO2',
        'quantity.inner_major_axis': 'Eje mayor interno',
        'quantity.outer_major_axis': 'Eje mayor externo',
        'quantity.shell_thickness': 'Espesor de corteza',

        'backend.Low contrast': 'Contraste bajo',
        'backend.Scale was auto-detected; manual scale is recommended': 'La escala se detectó automáticamente; se recomienda marcarla a mano',
        'backend.Too many edge objects': 'Demasiados objetos en el borde',
        'backend.Many unpaired objects': 'Muchos objetos sin emparejar',
        'backend.no data': 'sin datos',
        'backend.insufficient_n': 'muy pocos datos para evaluar la forma',
        'backend.roughly_normal': 'aproximadamente normal',
        'backend.check_distribution': 'revisar la distribución',
        'backend.not evaluated': 'sin evaluar',

        'chart.innerDiameter': 'Diámetro interno',
        'chart.outerDiameter': 'Diámetro externo',
        'chart.shellThickness': 'Espesor de corteza',
        'chart.innerMajor': 'Eje mayor interno',
        'chart.outerMajor': 'Eje mayor externo',
        'chart.outerMinor': 'Eje menor externo',
        'chart.carrierOuter': 'Portador de SiO2, externo',
        'chart.decorationDensity': 'Densidad de decoraciones',
        'chart.densityUnit': 'decoraciones / 1000 nm²',
        'chart.title': '{name}: distribución de tamaños',
        'chart.binWidth': 'ancho de barra',
        'chart.gaussian': 'Ajuste gaussiano',
        'chart.sizeAxis': 'Tamaño (nm)',
        'chart.frequency': 'Frecuencia',
        'chart.export': 'Exportar PNG',
        'chart.saveTitle': 'Exportar gráfica como PNG',
        'chart.saved': 'Gráfica guardada en:\n{path}',

        'table.title': 'Revisión de mediciones',
        'table.export': 'Exportar CSV',
        'table.object': 'Objeto',
        'table.status': 'Estado',
        'table.inner': 'Eje mayor interno (nm)',
        'table.outer': 'Eje mayor externo (nm)',
        'table.decorations': 'Decoraciones',
        'table.shell': 'Corteza (nm)',
        'table.confidence': 'Confianza',
        'table.flags': 'Indicadores',
        'table.actions': 'Acciones',
        'table.scaleTitle': 'Candidatos de escala',
        'table.method': 'Método',
        'table.width': 'Ancho (px)',
        'table.position': 'Posición',
        'table.noCandidates': 'Sin candidatos. Usa la longitud manual de la barra de escala (px).',

        'csv.none': 'No hay mediciones para exportar.',
        'csv.saveTitle': 'Exportar mediciones como CSV',
        'csv.saved': 'Exportadas {count} mediciones a:\n{path}',

        'dialog.pngFiles': 'Imagen PNG',
        'dialog.modelTitle': 'Seleccionar pesos YOLO-seg (.pt)',
        'dialog.modelFiles': 'Pesos de PyTorch o YOLO',

        'error.positive': '«{field}» debe ser mayor que 0.',
        'error.auRange': 'El radio mínimo de Au/Núcleo debe ser menor que el máximo.',
        'error.sio2Range': 'El radio mínimo de SiO2/Exterior debe ser menor que el máximo.',
        'error.noModel': 'Selecciona un archivo de pesos (.pt) para usar la IA o el modo híbrido.',
        'error.noImage': 'Selecciona una imagen primero.',
        'error.imagePath': 'No se pudo leer la ruta local de la imagen seleccionada.',
        'error.processing': 'No se pudo procesar la imagen.',
        'error.resultsDir': 'No se pudo crear la carpeta de resultados: {detail}'
    },
    en: {
        'app.language': 'Language',
        'panel.title': 'Particle measurement',
        'step.image': '1. Image',
        'step.sample': '2. Sample type',
        'step.scale': '3. Scale',
        'step.process': '4. Process and review',

        'field.uiMode': 'Workflow',
        'option.easy': 'Easy: basic and guided',
        'option.advanced': 'Advanced: all settings',
        'field.image': 'Image',
        'image.choose': 'Choose image…',
        'image.none': 'No image chosen',
        'field.shape': '1. Shape',
        'option.spheres': 'Core-shell spheres',
        'option.pellets': 'Core-shell pellets or rods',
        'option.decorated': 'Decorated nanoparticles',
        'option.generic': 'Generic particles',
        'field.measure': '2. What to measure',
        'option.both': 'Measure both separately',
        'option.au': 'Measure Au decorations',
        'option.sio2': 'Measure SiO2 carriers',
        'field.scale': '3. Scale length (nm)',
        'help.scale': 'Number printed next to the scale bar, e.g. 50.',
        'field.binDecoration': 'Bin width, decoration (nm)',
        'field.binCarrier': 'Bin width, carrier (nm)',
        'field.manualScalePx': 'Manual scale bar length (px)',
        'placeholder.optional': 'optional',
        'help.manualScalePx': 'Leave it empty if the automatic detection is correct.',
        'field.excludeEdges': 'Exclude particles at the edge',
        'field.backend': 'Segmentation engine',
        'option.classical': 'Classical (OpenCV)',
        'option.ai': 'AI (YOLO-seg · needs review)',
        'option.hybrid': 'Hybrid (YOLO + classical fallback)',
        'field.modelSelect': 'YOLO-seg weights found (.pt)',
        'option.noModel': '(Select or browse for a .pt file)',
        'field.modelPath': 'Path to the weights (.pt)',
        'button.browseModel': 'Browse for .pt…',
        'help.aiLimits': 'The size and shape limits that come with each sample type do not apply to the AI. Only those you change in the advanced workflow count.',

        'group.filters': 'Particle filters',
        'field.auMin': 'Min. radius Au/Core (nm)',
        'field.auMax': 'Max. radius Au/Core (nm)',
        'field.sio2Min': 'Min. radius SiO2/Outer (nm)',
        'field.sio2Max': 'Max. radius SiO2/Outer (nm)',
        'field.watershed': 'Split touching round particles',
        'field.includeHoles': 'Include inner holes',
        'field.minCircularity': 'Minimum circularity',
        'field.maxCircularity': 'Maximum circularity',
        'field.minElongation': 'Minimum elongation',
        'field.maxElongation': 'Maximum elongation',

        'group.segmentation': 'Segmentation aids',
        'field.contrast': 'Contrast strategy',
        'option.darkParticles': 'Dark particles on a bright background',
        'option.brightShells': 'Bright shells or low-contrast carrier',
        'option.manualGray': 'Manual gray range',
        'field.grayMin': 'Minimum gray',
        'field.grayMax': 'Maximum gray',
        'field.reviewView': 'Review view',
        'option.overlay': 'Overlaid outlines',
        'option.numbered': 'Numbered objects',
        'field.aiConfidence': 'Minimum AI confidence',
        'field.cleanupOpening': 'Cleanup opening (fraction of the diameter)',
        'field.maskCleanup': 'Clean the masks (remove fragments and bridges)',
        'field.autoImageSize': 'Automatic size (avoids cut edges on large particles)',

        'button.process': 'Process image',
        'button.processing': 'Processing…',
        'button.restore': 'Restore settings',

        'scaleLine.title': 'Manual scale line',
        'scaleLine.help': 'Click both ends of the printed scale bar. The length in px is filled in for you.',
        'scaleLine.mark': 'Mark scale bar',
        'scaleLine.clear': 'Clear scale bar',
        'scaleLine.none': 'No scale line marked.',
        'scaleLine.first': 'Click the first end of the printed scale bar.',
        'scaleLine.second': 'First point marked. Click the other end of the bar.',
        'scaleLine.length': 'Manual scale: {px} px',
        'scaleLine.typed': 'Using the bar length typed by hand.',
        'scaleLine.previewFailed': 'The scale preview could not be loaded.',

        'manual.start': 'Manual measurement',
        'manual.cancel': 'Cancel',
        'manual.clickCenter': '1. Click the center of the particle.',
        'manual.clickEdge': '2. Click the edge of the particle.',
        'manual.estimate': 'Estimated diameter: {nm} nm',
        'manual.ready': 'Done. Add it to the histogram or measure again.',
        'manual.noScale': 'No scale available. Process the image first.',
        'manual.add': 'Add',
        'manual.clear': 'Clear',
        'manual.added': 'Added: {nm} nm',
        'manual.again': 'Press “Manual measurement” to measure another one.',
        'manual.classAu': 'Au decoration',
        'manual.classSio2': 'SiO2 carrier',

        'action.edit': 'Edit',
        'action.reject': 'Reject',
        'action.close': 'Close',
        'action.save': 'Save',
        'action.cancel': 'Cancel',

        'hint.spheres': 'For core-shell spheres. Pairs the Au cores (red) with the SiO2 carriers (cyan) and reports inner diameter, outer diameter and shell thickness.',
        'hint.pellets': 'For rods or pellets. Measures the long axis of the dark Au core and that of the SiO2 carrier around it.',
        'hint.decorated': 'For SiO2 nanoparticles decorated with Au. Detects the small dark decorations and the outer carrier to estimate size, number of decorations and approximate density.',
        'hint.generic': 'General contour detector for mixed particles. Use it when the sample is not clearly spherical or rod-like.',

        'class.au': 'Au decorations',
        'class.sio2': 'SiO2 carriers',
        'status.ready': 'ready',
        'status.needs_review': 'review',
        'pair.paired': 'paired',
        'pair.partial': 'partial',
        'pair.decorated_carrier': 'decorated carrier',
        'pair.manual': 'manual',

        'summary.none': 'No measurements found',
        'summary.processing': 'Processing image…',
        'summary.mean': 'Mean: {value}',
        'summary.decorationsPerCarrier': 'decorations per carrier',
        'summary.decorationDensity': 'decorations / 1000 nm²',
        'summary.aiProposal': 'AI proposal · needs review',
        'summary.localModel': 'local model',
        'summary.paired': 'paired objects',
        'summary.meanInner': 'mean inner major axis',
        'summary.meanOuter': 'mean outer major axis',
        'summary.watershed': 'watershed splits',
        'summary.nmPerPx': 'nm per px',
        'summary.scaleBar': 'scale bar (px)',
        'summary.candidates': 'candidates: {count}',

        'quantity.Au_decorations_diameter': 'Au diameter',
        'quantity.SiO2_carrier_diameter': 'SiO2 diameter',
        'quantity.inner_major_axis': 'Inner major axis',
        'quantity.outer_major_axis': 'Outer major axis',
        'quantity.shell_thickness': 'Shell thickness',

        'backend.Low contrast': 'Low contrast',
        'backend.Scale was auto-detected; manual scale is recommended': 'The scale was detected automatically; marking it by hand is recommended',
        'backend.Too many edge objects': 'Too many objects at the edge',
        'backend.Many unpaired objects': 'Many unpaired objects',
        'backend.no data': 'no data',
        'backend.insufficient_n': 'too few data to assess the shape',
        'backend.roughly_normal': 'roughly normal',
        'backend.check_distribution': 'check the distribution',
        'backend.not evaluated': 'not evaluated',

        'chart.innerDiameter': 'Inner diameter',
        'chart.outerDiameter': 'Outer diameter',
        'chart.shellThickness': 'Shell thickness',
        'chart.innerMajor': 'Inner major axis',
        'chart.outerMajor': 'Outer major axis',
        'chart.outerMinor': 'Outer minor axis',
        'chart.carrierOuter': 'SiO2 carrier, outer',
        'chart.decorationDensity': 'Decoration density',
        'chart.densityUnit': 'decorations / 1000 nm²',
        'chart.title': '{name}: size distribution',
        'chart.binWidth': 'bin width',
        'chart.gaussian': 'Gaussian fit',
        'chart.sizeAxis': 'Size (nm)',
        'chart.frequency': 'Frequency',
        'chart.export': 'Export PNG',
        'chart.saveTitle': 'Export chart as PNG',
        'chart.saved': 'Chart saved to:\n{path}',

        'table.title': 'Measurement review',
        'table.export': 'Export CSV',
        'table.object': 'Object',
        'table.status': 'Status',
        'table.inner': 'Inner major axis (nm)',
        'table.outer': 'Outer major axis (nm)',
        'table.decorations': 'Decorations',
        'table.shell': 'Shell (nm)',
        'table.confidence': 'Confidence',
        'table.flags': 'Flags',
        'table.actions': 'Actions',
        'table.scaleTitle': 'Scale candidates',
        'table.method': 'Method',
        'table.width': 'Width (px)',
        'table.position': 'Position',
        'table.noCandidates': 'No candidates. Use the manual scale bar length (px).',

        'csv.none': 'There are no measurements to export.',
        'csv.saveTitle': 'Export measurements as CSV',
        'csv.saved': 'Exported {count} measurements to:\n{path}',

        'dialog.pngFiles': 'PNG image',
        'dialog.modelTitle': 'Select YOLO-seg weights (.pt)',
        'dialog.modelFiles': 'PyTorch or YOLO weights',

        'error.positive': '“{field}” must be greater than 0.',
        'error.auRange': 'The minimum Au/Core radius must be smaller than the maximum.',
        'error.sio2Range': 'The minimum SiO2/Outer radius must be smaller than the maximum.',
        'error.noModel': 'Select a weights file (.pt) to use the AI or hybrid engine.',
        'error.noImage': 'Select an image first.',
        'error.imagePath': 'The local path of the selected image could not be read.',
        'error.processing': 'The image could not be processed.',
        'error.resultsDir': 'The results folder could not be created: {detail}'
    }
};

const STORAGE_KEY = 'corpus.language';
const textValues = new WeakMap();
let language = 'en';

// The saved choice wins; otherwise Spanish on a Spanish system and English on any other.
function initialLanguage(saved, systemLanguage) {
    if (Object.hasOwn(TRANSLATIONS, saved || '')) return saved;
    return /^es\b/i.test(systemLanguage || '') ? 'es' : 'en';
}

function currentLanguage() {
    return language;
}

function t(key, values = {}) {
    const text = TRANSLATIONS[language][key];
    if (text === undefined) throw new Error(`Missing text: ${key}`);
    return text.replace(/\{(\w+)\}/g, (_, name) => String(values[name]));
}

// Codes and messages that come from Python. An unknown one is shown as it arrives.
function translateCode(group, code) {
    const key = `${group}.${code}`;
    return Object.hasOwn(TRANSLATIONS[language], key) ? t(key) : String(code ?? '');
}

// Writes a text that follows later changes of language. A null key empties the element.
function setText(element, key, values = {}) {
    if (!key) {
        delete element.dataset.i18n;
        element.textContent = '';
        return;
    }
    element.dataset.i18n = key;
    textValues.set(element, values);
    element.textContent = t(key, values);
}

function applyTranslations() {
    document.documentElement.lang = language;
    document.querySelectorAll('[data-i18n]').forEach((element) => {
        element.textContent = t(element.dataset.i18n, textValues.get(element));
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach((element) => {
        element.placeholder = t(element.dataset.i18nPlaceholder);
    });
}

function setLanguage(next) {
    language = initialLanguage(next, '');
    localStorage.setItem(STORAGE_KEY, language);
    applyTranslations();
}

function loadLanguage() {
    language = initialLanguage(localStorage.getItem(STORAGE_KEY), navigator.language);
    applyTranslations();
}

module.exports = {
    TRANSLATIONS, applyTranslations, currentLanguage, initialLanguage, loadLanguage, setLanguage, setText, t, translateCode
};
