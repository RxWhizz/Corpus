const fs = require('fs');
const path = require('path');
const electron = require('electron');
const echarts = require('echarts');
const { ipcRenderer, webUtils } = electron;
const { currentLanguage, loadLanguage, setLanguage, setText, t, translateCode } = require('./i18n');

const BROWSER_IMAGE_EXTS = new Set(['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.svg']);

function needsPreviewConversion(filePath) {
  return !BROWSER_IMAGE_EXTS.has(path.extname(filePath).toLowerCase());
}

async function resolvePreviewSrc(filePath) {
  if (!needsPreviewConversion(filePath)) {
    return fileUrl(filePath);
  }
  try {
    const result = await ipcRenderer.invoke('image-to-preview', { imagePath: filePath });
    if (result && result.ok) return result.dataUrl;
  } catch (_) {}
  return null;
}

function selectedFilePath(file) {
    if (!file) {
        return '';
    }
    if (file.path) {
        return file.path;
    }
    if (webUtils && typeof webUtils.getPathForFile === 'function') {
        return webUtils.getPathForFile(file);
    }
    return '';
}

let Scale = document.getElementById('scale');
let Count = document.getElementById('Count');
let CountCarrier = document.getElementById('CountCarrier');
const manualMeasureBar     = document.getElementById('manualMeasureBar');
const manualMeasureBtn     = document.getElementById('manualMeasureBtn');
const manualMeasureStatus  = document.getElementById('manualMeasureStatus');
const manualMeasureResult  = document.getElementById('manualMeasureResult');
const manualMeasureAddArea = document.getElementById('manualMeasureAddArea');
const manualMeasureClass   = document.getElementById('manualMeasureClass');
const manualMeasureAdd     = document.getElementById('manualMeasureAdd');
const manualMeasureClear   = document.getElementById('manualMeasureClear');
const languageSelect = document.getElementById('languageSelect');
const imageInput = document.getElementById('imageInput');
const chooseImageButton = document.getElementById('chooseImageButton');
const imageFileName = document.getElementById('imageFileName');
const measurementMode = document.getElementById('measurementMode');
const shapePreset = document.getElementById('shapePreset');
const uiMode = document.getElementById('uiMode');
const contrastStrategy = document.getElementById('contrastStrategy');
const manualThresholdMin = document.getElementById('manualThresholdMin');
const manualThresholdMax = document.getElementById('manualThresholdMax');
const minCircularity = document.getElementById('minCircularity');
const maxCircularity = document.getElementById('maxCircularity');
const minElongation = document.getElementById('minElongation');
const maxElongation = document.getElementById('maxElongation');
const includeHoles = document.getElementById('includeHoles');
const reviewView = document.getElementById('reviewView');
const auMinRadiusInput = document.getElementById('auMinRadius');
const auMaxRadiusInput = document.getElementById('auMaxRadius');
const sio2MinRadiusInput = document.getElementById('sio2MinRadius');
const sio2MaxRadiusInput = document.getElementById('sio2MaxRadius');
const manualScalePx = document.getElementById('manualScalePx');
const excludeEdges = document.getElementById('excludeEdges');
const watershed = document.getElementById('watershed');
const segmentationBackend = document.getElementById('segmentationBackend');
const aiModelControls = document.getElementById('aiModelControls');
const aiModelSelect = document.getElementById('aiModelSelect');
const aiModelPath = document.getElementById('aiModelPath');
const browseAiModelButton = document.getElementById('browseAiModelButton');
const aiConfidenceInput = document.getElementById('aiConfidence');
const applyMaskCleanup = document.getElementById('applyMaskCleanup');
const autoImageSize = document.getElementById('autoImageSize');
// Size and shape limits. Those the user has not edited come from the preset, which is
// tuned for the classical method, so the backend does not apply them to AI proposals.
const limitInputs = {
    au_min_radius: document.getElementById('auMinRadius'),
    au_max_radius: document.getElementById('auMaxRadius'),
    sio2_min_radius: document.getElementById('sio2MinRadius'),
    sio2_max_radius: document.getElementById('sio2MaxRadius'),
    min_circularity: document.getElementById('minCircularity'),
    max_circularity: document.getElementById('maxCircularity'),
    min_elongation: document.getElementById('minElongation'),
    max_elongation: document.getElementById('maxElongation')
};
const editedLimits = new Set();
for (const [name, input] of Object.entries(limitInputs)) {
    input.addEventListener('input', () => editedLimits.add(name));
}
const cleanupOpeningFractionInput = document.getElementById('cleanupOpeningFraction');
const processButton = document.getElementById('processButton');
const recommendedSettingsButton = document.getElementById('recommendedSettingsButton');
const measurementHint = document.getElementById('measurementHint');
const scaleTool = document.getElementById('scaleTool');
const scaleCanvas = document.getElementById('scaleCanvas');
const scaleLineStatus = document.getElementById('scaleLineStatus');
const markScaleLineButton = document.getElementById('markScaleLineButton');
const clearScaleLineButton = document.getElementById('clearScaleLineButton');
let resultDiv = document.getElementById('result');
const measurementSummary = document.getElementById('measurementSummary');
const measurementDetails = document.getElementById('measurementDetails');

let image = null;
let img = document.createElement('img');
let charts = [];
let scalePreviewImage = null;
let currentPayload = null;
let editingObjectId = null;
let tableSortCol = null;
let tableSortAsc = true;

// Particle overlay
const overlayCanvas = document.createElement('canvas');
overlayCanvas.id = 'particleOverlay';
const particleMenu = document.getElementById('particleMenu');
const particleMenuLabel = document.getElementById('particleMenuLabel');
const pmEditBtn = document.getElementById('pmEditBtn');
const pmRejectBtn = document.getElementById('pmRejectBtn');
const pmCloseBtn = document.getElementById('pmCloseBtn');
let activeParticleId  = null;
let manualMeasureMode = false;
let manualCenter      = null;   // {x, y} in image coords
let manualLastMeasure = null;   // {center, edge, rPx, diamNm} after second click
const rejectedObjects = new Map(); // objectId → {center_x, center_y, radius_px}

function particleDisplayScale() {
    if (!img.naturalWidth) return { sx: 1, sy: 1 };
    return {
        sx: img.offsetWidth  / img.naturalWidth,
        sy: img.offsetHeight / img.naturalHeight
    };
}

function drawParticleOverlay(highlightId) {
    if (!currentPayload || !currentPayload.measurements) return;
    const { sx, sy } = particleDisplayScale();
    overlayCanvas.width  = img.offsetWidth;
    overlayCanvas.height = img.offsetHeight;
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    // Cover rejected particles by painting over with the sampled background color
    if (rejectedObjects.size > 0 && img.complete && img.naturalWidth) {
        let coverCtx = overlayCanvas._coverCtx;
        if (!coverCtx || overlayCanvas._coverSrc !== img.src) {
            const tmp = document.createElement('canvas');
            tmp.width  = img.naturalWidth;
            tmp.height = img.naturalHeight;
            coverCtx = tmp.getContext('2d');
            coverCtx.drawImage(img, 0, 0);
            overlayCanvas._coverCtx = coverCtx;
            overlayCanvas._coverSrc = img.src;
        }
        rejectedObjects.forEach(obj => {
            const cx = obj.center_x * sx;
            const cy = obj.center_y * sy;
            const r  = Math.max(10, (obj.radius_px || 20) * sx) + 3;
            // Sample background color from just outside the circle (8 points)
            const imgCx = obj.center_x;
            const imgCy = obj.center_y;
            const imgR  = (obj.radius_px || 20) + 6;
            let rSum = 0, gSum = 0, bSum = 0, n = 0;
            for (let i = 0; i < 8; i++) {
                const a  = i * Math.PI / 4;
                const px = Math.round(imgCx + Math.cos(a) * imgR);
                const py = Math.round(imgCy + Math.sin(a) * imgR);
                if (px >= 0 && py >= 0 && px < img.naturalWidth && py < img.naturalHeight) {
                    const d = coverCtx.getImageData(px, py, 1, 1).data;
                    rSum += d[0]; gSum += d[1]; bSum += d[2]; n++;
                }
            }
            const col = n > 0
                ? `rgb(${Math.round(rSum/n)},${Math.round(gSum/n)},${Math.round(bSum/n)})`
                : 'rgb(128,128,128)';
            ctx.save();
            ctx.fillStyle   = col;
            ctx.strokeStyle = col;
            ctx.lineWidth   = 5;
            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.restore();
        });
    }

    // Draw active measurements
    currentPayload.measurements.forEach(obj => {
        const cx = obj.center_x * sx;
        const cy = obj.center_y * sy;
        const r  = Math.max(10, (obj.inner ? obj.inner.radius_px : 20) * sx);
        const isHl = obj.object_id === highlightId;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        if (isHl) {
            ctx.fillStyle   = 'rgba(255, 255, 255, 0.25)';
            ctx.fill();
            ctx.strokeStyle = '#facc15';
            ctx.lineWidth   = 3;
        } else {
            ctx.strokeStyle = obj.review_status === 'needs_review'
                ? 'rgba(220, 80, 80, 0.55)'
                : 'rgba(80, 200, 80, 0.55)';
            ctx.lineWidth = 2;
        }
        ctx.stroke();
    });
}

function particleAtPoint(clientX, clientY) {
    if (!currentPayload || !currentPayload.measurements) return null;
    const rect = img.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const { sx, sy } = particleDisplayScale();
    let best = null, bestDist = Infinity;
    currentPayload.measurements.forEach(obj => {
        const cx = obj.center_x * sx;
        const cy = obj.center_y * sy;
        const r  = Math.max(10, (obj.inner ? obj.inner.radius_px : 20) * sx);
        const d  = Math.hypot(cx - mx, cy - my);
        if (d <= r + 8 && d < bestDist) { best = obj; bestDist = d; }
    });
    return best;
}

function showParticleMenu(obj, clientX, clientY) {
    activeParticleId = obj.object_id;
    particleMenuLabel.textContent = `${obj.object_id} · ${translateCode('status', obj.review_status)}`;
    const menuW = 170, menuH = 130;
    const left = Math.min(clientX + 10, window.innerWidth  - menuW - 10);
    const top  = Math.min(clientY + 10, window.innerHeight - menuH - 10);
    particleMenu.style.left    = left + 'px';
    particleMenu.style.top     = top  + 'px';
    particleMenu.style.display = 'block';
    drawParticleOverlay(obj.object_id);
}

function hideParticleMenu() {
    particleMenu.style.display = 'none';
    activeParticleId = null;
    drawParticleOverlay(null);
}

function clientToImageCoords(clientX, clientY) {
    const rect = img.getBoundingClientRect();
    const sx   = img.naturalWidth  / img.offsetWidth;
    const sy   = img.naturalHeight / img.offsetHeight;
    return {
        x: (clientX - rect.left) * sx,
        y: (clientY - rect.top)  * sy
    };
}

function drawManualMeasure(centerImg, edgeImg) {
    const { sx, sy } = particleDisplayScale();
    const ctx = overlayCanvas.getContext('2d');

    if (centerImg) {
        const cx = centerImg.x / sx * sx;   // already in image coords, convert to canvas
        const cy = centerImg.y / sy * sy;
        const cx2 = centerImg.x * (img.offsetWidth  / img.naturalWidth);
        const cy2 = centerImg.y * (img.offsetHeight / img.naturalHeight);

        ctx.save();
        ctx.strokeStyle = '#facc15';
        ctx.fillStyle   = '#facc15';
        ctx.lineWidth   = 2;
        // crosshair at center
        ctx.beginPath(); ctx.moveTo(cx2 - 10, cy2); ctx.lineTo(cx2 + 10, cy2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(cx2, cy2 - 10); ctx.lineTo(cx2, cy2 + 10); ctx.stroke();

        if (edgeImg) {
            const ex2 = edgeImg.x * (img.offsetWidth  / img.naturalWidth);
            const ey2 = edgeImg.y * (img.offsetHeight / img.naturalHeight);
            const rPx = Math.hypot(ex2 - cx2, ey2 - cy2);
            // radius line
            ctx.beginPath(); ctx.moveTo(cx2, cy2); ctx.lineTo(ex2, ey2); ctx.stroke();
            // circle
            ctx.beginPath(); ctx.arc(cx2, cy2, rPx, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(250,204,21,0.7)'; ctx.stroke();
            // dot at edge
            ctx.beginPath(); ctx.arc(ex2, ey2, 4, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
    }
}

function startManualMeasure() {
    manualMeasureMode = true;
    manualCenter      = null;
    setText(manualMeasureBtn, 'manual.cancel');
    manualMeasureBtn.classList.remove('secondary');
    setText(manualMeasureResult, null);
    setText(manualMeasureStatus, 'manual.clickCenter');
    drawParticleOverlay(null);
}

function stopManualMeasure() {
    manualMeasureMode = false;
    manualCenter      = null;
    setText(manualMeasureBtn, 'manual.start');
    manualMeasureBtn.classList.add('secondary');
    setText(manualMeasureStatus, null);
    drawParticleOverlay(null);
}

manualMeasureBtn.onclick   = () => manualMeasureMode ? stopManualMeasure() : startManualMeasure();
manualMeasureClear.onclick = () => {
    stopManualMeasure();
    setText(manualMeasureResult, null);
    manualMeasureAddArea.style.display = 'none';
    manualLastMeasure = null;
};

manualMeasureAdd.onclick = () => {
    if (!manualLastMeasure || !currentPayload) return;
    const { center, rPx, diamNm } = manualLastMeasure;
    const cls = manualMeasureClass.value;
    const id  = `manual_${Date.now()}`;
    const innerObj = {
        class:              cls,
        diameter:           diamNm,
        major_axis:         diamNm,
        minor_axis:         diamNm,
        equivalent_diameter: diamNm,
        radius_px:          rPx,
        center_x:           center.x,
        center_y:           center.y,
        area_px:            Math.PI * rPx * rPx,
        aspect_ratio:       1.0,
        shape:              'manual',
        angle:              0,
        separation_method:  'manual',
        flags:              ['manual']
    };
    currentPayload.measurements.push({
        object_id:               id,
        review_status:           'ready',
        pair_status:             'manual',
        confidence_score:        1.0,
        center_x:                center.x,
        center_y:                center.y,
        inner_major_axis:        diamNm,
        inner_minor_axis:        diamNm,
        outer_major_axis:        0,
        outer_minor_axis:        0,
        equivalent_diameter:     diamNm,
        shell_thickness_estimate: 0,
        inner_outer_ratio:       0,
        flags:                   ['manual'],
        inner:                   innerObj,
        outer:                   null
    });
    manualMeasureAddArea.style.display = 'none';
    setText(manualMeasureResult, 'manual.added', { nm: diamNm.toFixed(2) });
    setText(manualMeasureStatus, 'manual.again');
    manualLastMeasure = null;
    refreshResults();
};

function mountOverlay() {
    if (!img.naturalWidth) return;

    // Wrap img so overlay canvas can be positioned on top of it
    let wrap = img.parentNode;
    if (!wrap || !wrap.classList.contains('img-wrap')) {
        wrap = document.createElement('div');
        wrap.className = 'img-wrap';
        resultDiv.replaceChild(wrap, img);
        wrap.appendChild(img);
    }

    overlayCanvas.width  = img.offsetWidth;
    overlayCanvas.height = img.offsetHeight;
    overlayCanvas.style.width  = img.offsetWidth  + 'px';
    overlayCanvas.style.height = img.offsetHeight + 'px';

    if (!wrap.contains(overlayCanvas)) wrap.appendChild(overlayCanvas);
    drawParticleOverlay(null);

    overlayCanvas.onmousemove = (e) => {
        const obj = particleAtPoint(e.clientX, e.clientY);
        overlayCanvas.style.cursor = obj ? 'pointer' : 'default';
        if (particleMenu.style.display === 'none' || !particleMenu.style.display) {
            drawParticleOverlay(obj ? obj.object_id : null);
        }
    };
    overlayCanvas.onmouseleave = () => {
        if (!activeParticleId) drawParticleOverlay(null);
        overlayCanvas.style.cursor = 'default';
    };
    overlayCanvas.onclick = (e) => {
        if (manualMeasureMode) {
            const pt = clientToImageCoords(e.clientX, e.clientY);
            if (!manualCenter) {
                manualCenter = pt;
                setText(manualMeasureStatus, 'manual.clickEdge');
                drawParticleOverlay(null);
                drawManualMeasure(manualCenter, null);
            } else {
                const nmPerPx = currentPayload && currentPayload.nm_per_px;
                if (nmPerPx) {
                    const rPx  = Math.hypot(pt.x - manualCenter.x, pt.y - manualCenter.y);
                    const diam = 2 * rPx * nmPerPx;
                    manualLastMeasure = { center: manualCenter, edge: pt, rPx, diamNm: diam };
                    setText(manualMeasureResult, 'manual.estimate', { nm: diam.toFixed(2) });
                    setText(manualMeasureStatus, 'manual.ready');
                    manualMeasureAddArea.style.display = 'flex';
                } else {
                    setText(manualMeasureResult, 'manual.noScale');
                    manualLastMeasure = null;
                }
                drawParticleOverlay(null);
                drawManualMeasure(manualCenter, pt);
                manualMeasureMode = false;
                setText(manualMeasureBtn, 'manual.start');
                manualMeasureBtn.classList.add('secondary');
            }
            return;
        }
        const obj = particleAtPoint(e.clientX, e.clientY);
        if (obj) showParticleMenu(obj, e.clientX, e.clientY);
        else     hideParticleMenu();
    };
}

pmEditBtn.onclick   = () => { hideParticleMenu(); startEdit(activeParticleId); document.getElementById('measurementDetails').scrollIntoView({ behavior: 'smooth' }); };
pmRejectBtn.onclick = () => { const id = activeParticleId; hideParticleMenu(); rejectMeasurement(id); };
pmCloseBtn.onclick  = () => hideParticleMenu();
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hideParticleMenu(); });
let scaleCanvasScale = 1;
let scaleLineMode = false;
let scaleLineDraft = [];
let manualScaleLine = null;

const measurementPresets = {
    spheres: {
        mode: 'both',
        scale: 50,
        binWidth: '',
        auMin: 8,
        auMax: 18,
        sio2Min: 18,
        sio2Max: 35,
        minCircularity: 0.45,
        maxCircularity: 1,
        minElongation: 1,
        maxElongation: 1.8,
        contrastStrategy: 'dark_particles',
        watershed: true
    },
    pellets: {
        mode: 'both',
        scale: 50,
        binWidth: '',
        auMin: 20,
        auMax: 35,
        sio2Min: 30,
        sio2Max: 45,
        minCircularity: 0.15,
        maxCircularity: 1,
        minElongation: 1.4,
        maxElongation: 8,
        contrastStrategy: 'dark_particles',
        watershed: false
    },
    decorated: {
        mode: 'both',
        scale: 100,
        binWidth: '',
        auMin: 1,
        auMax: 15,
        sio2Min: 60,
        sio2Max: 160,
        minCircularity: 0.15,
        maxCircularity: 1,
        minElongation: 1,
        maxElongation: 4,
        contrastStrategy: 'dark_particles',
        watershed: true
    },
    generic: {
        mode: 'both',
        scale: 50,
        binWidth: '',
        auMin: 1,
        auMax: 50,
        sio2Min: 20,
        sio2Max: 500,
        minCircularity: 0,
        maxCircularity: 1,
        minElongation: 1,
        maxElongation: 999,
        contrastStrategy: 'dark_particles',
        watershed: true
    }
};

function parsePositiveNumber(input, labelKey) {
    const value = parseFloat(input.value);
    if (!Number.isFinite(value) || value <= 0) {
        throw new Error(t('error.positive', { field: t(labelKey) }));
    }
    return value;
}

function parseNumberWithDefault(input, fallback) {
    const value = parseFloat(input.value);
    return Number.isFinite(value) ? value : fallback;
}

function setAdvancedVisibility() {
    const advanced = uiMode && uiMode.value === 'advanced';
    document.querySelectorAll('.advanced-only').forEach((element) => {
        element.classList.toggle('hidden', !advanced);
        if (!advanced && element.tagName === 'DETAILS') {
            element.open = false;
        }
    });
}

function clearMeasurementResults() {
    if (img.parentNode === resultDiv) {
        resultDiv.removeChild(img);
    }
    measurementSummary.innerHTML = '';
    measurementDetails.innerHTML = '';
    charts.forEach(c => c.dispose());
    charts = [];
}

function scaleLineLength(line) {
    if (!line) {
        return 0;
    }
    const dx = line.x2 - line.x1;
    const dy = line.y2 - line.y1;
    return Math.sqrt(dx * dx + dy * dy);
}

function updateScaleLineStatus(key) {
    if (!scaleLineStatus) {
        return;
    }
    if (key) {
        setText(scaleLineStatus, key);
        return;
    }
    if (manualScaleLine) {
        setText(scaleLineStatus, 'scaleLine.length', { px: scaleLineLength(manualScaleLine).toFixed(2) });
    } else if (scaleLineDraft.length === 1) {
        setText(scaleLineStatus, 'scaleLine.second');
    } else {
        setText(scaleLineStatus, 'scaleLine.none');
    }
}

function drawScaleCanvas() {
    if (!scaleCanvas || !scalePreviewImage) {
        return;
    }
    const context = scaleCanvas.getContext('2d');
    context.clearRect(0, 0, scaleCanvas.width, scaleCanvas.height);
    context.drawImage(scalePreviewImage, 0, 0, scaleCanvas.width, scaleCanvas.height);

    const points = manualScaleLine
        ? [{ x: manualScaleLine.x1, y: manualScaleLine.y1 }, { x: manualScaleLine.x2, y: manualScaleLine.y2 }]
        : scaleLineDraft;

    if (!points.length) {
        return;
    }

    context.save();
    context.lineWidth = 3;
    context.strokeStyle = '#facc15';
    context.fillStyle = '#facc15';
    context.shadowColor = '#111827';
    context.shadowBlur = 3;
    points.forEach((point) => {
        context.beginPath();
        context.arc(point.x * scaleCanvasScale, point.y * scaleCanvasScale, 4, 0, Math.PI * 2);
        context.fill();
    });
    if (points.length === 2) {
        context.beginPath();
        context.moveTo(points[0].x * scaleCanvasScale, points[0].y * scaleCanvasScale);
        context.lineTo(points[1].x * scaleCanvasScale, points[1].y * scaleCanvasScale);
        context.stroke();
    }
    context.restore();
}

function resetManualScaleLine(clearInput = true) {
    scaleLineMode = false;
    scaleLineDraft = [];
    manualScaleLine = null;
    if (clearInput) {
        manualScalePx.value = '';
    }
    updateScaleLineStatus();
    drawScaleCanvas();
}

function loadScalePreview(filePath) {
    if (!scaleTool || !scaleCanvas) {
        return;
    }
    if (!filePath) {
        scaleTool.classList.remove('active');
        scalePreviewImage = null;
        resetManualScaleLine(true);
        return;
    }

    scaleTool.classList.add('active');
    scalePreviewImage = new Image();
    scalePreviewImage.onload = () => {
        const maxW = 900;
        const maxH = window.innerHeight - 300;
        scaleCanvasScale = Math.min(
            1,
            maxW / scalePreviewImage.naturalWidth,
            maxH / scalePreviewImage.naturalHeight
        );
        scaleCanvas.width = Math.max(1, Math.round(scalePreviewImage.naturalWidth * scaleCanvasScale));
        scaleCanvas.height = Math.max(1, Math.round(scalePreviewImage.naturalHeight * scaleCanvasScale));
        resetManualScaleLine(true);
        drawScaleCanvas();
    };
    scalePreviewImage.onerror = () => {
        scaleTool.classList.remove('active');
        updateScaleLineStatus('scaleLine.previewFailed');
    };
    resolvePreviewSrc(filePath).then(src => {
        if (src) {
            scalePreviewImage.src = src;
        } else {
            scaleTool.classList.remove('active');
            updateScaleLineStatus('scaleLine.previewFailed');
        }
    });
}

function canvasEventToImagePoint(event) {
    const rect = scaleCanvas.getBoundingClientRect();
    const visibleScaleX = scaleCanvas.width / Math.max(rect.width, 1);
    const visibleScaleY = scaleCanvas.height / Math.max(rect.height, 1);
    const canvasX = (event.clientX - rect.left) * visibleScaleX;
    const canvasY = (event.clientY - rect.top) * visibleScaleY;
    return {
        x: Math.max(0, Math.min(scalePreviewImage.naturalWidth, canvasX / scaleCanvasScale)),
        y: Math.max(0, Math.min(scalePreviewImage.naturalHeight, canvasY / scaleCanvasScale))
    };
}

function updateModeInputState() {
    const mode = measurementMode.value;
    const auDisabled = mode === 'sio2';
    const sio2Disabled = mode === 'au';
    auMinRadiusInput.disabled = auDisabled;
    auMaxRadiusInput.disabled = auDisabled;
    sio2MinRadiusInput.disabled = sio2Disabled;
    sio2MaxRadiusInput.disabled = sio2Disabled;
}

function applyRecommendedSettings(forceMode = true) {
    const shape = measurementPresets[shapePreset.value] ? shapePreset.value : 'spheres';
    const preset = measurementPresets[shape];
    if (forceMode) {
        measurementMode.value = preset.mode;
    }
    Scale.value = preset.scale;
    Count.value = preset.binWidth;
    CountCarrier.value = preset.binWidth;
    auMinRadiusInput.value = preset.auMin;
    auMaxRadiusInput.value = preset.auMax;
    sio2MinRadiusInput.value = preset.sio2Min;
    sio2MaxRadiusInput.value = preset.sio2Max;
    minCircularity.value = preset.minCircularity;
    maxCircularity.value = preset.maxCircularity;
    minElongation.value = preset.minElongation;
    maxElongation.value = preset.maxElongation;
    editedLimits.clear();
    contrastStrategy.value = preset.contrastStrategy;
    manualThresholdMin.value = 0;
    manualThresholdMax.value = 120;
    includeHoles.checked = false;
    reviewView.value = 'overlay';
    manualScalePx.value = '';
    resetManualScaleLine(true);
    excludeEdges.checked = true;
    watershed.checked = preset.watershed;
    setText(measurementHint, `hint.${shape}`);
    updateModeInputState();
    setAdvancedVisibility();
}

function setProcessing(isProcessing) {
    processButton.disabled = isProcessing;
    setText(processButton, isProcessing ? 'button.processing' : 'button.process');
}

function classesForMode(mode) {
    if (mode === 'au') {
        return ['Au_decorations'];
    }
    if (mode === 'sio2') {
        return ['SiO2_carrier'];
    }
    return ['Au_decorations', 'SiO2_carrier'];
}

function classColor(className) {
    return className === 'Au_decorations'
        ? 'rgba(220, 38, 38, 0.72)'
        : 'rgba(14, 165, 233, 0.72)';
}

function classLabel(className) {
    return t(className === 'Au_decorations' ? 'class.au' : 'class.sio2');
}

function summarizeMeasurements(payload) {
    const objectSummary = payload.object_summary || {};
    const classSummary = payload.summary || {};
    const entries = Object.entries(classSummary);
    if (!entries.length && !objectSummary.objects) {
        measurementSummary.innerHTML = `<div class="metric"><strong>0</strong>${t('summary.none')}</div>`;
        return;
    }

    const scaleCandidates = payload.scale_candidates || [];
    const selectedScale = payload.selected_scale || {};
    const warnings = payload.warnings || [];
    const normality = payload.normality_report || {};
    const decoratedMetrics = payload.decorated_particle_metrics || null;
    const warningMetrics = warnings.length
        ? `<div class="metric"><strong>${warnings.length}</strong>${warnings.map((text) => escapeHtml(translateCode('backend', text))).join('<br>')}</div>`
        : '';
    const normalityMetrics = Object.entries(normality).slice(0, 3).map(([name, stats]) => `
        <div class="metric">
            <strong>${stats.n || 0}</strong>
            ${escapeHtml(translateCode('quantity', name))}<br>
            ${escapeHtml(translateCode('backend', stats.normality_hint || 'not evaluated'))}
        </div>
    `).join('');
    const decoratedMetricHtml = decoratedMetrics ? `
        <div class="metric">
            <strong>${Number(decoratedMetrics.mean_decorations_per_carrier || 0).toFixed(2)}</strong>
            ${t('summary.decorationsPerCarrier')}
        </div>
        <div class="metric">
            <strong>${Number(decoratedMetrics.mean_decoration_density_per_1000_nm2 || 0).toFixed(2)}</strong>
            ${t('summary.decorationDensity')}
        </div>
    ` : '';
    const classMetrics = entries.map(([className, stats]) => `
        <div class="metric">
            <strong>${stats.count || 0}</strong>
            ${classLabel(className)}<br>
            ${t('summary.mean', { value: Number(stats.mean_diameter || 0).toFixed(2) })}
        </div>
    `).join('');

    const backendBadgeHtml = payload.review_required || (payload.segmentation_backend && payload.segmentation_backend !== 'classical')
        ? `
        <div class="metric" style="border-color:#d97706; background:#fffbeb;">
            <strong>${escapeHtml(payload.segmentation_backend || 'ai')}</strong>
            ${t('summary.aiProposal')}<br>
            ${escapeHtml(payload.model_version || t('summary.localModel'))}
        </div>
        `
        : '';

    measurementSummary.innerHTML = `
        ${backendBadgeHtml}
        <div class="metric">
            <strong>${objectSummary.paired || 0}/${objectSummary.objects || 0}</strong>
            ${t('summary.paired')}
        </div>
        <div class="metric">
            <strong>${Number(objectSummary.mean_inner_major_axis || 0).toFixed(2)}</strong>
            ${t('summary.meanInner')}
        </div>
        <div class="metric">
            <strong>${Number(objectSummary.mean_outer_major_axis || 0).toFixed(2)}</strong>
            ${t('summary.meanOuter')}
        </div>
        <div class="metric">
            <strong>${objectSummary.watershed_splits || 0}</strong>
            ${t('summary.watershed')}<br>
            ${escapeHtml(payload.separation_method || 'contour/hough')}
        </div>
        ${warningMetrics}
        ${decoratedMetricHtml}
        ${classMetrics}
        ${normalityMetrics}
        <div class="metric">
            <strong>${Number(payload.nm_per_px || 0).toPrecision(5)}</strong>
            ${t('summary.nmPerPx')}
        </div>
        <div class="metric">
            <strong>${Number(selectedScale.width_px || payload.scale_bar_px || 0).toFixed(1)}</strong>
            ${t('summary.scaleBar')}<br>
            ${t('summary.candidates', { count: scaleCandidates.length })}
        </div>
    `;
}

function autoBinWidth(values) {
    const n = values.length;
    if (n < 2) return 1;
    const sorted = [...values].sort((a, b) => a - b);
    const range  = sorted[sorted.length - 1] - sorted[0];
    if (range === 0) return 1;
    const mean = values.reduce((a, b) => a + b, 0) / n;
    const std  = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / n);

    // Scott's rule, clamped to 6–25 bins
    const scott  = std > 0 ? 3.49 * std * Math.pow(n, -1 / 3) : range / 10;
    const bwMin  = range / 25;
    const bwMax  = range / 6;
    let bw       = Math.max(bwMin, Math.min(bwMax, scott));

    // Round to nearest "nice" number
    const mag        = Math.pow(10, Math.floor(Math.log10(bw)));
    const candidates = [0.5, 1, 1.5, 2, 2.5, 5, 10].map(f => f * mag);
    bw = candidates
        .filter(c => c >= bwMin * 0.9)
        .reduce((best, c) => Math.abs(c - bw) < Math.abs(best - bw) ? c : best);

    return Math.max(0.1, bw);
}

// Returns 100-point [x, y] pairs for a smooth Gaussian on a value axis
function smoothGaussian(values, minVal, maxVal, binWidth) {
    const n = values.length;
    if (n < 2) return null;
    const mean = values.reduce((a, b) => a + b, 0) / n;
    const std  = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
    if (std < 1e-9) return null;
    const PTS  = 120;
    const step = (maxVal - minVal) / PTS;
    return Array.from({ length: PTS + 1 }, (_, i) => {
        const x = minVal + i * step;
        const y = (n * binWidth) / (std * Math.sqrt(2 * Math.PI)) *
                  Math.exp(-0.5 * ((x - mean) / std) ** 2);
        return [parseFloat(x.toFixed(4)), parseFloat(y.toFixed(4))];
    });
}

function measurementSeries(payload) {
    const objects = payload.measurements || [];
    if (payload.shape_preset === 'spheres') {
        return [
            {
                name: t('chart.innerDiameter'),
                color: 'rgba(220, 38, 38, 0.72)',
                unit: 'nm',
                values: objects.map((row) => Number(row.inner_major_axis)).filter((value) => value > 0)
            },
            {
                name: t('chart.outerDiameter'),
                carrier: true,
                color: 'rgba(14, 165, 233, 0.72)',
                unit: 'nm',
                values: objects.map((row) => Number(row.outer_major_axis)).filter((value) => value > 0)
            },
            {
                name: t('chart.shellThickness'),
                carrier: true,
                color: 'rgba(245, 158, 11, 0.72)',
                unit: 'nm',
                values: objects.map((row) => Number(row.shell_thickness_estimate)).filter((value) => value > 0)
            }
        ];
    }
    if (payload.shape_preset === 'pellets') {
        return [
            {
                name: t('chart.innerMajor'),
                color: 'rgba(220, 38, 38, 0.72)',
                unit: 'nm',
                values: objects.map((row) => Number(row.inner_major_axis)).filter((value) => value > 0)
            },
            {
                name: t('chart.outerMajor'),
                carrier: true,
                color: 'rgba(14, 165, 233, 0.72)',
                unit: 'nm',
                values: objects.map((row) => Number(row.outer_major_axis)).filter((value) => value > 0)
            },
            {
                name: t('chart.outerMinor'),
                carrier: true,
                color: 'rgba(16, 185, 129, 0.72)',
                unit: 'nm',
                values: objects.map((row) => Number(row.outer_minor_axis)).filter((value) => value > 0)
            }
        ];
    }
    if (payload.shape_preset === 'decorated') {
        const objects = payload.measurements || [];
        const flat = payload.class_measurements || [];
        return [
            {
                name: t('class.au'),
                color: 'rgba(220, 38, 38, 0.72)',
                unit: 'nm',
                values: flat.filter((row) => row.class === 'Au_decorations').map((row) => Number(row.diameter))
            },
            {
                name: t('chart.carrierOuter'),
                carrier: true,
                color: 'rgba(14, 165, 233, 0.72)',
                unit: 'nm',
                values: flat.filter((row) => row.class === 'SiO2_carrier').map((row) => Number(row.diameter))
            },
            {
                name: t('chart.decorationDensity'),
                color: 'rgba(16, 185, 129, 0.72)',
                unit: t('chart.densityUnit'),
                values: objects.map((row) => Number(row.decoration_density_per_1000_nm2)).filter((value) => value > 0)
            }
        ];
    }

    const flat = payload.class_measurements || [];
    return classesForMode(payload.mode)
        .filter((className) => flat.some((row) => row.class === className))
        .map((className) => ({
            name: classLabel(className),
            carrier: className === 'SiO2_carrier',
            color: classColor(className),
            unit: 'nm',
            values: flat.filter((row) => row.class === className).map((row) => Number(row.diameter))
        }));
}

async function exportChartPng(chartInstance, seriesName) {
    const url = chartInstance.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: '#fff' });
    const base64 = url.replace(/^data:image\/png;base64,/, '');
    const safeName = seriesName.replace(/[^a-z0-9]/gi, '_');
    const defaultPath = currentPayload && currentPayload.measurements_path
        ? currentPayload.measurements_path.replace(/\.json$/, `_${safeName}.png`)
        : `${safeName}.png`;
    const savePath = await ipcRenderer.invoke('show-save-dialog', {
        title: t('chart.saveTitle'),
        defaultPath,
        filters: [{ name: t('dialog.pngFiles'), extensions: ['png'] }]
    });
    if (!savePath) return;
    fs.writeFileSync(savePath, Buffer.from(base64, 'base64'));
    alert(t('chart.saved', { path: savePath }));
}

function renderMeasurementChart(payload) {
    const userBwDecoration = parseFloat(Count.value);
    const userBwCarrier    = parseFloat(CountCarrier.value);
    const seriesDefs = measurementSeries(payload);
    const container  = document.getElementById('chartsContainer');

    charts.forEach(c => c.dispose());
    charts = [];
    container.innerHTML = '';

    seriesDefs.forEach(def => {
        const values = def.values.filter(v => Number.isFinite(v) && v > 0);
        if (!values.length) return;

        // Pick the right bin input: decoration (Au) vs carrier (SiO2)
        const isCarrier = Boolean(def.carrier);
        const userBw = isCarrier ? userBwCarrier : userBwDecoration;
        const binInput = isCarrier ? CountCarrier : Count;

        // Auto bin width unless user specified one
        const binWidth = (userBw > 0) ? userBw : autoBinWidth(values);
        if (!(userBw > 0) && binInput) binInput.placeholder = `auto: ${binWidth}`;
        const unit = def.unit || 'nm';

        const rawMin  = Math.min(...values);
        const rawMax  = Math.max(...values);
        const minVal  = Math.floor(rawMin / binWidth) * binWidth;
        const maxVal  = Math.ceil(rawMax  / binWidth) * binWidth;
        const nBins   = Math.max(1, Math.ceil((maxVal - minVal) / binWidth));

        const labels = Array.from({ length: nBins }, (_, i) =>
            (minVal + i * binWidth).toFixed(binWidth < 1 ? 2 : 1)
        );
        const counts = new Array(nBins).fill(0);
        values.forEach(v => {
            const idx = Math.min(nBins - 1, Math.max(0, Math.floor((v - minVal) / binWidth)));
            counts[idx]++;
        });

        const n    = values.length;
        const mean = values.reduce((a, b) => a + b, 0) / n;
        const std  = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / n);

        // Extend Gaussian range slightly beyond data for full bell shape
        const gaussMin = minVal - binWidth;
        const gaussMax = maxVal + binWidth;
        const gaussData = smoothGaussian(values, gaussMin, gaussMax, binWidth);

        const wrap = document.createElement('div');
        wrap.style.cssText = 'position:relative; margin-bottom:20px;';

        const exportBtn = document.createElement('button');
        exportBtn.textContent = t('chart.export');
        exportBtn.className = 'secondary';
        exportBtn.style.cssText = 'position:absolute;top:10px;right:10px;z-index:10;padding:5px 12px;font-size:12px';

        const chartDiv = document.createElement('div');
        chartDiv.style.cssText = 'width:100%;height:400px';

        wrap.appendChild(exportBtn);
        wrap.appendChild(chartDiv);
        container.appendChild(wrap);

        const c = echarts.init(chartDiv);

        const series = [
            {
                name: def.name,
                type: 'bar',
                xAxisIndex: 0,
                data: counts,
                barWidth: '85%',
                barGap: '0%',
                itemStyle: {
                    color: 'rgba(143,170,143,0.88)',
                    borderColor: 'rgba(90,120,90,0.4)',
                    borderWidth: 0.5
                },
                z: 1
            }
        ];

        if (gaussData) {
            series.push({
                name: t('chart.gaussian'),
                type: 'line',
                xAxisIndex: 1,   // value axis — 120 fine points
                data: gaussData,
                smooth: false,
                symbol: 'none',
                lineStyle: { color: '#c0392b', width: 2.5 },
                itemStyle: { color: '#c0392b' },
                z: 2
            });
        }

        c.setOption({
            title: {
                text: t('chart.title', { name: def.name }),
                subtext: `n = ${n}    μ = ${mean.toFixed(2)} ${unit}    σ = ${std.toFixed(2)} ${unit}    ${t('chart.binWidth')} = ${binWidth} ${unit}`,
                left: 'center',
                top: 8,
                subtextStyle: { fontSize: 12, color: '#555' }
            },
            tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
            legend: { bottom: 0, data: [def.name, t('chart.gaussian')] },
            grid: { top: 72, bottom: 48, left: 48, right: 20, containLabel: true },
            xAxis: [
                {
                    type: 'category',
                    data: labels,
                    name: unit === 'nm' ? t('chart.sizeAxis') : unit,
                    nameLocation: 'middle',
                    nameGap: 30
                },
                {
                    type: 'value',
                    min: gaussMin,
                    max: gaussMax,
                    show: false    // hidden — only used for Gaussian alignment
                }
            ],
            yAxis: {
                type: 'value',
                name: t('chart.frequency'),
                nameLocation: 'middle',
                nameGap: 40
            },
            series
        });

        charts.push(c);
        exportBtn.onclick = () => exportChartPng(c, def.name);
    });
}

function formatMeasurement(value) {
    const number = Number(value);
    return Number.isFinite(number) && number > 0 ? number.toFixed(2) : '';
}

function recalculatePayload() {
    const measurements = currentPayload.measurements;
    const flat = [];
    measurements.forEach(obj => {
        if (obj.inner) flat.push(Object.assign({}, obj.inner));
        if (obj.outer) flat.push(Object.assign({}, obj.outer));
    });
    currentPayload.class_measurements = flat;

    const byClass = {};
    flat.forEach(item => {
        if (!byClass[item.class]) byClass[item.class] = [];
        byClass[item.class].push(item.diameter || 0);
    });
    const newSummary = {};
    Object.entries(byClass).forEach(([cls, vals]) => {
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        newSummary[cls] = {
            count: vals.length,
            mean_diameter: mean,
            min_diameter: Math.min(...vals),
            max_diameter: Math.max(...vals)
        };
    });
    currentPayload.summary = newSummary;

    const paired = measurements.filter(m => m.pair_status === 'paired').length;
    const ready  = measurements.filter(m => m.review_status === 'ready').length;
    const innerAxes = measurements.map(m => m.inner_major_axis).filter(v => v > 0);
    const outerAxes = measurements.map(m => m.outer_major_axis).filter(v => v > 0);
    const avg = arr => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
    currentPayload.object_summary = Object.assign(
        {}, currentPayload.object_summary,
        {
            objects: measurements.length,
            paired,
            ready,
            needs_review: measurements.length - ready,
            mean_inner_major_axis: avg(innerAxes),
            mean_outer_major_axis: avg(outerAxes)
        }
    );
}

function saveMeasurementsJson() {
    if (!currentPayload || !currentPayload.measurements_path) return;
    try {
        fs.writeFileSync(
            currentPayload.measurements_path,
            JSON.stringify(currentPayload, null, 2)
        );
    } catch (e) {
        console.error('Could not save measurements.json:', e);
    }
}

async function exportCsv() {
    if (!currentPayload || !currentPayload.measurements || !currentPayload.measurements.length) {
        alert(t('csv.none'));
        return;
    }
    const defaultPath = currentPayload.measurements_path
        ? currentPayload.measurements_path.replace(/\.json$/, '.csv')
        : 'measurements.csv';

    const savePath = await ipcRenderer.invoke('show-save-dialog', {
        title: t('csv.saveTitle'),
        defaultPath,
        filters: [{ name: 'CSV', extensions: ['csv'] }]
    });
    if (!savePath) return;

    const cols = [
        'object_id', 'review_status', 'pair_status', 'confidence_score',
        'inner_major_axis', 'inner_minor_axis', 'outer_major_axis', 'outer_minor_axis',
        'equivalent_diameter', 'shell_thickness_estimate', 'inner_outer_ratio',
        'decoration_count', 'decoration_density_per_1000_nm2',
        'center_x', 'center_y', 'flags'
    ];

    const escape = v => {
        if (v === null || v === undefined) return '';
        const s = Array.isArray(v) ? v.join('|') : String(v);
        return s.includes(',') || s.includes('"') || s.includes('\n')
            ? `"${s.replace(/"/g, '""')}"` : s;
    };

    const rows = [cols.join(',')];
    currentPayload.measurements.forEach(m => {
        rows.push(cols.map(c => escape(m[c])).join(','));
    });

    fs.writeFileSync(savePath, rows.join('\n'), 'utf8');
    alert(t('csv.saved', { count: currentPayload.measurements.length, path: savePath }));
}

function refreshResults() {
    recalculatePayload();
    saveMeasurementsJson();
    summarizeMeasurements(currentPayload);
    renderMeasurementChart(currentPayload);
    renderMeasurementDetails(currentPayload);
    drawParticleOverlay(null);
}

function setTableSort(col) {
    if (tableSortCol === col) {
        tableSortAsc = !tableSortAsc;
    } else {
        tableSortCol = col;
        tableSortAsc = false; // first click: mayor a menor
    }
    renderMeasurementDetails(currentPayload);
}

function rejectMeasurement(objectId) {
    const obj = currentPayload.measurements.find(m => m.object_id === objectId);
    if (obj) {
        rejectedObjects.set(objectId, {
            center_x:  obj.center_x,
            center_y:  obj.center_y,
            radius_px: obj.inner ? obj.inner.radius_px : 20
        });
    }
    currentPayload.measurements = currentPayload.measurements.filter(m => m.object_id !== objectId);
    editingObjectId = null;
    refreshResults();
}

function startEdit(objectId) {
    editingObjectId = objectId;
    renderMeasurementDetails(currentPayload);
}

function cancelEdit() {
    editingObjectId = null;
    renderMeasurementDetails(currentPayload);
}

function saveEdit(objectId) {
    const obj = currentPayload.measurements.find(m => m.object_id === objectId);
    if (!obj) return;
    const innerVal = parseFloat(document.getElementById('edit-inner-' + objectId).value);
    const outerVal = parseFloat(document.getElementById('edit-outer-' + objectId).value);
    const statusVal = document.getElementById('edit-status-' + objectId).value;
    if (Number.isFinite(innerVal) && innerVal > 0) {
        obj.inner_major_axis = innerVal;
        if (obj.inner) obj.inner.diameter = innerVal;
    }
    if (Number.isFinite(outerVal) && outerVal > 0) {
        obj.outer_major_axis = outerVal;
        if (obj.outer) obj.outer.diameter = outerVal;
    }
    obj.review_status = statusVal;
    editingObjectId = null;
    refreshResults();
}

function renderMeasurementDetails(payload) {
    const objects = payload.measurements || [];
    if (!objects.length) {
        measurementDetails.innerHTML = '';
        return;
    }

    const scaleRows = (payload.scale_candidates || []).slice(0, 4).map((row) => `
        <tr>
            <td>${escapeHtml(row.method)}</td>
            <td>${formatMeasurement(row.width_px)}</td>
            <td>${Number(row.confidence || 0).toFixed(2)}</td>
            <td>${escapeHtml(row.x)}, ${escapeHtml(row.y)}</td>
        </tr>
    `).join('');

    // Sort objects if a column is selected
    const SORT_KEYS = {
        'object_id':              r => r.object_id,
        'review_status':          r => r.review_status,
        'inner_major_axis':       r => Number(r.inner_major_axis) || 0,
        'outer_major_axis':       r => Number(r.outer_major_axis) || 0,
        'decoration_count':       r => Number(r.decoration_count) || 0,
        'shell_thickness_estimate': r => Number(r.shell_thickness_estimate) || 0,
        'confidence_score':       r => Number(r.confidence_score) || 0,
    };
    let sorted = [...objects];
    if (tableSortCol && SORT_KEYS[tableSortCol]) {
        const key = SORT_KEYS[tableSortCol];
        sorted.sort((a, b) => {
            const va = key(a), vb = key(b);
            if (va < vb) return tableSortAsc ? -1 : 1;
            if (va > vb) return tableSortAsc ? 1 : -1;
            return 0;
        });
    }

    const thStyle = 'cursor:pointer;user-select:none;white-space:nowrap';
    const arrow = col => tableSortCol === col ? (tableSortAsc ? ' ▲' : ' ▼') : ' ⇅';
    const thClick = col => `onclick="setTableSort('${col}')"`;

    measurementDetails.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
            <h3 style="margin:0">${t('table.title')}</h3>
            <button onclick="exportCsv()" class="secondary" style="padding:6px 14px">${t('table.export')}</button>
        </div>
        <table>
            <thead>
                <tr>
                    <th style="${thStyle}" ${thClick('object_id')}>${t('table.object')}${arrow('object_id')}</th>
                    <th style="${thStyle}" ${thClick('review_status')}>${t('table.status')}${arrow('review_status')}</th>
                    <th style="${thStyle}" ${thClick('inner_major_axis')}>${t('table.inner')}${arrow('inner_major_axis')}</th>
                    <th style="${thStyle}" ${thClick('outer_major_axis')}>${t('table.outer')}${arrow('outer_major_axis')}</th>
                    <th style="${thStyle}" ${thClick('decoration_count')}>${t('table.decorations')}${arrow('decoration_count')}</th>
                    <th style="${thStyle}" ${thClick('shell_thickness_estimate')}>${t('table.shell')}${arrow('shell_thickness_estimate')}</th>
                    <th style="${thStyle}" ${thClick('confidence_score')}>${t('table.confidence')}${arrow('confidence_score')}</th>
                    <th>${t('table.flags')}</th>
                    <th>${t('table.actions')}</th>
                </tr>
            </thead>
            <tbody>
                ${sorted.map((row) => {
                    const isEditing = editingObjectId === row.object_id;
                    const id = escapeHtml(row.object_id);
                    const statusBadge = row.review_status === 'needs_review'
                        ? `<span style="color:#b42318;font-weight:700">${t('status.needs_review')}</span>`
                        : `<span style="color:#1a7f37;font-weight:700">${escapeHtml(translateCode('status', row.review_status))}</span>`;
                    if (isEditing) {
                        return `<tr style="background:#fffbe6">
                            <td>${id}</td>
                            <td>
                                <select id="edit-status-${id}" style="width:130px">
                                    <option value="ready" ${row.review_status === 'ready' ? 'selected' : ''}>${t('status.ready')}</option>
                                    <option value="needs_review" ${row.review_status === 'needs_review' ? 'selected' : ''}>${t('status.needs_review')}</option>
                                </select>
                            </td>
                            <td><input id="edit-inner-${id}" type="number" step="0.01" min="0"
                                value="${Number(row.inner_major_axis || 0).toFixed(3)}"
                                style="width:90px"></td>
                            <td><input id="edit-outer-${id}" type="number" step="0.01" min="0"
                                value="${Number(row.outer_major_axis || 0).toFixed(3)}"
                                style="width:90px"></td>
                            <td>${Number(row.decoration_count || 0)}</td>
                            <td>${formatMeasurement(row.shell_thickness_estimate)}</td>
                            <td>${Number(row.confidence_score || 0).toFixed(2)}</td>
                            <td>${escapeHtml((row.flags || []).join(', '))}</td>
                            <td>
                                <button onclick="saveEdit('${id}')" style="margin-right:4px;padding:4px 8px">${t('action.save')}</button>
                                <button onclick="cancelEdit()" class="secondary" style="padding:4px 8px">${t('action.cancel')}</button>
                            </td>
                        </tr>`;
                    }
                    return `<tr>
                        <td>${id}</td>
                        <td>${statusBadge} / ${escapeHtml(translateCode('pair', row.pair_status))}</td>
                        <td>${formatMeasurement(row.inner_major_axis)}</td>
                        <td>${formatMeasurement(row.outer_major_axis)}</td>
                        <td>${Number(row.decoration_count || 0)}</td>
                        <td>${formatMeasurement(row.shell_thickness_estimate)}</td>
                        <td>${Number(row.confidence_score || 0).toFixed(2)}</td>
                        <td>${escapeHtml((row.flags || []).join(', '))}</td>
                        <td>
                            <button onclick="startEdit('${id}')" class="secondary" style="margin-right:4px;padding:4px 8px">${t('action.edit')}</button>
                            <button onclick="rejectMeasurement('${id}')" class="danger" style="padding:4px 8px">${t('action.reject')}</button>
                        </td>
                    </tr>`;
                }).join('')}
            </tbody>
        </table>
        <h3>${t('table.scaleTitle')}</h3>
        <table>
            <thead>
                <tr>
                    <th>${t('table.method')}</th>
                    <th>${t('table.width')}</th>
                    <th>${t('table.confidence')}</th>
                    <th>${t('table.position')}</th>
                </tr>
            </thead>
            <tbody>
                ${scaleRows || `<tr><td colspan="4">${t('table.noCandidates')}</td></tr>`}
            </tbody>
        </table>
    `;
}

//Clear the input when changing the image
imageInput.addEventListener('change', (event) => {
    if (!event.target.files.length) {
        image = null;
        setText(imageFileName, 'image.none');
        clearMeasurementResults();
        loadScalePreview(null);
        return;
    }
    const filePath = selectedFilePath(event.target.files[0]);
    if (!filePath) {
        alert(t('error.imagePath'));
        return;
    }
    console.log(filePath);
    image = filePath;
    setText(imageFileName, null);
    imageFileName.textContent = path.basename(filePath);
    console.log(`Selected image: ${image}`);
    clearMeasurementResults();
    applyRecommendedSettings(false);
    loadScalePreview(image);
    resolvePreviewSrc(image).then(src => { if (src) img.src = src; });
});

chooseImageButton.addEventListener('click', () => imageInput.click());
measurementMode.addEventListener('change', updateModeInputState);
shapePreset.addEventListener('change', () => applyRecommendedSettings(true));
uiMode.addEventListener('change', setAdvancedVisibility);
recommendedSettingsButton.addEventListener('click', () => applyRecommendedSettings(true));
markScaleLineButton.addEventListener('click', () => {
    if (!scalePreviewImage) {
        alert(t('error.noImage'));
        return;
    }
    scaleLineMode = true;
    scaleLineDraft = [];
    manualScaleLine = null;
    manualScalePx.value = '';
    updateScaleLineStatus('scaleLine.first');
    drawScaleCanvas();
});
clearScaleLineButton.addEventListener('click', () => resetManualScaleLine(true));
manualScalePx.addEventListener('input', () => {
    if (manualScaleLine) {
        scaleLineDraft = [];
        manualScaleLine = null;
        drawScaleCanvas();
        updateScaleLineStatus('scaleLine.typed');
    }
});
scaleCanvas.addEventListener('click', (event) => {
    if (!scaleLineMode || !scalePreviewImage) {
        return;
    }
    const point = canvasEventToImagePoint(event);
    scaleLineDraft.push(point);
    if (scaleLineDraft.length === 2) {
        manualScaleLine = {
            x1: scaleLineDraft[0].x,
            y1: scaleLineDraft[0].y,
            x2: scaleLineDraft[1].x,
            y2: scaleLineDraft[1].y
        };
        manualScalePx.value = scaleLineLength(manualScaleLine).toFixed(4);
        scaleLineMode = false;
        scaleLineDraft = [];
    }
    updateScaleLineStatus();
    drawScaleCanvas();
});
loadLanguage();
languageSelect.value = currentLanguage();
applyRecommendedSettings(true);
updateModeInputState();
//Sends image processing events to the main process
processButton.addEventListener('click', () => {
    if (!image) {
        alert(t('error.noImage'));
        return;
    }

    try {
        const mode = measurementMode.value;
        const preset = shapePreset.value;
        const scale = parsePositiveNumber(Scale, 'field.scale');
        const histogramBinWidth = parseFloat(Count.value) > 0 ? parseFloat(Count.value) : 5;
        const manualScalePxValue = parseFloat(manualScalePx.value);
        const auMinRadius = mode !== 'sio2' ? parsePositiveNumber(auMinRadiusInput, 'field.auMin') : 1;
        const auMaxRadius = mode !== 'sio2' ? parsePositiveNumber(auMaxRadiusInput, 'field.auMax') : 50;
        const sio2MinRadius = mode !== 'au' ? parsePositiveNumber(sio2MinRadiusInput, 'field.sio2Min') : 20;
        const sio2MaxRadius = mode !== 'au' ? parsePositiveNumber(sio2MaxRadiusInput, 'field.sio2Max') : 500;

        if (auMinRadius >= auMaxRadius) {
            throw new Error(t('error.auRange'));
        }
        if (sio2MinRadius >= sio2MaxRadius) {
            throw new Error(t('error.sio2Range'));
        }

        const selectedBackend = segmentationBackend ? segmentationBackend.value : 'classical';
        const chosenModelPath = aiModelPath ? aiModelPath.value.trim() : '';
        if ((selectedBackend === 'ai' || selectedBackend === 'hybrid') && !chosenModelPath) {
            throw new Error(t('error.noModel'));
        }

        setProcessing(true);
        measurementSummary.innerHTML = `<div class="metric"><strong>...</strong>${t('summary.processing')}</div>`;
        measurementDetails.innerHTML = '';
        ipcRenderer.send('process-image', {
            image,
            mode,
            shapePreset: preset,
            uiMode: uiMode.value,
            contrastStrategy: contrastStrategy.value,
            manualThresholdMin: parseNumberWithDefault(manualThresholdMin, 0),
            manualThresholdMax: parseNumberWithDefault(manualThresholdMax, 255),
            minCircularity: parseNumberWithDefault(minCircularity, 0),
            maxCircularity: parseNumberWithDefault(maxCircularity, 1),
            minElongation: parseNumberWithDefault(minElongation, 1),
            maxElongation: parseNumberWithDefault(maxElongation, 999),
            includeHoles: includeHoles.checked,
            reviewView: reviewView.value,
            scale,
            manualScalePx: Number.isFinite(manualScalePxValue) && manualScalePxValue > 0 ? manualScalePxValue : 0,
            manualScaleLine,
            excludeEdges: excludeEdges.checked,
            watershed: watershed.checked,
            auMinRadius,
            auMaxRadius,
            sio2MinRadius,
            sio2MaxRadius,
            histogramBinWidth,
            segmentationBackend: selectedBackend,
            modelPath: chosenModelPath,
            aiConfidence: aiConfidenceInput ? parseNumberWithDefault(aiConfidenceInput, 0.25) : 0.25,
            cleanupOpeningFraction: cleanupOpeningFractionInput ? parseNumberWithDefault(cleanupOpeningFractionInput, 0.2) : 0.2,
            applyMaskCleanup: applyMaskCleanup ? applyMaskCleanup.checked : true,
            autoImageSize: autoImageSize ? autoImageSize.checked : true,
            presetLimits: Object.keys(limitInputs).filter((name) => !editedLimits.has(name))
        });
    } catch (error) {
        alert(error.message);
    }
});

// Process the results returned by the main process
ipcRenderer.on('image-processed', (event, payload) => {
    const imagePath = payload.imagePath || payload.processed_image_path;
    currentPayload = payload;
    editingObjectId = null;
    rejectedObjects.clear();
    hideParticleMenu();

    // Restore img to a plain state before setting new src
    if (img.parentNode && img.parentNode !== resultDiv) {
        img.parentNode.replaceWith(img);
    }
    img.onload = () => { mountOverlay(); manualMeasureBar.style.display = 'flex'; };
    img.src = imagePath;

    resultDiv.innerHTML = '';
    resultDiv.appendChild(img);

    setProcessing(false);
    summarizeMeasurements(payload);
    renderMeasurementChart(payload);
    renderMeasurementDetails(payload);
});

ipcRenderer.on('image-process-error', (event, payload) => {
    setProcessing(false);
    measurementSummary.innerHTML = '';
    alert(payload.messageKey
        ? t(payload.messageKey, { detail: payload.detail })
        : payload.message || t('error.processing'));
});

function fileUrl(filePath) {
    if (!filePath) {
        return '';
    }
    const absolutePath = path.isAbsolute(filePath) ? filePath : path.join(__dirname, filePath);
    return `file:///${absolutePath.replace(/\\/g, '/')}`;
}

function escapeHtml(value) {
    return String(value || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function updateAiBackendControls() {
    if (!segmentationBackend || !aiModelControls) return;
    const usesAi = segmentationBackend.value === 'ai' || segmentationBackend.value === 'hybrid';
    aiModelControls.style.display = usesAi ? 'grid' : 'none';
}

async function refreshAiModelList() {
    if (!aiModelSelect) return;
    try {
        const models = await ipcRenderer.invoke('list-ai-models');
        aiModelSelect.innerHTML = '<option value=""></option>';
        setText(aiModelSelect.options[0], 'option.noModel');
        for (const item of models || []) {
            const opt = document.createElement('option');
            opt.value = item.path;
            opt.textContent = item.label;
            aiModelSelect.appendChild(opt);
        }
        if (models && models.length && aiModelPath && !aiModelPath.value.trim()) {
            aiModelSelect.value = models[0].path;
            aiModelPath.value = models[0].path;
        }
    } catch (_) {}
}

if (segmentationBackend) {
    segmentationBackend.addEventListener('change', () => {
        updateAiBackendControls();
        if (segmentationBackend.value !== 'classical') {
            refreshAiModelList();
        }
    });
    updateAiBackendControls();
}

if (aiModelSelect && aiModelPath) {
    aiModelSelect.addEventListener('change', () => {
        if (aiModelSelect.value) {
            aiModelPath.value = aiModelSelect.value;
        }
    });
}

if (browseAiModelButton && aiModelPath) {
    browseAiModelButton.addEventListener('click', async () => {
        const chosen = await ipcRenderer.invoke('show-open-model-dialog', {
            title: t('dialog.modelTitle'),
            filterName: t('dialog.modelFiles')
        });
        if (chosen) {
            aiModelPath.value = chosen;
            if (aiModelSelect) aiModelSelect.value = '';
        }
    });
}

refreshAiModelList();

// The results on screen are drawn again from memory: nothing is processed or saved.
languageSelect.addEventListener('change', () => {
    setLanguage(languageSelect.value);
    hideParticleMenu();
    if (processButton.disabled) {
        measurementSummary.innerHTML = `<div class="metric"><strong>...</strong>${t('summary.processing')}</div>`;
        return;
    }
    if (!currentPayload || !measurementSummary.innerHTML) return;

    const typed = [...measurementDetails.querySelectorAll('[id^="edit-"]')].map((field) => [field.id, field.value]);
    summarizeMeasurements(currentPayload);
    renderMeasurementChart(currentPayload);
    renderMeasurementDetails(currentPayload);
    typed.forEach(([id, value]) => { document.getElementById(id).value = value; });
});
