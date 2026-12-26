const { app, BrowserWindow, ipcMain, dialog } = require('electron');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const corpusScripts = {
  status: 'status.py',
  searchSources: 'search_sources.py',
  downloadSources: 'download_sources.py',
  extractFigures: 'extract_figures.py',
  curateImage: 'curate_images.py',
  calibrateImage: 'calibrate_images.py',
  exportDataset: 'export_dataset.py',
  metadata: 'metadata.py',
  triageFigures: path.join('..', 'training', 'triage_pdf_figures.py'),
  buildReviewBatch: path.join('..', 'training', 'build_review_batch.py'),
  exportLabelStudioPackage: path.join('..', 'training', 'export_label_studio_package.py'),
  importLabelStudio: path.join('..', 'training', 'import_label_studio.py'),
  auditLabelingReadiness: path.join('..', 'training', 'audit_labeling_readiness.py'),
  runSemiautoPipeline: path.join('..', 'training', 'run_semiauto_pipeline.py'),
  acceptTriageCandidate: 'accept_triage_candidate.py'
};

// Installed copies can live in a read-only place (an AppImage, Program Files), so
// their results go to the user's documents. A clone keeps them in its own folder.
function resultsDir() {
  const candidates = [];
  if (process.env.CORPUS_RESULTS_DIR) {
    candidates.push(() => path.resolve(process.env.CORPUS_RESULTS_DIR));
  } else if (app.isPackaged) {
    candidates.push(() => path.join(app.getPath('documents'), 'Corpus'));
    candidates.push(() => path.join(app.getPath('userData'), 'results'));
  } else {
    return __dirname;
  }
  let lastError = null;
  for (const candidate of candidates) {
    try {
      const dir = candidate();
      fs.mkdirSync(dir, { recursive: true });
      fs.accessSync(dir, fs.constants.W_OK);
      return dir;
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError;
}

function appFolderIsWritable() {
  try {
    fs.accessSync(__dirname, fs.constants.W_OK);
    return true;
  } catch (_) {
    return false;
  }
}

function pythonCandidates() {
  const localVenvPaths = [
    path.join(__dirname, '.venv', 'Scripts', 'python.exe'),
    path.join(__dirname, '.venv', 'bin', 'python3'),
    path.join(__dirname, '.venv', 'bin', 'python')
  ];
  const localVenvCandidates = localVenvPaths
    .filter((candidatePath) => fs.existsSync(candidatePath))
    .map((candidatePath) => ({ command: candidatePath, args: [] }));

  return [
    process.env.PYTHON ? { command: process.env.PYTHON, args: [] } : null,
    ...localVenvCandidates,
    { command: 'python', args: [] },
    { command: 'python3', args: [] },
    { command: 'py', args: ['-3'] }
  ].filter(Boolean);
}

function isRecoverablePythonAlias(stdout, stderr) {
  const combined = `${stdout || ''}\n${stderr || ''}`.toLowerCase();
  return combined.includes('python was not found') ||
    combined.includes('microsoft store') ||
    combined.includes('app execution aliases');
}

function runPythonRaw(script, args = [], cwd = __dirname) {
  return new Promise((resolve) => {
    const scriptPath = path.isAbsolute(script) ? script : path.join(__dirname, script);
    const candidates = pythonCandidates();
    let index = 0;

    function tryNext(lastError = '') {
      if (index >= candidates.length) {
        resolve({ code: -1, stdout: '', stderr: lastError || 'No Python executable could be started.' });
        return;
      }

      const candidate = candidates[index];
      index += 1;
      const env = {
        MKL_CBWR: 'COMPATIBLE',
        OMP_NUM_THREADS: '4',
        MKL_NUM_THREADS: '4',
        ...process.env
      };
      const pythonProcess = spawn(candidate.command, [...candidate.args, scriptPath, ...args], { cwd, env });
      let stdout = '';
      let stderr = '';
      let failedToStart = false;

      pythonProcess.stdout.on('data', (data) => {
        stdout += data.toString();
      });

      pythonProcess.stderr.on('data', (data) => {
        stderr += data.toString();
      });

      pythonProcess.on('error', (error) => {
        failedToStart = true;
        tryNext(error.message);
      });

      pythonProcess.on('close', (code) => {
        if (failedToStart) {
          return;
        }
        if (code !== 0 && isRecoverablePythonAlias(stdout, stderr) && index < candidates.length) {
          tryNext(stderr || stdout);
          return;
        }
        resolve({ code, stdout, stderr });
      });
    }

    tryNext();
  });
}

async function runPython(script, args = [], cwd = __dirname) {
  const result = await runPythonRaw(script, args, cwd);
  let payload = null;
  try {
    payload = JSON.parse(result.stdout.trim() || '{}');
  } catch (error) {
    payload = {
      ok: false,
      message: 'Python script returned invalid JSON.',
      stdout: result.stdout,
      stderr: result.stderr || error.message
    };
  }

  if (result.code !== 0) {
    payload.ok = false;
    payload.message = payload.message || `Python process exited with code ${result.code}`;
    payload.stderr = result.stderr;
  }

  return payload;
}
//Initialize the window
function createWindow() {
  const win = new BrowserWindow({
    width: 1500,
    height: 1200,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false
    },
  });
  win.loadFile('index.html');
  if (process.env.CORPUS_OPEN_DEVTOOLS === '1') {
    win.webContents.openDevTools({ mode: 'bottom' });
  }
}
app.whenReady().then(createWindow);
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    createWindow();
  }
});

// Process the image
ipcMain.on('process-image', async (event, {
  image,
  mode,
  shapePreset,
  uiMode,
  contrastStrategy,
  manualThresholdMin,
  manualThresholdMax,
  minCircularity,
  maxCircularity,
  minElongation,
  maxElongation,
  includeHoles,
  reviewView,
  scale,
  manualScalePx,
  manualScaleLine,
  excludeEdges,
  watershed,
  auMinRadius,
  auMaxRadius,
  sio2MinRadius,
  sio2MaxRadius,
  histogramBinWidth,
  minRadius,
  maxRadius,
  segmentationBackend,
  modelPath,
  aiConfidence,
  cleanupOpeningFraction,
  applyMaskCleanup,
  autoImageSize,
  presetLimits
}) => {
  const effectiveMode = mode || 'au';
  const effectiveAuMin = auMinRadius || minRadius || 1;
  const effectiveAuMax = auMaxRadius || maxRadius || 50;
  const effectiveSio2Min = sio2MinRadius || minRadius || 20;
  const effectiveSio2Max = sio2MaxRadius || maxRadius || 500;
  const effectiveBackend = segmentationBackend || 'classical';
  const args = [
    '--image', image,
    '--mode', effectiveMode,
    '--shape-preset', shapePreset || 'generic',
    '--ui-mode', uiMode || 'easy',
    '--contrast-strategy', contrastStrategy || 'dark_particles',
    '--manual-threshold-min', manualThresholdMin || 0,
    '--manual-threshold-max', manualThresholdMax || 255,
    '--min-circularity', minCircularity || 0,
    '--max-circularity', maxCircularity || 1,
    '--min-elongation', minElongation || 1,
    '--max-elongation', maxElongation || 999,
    '--include-holes', includeHoles === true ? 'true' : 'false',
    '--review-view', reviewView || 'overlay',
    '--scale', scale,
    '--manual-scale-px', manualScalePx || 0,
    '--exclude-edges', excludeEdges === false ? 'false' : 'true',
    '--watershed', watershed === false ? 'false' : 'true',
    '--au-min-radius', effectiveAuMin,
    '--au-max-radius', effectiveAuMax,
    '--sio2-min-radius', effectiveSio2Min,
    '--sio2-max-radius', effectiveSio2Max,
    '--histogram-bin-width', histogramBinWidth || 5,
    '--backend', effectiveBackend
  ];
  if (effectiveBackend === 'ai' || effectiveBackend === 'hybrid') {
    if (modelPath) {
      args.push('--model', modelPath);
    }
    if (aiConfidence !== undefined && aiConfidence !== null && aiConfidence !== '') {
      args.push('--ai-confidence', aiConfidence);
    }
    if (cleanupOpeningFraction !== undefined && cleanupOpeningFraction !== null && cleanupOpeningFraction !== '') {
      args.push('--cleanup-opening-fraction', cleanupOpeningFraction);
    }
    if (applyMaskCleanup === false) {
      args.push('--no-mask-cleanup');
    }
    if (autoImageSize === false) {
      args.push('--no-auto-image-size');
    }
    if (Array.isArray(presetLimits) && presetLimits.length) {
      args.push('--preset-limits', presetLimits.join(','));
    }
  }
  if (manualScaleLine) {
    args.push(
      '--manual-scale-line',
      [
        manualScaleLine.x1,
        manualScaleLine.y1,
        manualScaleLine.x2,
        manualScaleLine.y2
      ].join(',')
    );
  }
  let result;
  try {
    result = await runPython('measurement_modes.py', args, resultsDir());
  } catch (error) {
    result = { ok: false, message: `No se pudo crear la carpeta de resultados: ${error.message}` };
  }

  if (result.ok) {
    event.sender.send('image-processed', {
      imagePath: result.processed_image_path,
      ...result
    });
  } else {
    event.sender.send('image-process-error', result);
    console.error(`Python Error: ${result.stderr || result.message}`);
  }
});

ipcMain.on('corpus-command', async (event, { command, args }) => {
  const script = corpusScripts[command];
  if (!script) {
    event.sender.send('corpus-result', {
      command,
      ok: false,
      message: `Unknown corpus command: ${command}`
    });
    return;
  }

  // The dataset tools keep their data next to the code, so they need a clone.
  if (!appFolderIsWritable()) {
    event.sender.send('corpus-result', {
      command,
      ok: false,
      message: 'Las herramientas de dataset no funcionan en esta instalación porque su carpeta es de solo lectura. Instala Corpus desde el código fuente para usarlas.'
    });
    return;
  }

  const result = await runPython(path.join('corpus_pipeline', script), args || []);
  event.sender.send('corpus-result', { command, ...result });
});

ipcMain.handle('image-to-preview', async (_event, { imagePath }) => {
  return await runPython('preview_image.py', [imagePath]);
});

ipcMain.handle('show-save-dialog', async (_event, options) => {
  if (process.env.CORPUS_QA_SAVE_DIALOG_DIR) {
    const defaultName = options && options.defaultPath ? path.basename(options.defaultPath) : 'corpus-export';
    fs.mkdirSync(process.env.CORPUS_QA_SAVE_DIALOG_DIR, { recursive: true });
    return path.join(process.env.CORPUS_QA_SAVE_DIALOG_DIR, defaultName);
  }
  const result = await dialog.showSaveDialog(options || {});
  return result.canceled ? null : result.filePath;
});

function discoverModelFiles(roots, maxDepth = 4) {
  const found = [];
  function walk(dir, depth) {
    if (depth > maxDepth || !fs.existsSync(dir)) return;
    let entries = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch (_) {
      return;
    }
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(fullPath, depth + 1);
      } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.pt')) {
        found.push({
          label: path.relative(__dirname, fullPath).replace(/\\/g, '/'),
          path: fullPath
        });
      }
    }
  }
  for (const root of roots) {
    walk(root, 0);
  }
  return found.sort((a, b) => {
    const aBest = a.label.includes('best.pt') ? 0 : 1;
    const bBest = b.label.includes('best.pt') ? 0 : 1;
    return aBest - bBest || a.label.localeCompare(b.label);
  });
}

ipcMain.handle('list-ai-models', async () => {
  return discoverModelFiles([
    path.join(__dirname, 'data', 'models'),
    path.join(__dirname, 'runs')
  ]);
});

ipcMain.handle('show-open-model-dialog', async () => {
  const result = await dialog.showOpenDialog({
    title: 'Seleccionar pesos YOLO-seg (.pt)',
    properties: ['openFile'],
    filters: [{ name: 'PyTorch / YOLO weights', extensions: ['pt'] }]
  });
  return result.canceled || !result.filePaths.length ? null : result.filePaths[0];
});
