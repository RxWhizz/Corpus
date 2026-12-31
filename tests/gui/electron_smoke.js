const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { _electron: electron } = require('playwright');

const repoRoot = path.resolve(__dirname, '..', '..');
const qaDir = path.join(repoRoot, 'reports', 'gui_qa');
const imagePath = path.join(repoRoot, 'Examples', 'demo_dataset', 'images', 'demo_001_core_shell_spheres.png');
const artifactNames = ['measurements.json', 'processed_image.jpg', 'diameters.txt'];
// Set CORPUS_APP to a packaged executable to test it instead of the clone.
const packagedApp = process.env.CORPUS_APP ? path.resolve(process.env.CORPUS_APP) : '';

function assertOk(condition, message) {
  assert.strictEqual(Boolean(condition), true, message);
}

function findPython() {
  const candidates = [
    process.env.PYTHON,
    path.join(repoRoot, '.venv', 'Scripts', 'python.exe'),
    path.join(repoRoot, '.venv', 'bin', 'python3'),
    path.join(repoRoot, '.venv', 'bin', 'python'),
    'python',
    'python3',
  ].filter(Boolean);
  return candidates.find((candidate) => {
    if (path.isAbsolute(candidate)) {
      return fs.existsSync(candidate);
    }
    return true;
  });
}

function cleanQaOutputs() {
  fs.rmSync(qaDir, { recursive: true, force: true });
  fs.mkdirSync(qaDir, { recursive: true });
  if (packagedApp) return;
  for (const name of artifactNames) {
    fs.rmSync(path.join(repoRoot, name), { force: true });
  }
}

function launchOptions() {
  const env = {
    ...process.env,
    PYTHON: findPython(),
    CORPUS_OPEN_DEVTOOLS: '0',
    CORPUS_QA_SAVE_DIALOG_DIR: qaDir,
  };
  // A profile of its own: the test starts without a saved language and leaves the user's alone.
  const args = [`--user-data-dir=${path.join(qaDir, 'profile')}`];
  if (!packagedApp) {
    return { executablePath: require('electron'), args: [...args, '.'], cwd: repoRoot, env };
  }
  if (process.platform === 'linux') {
    // Keep the results out of the real home folder. The sandbox helper of an
    // unpacked build is not setuid root, so Chromium would refuse to start.
    env.HOME = path.join(qaDir, 'home');
    env.XDG_CONFIG_HOME = path.join(env.HOME, '.config');
    fs.mkdirSync(env.XDG_CONFIG_HOME, { recursive: true });
    args.push('--no-sandbox');
  }
  return { executablePath: packagedApp, args, cwd: qaDir, env };
}

async function waitForCanvasReady(page) {
  await page.waitForFunction(() => {
    const canvas = document.querySelector('#scaleCanvas');
    return canvas && canvas.width > 100 && canvas.height > 100;
  }, null, { timeout: 30000 });
}

// The preview is shrunk to fit small windows, so image and canvas pixels can differ.
async function clickImagePointOnScaleCanvas(page, imageX, imageY) {
  const canvasState = await page.evaluate(() => {
    const canvas = document.querySelector('#scaleCanvas');
    const rect = canvas.getBoundingClientRect();
    return {
      width: scalePreviewImage.naturalWidth,
      height: scalePreviewImage.naturalHeight,
      rectWidth: rect.width,
      rectHeight: rect.height,
    };
  });
  assertOk(canvasState.width > 0 && canvasState.height > 0, 'scale canvas has no drawable size');
  const x = imageX * (canvasState.rectWidth / canvasState.width);
  const y = imageY * (canvasState.rectHeight / canvasState.height);
  await page.locator('#scaleCanvas').click({ position: { x, y } });
}

async function run() {
  cleanQaOutputs();

  const startedAt = Date.now();
  const app = await electron.launch(launchOptions());

  const report = {
    ok: false,
    checks: [],
    qa_dir: qaDir,
    image: imagePath,
  };

  try {
    const page = await app.firstWindow();
    page.setDefaultTimeout(45000);
    page.on('dialog', async (dialog) => {
      report.checks.push(`dialog:${dialog.type()}:${dialog.message().split('\n')[0]}`);
      await dialog.accept();
    });

    await page.waitForSelector('#imageInput');
    assertOk((await app.windows()).length === 1, 'DevTools or extra windows opened unexpectedly');
    report.checks.push('app opened with one window');

    const first = await page.evaluate(() => ({ system: navigator.language, shown: languageSelect.value }));
    assert.strictEqual(first.shown, /^es\b/i.test(first.system) ? 'es' : 'en', 'the first language is not the one of the system');
    await page.selectOption('#languageSelect', 'es');
    report.checks.push(`opened in ${first.shown} on a ${first.system} system`);

    await page.locator('#imageInput').setInputFiles(imagePath);
    assert.strictEqual(await page.locator('#imageFileName').textContent(), path.basename(imagePath));
    // The settings of the quick start in the README, which hold for small
    // differences in the scale; the guided presets are borderline for this image.
    await page.selectOption('#uiMode', 'advanced');
    await page.selectOption('#shapePreset', 'spheres');
    await page.selectOption('#measurementMode', 'both');
    await page.fill('#scale', '100');
    await page.evaluate(() => { document.querySelector('#auMinRadius').closest('details').open = true; });
    for (const [id, value] of [['auMinRadius', 5], ['auMaxRadius', 40], ['sio2MinRadius', 30], ['sio2MaxRadius', 90]]) {
      await page.fill(`#${id}`, String(value));
    }
    await waitForCanvasReady(page);
    report.checks.push('demo image loaded and scale canvas rendered');

    await page.click('#markScaleLineButton');
    await clickImagePointOnScaleCanvas(page, 384, 454);
    await clickImagePointOnScaleCanvas(page, 484, 454);
    const manualPx = Number(await page.locator('#manualScalePx').inputValue());
    // A click lands on a whole screen pixel, which is more than one image pixel
    // when the preview is shrunk.
    const pixelSize = await page.evaluate(() => 1 / scaleCanvasScale);
    assertOk(Math.abs(manualPx - 100) <= Math.max(1, pixelSize), `manual scale should be near 100 px, got ${manualPx}`);
    report.checks.push(`manual scale line measured ${manualPx.toFixed(2)} px`);

    await page.click('#processButton');
    await page.waitForFunction(() => {
      const summary = document.querySelector('#measurementSummary');
      const details = document.querySelector('#measurementDetails');
      return summary && details &&
        summary.textContent.includes('objetos') &&
        summary.textContent.includes('escala') &&
        details.textContent.includes('Revisión de mediciones') &&
        details.textContent.includes('obj_');
    }, null, { timeout: 60000 });
    report.checks.push('image processed and measurement UI populated');

    const measurementsPath = await page.evaluate(() => currentPayload.measurements_path);
    const processedImagePath = path.join(path.dirname(measurementsPath), 'processed_image.jpg');
    const appInfo = await app.evaluate(({ app: electronApp }) => ({
      packaged: electronApp.isPackaged,
      folder: electronApp.getAppPath(),
      documents: electronApp.getPath('documents'),
    }));
    assertOk(appInfo.packaged === Boolean(packagedApp), 'the wrong kind of application was tested');
    const expectedDir = packagedApp ? path.join(appInfo.documents, 'Corpus') : repoRoot;
    assert.strictEqual(path.dirname(measurementsPath), expectedDir, 'results were saved in the wrong folder');
    if (packagedApp) {
      for (const name of artifactNames) {
        assertOk(!fs.existsSync(path.join(appInfo.folder, name)), `${name} was written in the application folder`);
      }
    }
    report.checks.push(`results saved in ${expectedDir}`);

    assertOk(fs.existsSync(measurementsPath), 'measurements.json was not written');
    assertOk(fs.statSync(measurementsPath).mtimeMs >= startedAt - 2000, 'measurements.json is from an earlier run');
    assertOk(fs.existsSync(processedImagePath), 'processed_image.jpg was not written');
    const payload = JSON.parse(fs.readFileSync(measurementsPath, 'utf8'));
    assertOk(payload.ok, 'measurement payload is not ok');
    assertOk(payload.selected_scale && payload.selected_scale.method === 'manual_line', 'manual scale line was not used');
    assertOk(Math.abs(payload.nm_per_px - 1) < 0.02 * Math.max(1, pixelSize), `nm_per_px should be near 1, got ${payload.nm_per_px}`);
    assertOk(payload.object_summary && payload.object_summary.objects === 4, 'expected 4 measured objects');
    assertOk(payload.object_summary.paired === 4, 'expected 4 paired objects');
    assertOk(payload.summary && payload.summary.Au_decorations && payload.summary.SiO2_carrier, 'expected both class summaries');
    report.checks.push(`payload ok with ${payload.object_summary.objects} objects and ${payload.object_summary.paired} pairs`);

    await page.screenshot({ path: path.join(qaDir, 'particle-measurement-result.png'), fullPage: true });
    report.checks.push('result screenshot captured');

    const resultTexts = () => page.evaluate(() => ({
      summary: measurementSummary.textContent,
      details: measurementDetails.textContent,
      charts: charts.map((chart) => {
        const { title, legend, series } = chart.getOption();
        return { title: title[0].text, legend: legend[0].data, series: series.map((row) => row.name) };
      }),
      cells: [...measurementDetails.querySelectorAll('tbody')[0].rows].map((row) => (
        [0, 2, 3, 4, 5, 6].map((column) => row.cells[column].textContent)
      )),
    }));
    const spanish = await resultTexts();
    const savedBefore = fs.readFileSync(measurementsPath);

    // A row being edited keeps what was typed when the language changes.
    await page.locator('#measurementDetails button', { hasText: 'Editar' }).first().click();
    await page.locator('[id^="edit-inner-"]').fill('12.5');
    await page.selectOption('#languageSelect', 'en');
    assert.strictEqual(await page.locator('[id^="edit-inner-"]').inputValue(), '12.5', 'the edit was lost');
    await page.locator('#measurementDetails button', { hasText: 'Cancel' }).click();

    const english = await resultTexts();
    assertOk(english.summary.includes('paired objects') && !english.summary.includes('objetos'), 'the summary is not in English');
    assertOk(english.details.includes('Measurement review'), 'the table is not in English');
    assert.deepStrictEqual(english.cells, spanish.cells, 'the measured values changed with the language');
    assert.strictEqual(english.charts.length, spanish.charts.length);
    assertOk(english.charts[0].title.includes('size distribution'), 'the charts are not in English');
    for (const chart of [...spanish.charts, ...english.charts]) {
      assert.deepStrictEqual(chart.legend, chart.series, 'the legend does not match the series');
    }
    assertOk(savedBefore.equals(fs.readFileSync(measurementsPath)), 'changing the language rewrote measurements.json');
    const leftovers = await page.evaluate(() => document.body.innerText.replace('Español', '').match(/\S*[áéíóúñ¿¡]\S*/g));
    assert.strictEqual(leftovers, null, `texts left in Spanish: ${leftovers}`);
    await page.screenshot({ path: path.join(qaDir, 'particle-measurement-result-en.png'), fullPage: true });
    report.checks.push('interface changed to English with the results on screen');

    await page.click('text=Export CSV');
    await page.waitForTimeout(500);
    const csvPath = path.join(qaDir, 'measurements.csv');
    assertOk(fs.existsSync(csvPath), 'CSV export was not written');
    assertOk(fs.statSync(csvPath).size > 100, 'CSV export is unexpectedly small');
    report.checks.push('CSV export written');

    const chartExportButtons = page.locator('button', { hasText: 'Export PNG' });
    const pngButtons = await chartExportButtons.count();
    assertOk(pngButtons > 0, 'no chart PNG export buttons found');
    await chartExportButtons.first().click();
    await page.waitForTimeout(500);
    const pngs = fs.readdirSync(qaDir).filter((name) => name.toLowerCase().endsWith('.png'));
    assertOk(pngs.length >= 3, 'expected two screenshots and the exported chart PNG');
    report.checks.push('chart PNG export written');

    await page.reload();
    await page.waitForSelector('#imageInput', { state: 'attached' });
    assert.strictEqual(await page.locator('#languageSelect').inputValue(), 'en', 'the language was not remembered');
    report.checks.push('language remembered');

    report.ok = true;
  } catch (error) {
    report.error = error && error.stack ? error.stack : String(error);
    try {
      const page = (await app.windows())[0];
      if (page) {
        await page.screenshot({ path: path.join(qaDir, 'failure.png'), fullPage: true });
      }
    } catch (_) {}
    throw error;
  } finally {
    fs.writeFileSync(path.join(qaDir, 'electron_smoke_report.json'), JSON.stringify(report, null, 2));
    await app.close();
  }

  console.log(JSON.stringify(report, null, 2));
}

run().catch((error) => {
  console.error(error && error.stack ? error.stack : error);
  process.exit(1);
});
