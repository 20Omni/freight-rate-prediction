const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, HeadingLevel, WidthType, ShadingType, AlignmentType, LevelFormat, BorderStyle } = require('docx');
const m = JSON.parse(fs.readFileSync('metrics.json')), e = JSON.parse(fs.readFileSync('experiments.json')), q = JSON.parse(fs.readFileSync('report/data_quality.json'));
const pct = (x, d = 2) => (x * 100).toFixed(d) + '%', usd = x => '$' + x.toFixed(0), num = x => x.toLocaleString('en-US');
const F = 'Arial', oct = m.october_holdout;
const r = t => new TextRun({ text: t, font: F, size: 21 });
const b = t => new TextRun({ text: t, font: F, size: 21, bold: true });
const p = (t, o = {}) => new Paragraph({ spacing: { after: 110 }, ...o, children: Array.isArray(t) ? t : [r(t)] });
const bullet = parts => new Paragraph({ numbering: { reference: 'bul', level: 0 }, spacing: { after: 70 }, children: parts });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: F })] });
const bd = { style: BorderStyle.SINGLE, size: 4, color: 'BBBBBB' }, borders = { top: bd, bottom: bd, left: bd, right: bd };
function table(widths, rows) {
  const total = widths.reduce((a, c) => a + c, 0);
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: rows.map((row, i) => new TableRow({ children: row.map((c, j) => new TableCell({
    width: { size: widths[j], type: WidthType.DXA }, borders, margins: { top: 50, bottom: 50, left: 90, right: 90 },
    shading: i === 0 ? { fill: 'DCEBEE', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text: String(c), font: F, size: 18, bold: i === 0 })] })] })) })) });
}
const img = (f, w, h) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new ImageRun({ type: 'png', data: fs.readFileSync(f), transformation: { width: w, height: h }, altText: { title: f, description: f, name: f } })] });
const labels = ['Train Jan–Jun → test Jul–Aug', 'Train Jan–Jul → test Aug–Sep', 'Train Jan–Aug → test Sep–Oct'];
const foldRows = [['Time-ordered split', 'Train rows', 'Test rows', 'MAE', 'WAPE', 'R²', 'MAPE (clean)']]
  .concat(m.time_folds.map((f, i) => [labels[i], num(f.n_train), num(f.n_test), '$' + f.MAE.toFixed(1), pct(f.WAPE), f.R2.toFixed(3), pct(f.MAPE_clean)]))
  .concat([['Train Jan–Sep → test Oct (headline)', num(oct.n_train), num(oct.n_test), '$' + oct.MAE.toFixed(1), pct(oct.WAPE), oct.R2.toFixed(3), pct(oct.MAPE_clean)]]);
const names = Object.keys(e);
const expRows = [['Model (mean of 3 time folds)', 'MAE', 'WAPE', 'MAPE (clean)', 'MedAPE']]
  .concat(names.map(n => [n, '$' + e[n].MAE.toFixed(1), pct(e[n].WAPE), pct(e[n].MAPE_clean), pct(e[n].MedAPE)]));
const dqRows = [['Issue', 'Train', 'Validation', 'Treatment'],
  ['Corrupt target (rate ×2–×6 off)', num(m.final_corrupt_labels_dropped) + ' (1.4%)', 'n/a (unlabeled)', 'Detected with robust fit; dropped from training only'],
  ['Negative weight (sign error)', num(q.negative_weight), num(q.val_negative_weight), 'Absolute value'],
  ['Missing weight', num(q.missing_weight), num(q.val_missing_weight), 'Median by equipment + missing flag'],
  ['Missing market_index', num(q.missing_market_index), num(q.val_missing_market_index), 'Feature not used (see §4)'],
  ['Duplicate load_id / rows', num(q.duplicate_ids), '0', 'None found'],
  ['Lanes unseen in training', '–', num(q.val_rows_on_unseen_lanes) + ' rows (12%)', 'Geometry-based features, no lane encoding']];

const doc = new Document({
  styles: { default: { document: { run: { font: F, size: 21 } } }, paragraphStyles: [
    { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: F, size: 38, bold: true, color: '064A56' }, paragraph: { spacing: { before: 0, after: 100 } } },
    { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: F, size: 27, bold: true, color: '064A56' }, paragraph: { spacing: { before: 260, after: 110 }, keepNext: true, outlineLevel: 0 } }] },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1000, bottom: 1000, left: 1200, right: 1200 } } }, children: [
    new Paragraph({ style: 'Title', children: [new TextRun({ text: 'Freight Rate Prediction – Approach & Validation Report', font: F })] }),
    p('Machine Learning Engineer assessment · 48,000 labeled loads (Jan–Oct 2025) · 12,000 loads to predict (Nov–Dec 2025)'),

    h1('1. Summary'),
    p([r('Final model: '), b('gradient-boosted trees on log(rate)'), r(' using static load features (distance, equipment, weight, geography) plus a day-of-week adjustment, trained after removing corrupt labels. On the October hold-out (trained Jan–Sep, '), b(num(oct.n_test) + ' loads'), r(') it scores '), b('MAE $' + oct.MAE.toFixed(2) + ', WAPE ' + pct(oct.WAPE) + ', R² ' + oct.R2.toFixed(3)), r('. On loads with valid labels the mean error is only ' + pct(oct.MAPE_clean) + ' (median ' + pct(oct.MedAPE) + '). The remaining overall error (RMSE $' + oct.RMSE.toFixed(0) + ') is almost entirely caused by ~1.4% of rows whose recorded rate is corrupt and unpredictable.')]),

    h1('2. Validation and data-split approach'),
    p('The labeled data ends on 31 Oct 2025 and the loads to predict are from Nov–Dec 2025, i.e. the future. A random split would leak information from neighbouring days and overstate accuracy, so every validation here is time-ordered:'),
    bullet([b('Headline hold-out: '), r('train on Jan–Sep, test on October (4,853 loads).')]),
    bullet([b('Rolling-origin folds: '), r('three expanding-window folds (cut-offs 1 Jul, 1 Aug, 1 Sep), each testing on the next two months, to check the result is stable over time.')]),
    bullet([b('No leakage: '), r('weight medians, outlier filtering and model fitting use only the training window. Lane IDs / lane averages are not used because 12% of the validation loads are on lanes never seen in training.')]),
    bullet([b('Final model: '), r('refit on all 48,000 labeled loads and applied to validation.csv.')]),
    p(''), table([3200, 1000, 1000, 900, 900, 800, 1400], foldRows),
    p([r('Metrics: MAE and RMSE in dollars; WAPE = total absolute error ÷ total actual rate; “clean” = loads whose error is under 30%, i.e. excluding corrupt labels.')], { spacing: { before: 60, after: 110 } }),
    img('report/figures/actual_vs_predicted.png', 330, 301),

    h1('3. Data-quality issues and handling'),
    table([2700, 1300, 1500, 3700], dqRows), p(''),
    bullet([b('Corrupt labels: '), r('after a robust fit, residuals form one tight cluster (≈1.8% std on the log scale) and a separate, symmetric population where the rate is ×2–×6 too high or too low (figure below). They are spread evenly across equipment, month, distance and lane, so they look like random recording errors rather than real pricing. They are dropped from training but intentionally kept in the hold-out folds, which is why RMSE stays high and why “clean” metrics are shown.')]),
    bullet([b('Weight: '), r('negative values mirror the valid 5,000–47,500 range, so they are sign errors.')]),
    bullet([b('Distance: '), r('road distance is ≈1.06–1.2× the great-circle distance and varies about ±1.5% within a lane; it is the dominant driver (correlation 0.91 with rate). Categories are clean (3 equipment types, 64 cities).')]),
    img('report/figures/label_outliers.png', 430, 229),
    img('report/figures/rate_vs_distance.png', 430, 242),

    h1('4. Model choice and reasoning'),
    p('Rates scale multiplicatively with distance and equipment, so the model predicts log(rate) and exponentiates. Gradient-boosted trees (scikit-learn HistGradientBoostingRegressor) capture the non-linear distance, equipment and geography effects without hand-built features; a small ridge-regression stage adds the day-of-week effect (Thursday ≈ +1%, Sunday ≈ −1%).'),
    p([b('Market features were deliberately excluded. '), r('market_index and quote_signal correlate with rates in-sample, but the relationship is unstable: market_index fell in Aug–Oct while rates did not. Models using them, seasonality, or a linear market adjustment were worse on every out-of-time fold. The December chart inputs also contain no market data, so a model that does not depend on them is the consistent choice.')]),
    img('report/figures/market_drift.png', 430, 229),
    table([4300, 1000, 1000, 1300, 1000], expRows),

    h1('5. Fixed December prediction chart (produced by score.py)'),
    p('Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. The only date effect in the final model is day of week, so predictions stay between $812 and $830 (mean ≈ $820), with Thursday highest and Sunday lowest.'),
    img('report/candidate_december.png', 600, 267),

    h1('6. Limitations'),
    bullet([r('A real December market shock or holiday effect cannot be anticipated by a static model, and there are no December labels to test this.')]),
    bullet([r('Corrupt labels in the final test set will dominate squared-error metrics (RMSE, R²) regardless of model quality; MAE and WAPE are the more informative measures.')]),

    h1('7. Reproducing the results'),
    p('pip install -r requirements.txt · python run_pipeline.py · python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs_filled.csv · python eda.py · python experiments.py. Full instructions are in README.md of the repository.'),
  ] }] });
Packer.toBuffer(doc).then(buf => fs.writeFileSync('report/Freight_Rate_Report.docx', buf));
