// frontend/script.js
const form          = document.getElementById('generate-form');
const generateBtn   = document.getElementById('generate-btn');
const loadingDiv    = document.getElementById('loading');
const errorDiv      = document.getElementById('error');
const resultDiv     = document.getElementById('result');
const placeholder   = document.getElementById('placeholder');
const imageEl       = document.getElementById('generated-image');
const metadataEl    = document.getElementById('metadata');
const seedInput     = document.getElementById('seed');
const randomSeedBtn = document.getElementById('random-seed');

// Relative paths – the frontend is served by FastAPI itself.
const API_GENERATE = '/generate';
const API_VERIFY   = '/generate-verify';
const API_HEALTH   = '/health';

randomSeedBtn.addEventListener('click', () => {
  seedInput.value = Math.floor(Math.random() * (2 ** 32 - 1));
});

const directBtn = document.getElementById('direct-btn');
const reportEl  = document.getElementById('report');

form.addEventListener('submit', (e) => {
  e.preventDefault();
  run(true);
});
directBtn.addEventListener('click', () => {
  if (form.reportValidity()) run(false);
});

async function run(verify) {
  errorDiv.classList.add('hidden');
  resultDiv.classList.add('hidden');
  reportEl.classList.add('hidden');
  placeholder.classList.add('hidden');
  loadingDiv.classList.remove('hidden');
  generateBtn.disabled = directBtn.disabled = true;

  const payload = {
    prompt: document.getElementById('prompt').value,
    negative_prompt: document.getElementById('negative-prompt').value,
    num_inference_steps: parseInt(document.getElementById('steps').value, 10),
    guidance_scale: parseFloat(document.getElementById('guidance').value),
    seed: parseInt(seedInput.value, 10),
  };

  try {
    const response = await fetch(verify ? API_VERIFY : API_GENERATE, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === 'string' ? data.detail : 'Generation failed');
    }
    if (verify) {
      showReport(data);
    } else {
      imageEl.src = data.image_url;          // already starts with /outputs/
      metadataEl.textContent =
        `Seed: ${data.metadata.seed}  ·  Steps: ${data.metadata.steps}  ·  ` +
        `Guidance: ${data.metadata.guidance_scale}  ·  Time: ${data.metadata.elapsed_seconds}s`;
    }
    resultDiv.classList.remove('hidden');
  } catch (err) {
    errorDiv.textContent = err.message;
    errorDiv.classList.remove('hidden');
    placeholder.classList.remove('hidden');
  } finally {
    loadingDiv.classList.add('hidden');
    generateBtn.disabled = directBtn.disabled = false;
  }
}

// Only textContent is used below, so user text is never treated as HTML.
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showReport(data) {
  const best = data.attempts.find(a => a.attempt === data.best_attempt);
  const report = best.report;

  imageEl.src = best.image_url;
  metadataEl.textContent =
    `Best: attempt ${best.attempt} of ${data.attempts.length}  ·  Seed: ${best.seed}`;

  const objects = data.scene.objects.map(o =>
    [o.count ?? 'some', ...o.attributes, o.name].join(' '));
  const relations = data.scene.relationships.map(r => `${r.subject} ${r.relation} ${r.object}`);
  document.getElementById('nlp-summary').textContent =
    [...objects, ...relations].join('  ·  ') || 'No objects found in the prompt.';
  document.getElementById('prompts').textContent =
    `Original: ${data.original_prompt}  |  Processed: ${data.scene.refined_prompt}`;

  document.getElementById('score').textContent = report.checks.length
    ? `Passed ${report.passed} of ${report.checks.length} checks · failed ${report.failed} · unknown ${report.unknown}`
    : 'Nothing in this prompt could be verified.';

  document.getElementById('checks').replaceChildren(...report.checks.map(c => {
    const row = el('tr');
    row.append(el('td', c.requirement), el('td', c.observed),
               el('td', c.status.toUpperCase(), `status ${c.status}`));
    return row;
  }));

  const notes = [];
  if (report.unverified.length) notes.push(`Not verified: ${report.unverified.join(', ')}`);
  const warnings = [...data.scene.warnings, ...report.warnings];
  if (warnings.length) notes.push(`Warnings: ${warnings.join('; ')}`);
  document.getElementById('notes').textContent = notes.join('  |  ');

  document.getElementById('attempts').replaceChildren(...data.attempts.map(a => {
    const card = el('figure', undefined, a.attempt === data.best_attempt ? 'attempt best' : 'attempt');
    const img = el('img');
    img.src = a.boxes_url;
    img.alt = `Attempt ${a.attempt} with detection boxes`;
    card.append(img, el('figcaption',
      `Attempt ${a.attempt}${a.attempt === data.best_attempt ? ' (best)' : ''}: ` +
      `${a.report.passed}/${a.report.checks.length} passed. Prompt: ${a.prompt}`));
    return card;
  }));

  reportEl.classList.remove('hidden');
}
