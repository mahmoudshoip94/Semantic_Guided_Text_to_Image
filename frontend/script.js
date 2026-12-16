'use strict';
const $ = id => document.getElementById(id);
const API_CONTRACT = 'three-image-qwen-v4';
const form = $('generate-form');
const state = { busy: false, jobId: null, request: null, result: null, mode: 'original', sceneKey: '', preview: '', active: null, serverAck: null };
const stages = { parsing: 'nlp', optimizing: 'nlp', checking_tokens: 'generation', waiting_gpu: 'generation', loading_sdxl: 'generation', generating: 'generation', image_saved: 'generation', detecting: 'verification', verifying: 'verification', clip: 'verification', correcting: 'correction' };
const blobUrls = new Set();
const hide = (id, hidden = true) => $(id).classList.toggle('hidden', hidden);
const pct = value => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : 'Unavailable';
const seconds = value => Number.isFinite(value) ? `${value.toFixed(1)}s` : 'Unavailable';

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = String(text);
  if (className) item.className = className;
  return item;
}
function detail(title, ...children) {
  const item = node('details');
  item.append(node('summary', title), ...children);
  return item;
}
function status(value) {
  const key = ['pass', 'fail', 'unknown'].includes(value) ? value : 'unknown';
  return node('span', key.toUpperCase(), `status ${key}`);
}
function table(headers, rows) {
  const wrap = node('div', null, 'table-wrap'), item = node('table'), head = node('thead'), body = node('tbody');
  const heading = node('tr');
  heading.append(...headers.map(text => node('th', text)));
  head.append(heading);
  for (const values of rows) {
    const row = node('tr');
    for (const value of values) {
      const cell = node('td');
      cell.append(value instanceof Node ? value : document.createTextNode(String(value ?? '—')));
      row.append(cell);
    }
    body.append(row);
  }
  if (!rows.length) { const row = node('tr'), cell = node('td', 'No evidence available'); cell.colSpan = headers.length; row.append(cell); body.append(row); }
  item.append(head, body); wrap.append(item); return wrap;
}
function notes(values) {
  const list = node('ul');
  for (const text of [...new Set(values.filter(Boolean))]) list.append(node('li', text));
  return list;
}
function counts(report) {
  const item = node('div', null, 'status-counts');
  for (const [key, value] of [['pass', report.passed], ['fail', report.failed], ['unknown', report.unknown]]) {
    const label = status(key); label.append(` ${value}`); item.append(label);
  }
  return item;
}
function score(report) {
  const item = node('div', null, 'scoreline');
  item.append(node('span', pct(report.score), 'score-number'), node('span', 'semantic adherence', 'score-label'));
  return item;
}
function checkTable(checks, technical = false) {
  return table(technical ? ['Requirement', 'Evidence', 'Result', 'Object IDs', 'Detection IDs'] : ['Requirement', 'Evidence', 'Result'],
    checks.map(c => [c.requirement, c.observed, status(c.status), ...(technical ? [c.object_ids.join(', '), (c.detection_ids ?? []).join(', ')] : [])]));
}
function downloadJson(value, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }));
  blobUrls.add(url);
  const link = node('a'); link.href = url; link.download = filename; document.body.append(link); link.click(); link.remove();
  setTimeout(() => { URL.revokeObjectURL(url); blobUrls.delete(url); }, 60000);
}
function downloadLink(original, overlay, label = 'Download image') {
  const link = node('a', label, 'button secondary');
  link.dataset.viewDownload = ''; link.dataset.original = original; link.dataset.overlay = overlay ?? '';
  return link;
}
function media(original, overlay, alt) {
  const item = node('div', null, 'media'), link = node('a'), img = node('img');
  link.dataset.viewLink = ''; link.dataset.original = original; link.dataset.overlay = overlay ?? '';
  link.target = '_blank'; link.rel = 'noopener'; link.setAttribute('aria-label', `${alt}; open full-size image`);
  img.dataset.original = original; img.dataset.overlay = overlay ?? ''; img.alt = alt;
  const error = node('p', 'Image could not load. Check the backend connection; the report is still available.', 'media-error hidden');
  img.addEventListener('error', () => error.classList.remove('hidden'));
  img.addEventListener('load', () => error.classList.add('hidden'));
  link.append(img); item.append(link, error); return item;
}
function setView(mode) {
  state.mode = mode;
  $('view-original').setAttribute('aria-pressed', String(mode === 'original'));
  $('view-overlay').setAttribute('aria-pressed', String(mode === 'overlay'));
  document.querySelectorAll('[data-original]').forEach(item => {
    const url = mode === 'overlay' && item.dataset.overlay ? item.dataset.overlay : item.dataset.original;
    if (item.tagName === 'IMG') { if (item.getAttribute('src') !== url) item.src = url; }
    else { item.href = url; if ('viewDownload' in item.dataset) item.download = url.split('/').pop(); }
  });
}
function hero(original, overlay, label, meta) {
  $('hero-media').replaceChildren(media(original, overlay, label));
  $('download-image').dataset.original = original; $('download-image').dataset.overlay = overlay ?? '';
  $('download-image').dataset.viewDownload = '';
  $('preview-label').textContent = label; $('metadata').textContent = meta ?? '';
  hide('result', false); hide('placeholder'); setView(state.mode);
}
function busy(value) {
  state.busy = value; $('generation-inputs').disabled = value;
  document.querySelector('.canvas').setAttribute('aria-busy', String(value));
  hide('loading', !value);
}
function reset() {
  for (const url of blobUrls) URL.revokeObjectURL(url); blobUrls.clear();
  Object.assign(state, { result: null, jobId: null, sceneKey: '', preview: '', mode: 'original', active: null, serverAck: null, plannedPrompt: null });
  for (const id of ['error', 'result', 'comparison-section', 'analysis', 'scene-section', 'report', 'run-details', 'reconnect-btn']) hide(id);
  hide('placeholder', false); hide('step-progress'); $('attempts').replaceChildren(); $('run-summary').textContent = '';
  $('view-overlay').disabled = true; $('view-original').setAttribute('aria-pressed', 'true'); $('view-overlay').setAttribute('aria-pressed', 'false');
  document.querySelectorAll('.pipeline li').forEach(item => { item.className = ''; item.removeAttribute('aria-current'); });
}
function renderScene(scene, original) {
  const key = JSON.stringify(scene); if (key === state.sceneKey) return; state.sceneKey = key;
  const objects = scene.objects ?? [], relationships = scene.relationships ?? [];
  $('graph-objects').replaceChildren(...objects.map(obj => {
    const card = node('article', null, 'object-node');
    card.append(node('span', `OBJECT ${obj.id}`, 'object-id'), node('h3', obj.name),
      node('p', `Count: ${obj.count ?? 'unspecified'} · Color: ${obj.color ?? 'unspecified'}`, 'muted'));
    if (obj.attributes.length) card.append(node('p', obj.attributes.join(', '), 'muted'));
    return card;
  }));
  if (!objects.length) $('graph-objects').append(node('p', 'No concrete objects identified.', 'muted'));
  $('graph-relations').replaceChildren(...relationships.map(r => node('p',
    `#${r.subject_id} ${r.subject} → ${r.type.replaceAll('_', ' ')} → #${r.object_id} ${r.object}${r.verifiable ? '' : ' · unverified'}`, 'relation')));
  $('graph-notes').replaceChildren(notes([
    ...(scene.context ?? []).map(x => `Context: ${x}`), ...(scene.unverified_requirements ?? []).map(x => `Not verified: ${x}`),
    ...(scene.clarification_reasons ?? []), ...(scene.validation_errors ?? []), ...(scene.warnings ?? []),
  ]));
  $('prompt-details').replaceChildren(node('h4', 'Original'), node('p', original, 'prompt-text'), node('h4', 'Processed'), node('p', scene.refined_prompt, 'prompt-text'));
  $('analysis').classList.toggle('scene-only', $('report').classList.contains('hidden'));
  hide('analysis', false); hide('scene-section', false);
}
function progress(update) {
  if (update.planned_prompt_context) state.plannedPrompt = update.planned_prompt_context;
  const active = stages[update.stage] ?? stages[update.failed_stage];
  if (active) state.active = active;
  document.querySelectorAll('.pipeline li').forEach(item => {
    const isActive = update.status === 'running' && item.dataset.stage === active;
    item.classList.toggle('active', isActive);
    if (isActive) item.setAttribute('aria-current', 'step'); else item.removeAttribute('aria-current');
  });
  $('run-state').textContent = update.status === 'queued' ? 'Queued' : update.status === 'completed' ? 'Finished' : update.status === 'failed' ? 'Stopped' : 'Running';
  $('progress-message').textContent = `${update.attempt ? `Attempt ${update.attempt}/${update.max_attempts} · ` : ''}${update.message ?? ''}`;
  const hasSteps = update.stage === 'generating' && Number.isFinite(update.step) && Number.isFinite(update.steps);
  hide('step-progress', !hasSteps);
  if (hasSteps) { $('step-progress').max = update.steps; $('step-progress').value = update.step; }
  if (update.scene) { renderScene(update.scene, update.original_prompt); markComplete('nlp'); }
  if (update.stage === 'correcting') markComplete('verification');
  if (update.image_url) {
    markComplete('generation');
    if (state.preview !== update.image_url) {
      state.preview = update.image_url;
      hero(update.image_url, null, `Saved candidate ${update.image_attempt ?? ''}`, 'Visual verification may still be running.');
      const planned = state.plannedPrompt;
      if (planned?.prompt === update.actual_generation_prompt && planned.seed === update.image_seed) {
        $('hero-media').append(visiblePrompts({ ...planned, actual_generation_prompt: update.actual_generation_prompt },
          { original_prompt: state.request.prompt }));
      }
    }
  }
}
function markComplete(stage) { document.querySelector(`[data-stage="${stage}"]`).classList.add('complete'); }
function serverError(detail, code) {
  const message = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map(x => `${(x.loc ?? []).filter(p => p !== 'body').join('.')}: ${x.msg}`).join('; ') : detail?.message ?? 'The backend could not complete this request.';
  const error = new Error(message); error.detail = detail; error.status = code; return error;
}
async function requestJson(url, options = {}) {
  const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(url, { ...options, headers: { 'X-Studio-Contract': API_CONTRACT, ...(options.headers ?? {}) }, signal: controller.signal, cache: 'no-store' });
    let value;
    try { value = await response.json(); } catch { throw serverError(`Backend returned an unreadable response (HTTP ${response.status}).`, response.status); }
    if (!response.ok) throw serverError(value.detail, response.status);
    return value;
  } catch (error) {
    if (error.name === 'AbortError') {
      const timeoutError = new Error('Backend request timed out. Check the backend window and connection.');
      timeoutError.transient = true; throw timeoutError;
    }
    if (!error.status) error.transient = true;
    throw error;
  } finally { clearTimeout(timeout); }
}
async function checkBackendContract() {
  const health = await requestJson('/health');
  if (health.api_contract !== API_CONTRACT || health.restart_required) {
    throw new Error('GUI/backend version mismatch or stale backend process. Close the existing backend window, run .\\run.bat again, and refresh this page.');
  }
  return health;
}
function checkAcknowledgement(job, method) {
  if (job.api_contract !== API_CONTRACT || job.requested_correction_method !== method) {
    throw new Error('Backend did not acknowledge the requested correction method. Stop the old backend, restart run.bat, and refresh.');
  }
}
async function poll() {
  let failures = 0;
  for (;;) {
    let update;
    try { update = await requestJson(`/jobs/${state.jobId}`); failures = 0; }
    catch (error) {
      if (!error.transient && error.status < 500) throw error;
      if (++failures >= 5) { error.reconnect = true; throw error; }
      $('progress-message').textContent = 'Connection interrupted; attempting to reconnect to this run.';
      await new Promise(resolve => setTimeout(resolve, 1500)); continue;
    }
    if ($('connection').classList.contains('offline')) {
      $('connection').textContent = 'Backend connected'; $('connection').className = 'connection online';
    }
    progress(update);
    if (update.status === 'failed') throw serverError(update.error);
    if (update.status === 'completed') return update.result;
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}
function showError(error) {
  $('error-message').textContent = error.message || 'Unable to reach the backend.';
  hide('error', false); hide('reconnect-btn', !error.reconnect || !state.jobId);
  $('run-state').textContent = error.reconnect ? 'Connection lost' : 'Stopped';
  if (error.detail?.scene) renderScene(error.detail.scene, state.request.prompt);
  if (error.reconnect) $('error-message').append(' The backend may still be working. Reconnect to retrieve this run instead of submitting it again.');
  if (error.detail?.code === 'scene_requires_revision') state.active = 'nlp';
  if (error.detail?.code === 'prompt_limit') state.active = 'generation';
  if (state.active && !error.reconnect) document.querySelector(`[data-stage="${state.active}"]`).classList.add('failed');
}
function readSettings(verify) {
  return { prompt: $('prompt').value, negative_prompt: $('negative-prompt').value,
    num_inference_steps: Number($('steps').value), guidance_scale: Number($('guidance').value),
    seed: Number($('seed').value), width: Number($('width').value), height: Number($('height').value),
    evaluation_mode: null, correction_method: 'transformer', verify };
}

async function run(verify) {
  if (state.busy) return;
  $('prompt').setCustomValidity($('prompt').value.trim() ? '' : 'Describe the scene before generating an image.');
  if (!form.reportValidity()) return;
  const request = readSettings(verify); reset(); state.request = request; busy(true);
  $('run-state').textContent = 'Submitting'; $('progress-message').textContent = 'Submitting your request to the backend.';
  try {
    await checkBackendContract();
    const job = await requestJson('/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request) });
    checkAcknowledgement(job, request.correction_method); state.serverAck = job;
    state.jobId = job.job_id; renderResult(await poll());
  } catch (error) { showError(error); }
  finally { busy(false); }
}
function visiblePrompts(a, run) {
  const block = node('div', null, 'attempt-prompts');
  block.append(node('h4', 'Original Prompt'), node('p', a.original_prompt ?? run.original_prompt, 'prompt-text'),
    node('h4', 'Modified Prompt'), node('p', a.actual_generation_prompt ?? a.prompt, 'prompt-text'));
  return block;
}
function attemptCard(a, run, selected) {
  const card = node('article', null, `attempt${selected ? ' best' : ''}`), header = node('div', null, 'attempt-header');
  header.append(node('h3', `Attempt ${a.attempt}`), node('span', selected ? 'SELECTED BEST' : a.attempt === 1 ? 'INITIAL' : a.corrections?.length ? 'CORRECTION' : 'RETRY', `badge ${selected ? 'best' : 'neutral'}`));
  const overlay = a.overlay_available === false ? null : a.boxes_url;
  card.append(header, media(a.image_url, overlay, `Attempt ${a.attempt}${selected ? ', selected best' : ''}`), visiblePrompts(a, run));
  if (a.correction?.fallback_reason) card.append(node('p', `Prompt fallback: ${a.correction.fallback_reason}`, 'hint'));
  if (a.overlay_available === false && a.report) card.append(node('p', 'Detection overlay unavailable; original image shown.', 'hint'));
  if (a.report && run.verification_enabled !== false) {
    card.append(score(a.report), counts(a.report));
    if (a.verified === false) card.append(node('p', 'Verification unavailable; this image has UNKNOWN checks.', 'status unknown'));
  } else card.append(node('p', 'Generation only · no semantic verification', 'attempt-meta'));
  const actions = node('div', null, 'actions'), reportButton = node('button', 'Download report', 'button secondary'); reportButton.type = 'button';
  reportButton.addEventListener('click', () => downloadJson({ original_prompt: run.original_prompt ?? state.request.prompt, scene: run.scene ?? null,
    evaluation_mode: run.evaluation_mode, verification_enabled: run.verification_enabled,
    base_seed: run.base_seed, seeds: run.seeds,
    generation_config: run.generation_config ?? run.metadata, cv_models: run.cv_models ?? null,
    backend: run.backend, accepted_correction_method: run.accepted_correction_method, server_ack: state.serverAck, attempt: a }, `attempt-${a.attempt}-report.json`));
  actions.append(downloadLink(a.image_url, overlay), reportButton); card.append(actions);
  if (a.report && run.verification_enabled !== false) {
    card.append(detail('PASS / FAIL / UNKNOWN constraints', checkTable(a.report.checks, true)),
      detail('Coverage, uncertainty & limitations', node('p', `Coverage: ${pct(a.report.coverage)} · Unknown rate: ${pct(a.report.unknown_rate)} · CLIP similarity: ${a.report.clip_score ?? 'unavailable'} (not image quality)`, 'detail-text'),
        notes([...(a.report.unverified ?? []).map(x => `Not verified: ${x}`), ...(a.report.warnings ?? [])])));
  }
  return card;
}
function renderResult(data) {
  if (data.backend?.api_contract !== API_CONTRACT || data.accepted_correction_method !== state.request.correction_method) {
    throw new Error('Backend version mismatch. Restart the backend and refresh.');
  }
  if (data.attempts?.some(a => a.seed !== state.request.seed + a.attempt - 1 || a.prompt !== a.actual_generation_prompt ||
      a.metadata?.actual_generation_prompt !== a.actual_generation_prompt ||
      (a.executed_method === 'transformer' && a.correction?.validated_prompt !== a.actual_generation_prompt))) {
    throw new Error('The generation prompt or seed does not match the saved result. Restart the backend and refresh.');
  }
  if (data.attempts?.some(a => a.corrections?.length && (!a.correction?.executed_method ||
      (state.request.correction_method === 'transformer' && a.correction.executed_method !== 'transformer' && !a.correction.fallback_reason)))) {
    throw new Error('The correction result is incomplete. Save available images, restart the backend and refresh.');
  }
  state.result = data; hide('reconnect-btn'); hide('error');
  const verifiedRun = Array.isArray(data.attempts), config = data.generation_config ?? data.metadata ?? {};
  let attempts;
  if (verifiedRun) {
    const best = data.attempts.find(a => a.attempt === data.best_attempt);
    if (!best) throw new Error('The backend response is missing the selected image. Saved images remain in outputs/.');
    attempts = data.attempts; renderScene(data.scene, data.original_prompt);
    const overlay = best.overlay_available === false ? null : best.boxes_url;
    hero(best.image_url, overlay, data.verification_enabled === false ? 'Generated image · CV disabled' : best.verified === false ? 'Available image · unverified' : `Selected best · attempt ${best.attempt}`,
      `Seed ${best.seed} · SDXL call ${seconds(best.seconds)} · ${config.width} × ${config.height}`);
    $('hero-media').append(visiblePrompts(best, data));
    $('score').replaceChildren(score(best.report), counts(best.report)); $('checks').replaceChildren(checkTable(best.report.checks));
    $('selection-reason').textContent = data.best_selection_reason;
    $('notes').replaceChildren(notes([...(best.report.unverified ?? []).map(x => `Not verified: ${x}`), ...(best.report.warnings ?? [])]));
    hide('report', data.verification_enabled === false); $('analysis').classList.toggle('scene-only', data.verification_enabled === false); markComplete('nlp'); markComplete('generation');
    if (attempts.some(a => a.verified !== false)) markComplete('verification');
    if (attempts.some(a => a.corrections?.length)) markComplete('correction');
    if (data.errors?.length) { $('error-message').textContent = data.errors.join(' | '); hide('error', false); }
    const verifiedCount = attempts.filter(a => a.verified === true).length;
    $('run-summary').textContent = `${attempts.length} images generated; ${verifiedCount} verified. Best: attempt ${data.best_attempt}.`;
  } else {
    const meta = data.metadata;
    attempts = [{ attempt: 1, seed: meta.seed, prompt: state.request.prompt, image_url: data.image_url, seconds: meta.elapsed_seconds, metadata: meta, overlay_available: false, report: null }];
    hero(data.image_url, null, 'Generated image · verification off', `Seed ${meta.seed} · SDXL call ${seconds(meta.elapsed_seconds)} · ${meta.width} × ${meta.height}`);
    markComplete('generation'); $('run-summary').textContent = `${seconds(data.elapsed_seconds)} end to end · Generation only; NLP, CV verification and correction were not run.`;
  }
  $('view-overlay').disabled = !attempts.some(a => a.boxes_url && a.overlay_available !== false);
  $('attempts').style.setProperty('--attempt-count', attempts.length);
  $('attempts').style.gridTemplateColumns = attempts.length === 1 ? 'minmax(0, 520px)' : '';
  $('attempts').replaceChildren(...attempts.map(a => attemptCard(a, data, verifiedRun && a.attempt === data.best_attempt)));
  $('run-state').textContent = data.partial ? 'Partial result' : 'Finished';
  hide('comparison-section', false); hide('run-details'); setView(state.mode);
}

form.addEventListener('submit', event => { event.preventDefault(); run(true); });
form.addEventListener('invalid', event => { const section = event.target.closest('details'); if (section) section.open = true; }, true);
$('prompt').addEventListener('input', () => $('prompt').setCustomValidity(''));
$('random-seed').addEventListener('click', () => { $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0]; });
$('view-original').addEventListener('click', () => setView('original'));
$('view-overlay').addEventListener('click', () => setView('overlay'));
$('download-report').addEventListener('click', () => { if (state.result) downloadJson({ request: state.request, server_ack: state.serverAck, result: state.result }, 'semantic-image-run.json'); });
$('reconnect-btn').addEventListener('click', async () => {
  if (state.busy || !state.jobId) return; busy(true); hide('error'); hide('reconnect-btn');
  try { renderResult(await poll()); } catch (error) { showError(error); } finally { busy(false); }
});
checkBackendContract().then(health => {
  $('connection').textContent = health.cuda_available ? 'Backend connected · CUDA available' : 'Backend connected · CUDA unavailable';
  $('connection').className = `connection ${health.cuda_available ? 'online' : 'warning'}`;
}).catch(error => { $('connection').textContent = 'Backend unavailable or outdated'; $('connection').className = 'connection offline'; $('error-message').textContent = error.message; hide('error', false); });
