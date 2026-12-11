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
const API_HEALTH   = '/health';

randomSeedBtn.addEventListener('click', () => {
  seedInput.value = Math.floor(Math.random() * (2 ** 32 - 1));
});

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorDiv.classList.add('hidden');
  resultDiv.classList.add('hidden');
  placeholder.classList.add('hidden');
  loadingDiv.classList.remove('hidden');
  generateBtn.disabled = true;

  const payload = {
    prompt: document.getElementById('prompt').value,
    negative_prompt: document.getElementById('negative-prompt').value,
    num_inference_steps: parseInt(document.getElementById('steps').value, 10),
    guidance_scale: parseFloat(document.getElementById('guidance').value),
    seed: parseInt(seedInput.value, 10),
  };

  try {
    const response = await fetch(API_GENERATE, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || 'Generation failed');
    }
    imageEl.src = data.image_url;          // already starts with /outputs/
    metadataEl.textContent =
      `Seed: ${data.metadata.seed}  ·  Steps: ${data.metadata.steps}  ·  ` +
      `Guidance: ${data.metadata.guidance_scale}  ·  Time: ${data.metadata.elapsed_seconds}s`;
    resultDiv.classList.remove('hidden');
  } catch (err) {
    errorDiv.textContent = err.message;
    errorDiv.classList.remove('hidden');
    placeholder.classList.remove('hidden');
  } finally {
    loadingDiv.classList.add('hidden');
    generateBtn.disabled = false;
  }
});