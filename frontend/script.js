const form = document.getElementById('generate-form');
const generateBtn = document.getElementById('generate-btn');
const loadingDiv = document.getElementById('loading');
const errorDiv = document.getElementById('error');
const resultDiv = document.getElementById('result');
const imageEl = document.getElementById('generated-image');
const metadataEl = document.getElementById('metadata');

// Change if your backend runs on a different host/port
const API_BASE = 'http://127.0.0.1:8000';

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorDiv.classList.add('hidden');
  resultDiv.classList.add('hidden');
  loadingDiv.classList.remove('hidden');
  generateBtn.disabled = true;

  const payload = {
    prompt: document.getElementById('prompt').value,
    negative_prompt: document.getElementById('negative-prompt').value,
    num_inference_steps: parseInt(document.getElementById('steps').value, 10),
    guidance_scale: parseFloat(document.getElementById('guidance').value),
    seed: parseInt(document.getElementById('seed').value, 10),
  };

  try {
    const response = await fetch(`${API_BASE}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || 'Generation failed');
    }
    imageEl.src = `${API_BASE}${data.image_url}`;
    metadataEl.textContent = `Seed: ${data.metadata.seed} | Steps: ${data.metadata.steps} | Guidance: ${data.metadata.guidance_scale} | Time: ${data.metadata.elapsed_seconds}s`;
    resultDiv.classList.remove('hidden');
  } catch (err) {
    errorDiv.textContent = err.message;
    errorDiv.classList.remove('hidden');
  } finally {
    loadingDiv.classList.add('hidden');
    generateBtn.disabled = false;
  }
});