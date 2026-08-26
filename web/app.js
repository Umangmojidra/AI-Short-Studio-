const form = document.querySelector('#creation-form');
const createView = document.querySelector('#create-view');
const progressView = document.querySelector('#progress-view');
const resultsView = document.querySelector('#results-view');
const progressItems = [...document.querySelectorAll('#progress-list li')];
const toast = document.querySelector('#toast');
const storyboard = document.querySelector('#storyboard');
const previewStage = document.querySelector('#preview-stage');
const previewStatus = document.querySelector('#preview-status');
const downloadVideo = document.querySelector('#download-video');
const videoExport = document.querySelector('#video-export');
const finalVideo = document.querySelector('#final-video');
let previewScenes = [];
let previewTimers = [];
const apiSettings = document.querySelector('#api-settings');
const customApiFields = document.querySelector('#custom-api-fields');
const geminiModelField = document.querySelector('#gemini-model-field');

function updateEngineControls() {
  const provider = document.querySelector('input[name="llm-provider"]:checked').value;
  apiSettings.classList.toggle('hidden', provider === 'ollama' || provider === 'demo');
  customApiFields.classList.toggle('hidden', provider !== 'openai_compatible');
  geminiModelField.classList.toggle('hidden', provider !== 'gemini');
}
document.querySelectorAll('input[name="llm-provider"]').forEach(input => input.addEventListener('change', updateEngineControls));

function showToast(message) { toast.textContent = message; toast.classList.add('show'); setTimeout(() => toast.classList.remove('show'), 2200); }
function escapeHtml(value) { const element = document.createElement('div'); element.textContent = value || ''; return element.innerHTML; }
async function copyText(text) { try { await navigator.clipboard.writeText(text); showToast('✓ Prompt copied'); } catch { showToast('Select and copy the prompt'); } }

function stopPreview() {
  previewTimers.forEach(timer => clearTimeout(timer)); previewTimers = [];
  window.speechSynthesis?.cancel();
  previewStatus.textContent = 'Preview stopped';
}

function playPreview() {
  if (!previewScenes.length) { showToast('Images are unavailable — check your Hugging Face settings.'); return; }
  stopPreview();
  const runScene = index => {
    if (index >= previewScenes.length) { previewStatus.textContent = 'Preview complete'; return; }
    const scene = previewScenes[index];
    previewStage.innerHTML = `<img src="${scene.image_url}" alt="Scene ${index + 1} visual" />`;
    previewStatus.textContent = `Playing scene ${index + 1} of ${previewScenes.length}`;
    if ('speechSynthesis' in window && scene.narration) {
      const utterance = new SpeechSynthesisUtterance(scene.narration);
      utterance.rate = 0.94; utterance.pitch = 1;
      window.speechSynthesis.speak(utterance);
    }
    previewTimers.push(setTimeout(() => runScene(index + 1), Math.max(scene.duration_seconds * 1000, 900)));
  };
  runScene(0);
}

function renderResults(package, renderedScenes, videoUrl) {
  const { project, scenes } = package;
  const imageByScene = new Map(renderedScenes.map(item => [item.scene_id, item.image_url]));
  previewScenes = scenes.filter(scene => imageByScene.has(scene.scene_id)).map(scene => ({ ...scene, image_url: imageByScene.get(scene.scene_id) }));
  previewStage.innerHTML = previewScenes.length
    ? `<img src="${previewScenes[0].image_url}" alt="First rendered scene" />`
    : '<div id="preview-empty">No scene images were returned. Confirm HF_TOKEN and model access.</div>';
  previewStatus.textContent = previewScenes.length ? `${previewScenes.length} rendered scenes ready` : 'Rendered images unavailable';
  if (videoUrl) { finalVideo.src = videoUrl; downloadVideo.href = videoUrl; downloadVideo.classList.remove('hidden'); videoExport.classList.remove('hidden'); }
  else { finalVideo.removeAttribute('src'); downloadVideo.classList.add('hidden'); videoExport.classList.add('hidden'); }
  document.querySelector('#results-title').textContent = project.title || 'Your Short';
  document.querySelector('#results-meta').textContent = `${scenes.length} scenes · ${project.duration_seconds} seconds · ${project.visual_style}`;
  let elapsed = 0;
  const colors = [['#49311d','#171d35'],['#142e3d','#081317'],['#1b284d','#150d28'],['#342946','#151b28']];
  storyboard.innerHTML = scenes.map((scene, index) => {
    const start = elapsed; elapsed += scene.duration_seconds; const [a, b] = colors[index % colors.length];
    const imageUrl = imageByScene.get(scene.scene_id);
    const image = imageUrl ? `<img src="${imageUrl}" alt="Scene ${scene.scene_index} rendered artwork" />` : '<div class="visual-orbit"></div>';
    return `<article class="scene-card"><div class="scene-visual" style="--scene-a:${a};--scene-b:${b}"><span class="scene-number">SCENE ${String(scene.scene_index).padStart(2, '0')}</span>${image}<p>${escapeHtml(scene.visual_concept)}</p></div><div class="scene-body"><span class="scene-time">00:${String(Math.floor(start)).padStart(2, '0')} — 00:${String(Math.ceil(elapsed)).padStart(2, '0')}</span><h3>Scene ${String(scene.scene_index).padStart(2, '0')}</h3><span class="field-label">Narration</span><p class="narration">“${escapeHtml(scene.narration || 'Dialogue-driven scene')}”</p><span class="field-label">Image prompt</span><div class="prompt-box">${escapeHtml(scene.image_prompt)}</div><div class="scene-actions"><button class="copy-button" data-prompt="${encodeURIComponent(scene.image_prompt)}">Copy prompt</button></div></div></article>`;
  }).join('');
  document.querySelectorAll('.copy-button').forEach(button => button.addEventListener('click', () => copyText(decodeURIComponent(button.dataset.prompt))));
}

form.addEventListener('submit', async event => {
  event.preventDefault(); createView.classList.add('hidden'); progressView.classList.remove('hidden');
  let step = 0; const timer = setInterval(() => { if (step > 0) progressItems[step - 1].className = 'done'; if (step < progressItems.length) { progressItems[step].className = 'active'; step += 1; } }, 800);
  const data = new FormData(form);
  try {
    const provider = data.get('llm-provider');
    const model = provider === 'gemini' ? data.get('gemini-model') : data.get('llm-model');
    const response = await fetch('/api/generate', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ topic:data.get('topic'), information:data.get('information'), duration_seconds:Number(data.get('duration')), visual_style:data.get('visual-style'), render_images:true, demo_mode:provider === 'demo', llm_provider:provider, llm_api_key:data.get('llm-api-key') || null, llm_base_url:data.get('llm-base-url') || null, llm_model:model || null }) });
    const result = await response.json(); if (!response.ok) throw new Error(result.detail || 'Generation could not be completed.');
    clearInterval(timer); progressItems.forEach(item => item.className = 'done');
    setTimeout(() => { progressView.classList.add('hidden'); resultsView.classList.remove('hidden'); renderResults(result.package, result.rendered_scenes || [], result.video_url); }, 350);
  } catch (error) {
    clearInterval(timer); progressView.classList.add('hidden'); createView.classList.remove('hidden'); progressItems.forEach(item => item.className = ''); showToast(error.message || 'Generation failed. Please try again.');
  }
});
document.querySelector('#copy-all').addEventListener('click', () => copyText([...document.querySelectorAll('.prompt-box')].map((box, index) => `SCENE ${String(index + 1).padStart(2, '0')}\n\n${box.textContent}`).join('\n\n--------------------------------\n\n')));
document.querySelector('#restart').addEventListener('click', () => { stopPreview(); resultsView.classList.add('hidden'); createView.classList.remove('hidden'); progressItems.forEach(item => item.className = ''); });
document.querySelector('#play-preview').addEventListener('click', playPreview);
document.querySelector('#stop-preview').addEventListener('click', stopPreview);
