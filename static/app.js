const input = document.querySelector('#file');
const dropzone = document.querySelector('#dropzone');
const result = document.querySelector('#result');
const browse = document.querySelector('#browse');
const urlForm = document.querySelector('#url-form');
const urlInput = document.querySelector('#image-url');
const fileName = document.querySelector('#file-name');
const analyzeFile = document.querySelector('#analyze-file');

let selectedFile = null;

browse.addEventListener('click', event => { event.stopPropagation(); input.click(); });
analyzeFile.addEventListener('click', () => selectedFile && analyze(selectedFile));
urlForm.addEventListener('submit', event => { event.preventDefault(); analyzeUrl(urlInput.value); });

fetch('/api/health').then(response => response.json()).then(data => {
	const f1 = data.macro_f1 == null ? 'F1 PENDING' : `MACRO F1 ${data.macro_f1.toFixed(2)}`;
	document.querySelector('#status').textContent = `${data.model.toUpperCase()} / ${data.device.toUpperCase()} / ${Math.round(data.accuracy * 100)}% ACCURACY / ${f1}`;
	document.querySelector('#validation-metrics').textContent = `${Math.round(data.accuracy * 100)}% ACCURACY / ${f1}`;
}).catch(() => { document.querySelector('#status').textContent = 'MODEL OFFLINE'; });

input.addEventListener('change', () => {
	selectedFile = input.files[0] || null;
	if (selectedFile) {
		fileName.textContent = selectedFile.name;
		analyzeFile.textContent = selectedFile.type.startsWith('video/') ? 'Analyze video' : 'Analyze photo';
		analyzeFile.disabled = false;
	}
});
['dragenter', 'dragover'].forEach(event => dropzone.addEventListener(event, e => { e.preventDefault(); dropzone.classList.add('active'); }));
['dragleave', 'drop'].forEach(event => dropzone.addEventListener(event, e => { e.preventDefault(); dropzone.classList.remove('active'); }));
dropzone.addEventListener('drop', e => {
	if (e.dataTransfer.files[0]) {
		selectedFile = e.dataTransfer.files[0];
		fileName.textContent = selectedFile.name;
		analyzeFile.textContent = selectedFile.type.startsWith('video/') ? 'Analyze video' : 'Analyze photo';
		analyzeFile.disabled = false;
	}
});

async function analyze(file) {
	result.innerHTML = '<span class="eyebrow">ANALYSIS OUTPUT</span><div class="loading">Extracting visual signal...</div>';
	const body = new FormData(); body.append('file', file);
	const endpoint = file.type.startsWith('video/') ? '/api/predict-video' : '/api/predict';
	try {
		const response = await fetch(endpoint, { method: 'POST', body });
		const data = await response.json();
		if (!response.ok) throw new Error(data.detail || 'Analysis failed');
		render(data, endpoint.includes('video'));
	} catch (error) { result.innerHTML = `<span class="eyebrow">ANALYSIS OUTPUT</span><div class="error">${error.message}</div>`; }
}

async function analyzeUrl(url) {
	result.innerHTML = '<span class="eyebrow">ANALYSIS OUTPUT</span><div class="loading">Fetching image signal...</div>';
	const body = new FormData(); body.append('url', url);
	try {
		const response = await fetch('/api/predict-url', { method: 'POST', body });
		const data = await response.json();
		if (!response.ok) throw new Error(data.detail || 'Analysis failed');
		render(data, false);
	} catch (error) { result.innerHTML = `<span class="eyebrow">ANALYSIS OUTPUT</span><div class="error">${error.message}</div>`; }
}

function render(data, isVideo) {
	const probabilities = data.probabilities || data.temporal_probabilities;
	const bars = Object.entries(probabilities).sort((a, b) => b[1] - a[1]).map(([name, value]) => `<div class="bar-row"><span>${name}</span><div><i style="width:${value * 100}%"></i></div><b>${Math.round(value * 100)}%</b></div>`).join('');
	const confidenceLabel = isVideo ? 'video confidence (temporal average)' : 'image confidence';
	result.innerHTML = `<span class="eyebrow">${isVideo ? `${data.frames_analyzed} FRAMES / TEMPORAL RNN` : 'IMAGE CLASSIFIER'}</span><div class="mood">${data.mood}</div><div class="confidence">${Math.round(data.confidence * 100)}% ${confidenceLabel}</div><div class="bars">${bars}</div><div class="fuzzy"><strong>Fuzzy read:</strong> ${data.fuzzy.interpretation}<span>uncertainty ${Math.round(data.fuzzy.uncertainty * 100)}%</span></div>`;
}
