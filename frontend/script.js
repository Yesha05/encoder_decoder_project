const API = 'http://127.0.0.1:5000';

function switchTab(tab) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.add('hidden'));
  event.target.classList.add('active');
  document.getElementById(tab + '-panel').classList.remove('hidden');
}

async function doTranslate() {
  const text = document.getElementById('src-text').value.trim();
  if (!text) return;
  const out = document.getElementById('trans-output');
  out.textContent = 'Translating...';
  try {
    const res = await fetch(`${API}/translate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    out.textContent = data.translation || data.error;
  } catch (e) {
    out.textContent = 'Error: could not connect to backend.';
  }
}

async function doSummarize() {
  const text = document.getElementById('sum-text').value.trim();
  if (!text) return;
  const out = document.getElementById('sum-output');
  out.textContent = 'Summarizing...';
  try {
    const res = await fetch(`${API}/summarize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    out.textContent = data.summary || data.error;
  } catch (e) {
    out.textContent = 'Error: could not connect to backend.';
  }
}