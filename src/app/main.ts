import '../styles/app.css';
import { ACTION_TEXT } from '../active-liveness/challenge';
import type { Profile, FrameSample } from '../core/types';
import { PerfStats, assetSizes, capabilities, crossOriginRequests } from '../diagnostics/perf';
import { LandmarkEngine } from '../face/landmarker';
import { IdentityEngine } from '../identity/engine';
import { IdentityRegistry, type PersonRecord } from '../identity/registry';
import { RemoteIdentityModel } from '../identity/remote';
import type { RiskInput } from '../risk/engine';
import { REQUIRED } from '../risk/engine';
import { assertPasskey, hasPasskey, registerPasskey, removePasskey, webauthnSupported } from '../security/webauthn';
import { IdbKV } from '../storage/kv';
import { SecureStorageEngine } from '../storage/secure';
import { $, esc, kb, tag } from '../ui/dom';
import { AnalysisWorkerHost } from '../workers/host';
import { Session, type Mode, type SessionResult } from './session';

const kv = new IdbKV();
const storage = new SecureStorageEngine(kv);
const registry = new IdentityRegistry(storage, kv);

// Cache the heavy model/wasm assets for repeat visits (no effect on first visit).
if ('serviceWorker' in navigator && import.meta.env.PROD) {
  navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`).catch(() => {});
}
// Experimental: the distilled eight-head student replaces SFace when mf.student=1 AND it has passed
// the LFW ship bar (docs/MODEL_CARD.md). Default stays SFace.
// The model runs in a dedicated worker (RemoteIdentityModel) so ~100-200ms embedding
// inference never blocks the UI thread.
const model = new RemoteIdentityModel(
  () => new Worker(new URL('../workers/identity.worker.ts', import.meta.url), { type: 'module' }) as never,
  localStorage.getItem('mf.student') === '1' ? 'student' : 'sface');
const identity = new IdentityEngine();
const perf = new PerfStats();
const lmk = new LandmarkEngine();
const worker = new AnalysisWorkerHost(() => new Worker(new URL('../workers/analysis.worker.ts', import.meta.url), { type: 'module' }) as never);

const S = {
  profile: (localStorage.getItem('mf.profile') as Profile) || 'STANDARD',
  tryGpu: localStorage.getItem('mf.gpu') === '1',
  last: null as SessionResult | null,
  session: null as Session | null,
  running: false,
  enrolled: false,
  people: [] as PersonRecord[],
  badIds: [] as string[],
  pmsg: '',
  labLog: JSON.parse(localStorage.getItem('mf.lab') || '[]') as LabEntry[]
};
interface LabEntry { scenario: string; at: number; decision: string; states: Record<string, string>; observed: string; notes: string }

const PROFILE_TEXT: Record<Profile, string> = {
  STANDARD: 'Face + random active challenges (2). Fast. Everything else is advisory.',
  HIGH: 'Adds passive liveness, presentation-attack screening and replay checks (3 challenges).',
  MAXIMUM: 'Adds SceneLock, capture integrity, deepfake screening and requires a matching enrolled identity (4 challenges). Not equivalent to Face ID or depth/IR systems.'
};
const SCENARIOS = [
  'Genuine live face', 'Printed photograph', 'Photograph displayed on another phone', 'Prerecorded video replay',
  'Face movement (turn, nod, blink)', 'Lighting changes (lamp on/off)', 'Different distances (near / far)', 'Different lighting conditions (dim / bright / backlit)'
];
const LAB_EXPECT = 'Do not record an outcome you did not actually observe. Leave rows empty if untested.';

function route(): string { return location.hash.replace(/^#\/?/, '') || 'home'; }
function shell(body: string): string {
  const r = route();
  const L = (h: string, t: string) => `<a href="#/${h === 'home' ? '' : h}" class="${r === h ? 'on' : ''}">${t}</a>`;
  return `<header><div class="logo">MICRO<b>FACE</b></div><nav>${L('home', 'Dashboard')}${L('run', 'Camera')}${L('diagnostics', 'Diagnostics')}${L('perf', 'Performance')}${L('people', 'People')}${L('privacy', 'Privacy')}${L('lab', 'Test lab')}</nav></header>
<main>${body}</main><footer>MicroFace v0.1.0 · experimental RGB-only research demo · <a href="https://github.com/vio137/microface-rgb-security">source</a></footer>
<div id="sl"><div class="stage" id="slstage"></div></div>`;
}
const BANNER = `<div class="banner"><b>Local biometric demonstration, not production-grade authentication.</b> Face recognition uses a small open model (SFace) and has not been validated by an independent test. It can make mistakes, and identical twins or very different lighting can confuse it. Results are experimental and not validated against real attacks. See Limitations in the docs.</div>`;

function evRows(ev: RiskInput | undefined): string {
  if (!ev) return '<p class="mute">Nothing measured yet. Run a test from the Dashboard.</p>';
  const rows = (Object.values(ev) as RiskInput[keyof RiskInput][]).map((e) => `<tr><td>${esc(e.engine)}${e.experimental ? ' <span class="mute">(experimental)</span>' : ''}</td><td>${tag(e.state)}</td><td>${esc(e.reason)}${Object.keys(e.metrics).length ? `<details><summary>metrics</summary><div class="mono">${Object.entries(e.metrics).map(([k, v]) => `${esc(k)}: ${esc(v)}`).join('<br>')}</div></details>` : ''}</td></tr>`).join('');
  return `<table><tr><th>Engine</th><th>State</th><th>Evidence</th></tr>${rows}</table>`;
}

async function refreshEnrolled(): Promise<void> {
  S.people = [...(await registry.list())]; S.badIds = await registry.invalid(); S.enrolled = S.people.length > 0;
}

function renderHome(): string {
  const cam = S.running ? 'active' : 'inactive';
  return shell(`<h1>MicroFace</h1><p class="mute">Lightweight RGB biometric security engine. Camera, CPU and a few KB of code. Everything runs in this tab.</p>${BANNER}
<div class="grid g2">
<div class="card action"><h2>Start authentication</h2><p>Face check, random active challenges and the selected security profile.</p><button data-run="auth">Start</button></div>
<div class="card action"><h2>Enroll face</h2><p>Create a new identity: you get a unique 6-character ID, signed on this device. A face that is already enrolled is refused and shown its existing ID.</p><input id="pname" placeholder="Name (optional)" maxlength="40" style="width:100%;margin:.4rem 0"><button data-run="enroll" class="sec">Enroll</button></div>
<div class="card action"><h2>Test liveness</h2><p>Quick liveness only: random challenges plus passive signals.</p><button data-run="liveness" class="sec">Test</button></div>
<div class="card action"><h2>Run spoof detection</h2><p>Head movement analysis, PAD-lite, replay checks, deepfake screening and SceneLock (soft color sequence on screen).</p><button data-run="spoof" class="sec">Run</button></div>
</div>
<div class="grid g2" style="margin-top:.9rem">
<div class="card"><h2>Security profile</h2><select id="profile">${(['STANDARD', 'HIGH', 'MAXIMUM'] as Profile[]).map((p) => `<option ${p === S.profile ? 'selected' : ''}>${p}</option>`).join('')}</select>
<p class="mute" id="ptext">${esc(PROFILE_TEXT[S.profile])}</p>
<p class="mono mute">Required PASS: ${REQUIRED[S.profile].join(', ')}</p>
<label class="row"><input type="checkbox" id="gpu" ${S.tryGpu ? 'checked' : ''}> Try GPU delegate (falls back to CPU)</label></div>
<div class="card"><h2>Status</h2><div class="kv"><span>Camera</span><span>${cam}</span><span>Enrolled people</span><span>${S.people.length}</span><span>Face model</span><span>${lmk.ready ? 'loaded (' + esc(lmk.delegate) + ')' : 'not loaded (lazy)'}</span><span>Last result</span><span>${S.last?.decision ? tag(S.last.decision.state) : '-'}</span><span>Live FPS</span><span>${perf.fps ? perf.fps.toFixed(1) : '-'}</span></div></div>
</div>
<div class="card" style="margin-top:.9rem"><h2>Browser capabilities</h2><div class="row">${Object.entries(capabilities()).map(([k, v]) => `<span class="tag ${v ? 'PASS' : 'UNAVAILABLE'}">${esc(k)}</span>`).join('')}</div></div>`);
}

function renderRun(): string {
  const r = S.last;
  return shell(`<h1>Camera</h1>${BANNER}
<div class="grid g2"><div class="card"><div class="stage" id="stage"><video id="vid" autoplay playsinline muted></video><canvas id="ov" width="480" height="360"></canvas><div class="outline"></div></div>
<div class="big" id="chal"></div><div class="bar"><i id="bar"></i></div><p><b id="ptitle">${S.running ? '' : 'Idle'}</b><br><span class="mute" id="pdetail">${S.running ? '' : 'Pick a test on the Dashboard.'}</span></p>
<div class="row"><button id="stop" class="danger" ${S.running ? '' : 'disabled'}>Stop and release camera</button>
${(['auth', 'liveness', 'spoof', 'enroll'] as Mode[]).map((m) => `<button class="sec" data-run="${m}" ${S.running ? 'disabled' : ''}>${m}</button>`).join('')}</div></div>
<div class="card"><h2>Live</h2><div class="kv"><span>FPS</span><span id="m-fps">-</span><span>Lighting</span><span id="m-light">-</span><span>Face position</span><span id="m-pos">-</span><span>Camera</span><span id="m-cam">${S.running ? 'active' : 'inactive'}</span></div>
<h2 style="margin-top:1rem">Evidence</h2><div id="evbox">${evRows(r?.evidence)}</div></div></div><div id="result">${r ? resultCard(r) : ''}</div>`);
}

function resultCard(r: SessionResult): string {
  if (r.mode === 'enroll') {
    const e = r.enrollResult;
    if (e && e.ok) return `<div class="card decision PASS"><h2>Identity created</h2><div class="kv"><span>Face ID</span><span class="mono" style="font-size:1.6rem;letter-spacing:.15em">${esc(e.person.id)}</span><span>Name</span><span>${esc(e.person.label)}</span><span>Signature</span><span class="mono">ECDSA P-256 ${esc(e.person.sig.slice(0, 22))}...</span><span>Key fingerprint</span><span class="mono">${esc(e.person.keyFp)}</span></div><p class="mute">Stored encrypted in this browser only. See the People page to manage it.</p></div>`;
    if (e && !e.ok && e.reason === 'duplicate') return `<div class="card decision UNKNOWN"><h2>Already enrolled</h2><p>This face already has the ID <b class="mono">${esc(e.existing.id)}</b> (${esc(e.existing.label)}), similarity ${e.existing.score.toFixed(2)}. No new identity was created.</p></div>`;
    return `<div class="card decision UNKNOWN"><h2>Enrollment not completed</h2><p>${esc(r.note || (e && !e.ok ? e.detail : 'Enrollment did not finish.'))}</p></div>`;
  }
  const d = r.decision;
  if (!d) return `<div class="card decision UNKNOWN"><h2>No decision</h2><p>${esc(r.note || '')}</p></div>`;
  return `<div class="card decision ${d.state}"><h2>${tag(d.state)} ${esc(d.label)}</h2><div class="kv"><span>Profile</span><span>${d.profile}</span><span>Liveness verified</span><span>${d.livenessVerified ? 'yes' : 'no'}</span><span>Recognized as</span><span>${r.identify && r.identify.state === 'MATCH' ? `<b class="mono">${esc(r.identify.id)}</b> ${esc(r.identify.label)} (similarity ${r.identify.score.toFixed(2)})` : r.identify && r.identify.state === 'AMBIGUOUS' ? 'ambiguous (not accepted)' : r.identify && r.identify.state === 'NO_MATCH' ? 'nobody enrolled' : '-'}</span><span>Identity verified</span><span>${d.identityVerified ? 'yes' : 'no'}</span><span>Risk (display only)</span><span>${d.risk}</span><span>Engine disagreement</span><span>${d.disagreement.toFixed(2)}</span><span>Duration</span><span>${(r.durationMs / 1000).toFixed(1)} s</span></div><ul>${d.reasons.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>${r.note ? `<p class="mute">${esc(r.note)}</p>` : ''}</div>`;
}

function renderPeople(): string {
  const rows = S.people.map((p) => `<tr><td class="mono" style="font-size:1.1rem;letter-spacing:.12em">${esc(p.id)}</td><td>${esc(p.label)}</td><td>${new Date(p.createdAt).toLocaleString()}</td><td>${S.badIds.includes(p.id) ? tag('FAIL') + ' signature invalid' : tag('PASS') + ' signed'}</td><td><button class="sec" data-pren="${esc(p.id)}">Rename</button> <button class="sec" data-pexp="${esc(p.id)}">Proof</button> <button class="danger" data-pdel="${esc(p.id)}">Delete</button></td></tr>`).join('');
  return shell(`<h1>People</h1><p class="mute">Each enrolled face gets one random 6-character ID signed with an ECDSA P-256 key kept in this browser. Face templates are encrypted here and never leave this device. A face that already matches an ID cannot be enrolled again.</p>
<div class="card">${S.people.length ? `<table><tr><th>ID</th><th>Name</th><th>Created</th><th>Signature</th><th></th></tr>${rows}</table>` : '<p class="mute">Nobody is enrolled yet. Use Enroll face on the Dashboard.</p>'}<p id="people-msg" class="mute">${esc(S.pmsg)}</p><pre class="mono" id="proof" style="white-space:pre-wrap;word-break:break-all"></pre></div>
<div class="card"><h2>How matching works</h2><p class="mute">Model: SFace (OpenCV Zoo, Apache-2.0), 128-number face embedding. A match needs similarity of at least 0.40 and a lead of 0.05 over the next person. Enrollment is refused at 0.363 or more against someone already enrolled. These thresholds come from the model's published operating point and are not calibrated on your users. Matching is statistical: it can wrongly accept or reject, and identical twins can look alike to it.</p></div>`);
}

function renderDiag(): string {
  return shell(`<h1>Security diagnostics</h1><p class="mute">Every engine returns PASS, FAIL, UNKNOWN or UNAVAILABLE. UNKNOWN is never treated as PASS.</p><div class="card">${evRows(S.last?.evidence)}</div>
${S.last ? `<div style="margin-top:.9rem">${resultCard(S.last)}</div>` : ''}
<div class="card" style="margin-top:.9rem"><h2>Not implemented (reported honestly)</h2><ul><li>Identity recognition: no model bundled (adapter interface only).</li><li>Face-neck-shoulder movement, rolling-shutter and screen-boundary analysis.</li><li>Trained deepfake model (plugin interface only).</li><li>Depth, infrared or any non-RGB sensing (out of scope by design).</li></ul></div>`);
}

function renderPerf(): string {
  const now = performance.now();
  const rows = assetSizes().sort((a, b) => b.decoded - a.decoded).map((a) => `<tr><td class="mono">${esc(a.name)}</td><td>${kb(a.transfer)}</td><td>${kb(a.encoded)}</td><td>${kb(a.decoded)}</td><td>${a.ms.toFixed(0)} ms</td></tr>`).join('');
  const f = (v: number | null, d = 1, u = '') => (v === null ? 'n/a' : v.toFixed(d) + u);
  return shell(`<h1>Performance</h1><p class="mute">Measured in this browser from the most recent session. Nothing here is estimated. "n/a" means the browser does not expose it.</p>
<div class="grid g3"><div class="card"><h2>Frames</h2><div class="kv"><span>Processing FPS</span><span>${f(perf.fps || null)}</span><span>Frames</span><span>${perf.frames}</span></div></div>
<div class="card"><h2>Inference</h2><div class="kv"><span>Landmark avg</span><span>${f(perf.avgInferenceMs, 1, ' ms')}</span><span>Worker avg</span><span>${f(perf.avgWorkerMs, 1, ' ms')}</span><span>Model init</span><span>${f(perf.modelInitMs, 0, ' ms')}</span><span>Delegate</span><span>${esc(perf.delegate)}</span></div></div>
<div class="card"><h2>Resources</h2><div class="kv"><span>Main-thread busy</span><span>${f(perf.cpuBusyPct(now), 1, ' %')}</span><span>JS heap</span><span>${f(perf.memoryMB(), 0, ' MB')}</span></div></div></div>
<div class="card" style="margin-top:.9rem"><h2>Downloaded assets this page load</h2><table><tr><th>Asset</th><th>Transfer</th><th>Compressed</th><th>Decoded</th><th>Time</th></tr>${rows}</table><p class="mute">Transfer shows cached/0 when served from cache or hidden by the server's CORS policy (same-origin assets report sizes).</p></div>
<div class="row" style="margin-top:.9rem"><button class="sec" id="refresh">Refresh</button></div>`);
}

function renderPrivacy(): string {
  const xo = crossOriginRequests();
  return shell(`<h1>Privacy</h1><div class="grid g2"><div class="card"><h2>Status</h2><div class="kv"><span>Camera</span><span>${S.running ? 'ACTIVE' : 'inactive'}</span><span>Processing</span><span>on this device</span><span>Enrolled people</span><span>${S.people.length} (encrypted)</span>
<span>Cross-origin requests</span><span>${xo.length === 0 ? `${tag('PASS')} 0 observed this page load` : `${tag('FAIL')} ${xo.length}: ${esc(xo.join(', '))}`}</span></div>
<p class="mute">The check reads the browser's own resource timing list. The page also sets a Content-Security-Policy with <code>connect-src 'self'</code>, so scripts cannot send video, images, or landmarks to other sites. There are no analytics scripts.</p>
<div class="row"><button class="danger" id="del" ${S.enrolled ? '' : 'disabled'}>Delete all enrolled people</button><button class="sec" id="clear">Clear all local data</button></div><p id="pmsg" class="mute"></p></div>
<div class="card"><h2>Optional passkey (WebAuthn)</h2><p class="mute">An independent cryptographic factor. In this demo the challenge is created in the browser, so a real service would have to verify it on a server. Face matching is never a substitute for it.</p>
<div class="row"><button class="sec" id="pk-reg" ${webauthnSupported() ? '' : 'disabled'}>Create passkey</button><button class="sec" id="pk-auth" ${hasPasskey() ? '' : 'disabled'}>Use passkey</button><button class="sec" id="pk-del" ${hasPasskey() ? '' : 'disabled'}>Remove</button></div><p id="pkmsg" class="mute"></p>
<p class="mute">Local encryption (AES-GCM, non-extractable key) keeps casual readers out. It does not protect against a compromised browser, extension or operating system.</p></div></div>`);
}

function renderLab(): string {
  const rows = SCENARIOS.map((s, i) => {
    const e = [...S.labLog].reverse().find((x) => x.scenario === s);
    return `<tr><td>${i + 1}. ${esc(s)}</td><td><button class="sec" data-lab="${i}" ${S.running ? 'disabled' : ''}>Run spoof test</button></td><td>${e ? `${tag(e.decision)} <span class="mute">${new Date(e.at).toLocaleTimeString()}</span>` : '<span class="mute">not run</span>'}</td>
<td>${e ? `<select data-obs="${i}"><option ${e.observed === '' ? 'selected' : ''} value="">observed?</option>${['accepted', 'rejected', 'inconclusive'].map((o) => `<option ${e.observed === o ? 'selected' : ''}>${o}</option>`).join('')}</select> <input type="text" data-note="${i}" value="${esc(e.notes)}" placeholder="notes" size="14">` : ''}</td></tr>`;
  }).join('');
  return shell(`<h1>Manual test lab</h1><p class="mute">Run each scenario with a real webcam and record what you actually saw. ${esc(LAB_EXPECT)}</p><div class="card"><table><tr><th>Scenario</th><th></th><th>Last decision</th><th>Your observation</th></tr>${rows}</table>
<div class="row" style="margin-top:.8rem"><button class="sec" id="export">Download results (JSON)</button><button class="sec" id="labclear">Clear log</button></div></div>
<p class="mute">The software result is a heuristic output. "accepted" for an attack scenario means the attack was NOT stopped.</p>`);
}

function render(): void {
  const r = route();
  const app = $('#app')!;
  app.innerHTML = r === 'run' ? renderRun() : r === 'diagnostics' ? renderDiag() : r === 'perf' ? renderPerf() : r === 'people' ? renderPeople() : r === 'privacy' ? renderPrivacy() : r === 'lab' ? renderLab() : renderHome();
  bind();
}

function bind(): void {
  document.querySelectorAll<HTMLElement>('[data-run]').forEach((b) => b.addEventListener('click', () => { void begin(b.dataset.run as Mode); }));
  document.querySelectorAll<HTMLElement>('[data-lab]').forEach((b) => b.addEventListener('click', () => { void begin('spoof', SCENARIOS[Number(b.dataset.lab)]); }));
  $('#profile')?.addEventListener('change', (e) => { S.profile = (e.target as HTMLSelectElement).value as Profile; localStorage.setItem('mf.profile', S.profile); render(); });
  $('#gpu')?.addEventListener('change', (e) => { S.tryGpu = (e.target as HTMLInputElement).checked; localStorage.setItem('mf.gpu', S.tryGpu ? '1' : '0'); });
  $('#stop')?.addEventListener('click', () => { S.session?.stop(); S.running = false; render(); });
  $('#refresh')?.addEventListener('click', render);
  $('#del')?.addEventListener('click', async () => { await registry.clear(); await refreshEnrolled(); render(); });
  document.querySelectorAll<HTMLElement>('[data-pdel]').forEach((b) => b.addEventListener('click', async () => {
    const id = b.dataset.pdel!; if (!confirm(`Delete identity ${id}? This cannot be undone.`)) return;
    await registry.remove(id); S.pmsg = `Deleted ${id}.`; await refreshEnrolled(); render();
  }));
  document.querySelectorAll<HTMLElement>('[data-pren]').forEach((b) => b.addEventListener('click', async () => {
    const id = b.dataset.pren!; const name = prompt('New name', S.people.find((p) => p.id === id)?.label ?? ''); if (name === null) return;
    await registry.rename(id, name); S.pmsg = `Renamed ${id}.`; await refreshEnrolled(); render();
  }));
  document.querySelectorAll<HTMLElement>('[data-pexp]').forEach((b) => b.addEventListener('click', async () => {
    const pr = await registry.exportProof(b.dataset.pexp!); const el = $('#proof'); if (el) el.textContent = JSON.stringify(pr, null, 1);
  }));
  $('#clear')?.addEventListener('click', async () => {
    await storage.clearAll(); registry.reset(); removePasskey(); ['mf.profile', 'mf.gpu', 'mf.lab'].forEach((k) => localStorage.removeItem(k)); S.labLog = []; S.last = null; await refreshEnrolled(); render();
    $('#pmsg')!.textContent = 'All local data removed.';
  });
  const pk = (id: string, fn: () => Promise<string>) => $(id)?.addEventListener('click', async () => { try { $('#pkmsg')!.textContent = await fn(); } catch (e) { $('#pkmsg')!.textContent = String(e instanceof Error ? e.message : e); } setTimeout(() => { if (route() === 'privacy') { const m = $('#pkmsg')?.textContent; render(); $('#pkmsg')!.textContent = m ?? ''; } }, 50); });
  pk('#pk-reg', registerPasskey); pk('#pk-auth', assertPasskey); pk('#pk-del', async () => { removePasskey(); return 'Passkey reference removed from this browser.'; });
  document.querySelectorAll<HTMLSelectElement>('[data-obs]').forEach((s) => s.addEventListener('change', () => labEdit(Number(s.dataset.obs), { observed: s.value })));
  document.querySelectorAll<HTMLInputElement>('[data-note]').forEach((s) => s.addEventListener('change', () => labEdit(Number(s.dataset.note), { notes: s.value })));
  $('#export')?.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify({ exportedAt: new Date().toISOString(), userAgent: navigator.userAgent, results: S.labLog }, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'microface-lab-results.json'; a.click(); URL.revokeObjectURL(a.href);
  });
  $('#labclear')?.addEventListener('click', () => { S.labLog = []; localStorage.removeItem('mf.lab'); render(); });
}

function labEdit(i: number, patch: Partial<LabEntry>): void {
  const idx = [...S.labLog].map((x) => x.scenario).lastIndexOf(SCENARIOS[i]);
  if (idx >= 0) { S.labLog[idx] = { ...S.labLog[idx], ...patch }; localStorage.setItem('mf.lab', JSON.stringify(S.labLog)); }
}

async function begin(mode: Mode, tag?: string): Promise<void> {
  const label = (($('#pname') as HTMLInputElement | null)?.value ?? '').trim();
  if (S.running) return;
  if (route() !== 'run') { location.hash = '#/run'; await new Promise((r) => setTimeout(r, 30)); }
  const video = $('#vid') as HTMLVideoElement | null;
  if (!video) return;
  S.running = true; S.last = null;
  $('#stop')?.removeAttribute('disabled');
  $('#m-cam')!.textContent = 'active'; $('#result')!.innerHTML = '';
  const ov = $('#ov') as HTMLCanvasElement; const octx = ov.getContext('2d')!;
  const sl = $('#sl')!; const slstage = $('#slstage')!;
  const stage = $('#stage')!;
  const set = (id: string, t: string) => { const el = $(id); if (el) el.textContent = t; };
  const session = new Session({ mode, profile: S.profile, tryGpu: S.tryGpu, tag, label }, {
    phase: (t, d) => { set('#ptitle', t); set('#pdetail', d); },
    progress: (p) => { const b = $('#bar'); if (b) b.style.width = `${Math.round(p * 100)}%`; },
    challenge: (t) => set('#chal', t ?? ''),
    frame: (f: FrameSample, info) => {
      set('#m-fps', info.fps.toFixed(1)); set('#m-light', info.lighting); set('#m-pos', info.facePos);
      drawOverlay(octx, ov, f);
    },
    evidence: (e) => { const b = $('#evbox'); if (b) b.innerHTML = evRows(e); },
    screenColor: (c) => {
      if (c) { sl.style.display = 'flex'; sl.style.background = `rgb(${c[0]},${c[1]},${c[2]})`; if (stage.parentElement !== slstage) slstage.appendChild(stage); }
      else if (sl.style.display !== 'none') { sl.style.display = 'none'; const card = $('.card'); if (card && stage.parentElement === slstage) card.insertBefore(stage, card.firstChild); }
    },
    done: (r) => {
      S.running = false; S.last = r; void refreshEnrolled();
      if (tag && r.decision) {
        const st: Record<string, string> = {}; (Object.entries(r.evidence) as [string, { state: string }][]).forEach(([k, v]) => { st[k] = v.state; });
        S.labLog.push({ scenario: tag, at: r.at, decision: r.decision.state, states: st, observed: '', notes: '' });
        localStorage.setItem('mf.lab', JSON.stringify(S.labLog));
      }
      if (route() === 'run') { $('#result')!.innerHTML = resultCard(r); set('#ptitle', 'Finished'); set('#pdetail', 'Camera released.'); set('#chal', ''); set('#m-cam', 'inactive'); $('#stop')?.setAttribute('disabled', ''); octx.clearRect(0, 0, ov.width, ov.height); document.querySelectorAll('[data-run]').forEach((b) => b.removeAttribute('disabled')); }
    },
    error: (m) => { S.running = false; set('#ptitle', 'Could not run'); set('#pdetail', m); set('#m-cam', 'inactive'); document.querySelectorAll('[data-run]').forEach((b) => b.removeAttribute('disabled')); $('#stop')?.setAttribute('disabled', ''); }
  }, video, perf, identity, storage, { lmk, worker, model, registry });
  S.session = session;
  document.querySelectorAll('[data-run]').forEach((b) => b.setAttribute('disabled', ''));
  await session.start();
}

function drawOverlay(ctx: CanvasRenderingContext2D, c: HTMLCanvasElement, f: FrameSample): void {
  ctx.clearRect(0, 0, c.width, c.height);
  if (!f.lm) return;
  ctx.fillStyle = '#32e0a1aa';
  for (let i = 0; i < 468; i += 4) ctx.fillRect(f.lm[i * 2] * c.width - 1, f.lm[i * 2 + 1] * c.height - 1, 2, 2);
  ctx.fillStyle = '#ffc857';
  for (const i of [1, 33, 133, 159, 145, 263, 362, 386, 374, 61, 291, 13, 14]) ctx.fillRect(f.lm[i * 2] * c.width - 2, f.lm[i * 2 + 1] * c.height - 2, 4, 4);
  if (f.box) { ctx.strokeStyle = f.faces > 1 ? '#ff5d6c' : '#5aa9ff'; ctx.lineWidth = 2; ctx.strokeRect(f.box.x * c.width, f.box.y * c.height, f.box.w * c.width, f.box.h * c.height); }
}

window.addEventListener('hashchange', () => { if (!S.running) render(); else if (route() !== 'run') { S.session?.stop(); S.running = false; render(); } else render(); });
void refreshEnrolled().then(render);
render();
void ACTION_TEXT;
