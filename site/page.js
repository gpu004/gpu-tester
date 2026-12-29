const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const count = n => n.toLocaleString('en-US');

// The test
const lanes = $('#lanes'), say = $('#say'), out = $('#out'), testBtn = $('#test'), flipBtn = $('#flip');
lanes.innerHTML = KINDS.map((k, i) => `<div class="lane"><span>${k.name}</span><div class="cells">${Array.from({ length: BATCHES }, (_, b) => `<i data-k="${i}" data-b="${b}"></i>`).join('')}</div></div>`).join('');
const cell = $$('.cells').map(c => [...c.children]);
let gpu = null, busy = true;

function setBusy(on) {
  busy = on;
  testBtn.disabled = flipBtn.disabled = on;
  lanes.classList.toggle('busy', on);
}
const paint = (k, b, state) => { cell[k][b].className = state === 'ok' ? KINDS[k].colour : state === 'bad' ? 'red' : 'now'; };
const bits = (v, diff) => Array.from({ length: 32 }, (_, i) => {
  const at = 31 - i, bit = (v >>> at) & 1;
  return ((diff >>> at) & 1 ? `<b>${bit}</b>` : bit) + (at % 8 === 0 && at ? ' ' : '');
}).join('');
const asNumber = (kind, v) => {
  if (kind !== 1 && kind !== 2) return count(v);
  const f = new Float32Array(new Uint32Array([v]).buffer)[0];
  return Math.abs(f) >= 1e12 || (f && Math.abs(f) < 1e-3) ? f.toExponential(3) : f.toLocaleString('en-US', { maximumFractionDigits: 3 });
};

function report({ checked, wrong }, fault, seconds) {
  const who = gpu ? gpu.name : 'Demo on your CPU';
  if (!wrong.length) {
    say.innerHTML = `<span class="w"></span>: ${count(checked)} answers, <span class="green">all correct</span>.`;
    out.innerHTML = fault ? 'You flipped a bit and I missed it. That should not happen.' : `Took ${seconds.toFixed(1)} s. Now try to fool it: click any square to break one answer there.`;
  } else {
    const w = wrong[0], diff = (w.want ^ w.got) >>> 0;
    lanes.classList.add('caught');
    say.innerHTML = `<span class="w"></span>: ${count(checked)} answers, <span class="red">${count(wrong.length)} wrong</span>.`;
    out.innerHTML = `${KINDS[w.kind].name}, batch ${w.batch + 1}, answer ${count(w.at + 1)}`
      + `<dl><dt>should be</dt><dd><span class="w">${bits(w.want, 0)}</span> &nbsp;${asNumber(w.kind, w.want)}</dd><dt>got</dt><dd><span class="w">${bits(w.got, diff)}</span> &nbsp;${asNumber(w.kind, w.got)}</dd></dl>`
      + (fault ? 'That was the bit you flipped. Everything else is still right.' : '<span class="red">You did not plant this one.</span> Run it again. If it comes back, look into this GPU or its driver.');
  }
  say.firstChild.textContent = who; // the name comes from the browser, so never as HTML
}

async function go(fault) {
  if (busy) return;
  setBusy(true);
  lanes.classList.remove('caught');
  cell.flat().forEach(c => c.className = '');
  out.textContent = '';
  say.textContent = fault ? 'One bit flipped. Looking for it.' : 'Checking every answer.';
  const t0 = performance.now();
  try {
    if (gpu?.lost) gpu = await connect();
    report(await runTest(gpu, fault, paint), fault, (performance.now() - t0) / 1000);
  } catch (e) {
    console.error(e);
    if (gpu) gpu.lost = true;
    cell.flat().forEach(c => c.className = '');
    say.textContent = 'The browser stopped the test before it finished.';
    out.textContent = 'This says nothing about your GPU. Try again.';
  }
  setBusy(false);
}

const any = n => Math.random() * n | 0;
const faultAt = (kind, batch) => ({ kind, batch, at: any(KINDS[kind].size), mask: (1 << any(32)) >>> 0 });
testBtn.onclick = () => go(null);
flipBtn.onclick = () => go(faultAt(any(KINDS.length), any(BATCHES)));
lanes.onclick = e => { const { k, b } = e.target.dataset; if (k) go(faultAt(+k, +b)); };

async function connect() {
  const g = await openGpu();
  g?.device.lost.then(() => { g.lost = true; });
  return g;
}
connect().catch(e => { console.error(e); return null; }).then(g => {
  gpu = g;
  if (g) say.textContent = `Found ${g.name}. Not tested yet.`;
  else {
    say.textContent = "This browser won't let a page use the GPU.";
    out.textContent = 'You can still flip a bit to see how it works, but your CPU will stand in. For the real test, try a recent Chrome, Edge or Safari.';
    testBtn.hidden = true; testBtn.style.display = 'none';
  }
  setBusy(false);
});

// The 68 cards
const FINDINGS = [
  ['red', 'memory error it could not fix', c => c.unc],
  ['yellow', 'memory errors it fixed', c => c.cor],
  ['violet', 'slowed down by heat', c => c.hot >= 5],
  ['blue', 'slow for its model', c => c.speed <= -10],
  ['green', 'nothing stands out', () => true],
];
const wall = $('#wall'), found = CARDS.map(c => FINDINGS.findIndex(f => f[2](c)));
wall.innerHTML = CARDS.map((c, i) => `<button class="${FINDINGS[found[i]][0]}" tabindex="${i ? -1 : 0}" aria-label="${c.m}, ${FINDINGS[found[i]][1]}"></button>`).join('');
const squares = [...wall.children];
$('#key').innerHTML = FINDINGS.map(([colour, label], i) => `<span class="${colour}">${found.filter(f => f === i).length} ${label}</span>`).join('');

const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;
function read(i) {
  const c = CARDS[i], notes = [];
  if (c.unc) notes.push(`Had ${plural(c.unc, 'memory error')} it could not fix, then stopped using that part of its memory.`);
  if (c.cor) notes.push(`Fixed ${plural(c.cor, 'memory error')} by itself.`);
  if (c.hot >= 5) notes.push(`Heat slowed it down for ${c.hot}% of the time since it last started.`);
  const speed = c.n < 3 ? 'Too few of this model to compare speed.'
    : c.speed === 0 ? 'Same speed as the middle card of its model.' : `${Math.abs(c.speed)}% ${c.speed < 0 ? 'slower' : 'faster'} than the middle card of its model.`;
  $('#card').innerHTML = `<span class="w">${c.m}</span>, on for ${plural(c.days, 'day')} of its life. ${speed} <span class="${FINDINGS[found[i]][0]}">${notes.join(' ')}</span>`;
  squares.forEach((s, j) => s.tabIndex = j === i ? 0 : -1);
}
squares.forEach((s, i) => { s.onpointerenter = s.onfocus = s.onclick = () => read(i); });
wall.onkeydown = e => {
  const by = { h: -1, ArrowLeft: -1, l: 1, ArrowRight: 1, j: 17, ArrowDown: 17, k: -17, ArrowUp: -17 }[e.key];
  if (!by || e.metaKey || e.ctrlKey || e.altKey) return;
  e.preventDefault();
  squares[squares.indexOf(document.activeElement) + by]?.focus();
};
read(found.indexOf(0));

// Two-key shortcuts, like Vim
let typed = '';
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.key.length > 1) return;
  typed = (typed + e.key).slice(-2);
  const link = $$('a[data-k]').find(a => a.dataset.k === typed);
  if (link) { typed = ''; link.click(); }
});
