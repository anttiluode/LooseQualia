// The painting: a window over the galaxy, with the knobs and the live-show controls.
(() => {
const css = `
#painting{position:fixed;left:50%;top:96px;transform:translateX(-50%);width:clamp(300px,min(100vw - 820px,100vh - 420px),560px);
 background:var(--glass);border:1px solid var(--edge);border-radius:14px;padding:8px;z-index:5;backdrop-filter:blur(8px)}
#painting.small{left:410px;transform:none;width:260px}
#painting.full{left:0;top:0;transform:none;width:100vw;height:100vh;border-radius:0;z-index:50;display:flex;flex-direction:column}
#painting .view{position:relative;aspect-ratio:1/1;background:#000;border-radius:8px;overflow:hidden}
#painting.full .view{flex:1;aspect-ratio:auto}
#painting.small .knobs div:not(:last-child){display:none}
#painting img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;opacity:0;transition:opacity .45s}
#painting img.on{opacity:1}
#painting.black img{opacity:0 !important}
#pcap{font-size:12px;color:var(--dim);margin:6px 2px 0;display:flex;justify-content:space-between;gap:8px}
#painting .knobs{font-size:11px;color:var(--dim)}
#painting .knobs div{display:flex;gap:8px;align-items:center;margin-top:5px;flex-wrap:wrap}
#painting .knobs label{display:flex;gap:5px;align-items:center;flex:1;white-space:nowrap}
#painting input[type=range]{flex:1;min-width:50px;accent-color:#9fb0ff}
#painting select,#painting input[type=number]{background:#111428;color:var(--ink);border:1px solid var(--edge);border-radius:6px;padding:2px 4px}
#painting input[type=number]{width:48px}`;
document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`);
document.body.insertAdjacentHTML('beforeend', `
<div id="painting">
 <div class="view"><img id="pa"><img id="pb"></div>
 <div id="pcap"><span id="ptext">waiting for the first picture…</span><span id="pinfo"></span></div>
 <div class="knobs">
  <div><label>paint <select id="k_source"><option value="spot">the spot itself</option><option value="word">the nearest word</option><option value="thought">what it thinks</option></select></label>
       <label><input type="checkbox" id="k_sealed" checked> sealed</label>
       <label>in-betweens <input type="number" id="k_per_step" value="1" min="1" max="6"></label></div>
  <div><label>knob: words <input type="range" id="k_words" min="0" max="3" step="0.05" value="1"> <b id="v_words">1.00</b></label>
       <label>picture <input type="range" id="k_picture" min="0" max="2.5" step="0.05" value="1"> <b id="v_picture">1.00</b></label></div>
  <div><label>knob: its mind <input type="range" id="k_mind" min="0.3" max="2" step="0.05" value="1"> <b id="v_mind">1.00</b></label>
       <label>show after <input type="number" id="delay" value="5" min="0" max="60"> s</label></div>
  <div><button class="b" id="freeze">Freeze</button><button class="b" id="black">Black</button>
       <button class="b" id="size">Size</button><button class="b" id="film">Save film</button></div>
 </div>
</div>`);
const $ = id => document.getElementById(id);
const post = (path, body) => fetch(path, {method:'POST', headers:{'Content-Type':'application/json'},
  body: JSON.stringify(body)}).then(r => r.json());

let after = -1, waiting = [], guard = {freeze:false, black:false, drop:-1}, front = 0, lastShown = 0, heard = 0;
async function poll() {
  try {
    const sent = Date.now();                 // the reply knows of every STOP pressed before this
    const r = await (await fetch('/frames?after=' + after)).json();
    for (const f of r.items) { after = f.i; waiting.push({...f, got: Date.now()}); }
    obey(r.guard);
    heard = sent;
    $('pinfo').textContent = `${r.count} painted` + (r.skipped ? ` · ${r.skipped} held back` : '')
      + (waiting.length ? ` · ${waiting.length} waiting` : '') + (guard.freeze ? ' · FROZEN' : '');
  } catch (e) {}
  setTimeout(poll, 700);
}
function obey(g) {
  guard = g;
  waiting = waiting.filter(f => f.i > g.drop);
  $('painting').classList.toggle('black', g.black);
  $('freeze').textContent = g.freeze ? 'Unfreeze' : 'Freeze';
}
const set = c => post('/guard', c).then(r => obey(r.guard));
// A picture is shown only after the delay: time to see it in /preview and stop it before the audience does.
function show() {
  const now = Date.now();
  // due = the delay is over AND the server has been heard from since, so a STOP pressed during the delay is known
  const due = waiting.length ? waiting[0].got + 1000 * $('delay').value : Infinity;
  if (!guard.freeze && now >= due && heard >= due && now - lastShown >= 450) {
    const f = waiting.shift(), imgs = [$('pa'), $('pb')];
    front = 1 - front;
    imgs[front].src = f.img;
    imgs[front].onload = () => { imgs[front].classList.add('on'); imgs[1 - front].classList.remove('on'); };
    $('ptext').textContent = f.caption;
    lastShown = now;
  }
}
for (const id of ['words', 'picture', 'mind']) {
  $('k_' + id).oninput = () => $('v_' + id).textContent = (+$('k_' + id).value).toFixed(2);
  $('k_' + id).onchange = () => post('/knob', {[id]: +$('k_' + id).value});
}
$('k_source').onchange = () => post('/knob', {source: $('k_source').value});
$('k_sealed').onchange = () => post('/knob', {sealed: $('k_sealed').checked});
$('k_per_step').onchange = () => post('/knob', {per_step: +$('k_per_step').value});
$('freeze').onclick = () => set({freeze: !guard.freeze});
$('black').onclick = () => set({black: !guard.black});
const sizes = ['', 'small', 'full'];
$('size').onclick = () => { const p = $('painting'), i = (sizes.findIndex(s => s && p.classList.contains(s)) + 1 || 1);
  p.classList.remove('small', 'full'); if (sizes[i % 3]) p.classList.add(sizes[i % 3]); };
addEventListener('keydown', e => { if (e.key === 'Escape') set({freeze: true, black: true}); });
$('film').onclick = async () => { $('ptext').textContent = 'writing the film…';
  const r = await post('/film', {}); $('ptext').textContent = r.ok ? `saved ${r.files.join(', ')} in ${r.folder}` : r.error; };
poll(); setInterval(show, 100);   // not requestAnimationFrame: that stops when the window is behind another
})();
