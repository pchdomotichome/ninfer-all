

export const $ = s => document.querySelector(s);
export const state = { cfg:null, runs:[], open:new Set(), selected:new Set(), more:false, job:null,
                 page:1, size:10, total:0, convert:null, download:null, probe:null, win:'5m', hist:[],
                 histLoaded:false, series:{counters:{}, up:{}}, charts:{}, reqs:[], ctlLive:null,
                 alerts:null, alertsSig:'', recipeModel:null, recipeArtifact:null, recipeFlags0:null,
                 fit:null};
export const esc = s => String(s??'').replace(/[&<>"]/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
// Canvas paints hex strings, not var(): charts read the active theme's
// variables once at init and again on a theme change (themeCharts in live.js).
export const cssVar = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export function num(v, d=1){
  if (v===null||v===undefined) return '<span class="muted">—</span>';
  return typeof v==='number' ? v.toFixed(d) : esc(v);
}
export function flat(r){
  const s = r.server||{};
  return {...r, engine:s.binary||'', spec: s.spec_backend
    ? s.spec_backend + (s.draft_depth?'/'+s.draft_depth:'') : 'none'};
}
export function specKey(s){
  if (!s || !s.spec_backend) return '';
  return s.spec_backend + (s.draft_depth ? '/'+s.draft_depth : '');
}

// One hue per component name, so `dflash2` reads the same colour in the
// benchmark table, the request list and an artifact's components. The hue is
// taken from the name before the slash, since the tables carry `mtp/3` while
// the artifact inspector carries `mtp`.
const COMP_HUE = {text:'text', vision:'vision', mtp:'mtp', dflash:'dflash', dflash2:'dflash2'};
export function compPill(spec){
  const n = String(spec ?? '').trim();
  if (!n || n === 'none' || n === 'off') return '<span class="muted">off</span>';
  const hue = COMP_HUE[n.split('/')[0]] || '';
  return `<span class="pill ${hue}">${esc(n)}</span>`;
}


// live.js publishes here and models.js asks, so the two never import each other
// in the way a direct call would force.
export const refresh = { live: null };

export async function api(path, opts){
  let res;
  try{
    res = await fetch(path, opts);
  }catch(e){
    // fetch only rejects when the panel itself does not answer; a 4xx/5xx below is
    // the panel telling us something, which is not offline.
    noteOffline(true);
    const err = new Error('panel not answering');
    err.offline = true;
    throw err;
  }
  noteOffline(false);
  const body = await res.json().catch(()=>({error:res.statusText}));
  if (!res.ok) throw new Error(body.error || res.statusText);
  return body;
}

// The polls run every 2-5 s and they all fail together when the panel is down:
// one badge in the header says it, so nothing has to banner it every cycle.
export function noteOffline(off){
  const el = $('#offline');
  if (el) el.hidden = !off;
}

// One modal open at a time. The markup carries role/aria; this adds what markup
// cannot: Escape closes, Tab stays inside, and focus goes back where it came from.
const modalReturn = new WeakMap();

function modalFocusable(box){
  return [...box.querySelectorAll('button,[href],input,select,textarea,[tabindex]:not([tabindex="-1"])')]
    .filter(n => !n.disabled && n.getClientRects().length);
}

export function showModal(el, focusSel){
  modalReturn.set(el, document.activeElement);
  el.style.display = 'flex';
  const first = (focusSel && el.querySelector(focusSel)) || modalFocusable(el)[0];
  if (first) first.focus();
  el.onkeydown = ev => {
    if (ev.key === 'Escape'){ hideModal(el); return; }
    if (ev.key !== 'Tab') return;
    const f = modalFocusable(el);
    if (!f.length) return;
    const [head, tail] = [f[0], f[f.length - 1]];
    if (ev.shiftKey && document.activeElement === head){ ev.preventDefault(); tail.focus(); }
    else if (!ev.shiftKey && document.activeElement === tail){ ev.preventDefault(); head.focus(); }
  };
}

export function hideModal(el){
  el.style.display = 'none';
  el.onkeydown = null;
  const back = modalReturn.get(el);
  if (back && back.isConnected) back.focus();
  modalReturn.delete(el);
}
export function flash(msg, bad){
  $('#banner').innerHTML = `<div class="${bad?'err':'ok-msg'}">${esc(msg)}</div>`;
  setTimeout(()=>$('#banner').innerHTML='', 5000);
}

