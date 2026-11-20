import { $, state, esc, num } from './core.js';

// One drawer for every page. The bench stream, a conversion and a Hub download
// can each run for minutes; whichever tab is open, the operator sees that one is
// running. It shows progress and the last line, never the log itself.
function row(kind, id, cls, pct, right, note){
  return `<div class="jd-row ${cls}">
    <div class="jd-top"><span class="jd-kind">${kind}</span>
      <span class="jd-id" title="${esc(id)}">${esc(id)}</span>
      <span class="jd-num">${esc(right)}</span></div>
    ${pct!=null?`<div class="jd-track"><i style="width:${Math.max(0,Math.min(100,pct)).toFixed(1)}%"></i></div>`:''}
    ${note?`<div class="jd-note">${esc(note)}</div>`:''}
  </div>`;
}

export function renderJobs(){
  const dock = $('#jobdock');
  if (!dock) return;
  const rows = [];
  const j = state.job;
  if (j){
    const p = j.progress || {}, done = p.records || 0, want = j.total || 1;
    const PHASE = {starting:'starting', preparing:'preparing · dataset',
                   measuring:'measuring', failed:'failed'};
    const tail = p.phase === 'failed' ? (p.log_tail || 'run failed') : (PHASE[p.phase] || 'live');
    rows.push(row('bench', j.run_id, p.phase === 'failed' ? 'bad' : '',
      Math.min(100, done/want*100),
      `${done}/${want} req` + (done ? ` · ${num(p.out_tps_avg,1)} tok/s` : ''), tail));
  }
  const c = state.convert;
  if (c) rows.push(row('convert', c.run_id, '', null, 'running',
    (c.log || []).slice(-1)[0] || 'streaming the log'));
  const dl = state.download;
  if (dl){
    const pct = dl.pct ?? 0;
    rows.push(row('download', dl.model + (dl.quant ? ` · ${dl.quant}` : ''), '',
      pct, `${pct.toFixed(0)}%`, ''));
  }
  dock.hidden = !rows.length;
  if (!rows.length){ dock.innerHTML = ''; return; }
  // Expanded when a job appears; the operator's choice to fold it survives until
  // the drawer empties.
  const min = state.jobsMin === true;
  dock.className = 'jobdock' + (min ? ' min' : '');
  dock.innerHTML = `<div class="jd-head" role="button" tabindex="0" aria-expanded="${!min}">
      <span class="k">jobs</span><span class="n">${rows.length}</span>
      <span class="caret">▾</span></div>
    <div class="jd-body">${rows.join('')}</div>`;
  const head = dock.querySelector('.jd-head');
  const toggle = () => { state.jobsMin = !min; renderJobs(); };
  head.onclick = toggle;
  head.onkeydown = ev => {
    if (ev.key === 'Enter' || ev.key === ' '){ ev.preventDefault(); toggle(); }
  };
}
