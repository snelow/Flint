(() => {
  'use strict';

  // Antigravity (agy) model picker, reasoning effort pills, and live quota panel
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  let statusCache = null;
  let statusLoading = false;
  let selectedEffort = 'low';

  function formatReset(isoStr, pct) {
    if (!isoStr || isoStr.startsWith('1970-')) return pct >= 100 ? 'Full' : '';
    const ms = Date.parse(isoStr) - Date.now();
    if (!Number.isFinite(ms) || ms <= 0) return 'Soon';
    const mins = Math.round(ms / 60000);
    const d = Math.floor(mins / 1440);
    const h = Math.floor((mins % 1440) / 60);
    const m = mins % 60;
    if (d > 0) return `resets ${d}d ${h}h`;
    if (h > 0) return `resets ${h}h ${m}m`;
    return `resets ${m}m`;
  }

  function setEffortUI(eff) {
    selectedEffort = (eff === 'medium' || eff === 'high') ? eff : 'low';
    document.querySelectorAll('#toolAgyEffortPills .agy-eff-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.effort === selectedEffort);
    });
  }

  function populateModelSelect(models, currentVal) {
    const sel = $('toolAgyModelSelect');
    if (!sel) return;
    const prev = currentVal !== undefined ? currentVal : sel.value;
    sel.innerHTML = '<option value="">Default AGY Model (Auto)</option>';
    const list = Array.isArray(models) ? models : [];
    const gemini = list.filter(m => m.id.startsWith('gemini'));
    const other = list.filter(m => !m.id.startsWith('gemini'));
    const addGroup = (label, items) => {
      if (!items.length) return;
      const og = document.createElement('optgroup');
      og.label = label;
      for (const m of items) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.label || m.id;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    };
    addGroup('Gemini', gemini);
    addGroup('Claude & Others', other);
    if (prev && Array.from(sel.options).some(o => o.value === prev)) {
      sel.value = prev;
    } else if (prev && !list.length) {
      const opt = document.createElement('option');
      opt.value = prev;
      opt.textContent = prev;
      sel.appendChild(opt);
      sel.value = prev;
    } else {
      sel.value = '';
    }
  }

  function renderQuota(data) {
    const grid = $('agyQuotaGrid');
    const dot = $('agyQuotaDot');
    const meta = $('agyQuotaMeta');
    if (!grid) return;
    if (!data || !data.ok) {
      if (dot) dot.classList.add('err');
      if (meta) meta.textContent = 'Unavailable';
      grid.innerHTML = `<div class="agy-quota-loading">${esc((data && data.error) || 'Could not load AGY quota.')}</div>`;
      return;
    }
    if (dot) dot.classList.remove('err');
    if (meta && data.fetched_at) {
      const age = Math.max(0, Math.round(Date.now() / 1000 - data.fetched_at));
      meta.textContent = age < 15 ? 'Just now' : (age < 60 ? `${age}s ago` : `${Math.round(age / 60)}m ago`);
    }
    const groups = Array.isArray(data.groups) ? data.groups : [];
    if (!groups.length) {
      grid.innerHTML = '<div class="agy-quota-loading">No quota data returned.</div>';
      return;
    }
    grid.innerHTML = groups.map(g => {
      const shortName = String(g.name || 'Models').replace(/\s+models$/i, '');
      const rows = (g.buckets || []).map(b => {
        const pct = Math.max(0, Math.min(100, Number(b.pct ?? 0)));
        const cls = pct < 15 ? 'low' : (pct < 40 ? 'warn' : '');
        const winLbl = b.window === '5h' ? '5-Hour' : (b.window === 'weekly' ? 'Weekly' : (b.name || 'Limit'));
        const resetStr = formatReset(b.reset_time, pct);
        return (
          `<div class="agy-q-row">` +
            `<div class="agy-q-meta">` +
              `<span class="agy-q-win">${esc(winLbl)}</span>` +
              `<span class="agy-q-reset">${esc(resetStr)}</span>` +
              `<span class="agy-q-val">${pct}%</span>` +
            `</div>` +
            `<div class="agy-q-track"><div class="agy-q-fill ${cls}" style="width:${pct}%"></div></div>` +
          `</div>`
        );
      }).join('');
      return `<div class="agy-q-card"><div class="agy-q-group">${esc(shortName)}</div>${rows}</div>`;
    }).join('');
  }

  async function refreshStatus(force = false) {
    if (statusLoading) return;
    if (!force && statusCache && (Date.now() / 1000 - (statusCache.fetched_at || 0)) < 120) {
      renderQuota(statusCache);
      populateModelSelect(statusCache.models, $('toolWebModelName')?.value.trim() || '');
      return;
    }
    statusLoading = true;
    const btn = $('btnRefreshAgyQuota');
    const grid = $('agyQuotaGrid');
    if (btn) btn.classList.add('loading');
    if (grid && (!statusCache || force)) {
      grid.innerHTML = '<div class="agy-quota-loading">Fetching live AGY quota &amp; models…</div>';
    }
    try {
      const r = await fetch('/api/tools/agy-status' + (force ? '?refresh=1' : ''));
      const data = await r.json();
      if (data && data.ok) statusCache = data;
      renderQuota(data);
      if (data && Array.isArray(data.models) && data.models.length) {
        populateModelSelect(data.models, $('toolWebModelName')?.value.trim() || '');
      }
    } catch (e) {
      renderQuota({ ok: false, error: e.message || 'Fetch failed' });
    } finally {
      statusLoading = false;
      if (btn) btn.classList.remove('loading');
    }
  }

  $('toolAgyModelSelect')?.addEventListener('change', () => {
    const inp = $('toolWebModelName');
    if (inp) inp.value = $('toolAgyModelSelect').value;
  });
  $('toolAgyEffortPills')?.addEventListener('click', e => {
    const btn = e.target.closest('.agy-eff-btn');
    if (btn && btn.dataset.effort) setEffortUI(btn.dataset.effort);
  });
  $('btnRefreshAgyQuota')?.addEventListener('click', () => refreshStatus(true));

  window.FlintAgy = {
    refreshStatus,
    populateModelSelect,
    setEffortUI,
    getEffort: () => selectedEffort,
    getCachedModels: () => (statusCache ? statusCache.models : []),
  };
})();
