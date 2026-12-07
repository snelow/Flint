(() => {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.getRegistrations().then(regs => regs.forEach(r => r.unregister())).catch(() => {});
  }

  const $ = id => document.getElementById(id);
  const { escapeHtml, renderMarkdown, renderProse } = window.FlintMarkdown;

  const SETTINGS_KEY = 'flint_settings_v1';
  const TECH_PROMPT_PRESET =
    'You are Flint, a precise technical assistant. Be concise, accurate, and direct. Prefer verified commands and real explanations over filler or generic examples.';

  const SYNC_CLIENT_ID = 'tab_' + Math.random().toString(36).slice(2, 10) + '_' + Date.now().toString(36);
  const isTouchPhone = () => Boolean(
    (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) ||
    ('ontouchstart' in window && window.innerWidth <= 900)
  );
  function focusIfDesktop(el) {
    if (!el || isTouchPhone()) return;
    el.focus();
  }
  // Core Directives live on the server (/api/core-directives); view-only in Settings
  let _serverCoreDirectives = '';

  const DEFAULT_SETTINGS = {
    systemPrompt: '',
    maxTokens: 2048,
    tempMode: 'auto', // 'auto' | 'custom'
    customTemp: 0.3
  };

  function loadSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}');
      const maxTokens = Number(saved.maxTokens);
      const customTemp = Number(saved.customTemp);
      return {
        systemPrompt: typeof saved.systemPrompt === 'string' ? saved.systemPrompt : DEFAULT_SETTINGS.systemPrompt,
        maxTokens: Number.isFinite(maxTokens) ? Math.max(512, Math.min(4096, maxTokens)) : DEFAULT_SETTINGS.maxTokens,
        tempMode: saved.tempMode === 'custom' ? 'custom' : 'auto',
        customTemp: Number.isFinite(customTemp) ? Math.max(0, Math.min(1.2, customTemp)) : DEFAULT_SETTINGS.customTemp
      };
    } catch (_) {
      return { ...DEFAULT_SETTINGS };
    }
  }

  function saveSettings(next) {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
    } catch (_) {}
    fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(next)
    }).catch(() => {});
  }

  const mainStage = $('mainStage');
  const thread = $('thread');
  const composerBox = $('composerBox');
  const promptInput = $('promptInput');
  const btnSend = $('btnSend');
  const btnThinkEffort = $('btnThinkEffort');
  const thinkPopover = $('thinkPopover');

  const btnThemes = $('btnThemes');
  const themesDialog = $('themesDialog');
  const btnSettings = $('btnSettings');
  const settingsDialog = $('settingsDialog');
  const toolsDialog = $('toolsDialog');
  const discordDialog = $('discordDialog');

  const LEVEL_LABEL = { off: 'Off', low: 'Low', medium: 'Med', high: 'High' };
  const LEVEL_TEMP = { off: 0.6, low: 0.5, medium: 0.3, high: 0.2 };

  let settings = loadSettings();

  const state = {
    thinkLevel: 'medium',
    busy: false,
    abortCtrl: null,
    kvPos: 0,
    kvMax: 50000,
    hasImage: false,
    chatId: null,
    chatCreatedAt: 0,
    chatTitle: '',
    chatTurns: [],
    needsHistoryPrefill: false,
    pendingImages: [],
    visionQueue: Promise.resolve()
  };

  function ensureChatId() {
    if (!state.chatId) {
      state.chatId = `chat_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      state.chatCreatedAt = Date.now();
    }
    return state.chatId;
  }

  function emitInference(phase, extra = {}) {
    window.dispatchEvent(new CustomEvent('flint:inference', {
      detail: { phase, kvPos: state.kvPos, kvMax: state.kvMax || 50000, ...extra }
    }));
  }

  // ---------------- MOVABLE FLOATING WINDOWS ----------------
  let topWindowZ = 60;

  function bringToFront(dialogEl) {
    dialogEl.style.zIndex = String(++topWindowZ);
  }

  function clampWindowPosition(dialogEl) {
    if (!dialogEl.classList.contains('open')) return;
    const rect = dialogEl.getBoundingClientRect();
    const maxL = Math.max(8, window.innerWidth - rect.width - 8);
    const maxT = Math.max(8, window.innerHeight - 44);
    const curL = parseFloat(dialogEl.style.left);
    const curT = parseFloat(dialogEl.style.top);
    const left = Number.isFinite(curL) ? Math.max(8, Math.min(maxL, curL)) : 8;
    const top = Number.isFinite(curT) ? Math.max(8, Math.min(maxT, curT)) : 68;
    dialogEl.style.left = `${Math.round(left)}px`;
    dialogEl.style.top = `${Math.round(top)}px`;
  }

  function setupMovableWindow(dialogEl, defaultOffset) {
    const titlebar = dialogEl?.querySelector('.window-titlebar');
    if (!dialogEl || !titlebar) return () => {};

    dialogEl.addEventListener('pointerdown', () => bringToFront(dialogEl));

    titlebar.addEventListener('pointerdown', e => {
      if (e.button !== 0 || e.target.closest('.window-close')) return;
      e.preventDefault();
      bringToFront(dialogEl);

      const rect = dialogEl.getBoundingClientRect();
      const startX = e.clientX;
      const startY = e.clientY;
      const startL = rect.left;
      const startT = rect.top;
      const maxL = Math.max(8, window.innerWidth - rect.width - 8);
      const maxT = Math.max(8, window.innerHeight - 44);

      titlebar.setPointerCapture(e.pointerId);

      const onMove = ev => {
        const nextL = Math.max(8, Math.min(maxL, startL + (ev.clientX - startX)));
        const nextT = Math.max(8, Math.min(maxT, startT + (ev.clientY - startY)));
        dialogEl.style.left = `${Math.round(nextL)}px`;
        dialogEl.style.top = `${Math.round(nextT)}px`;
      };
      const onEnd = ev => {
        titlebar.removeEventListener('pointermove', onMove);
        titlebar.removeEventListener('pointerup', onEnd);
        titlebar.removeEventListener('pointercancel', onEnd);
        if (titlebar.hasPointerCapture(ev.pointerId)) {
          titlebar.releasePointerCapture(ev.pointerId);
        }
      };

      titlebar.addEventListener('pointermove', onMove);
      titlebar.addEventListener('pointerup', onEnd);
      titlebar.addEventListener('pointercancel', onEnd);
    });

    return () => {
      if (!dialogEl.dataset.positioned) {
        const rect = dialogEl.getBoundingClientRect();
        const left = (window.innerWidth - rect.width) / 2 + defaultOffset.x;
        const top = Math.max(66, (window.innerHeight - rect.height) * 0.28 + defaultOffset.y);
        dialogEl.style.left = `${Math.round(left)}px`;
        dialogEl.style.top = `${Math.round(top)}px`;
        dialogEl.dataset.positioned = '1';
      }
      clampWindowPosition(dialogEl);
      bringToFront(dialogEl);
    };
  }

  const placeThemesWindow = setupMovableWindow(themesDialog, { x: -24, y: 0 });
  const placeSettingsWindow = setupMovableWindow(settingsDialog, { x: 24, y: 24 });
  const placeToolsWindow = setupMovableWindow(toolsDialog, { x: 64, y: 48 });
  const placeDiscordWindow = setupMovableWindow(discordDialog, { x: 84, y: 56 });

  window.addEventListener('resize', () => {
    clampWindowPosition(themesDialog);
    clampWindowPosition(settingsDialog);
    clampWindowPosition(toolsDialog);
    clampWindowPosition(discordDialog);
  });

  window.FlintTheme.mountControls();

  function setThemesOpen(open) {
    themesDialog.classList.toggle('open', open);
    btnThemes.classList.toggle('active', open);
    if (open) {
      thinkPopover.classList.remove('open');
      placeThemesWindow();
    }
  }

  function updateCoreToggleMeta() {
    const open = $('corePromptPanel').classList.contains('open');
    $('btnToggleCorePrompt').setAttribute('aria-expanded', open ? 'true' : 'false');
    $('coreToggleMeta').textContent = `View-only · ${open ? 'Hide' : 'Show'}`;
  }

  async function loadServerCoreDirectives() {
    const ta = $('settingCorePrompt');
    if (!ta) return;
    if (_serverCoreDirectives) {
      ta.value = _serverCoreDirectives;
      return;
    }
    ta.value = 'Loading server directives...';
    try {
      const r = await fetch('/api/core-directives');
      const d = await r.json();
      if (d && typeof d.core_directives === 'string') {
        _serverCoreDirectives = d.core_directives;
        ta.value = _serverCoreDirectives;
      }
    } catch (_) {
      ta.value = 'Unable to load server directives.';
    }
  }

  function syncSettingsForm(draft) {
    $('settingSystemPrompt').value = draft.systemPrompt;
    $('settingCorePrompt').readOnly = true;
    loadServerCoreDirectives();
    updateCoreToggleMeta();
    $('settingMaxTokens').value = String(draft.maxTokens);
    $('settingMaxTokensVal').textContent = `${draft.maxTokens}`;

    const isCustom = draft.tempMode === 'custom';
    $('tempModeAuto').classList.toggle('selected', !isCustom);
    $('tempModeCustom').classList.toggle('selected', isCustom);
    $('customTempRow').style.display = isCustom ? 'flex' : 'none';
    $('settingTemp').value = String(draft.customTemp);
    $('settingTempVal').textContent = Number(draft.customTemp).toFixed(2);

    const hasHistory = thread.children.length > 0;
    $('btnSaveAndNewChat').style.display = hasHistory ? 'inline-flex' : 'none';
  }

  let settingsDraft = { ...settings };

  function setSettingsOpen(open) {
    settingsDialog.classList.toggle('open', open);
    btnSettings.classList.toggle('active', open);
    if (open) {
      thinkPopover.classList.remove('open');
      $('corePromptPanel').classList.remove('open');
      settingsDraft = { ...settings };
      syncSettingsForm(settingsDraft);
      refreshToolsConfig();
      placeSettingsWindow();
    }
  }

  let _agyStatusCache = null;
  let _agyStatusLoading = false;
  let _agySelectedEffort = 'low';

  function _formatAgyReset(isoStr, pct) {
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

  function _setAgyEffortUI(eff) {
    _agySelectedEffort = (eff === 'medium' || eff === 'high') ? eff : 'low';
    document.querySelectorAll('#toolAgyEffortPills .agy-eff-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.effort === _agySelectedEffort);
    });
  }

  function _populateAgyModelSelect(models, currentVal) {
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

  function _renderAgyQuota(data) {
    const grid = $('agyQuotaGrid');
    const dot = $('agyQuotaDot');
    const meta = $('agyQuotaMeta');
    if (!grid) return;
    if (!data || !data.ok) {
      if (dot) dot.classList.add('err');
      if (meta) meta.textContent = 'Unavailable';
      grid.innerHTML = `<div class="agy-quota-loading">${escapeHtml((data && data.error) || 'Could not load AGY quota.')}</div>`;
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
        const resetStr = _formatAgyReset(b.reset_time, pct);
        return (
          `<div class="agy-q-row">` +
            `<div class="agy-q-meta">` +
              `<span class="agy-q-win">${escapeHtml(winLbl)}</span>` +
              `<span class="agy-q-reset">${escapeHtml(resetStr)}</span>` +
              `<span class="agy-q-val">${pct}%</span>` +
            `</div>` +
            `<div class="agy-q-track"><div class="agy-q-fill ${cls}" style="width:${pct}%"></div></div>` +
          `</div>`
        );
      }).join('');
      return `<div class="agy-q-card"><div class="agy-q-group">${escapeHtml(shortName)}</div>${rows}</div>`;
    }).join('');
  }

  async function refreshAgyStatus(force = false) {
    if (_agyStatusLoading) return;
    if (!force && _agyStatusCache && (Date.now() / 1000 - (_agyStatusCache.fetched_at || 0)) < 120) {
      _renderAgyQuota(_agyStatusCache);
      _populateAgyModelSelect(_agyStatusCache.models, $('toolWebModelName').value.trim());
      return;
    }
    _agyStatusLoading = true;
    const btn = $('btnRefreshAgyQuota');
    const grid = $('agyQuotaGrid');
    if (btn) btn.classList.add('loading');
    if (grid && (!_agyStatusCache || force)) {
      grid.innerHTML = '<div class="agy-quota-loading">Fetching live AGY quota &amp; models…</div>';
    }
    try {
      const r = await fetch('/api/tools/agy-status' + (force ? '?refresh=1' : ''));
      const data = await r.json();
      if (data && data.ok) _agyStatusCache = data;
      _renderAgyQuota(data);
      if (data && Array.isArray(data.models) && data.models.length) {
        _populateAgyModelSelect(data.models, $('toolWebModelName').value.trim());
      }
    } catch (e) {
      _renderAgyQuota({ ok: false, error: e.message || 'Fetch failed' });
    } finally {
      _agyStatusLoading = false;
      if (btn) btn.classList.remove('loading');
    }
  }

  function syncToolsFormFields() {
    const sp = $('toolSearchProvider').value;
    $('toolSearchKeyRow').style.display = sp === 'duckduckgo' ? 'none' : 'block';
    const wp = $('toolWebModelProvider').value;
    const isAgy = wp === 'agy';
    $('toolWebModelBaseRow').style.display = wp === 'openai' ? 'block' : 'none';
    if ($('toolWebModelKeyRow')) $('toolWebModelKeyRow').style.display = isAgy ? 'none' : 'block';
    if ($('toolWebModelName')) $('toolWebModelName').style.display = isAgy ? 'none' : '';
    if ($('toolAgyModelSelect')) $('toolAgyModelSelect').style.display = isAgy ? '' : 'none';
    if ($('toolAgyEffortRow')) $('toolAgyEffortRow').style.display = isAgy ? 'flex' : 'none';
    if ($('toolAgyQuotaPanel')) $('toolAgyQuotaPanel').style.display = isAgy ? 'block' : 'none';
    if ($('toolAgyGuardBadge')) $('toolAgyGuardBadge').style.display = isAgy ? 'inline-flex' : 'none';
    if (!isAgy && !$('toolWebModelName').value.trim()) {
      $('toolWebModelName').placeholder = wp === 'gemini' ? 'gemini-2.5-flash' : 'gpt-4o-mini';
    }
    if (isAgy) {
      refreshAgyStatus(false);
    }
  }

  async function refreshToolsConfig() {
    try {
      const r = await fetch('/api/tools/config');
      const cfg = await r.json();
      const t = cfg.tools || {};
      const enCount = ['web_search', 'web_fetch', 'ask_web_model', 'generate_image', 'edit_image', 'run_python', 'run_terminal'].filter(k => t[k] !== false && !!t[k]).length;
      const online = !!cfg.online;
      $('toolsSummaryMeta').textContent = `${enCount}/7 enabled · ${online ? 'Online' : 'Offline'}`;

      const badge = $('toolsNetBadge');
      badge.textContent = online ? 'Online' : 'Offline';
      badge.classList.toggle('online', online);
      badge.classList.toggle('offline', !online);

      $('chkToolWebSearch').checked = !!t.web_search;
      $('chkToolWebFetch').checked = !!t.web_fetch;
      $('chkToolAskWebModel').checked = !!t.ask_web_model;
      $('chkToolGenImage').checked = t.generate_image !== false;
      $('chkToolEditImage').checked = t.edit_image !== false;
      if ($('chkToolReadSkill')) $('chkToolReadSkill').checked = false;
      $('chkToolRunPython').checked = t.run_python !== false;
      if ($('chkToolRunTerminal')) $('chkToolRunTerminal').checked = t.run_terminal !== false;
      $('toolSearchProvider').value = cfg.search_provider || 'duckduckgo';
      $('toolSearchApiKey').value = cfg.search_api_key || '';
      $('toolWebModelProvider').value = cfg.web_model_provider || 'gemini';
      $('toolWebModelName').value = cfg.web_model_name || '';
      _populateAgyModelSelect(_agyStatusCache ? _agyStatusCache.models : [], cfg.web_model_name || '');
      _setAgyEffortUI(cfg.web_model_effort || 'low');
      $('toolWebModelBaseUrl').value = cfg.web_model_base_url || '';
      $('toolWebModelApiKey').value = cfg.web_model_api_key || '';
      syncToolsFormFields();
    } catch {
      $('toolsSummaryMeta').textContent = 'Unavailable';
    }
  }

  function setToolsOpen(open) {
    toolsDialog.classList.toggle('open', open);
    if (open) {
      refreshToolsConfig();
      placeToolsWindow();
    }
  }

  $('btnOpenToolsWindow').addEventListener('click', e => {
    e.stopPropagation();
    setToolsOpen(true);
  });
  $('btnCloseTools').addEventListener('click', () => setToolsOpen(false));
  $('btnCancelTools').addEventListener('click', () => setToolsOpen(false));
  $('toolSearchProvider').addEventListener('change', syncToolsFormFields);
  $('toolWebModelProvider').addEventListener('change', syncToolsFormFields);
  $('toolAgyModelSelect')?.addEventListener('change', () => {
    $('toolWebModelName').value = $('toolAgyModelSelect').value;
  });
  $('toolAgyEffortPills')?.addEventListener('click', e => {
    const btn = e.target.closest('.agy-eff-btn');
    if (btn && btn.dataset.effort) _setAgyEffortUI(btn.dataset.effort);
  });
  $('btnRefreshAgyQuota')?.addEventListener('click', () => refreshAgyStatus(true));
  $('btnSaveTools').addEventListener('click', async () => {
    const wp = $('toolWebModelProvider').value;
    const modelNameVal = wp === 'agy'
      ? ($('toolAgyModelSelect')?.value || '').trim()
      : $('toolWebModelName').value.trim();
    const payload = {
      tools: {
        web_search: $('chkToolWebSearch').checked,
        web_fetch: $('chkToolWebFetch').checked,
        ask_web_model: $('chkToolAskWebModel').checked,
        generate_image: $('chkToolGenImage').checked,
        edit_image: $('chkToolEditImage').checked,
        read_skill: $('chkToolReadSkill') ? $('chkToolReadSkill').checked : false,
        run_python: $('chkToolRunPython').checked,
        run_terminal: $('chkToolRunTerminal') ? $('chkToolRunTerminal').checked : true
      },
      search_provider: $('toolSearchProvider').value,
      search_api_key: $('toolSearchApiKey').value.trim(),
      web_model_provider: wp,
      web_model_name: modelNameVal,
      web_model_effort: _agySelectedEffort,
      web_model_base_url: $('toolWebModelBaseUrl').value.trim(),
      web_model_api_key: $('toolWebModelApiKey').value.trim()
    };
    try {
      await fetch('/api/tools/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      await refreshToolsConfig();
      setToolsOpen(false);
    } catch (err) {
      alert('Failed to save tools config: ' + err.message);
    }
  });

  // ---------------- DISCORD BOT POP-OUT WINDOW ----------------
  let discordWhitelist = [];
  let discordStatusTimer = null;

  function renderDiscordWhitelist() {
    const listEl = $('discordWlList');
    const countEl = $('discordWlCount');
    countEl.textContent = `${discordWhitelist.length} user${discordWhitelist.length === 1 ? '' : 's'}`;
    listEl.innerHTML = '';
    if (!discordWhitelist.length) {
      listEl.innerHTML = '<div class="discord-wl-empty">Only Main Owner can use the bot.</div>';
      return;
    }
    discordWhitelist.forEach((item, idx) => {
      const chip = document.createElement('div');
      chip.className = 'discord-wl-chip';
      const lbl = item.label ? `<strong>${escapeHtml(item.label)}</strong> · ` : '';
      chip.innerHTML = `<span>${lbl}<code>${escapeHtml(item.id)}</code></span><button type="button" class="discord-wl-rm" title="Remove">&times;</button>`;
      chip.querySelector('.discord-wl-rm').addEventListener('click', () => {
        discordWhitelist.splice(idx, 1);
        renderDiscordWhitelist();
      });
      listEl.appendChild(chip);
    });
  }

  function applyDiscordStatusUi(st) {
    const badge = $('discordStatusBadge');
    const sum = $('discordSummaryMeta');
    const stateStr = st?.state || 'offline';
    badge.classList.remove('online', 'offline');
    if (stateStr === 'online') {
      const gLabel = st.guilds ? ` · ${st.guilds} ${st.guilds === 1 ? 'server' : 'servers'}` : '';
      const txt = `Online · @${st.bot_tag || 'Flint'}${gLabel}`;
      badge.textContent = txt;
      badge.classList.add('online');
      sum.textContent = txt;
    } else if (stateStr === 'connecting') {
      badge.textContent = 'Connecting...';
      sum.textContent = 'Connecting...';
    } else if (stateStr === 'error') {
      badge.textContent = `Error: ${(st.error || 'failed').slice(0, 42)}`;
      badge.classList.add('offline');
      sum.textContent = 'Error';
    } else {
      badge.textContent = 'Offline';
      badge.classList.add('offline');
      sum.textContent = 'Offline';
    }
  }

  async function refreshDiscordConfig() {
    try {
      const r = await fetch('/api/discord/config');
      const cfg = await r.json();
      $('chkDiscordEnabled').checked = !!cfg.enabled;
      $('chkDiscordTools').checked = cfg.enable_tools !== false;
      $('discordBotToken').value = '';
      $('discordBotToken').placeholder = cfg.has_token ? `Saved (${cfg.token_masked})` : 'Paste Discord Bot Token...';
      $('discordTokenMeta').textContent = cfg.has_token ? 'Saved' : 'Not set';
      $('discordOwnerId').value = cfg.owner_id || '';
      $('discordCtxMsgs').value = String(cfg.context_messages ?? 15);
      $('discordThinkLevel').value = cfg.think_level || 'low';
      discordWhitelist = Array.isArray(cfg.whitelist) ? cfg.whitelist.map(x => ({ id: String(x.id || ''), label: String(x.label || '') })).filter(x => x.id) : [];
      renderDiscordWhitelist();
      applyDiscordStatusUi(cfg.status);
    } catch (_) {
      $('discordSummaryMeta').textContent = 'Unavailable';
    }
  }

  function setDiscordOpen(open) {
    discordDialog.classList.toggle('open', open);
    if (discordStatusTimer) { clearInterval(discordStatusTimer); discordStatusTimer = null; }
    if (open) {
      refreshDiscordConfig();
      placeDiscordWindow();
      discordStatusTimer = setInterval(async () => {
        if (!discordDialog.classList.contains('open')) return;
        try {
          const r = await fetch('/api/discord/status');
          applyDiscordStatusUi(await r.json());
        } catch (_) {}
      }, 2500);
    }
  }

  $('btnOpenDiscordWindow').addEventListener('click', e => {
    e.stopPropagation();
    setDiscordOpen(true);
  });
  $('btnCloseDiscord').addEventListener('click', () => setDiscordOpen(false));
  $('btnCancelDiscord').addEventListener('click', () => setDiscordOpen(false));
  $('btnAddDiscordWl').addEventListener('click', () => {
    const uid = $('discordWlIdInput').value.replace(/\D+/g, '').trim();
    const lbl = $('discordWlLabelInput').value.trim().slice(0, 32);
    if (!uid) return;
    if (!discordWhitelist.some(x => x.id === uid)) {
      discordWhitelist.push({ id: uid, label: lbl });
      renderDiscordWhitelist();
    }
    $('discordWlIdInput').value = '';
    $('discordWlLabelInput').value = '';
  });
  $('btnSaveDiscord').addEventListener('click', async () => {
    const payload = {
      enabled: $('chkDiscordEnabled').checked,
      enable_tools: $('chkDiscordTools').checked,
      owner_id: $('discordOwnerId').value.replace(/\D+/g, '').trim(),
      whitelist: discordWhitelist,
      context_messages: Math.max(0, Math.min(40, parseInt($('discordCtxMsgs').value || '15', 10) || 15)),
      think_level: $('discordThinkLevel').value
    };
    const tok = $('discordBotToken').value.trim();
    if (tok) payload.bot_token = tok;
    try {
      const r = await fetch('/api/discord/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const out = await r.json();
      applyDiscordStatusUi(out.status);
      $('discordBotToken').value = '';
      if (out.has_token) {
        $('discordBotToken').placeholder = `Saved (${out.token_masked})`;
        $('discordTokenMeta').textContent = 'Saved';
      }
      setTimeout(async () => {
        try {
          const sr = await fetch('/api/discord/status');
          applyDiscordStatusUi(await sr.json());
        } catch (_) {}
      }, 2000);
    } catch (err) {
      alert('Failed to save Discord config: ' + err.message);
    }
  });
  refreshDiscordConfig();

  btnThemes.addEventListener('click', e => {
    e.stopPropagation();
    setThemesOpen(!themesDialog.classList.contains('open'));
  });
  $('btnCloseThemes').addEventListener('click', () => setThemesOpen(false));
  $('btnDoneThemes').addEventListener('click', () => setThemesOpen(false));

  btnSettings.addEventListener('click', e => {
    e.stopPropagation();
    setSettingsOpen(!settingsDialog.classList.contains('open'));
  });
  $('btnCloseSettings').addEventListener('click', () => setSettingsOpen(false));
  $('btnCancelSettings').addEventListener('click', () => setSettingsOpen(false));

  $('settingSystemPrompt').addEventListener('input', e => {
    settingsDraft.systemPrompt = e.target.value;
  });
  $('btnPresetTech').addEventListener('click', () => {
    settingsDraft.systemPrompt = TECH_PROMPT_PRESET;
    $('settingSystemPrompt').value = TECH_PROMPT_PRESET;
    focusIfDesktop($('settingSystemPrompt'));
  });
  $('btnClearSystemPrompt').addEventListener('click', () => {
    settingsDraft.systemPrompt = '';
    $('settingSystemPrompt').value = '';
    focusIfDesktop($('settingSystemPrompt'));
  });

  $('btnToggleCorePrompt').addEventListener('click', () => {
    $('corePromptPanel').classList.toggle('open');
    if ($('corePromptPanel').classList.contains('open')) loadServerCoreDirectives();
    updateCoreToggleMeta();
    clampWindowPosition(settingsDialog);
  });

  $('settingMaxTokens').addEventListener('input', e => {
    settingsDraft.maxTokens = parseInt(e.target.value, 10) || 2048;
    $('settingMaxTokensVal').textContent = `${settingsDraft.maxTokens}`;
  });
  $('tempModeAuto').addEventListener('click', () => {
    settingsDraft.tempMode = 'auto';
    syncSettingsForm(settingsDraft);
  });
  $('tempModeCustom').addEventListener('click', () => {
    settingsDraft.tempMode = 'custom';
    syncSettingsForm(settingsDraft);
  });
  $('settingTemp').addEventListener('input', e => {
    settingsDraft.customTemp = parseFloat(e.target.value) || 0;
    $('settingTempVal').textContent = settingsDraft.customTemp.toFixed(2);
  });

  function commitAndSaveSettings() {
    if (!$('settingCorePrompt').readOnly) {
      const cleaned = $('settingCorePrompt').value.trim() || DEFAULT_CORE_PROMPT;
      settingsDraft.corePrompt = cleaned;
      setCoreEditing(false, 'Saved · Read-only');
    }
    settings = { ...settingsDraft };
    saveSettings(settings);
  }

  $('btnSaveSettings').addEventListener('click', () => {
    commitAndSaveSettings();
    setSettingsOpen(false);
  });
  $('btnSaveAndNewChat').addEventListener('click', async () => {
    commitAndSaveSettings();
    setSettingsOpen(false);
    await startNewChat();
  });

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      setThemesOpen(false);
      setSettingsOpen(false);
      thinkPopover.classList.remove('open');
    }
  });

  function isVisionEncoding() {
    return state.pendingImages.some(x => !x.removed && !x.encoded && !x.failed);
  }

  // ---------------- ADAPTIVE COMPOSER TEXTAREA ----------------
  function syncTextarea() {
    composerBox.classList.remove('is-multiline');
    promptInput.style.height = '36px';

    const fontSize = parseFloat(getComputedStyle(promptInput).fontSize) || 15;
    const singleH = Math.max(38, Math.ceil(fontSize * 1.6 + 14));
    const isMulti = promptInput.value.includes('\n') || promptInput.scrollHeight > singleH;

    if (isMulti) {
      composerBox.classList.add('is-multiline');
      promptInput.style.height = 'auto';
      promptInput.style.height = Math.min(220, Math.max(48, promptInput.scrollHeight)) + 'px';
    } else {
      promptInput.style.height = '36px';
    }

    btnSend.disabled = (!state.busy && (isVisionEncoding() || (promptInput.value.trim().length === 0 && !state.hasImage)));
  }
  promptInput.addEventListener('input', syncTextarea);
  window.addEventListener('flint:themechange', syncTextarea);
  window.addEventListener('resize', syncTextarea);
  syncTextarea();

  // ---------------- THINKING EFFORT PICKER ----------------
  btnThinkEffort.addEventListener('click', e => {
    e.stopPropagation();
    thinkPopover.classList.toggle('open');
  });
  document.addEventListener('click', e => {
    if (!thinkPopover.contains(e.target) && !btnThinkEffort.contains(e.target)) {
      thinkPopover.classList.remove('open');
    }
  });
  thinkPopover.addEventListener('click', e => {
    const opt = e.target.closest('.pop-opt[data-level]');
    if (!opt) return;
    state.thinkLevel = opt.dataset.level;
    $('thinkBadge').textContent = LEVEL_LABEL[state.thinkLevel];
    btnThinkEffort.classList.toggle('active', state.thinkLevel !== 'off');
    [...thinkPopover.querySelectorAll('.pop-opt')].forEach(b => {
      b.classList.toggle('selected', b === opt);
    });
    thinkPopover.classList.remove('open');
  });

  // ---------------- + BUTTON, PASTE & DRAG-DROP MULTI-IMAGE UPLOAD ----------------
  function renderAttachRow() {
    const row = $('attachRow');
    row.innerHTML = '';
    const active = state.pendingImages.filter(it => !it.removed);
    const activeAudios = (state.pendingAudios || []).filter(it => !it.removed);
    state.hasImage = active.length > 0;
    if (!active.length && !activeAudios.length) {
      row.classList.remove('visible');
      syncTextarea();
      return;
    }
    row.classList.add('visible');
    for (const aItem of activeAudios) {
      const aChip = document.createElement('div');
      aChip.className = 'attach-audio-chip';
      const icon = document.createElement('span');
      icon.textContent = '🎵';
      const lbl = document.createElement('span');
      lbl.textContent = aItem.label || aItem.name || 'audio';
      const rm = document.createElement('button');
      rm.type = 'button';
      rm.className = 'attach-rm';
      rm.title = 'Remove audio';
      rm.innerHTML = '&times;';
      rm.addEventListener('click', e => {
        e.stopPropagation();
        aItem.removed = true;
        state.pendingAudios = (state.pendingAudios || []).filter(x => x !== aItem);
        renderAttachRow();
      });
      aChip.append(icon, lbl, rm);
      row.appendChild(aChip);
    }
    for (const item of active) {
      const chip = document.createElement('div');
      chip.className = 'attach-chip';

      const rm = document.createElement('button');
      rm.type = 'button';
      rm.className = 'attach-rm';
      rm.title = 'Remove image';
      rm.innerHTML = '&times;';
      rm.addEventListener('click', async e => {
        e.stopPropagation();
        item.removed = true;
        const encodedBefore = state.pendingImages.filter(x => !x.removed && x.encoded);
        const encIdx = item.encoded ? encodedBefore.length : -1;
        state.pendingImages = state.pendingImages.filter(x => x !== item);
        renderAttachRow();
        if (item.encoded) {
          const allEncoded = active.filter(x => x.encoded);
          const idx = allEncoded.indexOf(item);
          if (idx >= 0) {
            try {
              await fetch('/api/vision/clear', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ index: idx })
              });
            } catch (_) {}
          }
        }
      });

      const imgEl = document.createElement('img');
      imgEl.className = 'attach-thumb';
      imgEl.alt = item.name || 'Uploaded preview';
      imgEl.title = 'Click for larger preview';
      if (item.src) imgEl.src = item.src;
      imgEl.addEventListener('click', () => {
        if (item.src) openLightbox(item.src, item.name || '', imgEl);
      });

      const meta = document.createElement('div');
      meta.className = 'attach-meta';
      const lbl = document.createElement('span');
      lbl.textContent = item.label || item.name || 'image';
      meta.appendChild(lbl);

      chip.append(rm, imgEl, meta);
      row.appendChild(chip);
    }
    syncTextarea();
  }

  async function encodeImageElementToVision(img) {
    const cv = $('imgCanvas');
    const aspect = img.width / Math.max(1, img.height);
    const targetPixels = 614400;
    let targetW = Math.round(Math.sqrt(targetPixels * aspect) / 32) * 32;
    let targetH = Math.round(Math.sqrt(targetPixels / aspect) / 32) * 32;
    targetW = Math.max(224, Math.min(896, targetW));
    targetH = Math.max(224, Math.min(896, targetH));
    cv.width = targetW;
    cv.height = targetH;
    const ctx = cv.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const data = ctx.getImageData(0, 0, targetW, targetH).data;
    const buf = new ArrayBuffer(8 + targetW * targetH * 3 * 4);
    const hdr = new Uint32Array(buf, 0, 2);
    hdr[0] = targetW;
    hdr[1] = targetH;
    const rgb = new Float32Array(buf, 8);
    for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
      rgb[j] = data[i] / 255.0;
      rgb[j + 1] = data[i + 1] / 255.0;
      rgb[j + 2] = data[i + 2] / 255.0;
    }
    const res = await fetch('/api/vision/append', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: buf
    });
    return await res.json();
  }

  async function reencodeSavedImages(imgs) {
    if (!Array.isArray(imgs) || !imgs.length) return;
    await fetch('/api/vision/clear', { method: 'POST', body: '{}' }).catch(() => {});
    for (const im of imgs) {
      const src = im && (im.url || im.src);
      if (!src) continue;
      await new Promise(resolve => {
        const img = new Image();
        img.onload = async () => {
          try { await encodeImageElementToVision(img); } catch (_) {}
          resolve();
        };
        img.onerror = () => resolve();
        img.src = src;
      });
    }
  }

  function clearPendingImages(clearBackend = true) {
    for (const item of state.pendingImages) item.removed = true;
    state.pendingImages = [];
    for (const a of (state.pendingAudios || [])) a.removed = true;
    state.pendingAudios = [];
    renderAttachRow();
    if (clearBackend) {
      fetch('/api/vision/clear', { method: 'POST', body: '{}' }).catch(() => {});
    }
  }

  function handleAudioFiles(fileList) {
    const files = Array.from(fileList || []).filter(f =>
      f && ((f.type && f.type.startsWith('audio/')) || /\.(mp3|wav|ogg|m4a|flac|webm|opus)$/i.test(f.name || ''))
    );
    if (!files.length) return;
    if (!state.pendingAudios) state.pendingAudios = [];
    for (const file of files) {
      const rawName = (file.name && file.name.trim()) ? file.name.trim() : 'voice_sample.wav';
      const item = { file, name: rawName, url: '', label: 'Uploading audio...', ready: false, removed: false };
      state.pendingAudios.push(item);
      renderAttachRow();
      const reader = new FileReader();
      reader.onload = async () => {
        if (item.removed) return;
        try {
          const res = await fetch('/api/uploads', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              filename: rawName,
              chat_id: ensureChatId(),
              data_url: String(reader.result || '')
            })
          });
          const up = await res.json();
          if (!item.removed && up && up.url) {
            item.url = up.url;
            item.name = up.display_name || rawName;
            item.label = item.name;
            item.ready = true;
            renderAttachRow();
          }
        } catch (_) {
          if (!item.removed) {
            item.label = 'Upload failed';
            renderAttachRow();
          }
        }
      };
      reader.readAsDataURL(file);
    }
  }

  function handleImageFiles(fileList) {
    const files = Array.from(fileList || []).filter(f => f && f.type && f.type.startsWith('image/'));
    if (!files.length) return;
    for (const file of files) {
      const rawName = file.name && file.name.trim() ? file.name.trim() : 'pasted_image.png';
      const item = {
        file,
        name: rawName,
        src: '',
        url: '',
        label: 'Queued...',
        encoded: false,
        removed: false
      };
      state.pendingImages.push(item);
      renderAttachRow();

      state.visionQueue = state.visionQueue.then(async () => {
        if (item.removed) return;
        item.label = 'Reading...';
        renderAttachRow();

        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ''));
          reader.onerror = reject;
          reader.readAsDataURL(file);
        }).catch(() => '');

        if (!dataUrl || item.removed) {
          if (!item.removed) {
            item.failed = true;
            item.label = 'Read failed';
            renderAttachRow();
          }
          return;
        }

        item.src = dataUrl;
        item.label = 'Encoding...';
        renderAttachRow();

        const uploadPromise = fetch('/api/uploads', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            filename: rawName,
            chat_id: ensureChatId(),
            data_url: dataUrl
          })
        }).then(r => r.json()).then(up => {
          if (up && up.url) {
            item.url = up.url;
            item.src = up.url;
          }
          if (up && up.display_name) {
            item.name = up.display_name;
          } else if (up && up.stored_name) {
            item.name = up.stored_name;
          }
        }).catch(() => {});

        await new Promise(resolve => {
          const img = new Image();
          img.onload = async () => {
            if (item.removed) { resolve(); return; }
            try {
              const out = await encodeImageElementToVision(img);
              await uploadPromise;
              if (!item.removed) {
                item.encoded = true;
                item.label = item.name || 'image';
                renderAttachRow();
              } else {
                const encCount = state.pendingImages.filter(x => x.encoded).length;
                await fetch('/api/vision/clear', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ index: encCount })
                }).catch(() => {});
              }
            } catch (_) {
              if (!item.removed) {
                item.failed = true;
                item.label = 'Encode failed';
                renderAttachRow();
              }
            }
            resolve();
          };
          img.onerror = () => {
            item.failed = true;
            item.label = 'Decode failed';
            renderAttachRow();
            resolve();
          };
          img.src = dataUrl;
        });
      });
    }
  }

  $('btnPlus').addEventListener('click', () => $('fileInput').click());
  $('fileInput').addEventListener('change', e => {
    if (e.target.files && e.target.files.length) handleImageFiles(e.target.files);
    e.target.value = '';
  });

  document.addEventListener('paste', e => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const files = [];
    for (const item of items) {
      if (item.type && item.type.startsWith('image/')) {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) {
      e.preventDefault();
      handleImageFiles(files);
    }
  });

  // ---------------------------------------------------------------------------
  // FLIP Shared-Element Lightbox + Click-to-Zoom & Drag-to-Pan
  // ---------------------------------------------------------------------------
  const lbEl = $('imageLightbox');
  const lbImg = $('lightboxImg');
  const lbCap = $('lightboxCaption');
  let lbZoomPill = lbEl ? lbEl.querySelector('.lightbox-zoom-pill') : null;
  if (lbEl && !lbZoomPill) {
    lbZoomPill = document.createElement('div');
    lbZoomPill.className = 'lightbox-zoom-pill';
    lbEl.appendChild(lbZoomPill);
  }

  const lbState = {
    open: false,
    closing: false,
    originEl: null,
    scale: 1,
    panX: 0,
    panY: 0,
    dragging: false,
    moved: false,
    startX: 0,
    startY: 0,
    startPanX: 0,
    startPanY: 0,
    closeTimer: null,
  };

  function _lbClampPan(px, py, sc) {
    if (sc <= 1.01) return { x: 0, y: 0 };
    const rect = lbImg.getBoundingClientRect();
    const baseW = rect.width / (lbState.scale || 1);
    const baseH = rect.height / (lbState.scale || 1);
    const maxX = Math.max(0, (baseW * sc - window.innerWidth * 0.92) / 2);
    const maxY = Math.max(0, (baseH * sc - window.innerHeight * 0.88) / 2);
    return {
      x: Math.max(-maxX, Math.min(maxX, px)),
      y: Math.max(-maxY, Math.min(maxY, py)),
    };
  }

  function _lbApplyTransform(animate = true) {
    if (!lbImg) return;
    lbImg.style.transition = animate
      ? 'transform 300ms cubic-bezier(0.22, 1, 0.36, 1), border-radius 220ms ease'
      : 'none';
    lbImg.style.transform = `translate3d(${lbState.panX}px, ${lbState.panY}px, 0) scale(${lbState.scale})`;
    const isZoomed = lbState.scale > 1.02;
    lbEl.classList.toggle('zoomed', isZoomed);
    if (lbZoomPill) {
      lbZoomPill.textContent = `${lbState.scale.toFixed(1)}× · Click to reset`;
    }
  }

  function _lbResetOriginOpacity() {
    if (lbState.originEl) {
      lbState.originEl.style.opacity = '';
      lbState.originEl = null;
    }
  }

  function _lbValidOriginRect(el) {
    if (!el || !el.isConnected) return null;
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) return null;
    if (r.bottom < 0 || r.top > window.innerHeight || r.right < 0 || r.left > window.innerWidth) return null;
    return r;
  }

  function openLightbox(src, caption = '', originEl = null) {
    if (!src || !lbEl || !lbImg) return;
    if (lbState.closeTimer) {
      clearTimeout(lbState.closeTimer);
      lbState.closeTimer = null;
    }
    _lbResetOriginOpacity();

    lbState.open = true;
    lbState.closing = false;
    lbState.scale = 1;
    lbState.panX = 0;
    lbState.panY = 0;
    lbState.originEl = (originEl instanceof Element) ? originEl : null;

    const fromRect = _lbValidOriginRect(lbState.originEl);
    lbCap.textContent = caption || '';
    lbEl.classList.remove('zoomed', 'dragging');
    lbImg.style.transition = 'none';
    lbImg.style.transform = 'translate3d(0, 0, 0) scale(1)';

    const runFlipOpen = () => {
      if (!lbState.open) return;
      lbEl.classList.add('open');
      lbEl.setAttribute('aria-hidden', 'false');

      if (!fromRect) {
        lbImg.style.transition = 'none';
        lbImg.style.transform = 'translate3d(0, 0, 0) scale(0.92)';
        void lbImg.offsetWidth;
        lbImg.style.transition = 'transform 320ms cubic-bezier(0.22, 1, 0.36, 1)';
        lbImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
        return;
      }

      const toRect = lbImg.getBoundingClientRect();
      if (toRect.width < 8 || toRect.height < 8) return;

      const dx = (fromRect.left + fromRect.width / 2) - (toRect.left + toRect.width / 2);
      const dy = (fromRect.top + fromRect.height / 2) - (toRect.top + toRect.height / 2);
      const scaleStart = Math.max(0.08, Math.min(fromRect.width / toRect.width, fromRect.height / toRect.height));

      if (lbState.originEl) lbState.originEl.style.opacity = '0';
      lbImg.style.transition = 'none';
      lbImg.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scaleStart})`;
      void lbImg.offsetWidth;
      requestAnimationFrame(() => {
        if (!lbState.open || lbState.closing) return;
        lbImg.style.transition = 'transform 360ms cubic-bezier(0.22, 1, 0.36, 1)';
        lbImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
      });
    };

    const alreadySame = lbImg.getAttribute('src') === src && lbImg.complete && lbImg.naturalWidth > 0;
    if (alreadySame) {
      runFlipOpen();
    } else {
      lbImg.onload = () => {
        lbImg.onload = null;
        runFlipOpen();
      };
      lbImg.src = src;
      if (lbImg.complete && lbImg.naturalWidth > 0) {
        lbImg.onload = null;
        runFlipOpen();
      }
    }
  }

  function closeLightbox() {
    if (!lbEl || !lbState.open || lbState.closing) return;
    lbState.closing = true;
    lbState.open = false;
    lbEl.classList.remove('zoomed', 'dragging');

    const finishClose = () => {
      if (lbState.closeTimer) {
        clearTimeout(lbState.closeTimer);
        lbState.closeTimer = null;
      }
      lbState.closing = false;
      lbState.scale = 1;
      lbState.panX = 0;
      lbState.panY = 0;
      lbImg.style.transition = 'none';
      lbImg.style.transform = '';
      _lbResetOriginOpacity();
    };

    const destRect = _lbValidOriginRect(lbState.originEl);
    if (destRect && lbImg) {
      // Measure un-transformed natural lightbox box
      const curRect = lbImg.getBoundingClientRect();
      const baseW = curRect.width / (lbState.scale || 1);
      const baseH = curRect.height / (lbState.scale || 1);
      const baseCx = (curRect.left + curRect.width / 2) - lbState.panX;
      const baseCy = (curRect.top + curRect.height / 2) - lbState.panY;

      const dx = (destRect.left + destRect.width / 2) - baseCx;
      const dy = (destRect.top + destRect.height / 2) - baseCy;
      const scaleEnd = Math.max(0.08, Math.min(destRect.width / Math.max(1, baseW), destRect.height / Math.max(1, baseH)));

      lbImg.style.transition = 'transform 280ms cubic-bezier(0.22, 1, 0.36, 1)';
      lbImg.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scaleEnd})`;
    } else if (lbImg) {
      lbImg.style.transition = 'transform 240ms cubic-bezier(0.22, 1, 0.36, 1)';
      lbImg.style.transform = 'translate3d(0, 0, 0) scale(0.92)';
    }

    lbEl.classList.remove('open');
    lbEl.setAttribute('aria-hidden', 'true');
    lbState.closeTimer = setTimeout(finishClose, 300);
  }

  // Click-to-zoom (toward click point) + drag-to-pan when zoomed
  if (lbImg) {
    lbImg.addEventListener('pointerdown', e => {
      if (!lbState.open || e.button !== 0) return;
      e.stopPropagation();
      lbState.dragging = true;
      lbState.moved = false;
      lbState.startX = e.clientX;
      lbState.startY = e.clientY;
      lbState.startPanX = lbState.panX;
      lbState.startPanY = lbState.panY;
      if (lbState.scale > 1.02) {
        lbEl.classList.add('dragging');
        lbImg.setPointerCapture?.(e.pointerId);
      }
    });

    lbImg.addEventListener('pointermove', e => {
      if (!lbState.dragging || !lbState.open) return;
      const dx = e.clientX - lbState.startX;
      const dy = e.clientY - lbState.startY;
      if (Math.hypot(dx, dy) > 6) lbState.moved = true;
      if (lbState.scale > 1.02 && lbState.moved) {
        const clamped = _lbClampPan(lbState.startPanX + dx, lbState.startPanY + dy, lbState.scale);
        lbState.panX = clamped.x;
        lbState.panY = clamped.y;
        _lbApplyTransform(false);
      }
    });

    const endDrag = e => {
      if (!lbState.dragging) return;
      lbState.dragging = false;
      lbEl.classList.remove('dragging');
      try { lbImg.releasePointerCapture?.(e.pointerId); } catch (_) {}
      if (!lbState.moved && lbState.open) {
        // Pure click -> toggle zoom toward clicked spot!
        if (lbState.scale <= 1.02) {
          const rect = lbImg.getBoundingClientRect();
          const cx = rect.left + rect.width / 2;
          const cy = rect.top + rect.height / 2;
          const targetScale = 2.25;
          const rawPanX = (cx - e.clientX) * (targetScale - 1);
          const rawPanY = (cy - e.clientY) * (targetScale - 1);
          const clamped = _lbClampPan(rawPanX, rawPanY, targetScale);
          lbState.scale = targetScale;
          lbState.panX = clamped.x;
          lbState.panY = clamped.y;
          _lbApplyTransform(true);
        } else {
          lbState.scale = 1;
          lbState.panX = 0;
          lbState.panY = 0;
          _lbApplyTransform(true);
        }
      }
    };
    lbImg.addEventListener('pointerup', endDrag);
    lbImg.addEventListener('pointercancel', endDrag);
  }

  // Wheel zoom (1x -> 4x)
  lbEl?.addEventListener('wheel', e => {
    if (!lbState.open) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    const nextScale = Math.max(1, Math.min(4, lbState.scale * factor));
    if (nextScale <= 1.02) {
      lbState.scale = 1;
      lbState.panX = 0;
      lbState.panY = 0;
    } else {
      const rect = lbImg.getBoundingClientRect();
      const baseCx = (rect.left + rect.width / 2) - lbState.panX;
      const baseCy = (rect.top + rect.height / 2) - lbState.panY;
      const ratio = nextScale / lbState.scale;
      const rawX = lbState.panX * ratio + (baseCx - e.clientX) * (ratio - 1);
      const rawY = lbState.panY * ratio + (baseCy - e.clientY) * (ratio - 1);
      const clamped = _lbClampPan(rawX, rawY, nextScale);
      lbState.scale = nextScale;
      lbState.panX = clamped.x;
      lbState.panY = clamped.y;
    }
    _lbApplyTransform(false);
  }, { passive: false });

  $('btnCloseLightbox').addEventListener('click', closeLightbox);
  lbEl.addEventListener('click', e => {
    if (e.target === lbEl || e.target.classList.contains('lightbox-frame')) closeLightbox();
  });
  thread.addEventListener('click', e => {
    const img = e.target.closest('.prose img');
    if (img && img.src) {
      openLightbox(img.src, img.alt || '', img);
    }
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && lbState.open) {
      closeLightbox();
    }
  });

  let dragDepth = 0;
  function hasDraggedFiles(e) {
    return e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  }
  document.addEventListener('dragenter', e => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    $('dropOverlay').classList.add('open');
    $('dropOverlay').setAttribute('aria-hidden', 'false');
  });
  document.addEventListener('dragover', e => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });
  document.addEventListener('dragleave', e => {
    if (!hasDraggedFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      $('dropOverlay').classList.remove('open');
      $('dropOverlay').setAttribute('aria-hidden', 'true');
    }
  });
  document.addEventListener('drop', e => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    $('dropOverlay').classList.remove('open');
    $('dropOverlay').setAttribute('aria-hidden', 'true');
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) handleImageFiles(files);
  });

  // ---------------- TURN CREATION & STREAMING ----------------
  function createTurnElements(promptText, startKvPos, images = []) {
    mainStage.classList.remove('is-empty');

    const turnEl = document.createElement('article');
    turnEl.className = 'turn';
    turnEl.dataset.startPos = String(startKvPos);

    const userEl = document.createElement('div');
    userEl.className = 'user-anchor';

    const imgList = Array.isArray(images) ? images.filter(im => im && (im.src || im.url)) : [];
    if (imgList.length) {
      const listEl = document.createElement('div');
      listEl.className = 'user-attach-list';
      for (const im of imgList) {
        const src = im.src || im.url;
        const name = im.name || '';
        const attachWrap = document.createElement('div');
        attachWrap.className = 'user-attach-wrap';
        const imgEl = document.createElement('img');
        imgEl.className = 'user-attach-img';
        imgEl.src = src;
        imgEl.alt = name || 'Attached image';
        imgEl.title = 'Click for larger preview';
        imgEl.loading = 'lazy';
        imgEl.addEventListener('click', ev => {
          ev.stopPropagation();
          openLightbox(src, name, imgEl);
        });
        attachWrap.appendChild(imgEl);
        if (name) {
          const capEl = document.createElement('div');
          capEl.className = 'user-attach-caption';
          capEl.textContent = name;
          attachWrap.appendChild(capEl);
        }
        listEl.appendChild(attachWrap);
      }
      userEl.appendChild(listEl);
    }

    const userTextEl = document.createElement('div');
    userTextEl.className = 'user-anchor-text';
    userEl.appendChild(userTextEl);

    const isLong = promptText.length > 100 || promptText.split('\n').length > 2;
    const preview = isLong
      ? (promptText.split('\n').slice(0, 2).join('\n').slice(0, 100).trimEnd() + '...')
      : promptText;

    const setPromptView = expanded => {
      userTextEl.textContent = expanded ? promptText : preview;
      if (isLong) {
        const hint = document.createElement('span');
        hint.className = 'user-expand-hint';
        hint.textContent = expanded ? 'Click to collapse' : 'Click to expand';
        userTextEl.appendChild(hint);
      }
    };
    if (isLong) {
      userEl.classList.add('is-long');
      let expanded = false;
      setPromptView(false);
      userEl.addEventListener('click', () => {
        expanded = !expanded;
        setPromptView(expanded);
      });
    } else {
      setPromptView(true);
    }

    const timelineEl = document.createElement('div');
    timelineEl.className = 'agent-timeline';

    const thinkWrap = document.createElement('div');
    thinkWrap.className = 'think-wrap streaming';
    thinkWrap.style.display = 'none';
    thinkWrap.innerHTML = `
      <button class="think-toggle" type="button">
        <span class="think-dot"></span>
        <span class="think-label">Thinking...</span>
        <svg class="think-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18l6-6-6-6"/></svg>
      </button>
      <div class="think-body"></div>
    `;
    thinkWrap.querySelector('.think-toggle').addEventListener('click', () => {
      thinkWrap.classList.toggle('open');
    });
    const thinkLabel = thinkWrap.querySelector('.think-label');
    const thinkBody = thinkWrap.querySelector('.think-body');
    timelineEl.appendChild(thinkWrap);

    const imgGenCard = document.createElement('div');
    imgGenCard.className = 'img-gen-card';
    imgGenCard.style.display = 'none';
    imgGenCard.innerHTML = `
      <div class="img-gen-head">
        <span class="img-gen-phase">Preparing image...</span>
        <span class="img-gen-pct">0%</span>
      </div>
      <img class="img-gen-preview" alt="Live generation preview" style="display:none" />
      <div class="img-gen-bar-track"><div class="img-gen-bar-fill"></div></div>
      <div class="img-gen-meta">
        <span class="img-gen-elapsed">Elapsed: 0.0s</span>
        <span class="img-gen-eta">Estimating...</span>
      </div>
    `;

    const createSkillUsedEl = name => {
      const line = document.createElement('div');
      line.className = 'skill-used-line';
      const prefix = document.createElement('span');
      prefix.className = 'skill-used-prefix';
      prefix.textContent = 'Skill used';
      const skillEl = document.createElement('span');
      skillEl.className = 'skill-used-name';
      skillEl.textContent = name || 'skill';
      line.append(prefix, skillEl);
      return line;
    };

    const TOOL_META = {
      web_search:     { label: 'Web Search',   argLabel: 'Query',   ico: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>' },
      web_fetch:      { label: 'Page Reader',  argLabel: 'URL',     ico: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>' },
      run_python:     { label: 'Python',       argLabel: 'Code',    ico: '<polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>' },
      run_terminal:   { label: 'Terminal',     argLabel: 'Command', ico: '<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>' },
      generate_image: { label: 'Image Gen',    argLabel: 'Prompt',  ico: '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>' },
      edit_image:     { label: 'Image Edit',   argLabel: 'Prompt',  ico: '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>' },
      ask_web_model:  { label: 'Web Model',    argLabel: 'Prompt',  ico: '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>' }
    };

    const createToolPillEl = (specOrText, stateClass = '') => {
      const isObj = (specOrText && typeof specOrText === 'object');
      const name = isObj ? (specOrText.name || 'tool') : '';
      const rawArg = isObj ? String(specOrText.arg || '') : '';
      const initPreview = isObj ? String(specOrText.preview || '') : '';
      const initDur = isObj ? String(specOrText.duration || '') : '';
      const meta = TOOL_META[name] || {
        label: name || 'Tool',
        argLabel: 'Input',
        ico: '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>'
      };
      const summaryText = isObj
        ? (rawArg.replace(/\s+/g, ' ').trim())
        : String(specOrText || '');
      const shortArg = summaryText.length > 64 ? (summaryText.slice(0, 64) + '…') : summaryText;

      const card = document.createElement('div');
      card.className = 'tool-out-card' + (stateClass ? ` ${stateClass}` : ' running');

      const hdr = document.createElement('button');
      hdr.type = 'button';
      hdr.className = 'tool-out-hdr';
      hdr.innerHTML =
        `<span class="tool-out-ico"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${meta.ico}</svg></span>` +
        `<span class="tool-out-name">${escapeHtml(isObj ? meta.label : '')}</span>` +
        `<span class="tool-out-arg"></span>` +
        `<span class="tool-out-right">` +
          `<span class="tool-out-dur"></span>` +
          `<span class="tool-out-status"></span>` +
          `<svg class="tool-out-chev" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>` +
        `</span>`;

      const argEl = hdr.querySelector('.tool-out-arg');
      const durEl = hdr.querySelector('.tool-out-dur');
      const statusEl = hdr.querySelector('.tool-out-status');
      const nameEl = hdr.querySelector('.tool-out-name');
      if (!isObj) nameEl.style.display = 'none';
      argEl.textContent = shortArg;
      durEl.textContent = initDur;

      const body = document.createElement('div');
      body.className = 'tool-out-body';

      const syncBody = (argStr, previewStr) => {
        body.innerHTML = '';
        let hasDetails = false;
        if (argStr && argStr.trim()) {
          hasDetails = true;
          const sec = document.createElement('div');
          sec.className = 'tool-out-sec';
          const sh = document.createElement('div');
          sh.className = 'tool-out-sec-hdr';
          sh.innerHTML = `<span>${escapeHtml(meta.argLabel)}</span>`;
          const cp = document.createElement('button');
          cp.type = 'button';
          cp.className = 'tool-out-copy';
          cp.textContent = 'Copy';
          cp.addEventListener('click', ev => {
            ev.stopPropagation();
            navigator.clipboard.writeText(argStr);
            cp.textContent = 'Copied';
            setTimeout(() => { cp.textContent = 'Copy'; }, 1100);
          });
          sh.appendChild(cp);
          const pre = document.createElement('pre');
          pre.className = 'tool-out-pre';
          pre.textContent = argStr;
          sec.append(sh, pre);
          body.appendChild(sec);
        }
        if (previewStr && previewStr.trim()) {
          hasDetails = true;
          const sec = document.createElement('div');
          sec.className = 'tool-out-sec';
          const sh = document.createElement('div');
          sh.className = 'tool-out-sec-hdr';
          sh.innerHTML = `<span>Output</span>`;
          const cp = document.createElement('button');
          cp.type = 'button';
          cp.className = 'tool-out-copy';
          cp.textContent = 'Copy';
          cp.addEventListener('click', ev => {
            ev.stopPropagation();
            navigator.clipboard.writeText(previewStr);
            cp.textContent = 'Copied';
            setTimeout(() => { cp.textContent = 'Copy'; }, 1100);
          });
          sh.appendChild(cp);
          const pre = document.createElement('pre');
          pre.className = 'tool-out-pre';
          pre.textContent = previewStr;
          sec.append(sh, pre);
          body.appendChild(sec);
        }
        card.classList.toggle('has-details', hasDetails);
      };

      const setStatus = (cls) => {
        card.classList.remove('running', 'done', 'err');
        if (cls === 'done') {
          card.classList.add('done');
          statusEl.textContent = '✓';
        } else if (cls === 'err') {
          card.classList.add('err');
          statusEl.textContent = '✗';
        } else {
          card.classList.add('running');
          statusEl.innerHTML = '<span class="tool-out-dot"></span>';
        }
      };

      setStatus(stateClass);
      syncBody(rawArg, initPreview);

      hdr.addEventListener('click', () => {
        if (!card.classList.contains('has-details')) return;
        card.classList.toggle('open');
      });

      card.append(hdr, body);
      card.updateToolStream = (phase, streamText) => {
        setStatus('running');
        if (phase) durEl.textContent = String(phase);
        if (streamText && String(streamText).trim()) {
          syncBody(rawArg, String(streamText));
          card.classList.add('open');
        }
      };
      card.updateToolResult = (ok, durStr, previewStr) => {
        setStatus(ok ? 'done' : 'err');
        if (durStr) durEl.textContent = durStr;
        if (previewStr) syncBody(rawArg, String(previewStr));
      };
      return card;
    };

    const proseEl = document.createElement('div');
    proseEl.className = 'prose';

    const footerEl = document.createElement('div');
    footerEl.className = 'turn-footer';
    footerEl.innerHTML = `
      <div class="turn-actions">
        <button type="button" class="act-btn btn-copy">Copy</button>
        <button type="button" class="act-btn btn-retry">Retry</button>
      </div>
      <span class="speed-whisper"></span>
    `;

    turnEl.append(userEl, timelineEl, proseEl, footerEl);
    thread.appendChild(turnEl);
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });

    return {
      turnEl,
      timelineEl,
      thinkWrap,
      thinkLabel,
      thinkBody,
      createSkillUsedEl,
      createToolPillEl,
      imgGenCard,
      imgGenPhase: imgGenCard.querySelector('.img-gen-phase'),
      imgGenPct: imgGenCard.querySelector('.img-gen-pct'),
      imgGenPreview: imgGenCard.querySelector('.img-gen-preview'),
      imgGenBar: imgGenCard.querySelector('.img-gen-bar-fill'),
      imgGenElapsed: imgGenCard.querySelector('.img-gen-elapsed'),
      imgGenEta: imgGenCard.querySelector('.img-gen-eta'),
      proseEl,
      footerEl,
      speedWhisper: footerEl.querySelector('.speed-whisper')
    };
  }

  function setBusyUi(busy) {
    state.busy = busy;
    btnSend.classList.toggle('stop', busy);
    $('sendIcon').style.display = busy ? 'none' : 'block';
    $('stopIcon').style.display = busy ? 'block' : 'none';
    btnSend.title = busy ? 'Stop generating' : 'Send message';
    btnSend.disabled = (!busy && (isVisionEncoding() || (promptInput.value.trim().length === 0 && !state.hasImage)));
  }

  let autoScrollPinned = true;
  let _progScroll = false;
  const isNearPageBottom = (threshold = 72) => {
    const doc = document.documentElement;
    return (window.scrollY + window.innerHeight) >= (doc.scrollHeight - threshold);
  };
  const scrollPageIfSticky = () => {
    if (!autoScrollPinned) return;
    _progScroll = true;
    window.scrollTo({ top: document.documentElement.scrollHeight });
    requestAnimationFrame(() => { _progScroll = false; });
  };
  window.addEventListener('scroll', () => {
    if (_progScroll) return;
    autoScrollPinned = isNearPageBottom(72);
  }, { passive: true });
  window.addEventListener('wheel', (e) => {
    if (e.deltaY < 0) autoScrollPinned = false;
  }, { passive: true });
  let _touchStartY = 0;
  window.addEventListener('touchstart', (e) => {
    if (e.touches && e.touches.length) _touchStartY = e.touches[0].clientY;
  }, { passive: true });
  window.addEventListener('touchmove', (e) => {
    if (e.touches && e.touches.length && e.touches[0].clientY - _touchStartY > 8) {
      autoScrollPinned = false;
    }
  }, { passive: true });

  function renderTurnTelemetry(whisperEl, m, fallbackText = '') {
    if (!whisperEl) return;
    whisperEl.innerHTML = '';
    if (!m || typeof m !== 'object') {
      whisperEl.textContent = fallbackText || '';
      return;
    }
    const avg = Number(m.decode_tps ?? 0);
    const peak = Number(m.peak_tps ?? avg);
    const decS = Number(m.decode_ms ?? 0) / 1000;
    const toolS = Number(m.tool_ms ?? 0) / 1000;
    const wallS = Number(m.wall_ms ?? (m.decode_ms ?? 0)) / 1000;
    const ppTps = Number(m.prefill_tps ?? 0);
    const ppToks = Number(m.prefill_tokens ?? 0);
    const ppS = Number(m.prefill_ms ?? 0) / 1000;
    const outToks = Number(m.output_tokens ?? m.emitted_tokens ?? 0);
    const thToks = Number(m.thought_tokens ?? 0);
    const msPerTok = Number(m.ms_per_tok ?? 0);
    const toolCalls = Number(m.tool_calls ?? 0);

    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = 'speed-pill';
    pill.setAttribute('aria-label', 'Turn telemetry details');
    const shortTime = toolS >= 0.5 ? `${wallS.toFixed(1)}s` : `${decS.toFixed(1)}s`;
    pill.innerHTML = `<span class="sp-avg">${avg.toFixed(1)}</span><span class="sp-unit"> tok/s</span>` +
      `<span class="sp-peak-inline"> · peak ${peak.toFixed(1)}</span>` +
      `<span class="sp-time"> · ${shortTime}</span>`;

    const pop = document.createElement('div');
    pop.className = 'speed-popover';
    pop.setAttribute('role', 'tooltip');
    pop.innerHTML = `
      <div class="sp-title">Response Stats</div>
      <div class="sp-row"><span>Avg speed</span><strong>${avg.toFixed(1)} tok/s <em>(${msPerTok.toFixed(1)} ms)</em></strong></div>
      <div class="sp-row"><span>Peak speed</span><strong>${peak.toFixed(1)} tok/s</strong></div>
      <div class="sp-row"><span>Prefill</span><strong>${ppTps.toFixed(1)} tok/s <em>· ${ppToks} tok</em></strong></div>
      <div class="sp-row"><span>Tokens</span><strong>${outToks} out · ${thToks} thought</strong></div>
      <div class="sp-row"><span>Decode</span><strong>${decS.toFixed(2)}s</strong></div>
      ${toolCalls > 0 ? `<div class="sp-row"><span>Tools (${toolCalls})</span><strong>${toolS.toFixed(1)}s</strong></div>` : ''}
      <div class="sp-row sp-total"><span>Total</span><strong>${wallS.toFixed(1)}s</strong></div>
    `;

    pill.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = whisperEl.classList.contains('open');
      document.querySelectorAll('.speed-whisper.open').forEach(el => el.classList.remove('open'));
      if (!isOpen) whisperEl.classList.add('open');
    });

    whisperEl.appendChild(pill);
    whisperEl.appendChild(pop);
  }

  document.addEventListener('click', () => {
    document.querySelectorAll('.speed-whisper.open').forEach(el => el.classList.remove('open'));
  });

  async function runTurn(promptText, rewindPos = null, retryImages = null) {
    if (!promptText || state.busy) return;
    setBusyUi(true);
    state.abortCtrl = new AbortController();

    const needRestore = (state.needsHistoryPrefill && state.chatTurns.length > 0 && rewindPos === null);

    await state.visionQueue;
    const hasRetryImages = Array.isArray(retryImages) && retryImages.length > 0;
    const turnImages = hasRetryImages
      ? retryImages
          .filter(x => x && (x.url || x.src))
          .map(x => ({ src: x.url || x.src, url: x.url || x.src || '', name: x.name || '' }))
      : state.pendingImages
          .filter(x => !x.removed && (x.src || x.url))
          .map(x => ({ src: x.src || x.url, url: x.url || '', name: x.name || '' }));
    if (!hasRetryImages && (turnImages.length || state.hasImage)) {
      clearPendingImages(false);
    }
    const startKvPos = rewindPos !== null ? rewindPos : state.kvPos;
    const ui = createTurnElements(promptText, startKvPos, turnImages);
    const levelName = LEVEL_LABEL[state.thinkLevel];

    let rawThought = '';
    let rawOutput = '';
    let lastMetrics = null;
    autoScrollPinned = true;
    let thinkAutoScroll = true;
    let _progThinkScroll = false;
    let _thinkTouchY = 0;
    ui.thinkBody.addEventListener('scroll', () => {
      if (_progThinkScroll) return;
      thinkAutoScroll = (ui.thinkBody.scrollTop + ui.thinkBody.clientHeight) >= (ui.thinkBody.scrollHeight - 16);
    }, { passive: true });
    ui.thinkBody.addEventListener('wheel', (e) => {
      if (e.deltaY < 0) thinkAutoScroll = false;
    }, { passive: true });
    ui.thinkBody.addEventListener('touchstart', (e) => {
      if (e.touches && e.touches.length) _thinkTouchY = e.touches[0].clientY;
    }, { passive: true });
    ui.thinkBody.addEventListener('touchmove', (e) => {
      if (e.touches && e.touches.length && e.touches[0].clientY - _thinkTouchY > 6) {
        thinkAutoScroll = false;
      }
    }, { passive: true });
    const timeline = [];
    let curThinkSpan = null;
    let curThinkEntry = null;
    let thinkSegmentCount = 0;
    let totalThinkMs = 0;
    let thinkSegStart = null;
    let totalThinkTokens = 0;
    let lastToolPill = null;
    let lastToolEntry = null;
    let toolStartTime = 0;
    const tTurnStart = performance.now();

    let prefillDone = false;
    let tThinkWaitStart = performance.now();
    const prefillEl = document.createElement('div');
    prefillEl.className = 'prefill-status';
    const basePrefillLabel = turnImages.length > 0
      ? `Reading prompt & ${turnImages.length} image${turnImages.length > 1 ? 's' : ''}`
      : 'Reading prompt';
    let prefillLabelText = needRestore ? 'Restoring conversation history' : basePrefillLabel;
    prefillEl.innerHTML = `<div class="pf-row"><span class="pf-label">${prefillLabelText}... 0.0s</span></div><div class="pf-track"><div class="pf-bar"></div></div>`;
    const prefillLabelEl = prefillEl.querySelector('.pf-label');
    ui.timelineEl.appendChild(prefillEl);

    const hidePrefill = () => {
      if (prefillDone) return;
      prefillDone = true;
      prefillEl.remove();
      tThinkWaitStart = performance.now();
      if (state.thinkLevel !== 'off' && thinkSegmentCount === 0 && !rawOutput) {
        ui.thinkWrap.style.display = '';
        ui.thinkLabel.textContent = `Thinking (${levelName})... 0.0s`;
      }
    };

    const ensureThinkVisible = (openIt = false) => {
      ui.thinkWrap.style.display = '';
      if (openIt) ui.thinkWrap.classList.add('open');
    };

    const startThinkSegment = () => {
      if (curThinkSpan) return;
      ensureThinkVisible(true);
      ui.thinkWrap.classList.add('streaming');
      if (thinkSegmentCount > 0 || ui.thinkBody.children.length > 0) {
        const sep = document.createElement('div');
        sep.className = 'think-step-sep';
        sep.textContent = 'Continued thinking';
        ui.thinkBody.appendChild(sep);
      }
      const span = document.createElement('span');
      span.className = 'think-seg-text';
      ui.thinkBody.appendChild(span);
      curThinkSpan = span;
      curThinkEntry = { type: 'thought', text: '' };
      timeline.push(curThinkEntry);
      thinkSegmentCount++;
      thinkSegStart = performance.now();
    };

    const pauseThinkSegment = () => {
      if (thinkSegStart !== null) {
        totalThinkMs += performance.now() - thinkSegStart;
        thinkSegStart = null;
      }
      curThinkSpan = null;
      curThinkEntry = null;
    };

    const getThinkLabel = () => {
      const secs = (totalThinkMs / 1000).toFixed(1);
      if (totalThinkTokens > 0) {
        return `Thought for ${secs}s · ${totalThinkTokens} tokens`;
      }
      return timeline.length > 0 ? `Tools & reasoning (${secs}s)` : `Fast response (${secs}s)`;
    };

    const finalizeThinking = () => {
      pauseThinkSegment();
      ui.thinkWrap.classList.remove('streaming', 'open');
      if (timeline.length > 0 || totalThinkTokens > 0) {
        ensureThinkVisible(false);
        ui.thinkLabel.textContent = getThinkLabel();
      } else {
        ui.thinkWrap.style.display = 'none';
      }
    };

    const timer = setInterval(() => {
      if (!prefillDone) {
        const s = ((performance.now() - tTurnStart) / 1000).toFixed(1);
        prefillLabelEl.textContent = `${prefillLabelText}... ${s}s`;
      } else if (thinkSegStart !== null) {
        const s = ((totalThinkMs + (performance.now() - thinkSegStart)) / 1000).toFixed(1);
        ui.thinkLabel.textContent = state.thinkLevel === 'off'
          ? `Thinking... ${s}s`
          : `Thinking (${levelName})... ${s}s`;
      } else if (thinkSegmentCount === 0 && state.thinkLevel !== 'off' && !rawOutput) {
        const s = ((performance.now() - tThinkWaitStart) / 1000).toFixed(1);
        ui.thinkLabel.textContent = `Thinking (${levelName})... ${s}s`;
      }
    }, 100);

    try {
      if (needRestore) {
        try {
          const histText = state.chatTurns.map(t =>
            `<|im_start|>user\n${t.user || ''}<|im_end|>\n<|im_start|>assistant\n${t.assistant || ''}<|im_end|>\n`
          ).join('');
          const rRes = await fetch('/api/restore', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: state.abortCtrl.signal,
            body: JSON.stringify({ system_prompt: settings.systemPrompt || '', history_text: histText })
          });
          const rOut = await rRes.json();
          if (typeof rOut.kv_pos === 'number') state.kvPos = rOut.kv_pos;
        } catch (re) {
          if (re.name === 'AbortError') throw re;
        }
        state.needsHistoryPrefill = false;
        prefillLabelText = basePrefillLabel;
      }
      if (hasRetryImages) {
        await reencodeSavedImages(turnImages);
      }
      if (!state.chatId) ensureChatId();
      const payload = {
        prompt: promptText,
        chat_id: state.chatId || '',
        client_id: SYNC_CLIENT_ID,
        think_level: state.thinkLevel,
        max_tokens: settings.maxTokens,
        temp: settings.tempMode === 'custom'
          ? settings.customTemp
          : (LEVEL_TEMP[state.thinkLevel] ?? 0.3),
        min_p: 0.05
      };
      const userStyle = (settings.systemPrompt || '').trim();
      if (userStyle) {
        payload.system_prompt = userStyle;
      }
      if (turnImages.length >= 1) {
        if (turnImages[0].name) payload.image_name = turnImages[0].name;
        if (turnImages[0].url) payload.image_url = turnImages[0].url;
        payload.sync_images = turnImages
          .map(im => ({ url: im.url || '', name: im.name || '' }))
          .filter(im => im.url);
        const ord = (i) => (i === 0 ? '1st' : i === 1 ? '2nd' : i === 2 ? '3rd' : `${i + 1}th`);
        let lastGenUrl = '';
        for (let ti = state.chatTurns.length - 1; ti >= 0 && !lastGenUrl; ti--) {
          const txt = state.chatTurns[ti]?.assistant || '';
          const m = txt.match(/\/uploads\/gen_[A-Za-z0-9_.\-]+/g);
          if (m && m.length) lastGenUrl = m[m.length - 1];
        }
        let manifest = '[Images attached in THIS message (newest turn — when the user says "1st image", "2nd image", etc., they mean THESE in exact order below unless they explicitly say "previous/earlier/edited image"):\n' +
          turnImages.map((im, idx) => `- This turn\'s ${ord(idx)} image: ${im.name || `image${idx + 1}`}${im.url ? ` | url: ${im.url}` : ''}`).join('\n') +
          ']';
        if (lastGenUrl) {
          manifest += `\n[Most recent edited/generated image from previous turn: ${lastGenUrl}]`;
        }
        payload.image_manifest = manifest;
      }
      if (rewindPos !== null) payload.rewind_pos = rewindPos;

      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Id': SYNC_CLIENT_ID },
        signal: state.abortCtrl.signal,
        body: JSON.stringify(payload)
      });

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';

      let streamTokens = 0;
      emitInference('start');

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const events = buf.split('\n\n');
        buf = events.pop() || '';

        for (const block of events) {
          const line = block.split('\n').find(l => l.startsWith('data: '));
          if (!line) continue;
          const raw = line.slice(6).trim();
          if (!raw || raw === '[DONE]') continue;
          const ev = JSON.parse(raw);

          if (ev.type === 'prefill') {
            hidePrefill();
            ui.turnEl.dataset.startPos = String(ev.start_pos);
            emitInference('prefill', { startPos: ev.start_pos });
          } else if (ev.type === 'tool_call') {
            hidePrefill();
            pauseThinkSegment();
            toolStartTime = performance.now();
            if (ev.name === 'read_skill') {
              const sName = ev.args?.name || 'skill';
              ensureThinkVisible(false);
              ui.thinkBody.appendChild(ui.createSkillUsedEl(sName));
              timeline.push({ type: 'skill', name: sName });
              lastToolPill = null;
              lastToolEntry = null;
            } else {
              const rawArg = ev.args?.command || ev.args?.code || ev.args?.prompt || ev.args?.query || ev.args?.url || ev.args?.question || '';
              const pill = ui.createToolPillEl({ name: ev.name, arg: rawArg });
              // Show live card in timeline while tool runs; move inside thinkBody once finished
              ui.timelineEl.appendChild(pill);
              lastToolPill = pill;
              lastToolEntry = { type: 'tool', name: ev.name, arg: rawArg, preview: '', duration: '', ok: null };
              timeline.push(lastToolEntry);
            }

            if (ev.name === 'generate_image' || ev.name === 'edit_image' || ev.name === 'generate_voice') {
              ui.timelineEl.appendChild(ui.imgGenCard);
              ui.imgGenCard.style.display = '';
              ui.imgGenPhase.textContent = ev.name === 'generate_voice'
                ? 'Starting voice synthesis...'
                : (ev.name === 'edit_image' ? 'Starting image edit...' : 'Starting image generation...');
              ui.imgGenPct.textContent = '0%';
              ui.imgGenBar.style.width = '0%';
              ui.imgGenPreview.style.display = 'none';
              ui.imgGenPreview.removeAttribute('src');
              ui.imgGenElapsed.textContent = 'Elapsed: 0.0s';
              ui.imgGenEta.textContent = 'Estimating...';
            }
          } else if (ev.type === 'tool_progress' && ev.data) {
            const d = ev.data;
            if (d.kind === 'stream_text') {
              if (lastToolPill && typeof lastToolPill.updateToolStream === 'function') {
                lastToolPill.updateToolStream(d.phase || 'Streaming...', d.text || '');
              }
              if (lastToolEntry && d.text) lastToolEntry.preview = String(d.text);
              continue;
            }
            ui.imgGenCard.style.display = '';
            const pct = Math.max(0, Math.min(100, Number(d.pct ?? 0)));
            const stepLabel = (d.step && d.total_steps) ? ` (step ${d.step}/${d.total_steps})` : '';
            ui.imgGenPhase.textContent = `${d.phase || 'Working...'}${stepLabel}`;
            ui.imgGenPct.textContent = `${Math.round(pct)}%`;
            ui.imgGenBar.style.width = `${pct}%`;
            if (typeof d.elapsed_s === 'number') {
              ui.imgGenElapsed.textContent = `Elapsed: ${d.elapsed_s.toFixed(1)}s`;
            }
            if (typeof d.eta_s === 'number' && d.eta_s > 0) {
              ui.imgGenEta.textContent = `~${d.eta_s.toFixed(1)}s left`;
            } else if (pct >= 100) {
              ui.imgGenEta.textContent = 'Finishing...';
            } else {
              ui.imgGenEta.textContent = 'Estimating...';
            }
            if (d.preview) {
              ui.imgGenPreview.src = d.preview;
              ui.imgGenPreview.style.display = 'block';
            }
          } else if (ev.type === 'terminal_approval') {
            showTerminalApproval(ev.id, ev.command, ev.cwd, ev.kind);
          } else if (ev.type === 'terminal_approval_resolved') {
            hideTerminalApproval(ev.id);
          } else if (ev.type === 'tool_result') {
            if (ev.name !== 'read_skill' && lastToolPill) {
              const durStr = toolStartTime ? `${((performance.now() - toolStartTime) / 1000).toFixed(1)}s` : '';
              const prevStr = String(ev.preview || '').trim();
              if (typeof lastToolPill.updateToolResult === 'function') {
                lastToolPill.updateToolResult(!!ev.ok, durStr, prevStr);
              }
              if (lastToolEntry) {
                lastToolEntry.ok = !!ev.ok;
                lastToolEntry.duration = durStr;
                lastToolEntry.preview = prevStr;
              }
              ensureThinkVisible(false);
              ui.thinkBody.appendChild(lastToolPill);
              ui.thinkLabel.textContent = getThinkLabel();
            }
            if (ev.name === 'generate_image' || ev.name === 'edit_image' || ev.name === 'generate_voice') {
              ui.imgGenCard.style.display = 'none';
            }
          } else if (ev.type === 'token') {
            hidePrefill();
            streamTokens++;
            emitInference('token', {
              kvPos: startKvPos + streamTokens,
              channel: ev.channel,
              tps: Number(ev.tps || 0),
              avgTps: Number(ev.avg_tps || 0)
            });
            if (ev.channel === 'thought') {
              startThinkSegment();
              rawThought += ev.text;
              totalThinkTokens++;
              curThinkEntry.text += ev.text;
              curThinkSpan.textContent = curThinkEntry.text;
              if (thinkAutoScroll) {
                _progThinkScroll = true;
                ui.thinkBody.scrollTop = ui.thinkBody.scrollHeight;
                requestAnimationFrame(() => { _progThinkScroll = false; });
              }
              scrollPageIfSticky();
            } else {
              finalizeThinking();
              rawOutput += ev.text;
              renderProse(ui.proseEl, rawOutput, true);
              scrollPageIfSticky();
            }
          } else if (ev.type === 'done') {
            finalizeThinking();
            renderProse(ui.proseEl, rawOutput, false);
            state.kvPos = ev.kv_pos ?? state.kvPos;
            lastMetrics = {
              decode_tps: ev.decode_tps ?? 0,
              peak_tps: ev.peak_tps ?? ev.decode_tps ?? 0,
              decode_ms: ev.decode_ms ?? 0,
              tool_ms: ev.tool_ms ?? 0,
              tool_calls: ev.tool_calls ?? 0,
              wall_ms: ev.wall_ms ?? ev.decode_ms ?? 0,
              prefill_tps: ev.prefill_tps ?? 0,
              prefill_tokens: ev.prefill_tokens ?? 0,
              prefill_ms: ev.prefill_ms ?? 0,
              output_tokens: ev.output_tokens ?? ev.emitted_tokens ?? 0,
              thought_tokens: ev.thought_tokens ?? 0,
              ms_per_tok: ev.ms_per_tok ?? 0,
            };
            renderTurnTelemetry(ui.speedWhisper, lastMetrics);
          }
        }
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        ui.proseEl.innerHTML = `<p style="color:#ff7b72">Connection error: ${escapeHtml(err.message)}</p>`;
      }
    } finally {
      clearInterval(timer);
      hidePrefill();
      emitInference('end');
      finalizeThinking();
      ui.turnEl.classList.add('done');

      if (rawOutput.trim() || rawThought.trim() || timeline.length > 0) {
        if (!state.chatId) {
          state.chatId = `chat_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
          state.chatCreatedAt = Date.now();
          state.chatTitle = promptText.replace(/\s+/g, ' ').trim().slice(0, 64) || 'New Chat';
        }
        if (rewindPos !== null && state.chatTurns.length > 0) {
          state.chatTurns.pop();
        }
        state.chatTurns.push({
          user: promptText,
          thought: rawThought,
          thoughtLabel: getThinkLabel(),
          timeline,
          assistant: rawOutput,
          stats: lastMetrics
            ? `${lastMetrics.decode_tps.toFixed(1)} tok/s · peak ${lastMetrics.peak_tps.toFixed(1)} · ${(lastMetrics.wall_ms / 1000).toFixed(1)}s`
            : ui.speedWhisper.textContent,
          metrics: lastMetrics,
          images: turnImages.map(im => ({ url: im.url || im.src, name: im.name || '' })),
          imageUrl: turnImages[0]?.url || '',
          imageName: turnImages[0]?.name || ''
        });
        saveCurrentChat();
      }

      ui.footerEl.querySelector('.btn-copy').addEventListener('click', function () {
        navigator.clipboard.writeText(rawOutput.trim());
        this.textContent = 'Copied';
        setTimeout(() => { this.textContent = 'Copy'; }, 1200);
      });

      ui.footerEl.querySelector('.btn-retry').addEventListener('click', () => {
        if (state.busy) return;
        const rp = parseInt(ui.turnEl.dataset.startPos || '0', 10);
        while (ui.turnEl.nextSibling) ui.turnEl.nextSibling.remove();
        ui.turnEl.remove();
        runTurn(promptText, rp, turnImages);
      });

      setBusyUi(false);
    }
  }

  // ---------------- SUBMIT / STOP / NEW CHAT ----------------
  btnSend.addEventListener('click', () => {
    if (state.busy && state.abortCtrl) {
      state.abortCtrl.abort();
      hideTerminalApproval();
      fetch('/api/cancel', { method: 'POST', headers: { 'X-Client-Id': SYNC_CLIENT_ID } }).catch(() => {});
      return;
    }
    if (isVisionEncoding()) return;
    let text = promptInput.value.trim();
    const readyAudios = (state.pendingAudios || []).filter(a => !a.removed && a.url);
    if (!text && !state.hasImage && !readyAudios.length) return;
    if (readyAudios.length) {
      const audioHdr = readyAudios.map(a => `[Attached audio: ${a.name} | url: ${a.url}]`).join('\n');
      text = `${audioHdr}\n${text || 'Clone this voice and say hello.'}`;
      state.pendingAudios = [];
      renderAttachRow();
    }
    if (!text && state.hasImage) text = 'Describe this image.';
    promptInput.value = '';
    syncTextarea();
    runTurn(text);
  });

  promptInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!state.busy && !isVisionEncoding() && (promptInput.value.trim() || state.hasImage)) btnSend.click();
    }
  });

  function syncUrlForChat(id, replace = false) {
    const target = id ? `/c/${encodeURIComponent(id)}` : '/';
    if (window.location.pathname !== target) {
      window.history[replace ? 'replaceState' : 'pushState']({ chatId: id || null }, '', target);
    }
  }

  async function startNewChat(updateUrl = true) {
    if (state.busy && state.abortCtrl) {
      state.abortCtrl.abort();
      hideTerminalApproval();
      fetch('/api/cancel', { method: 'POST', headers: { 'X-Client-Id': SYNC_CLIENT_ID } }).catch(() => {});
    }
    thread.innerHTML = '';
    mainStage.classList.add('is-empty');
    clearPendingImages(false);
    state.kvPos = 0;
    state.chatId = null;
    state.chatCreatedAt = 0;
    state.chatTitle = '';
    state.chatTurns = [];
    state.needsHistoryPrefill = false;
    emitInference('sync');
    if (updateUrl) syncUrlForChat(null, false);
    try {
      await fetch('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keep_vision: false })
      });
    } catch (_) {}
    focusIfDesktop(promptInput);
  }

  $('btnNewChat').addEventListener('click', () => startNewChat(true));

  // ---------------- EMPTY HERO LIVE 12-HOUR CLOCK ----------------
  const heroClockHm = $('heroClockHm');
  const heroClockSec = $('heroClockSec');
  const heroClockAmPm = $('heroClockAmPm');
  const heroDate = $('heroDate');
  const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  function updateHeroClock() {
    if (!heroClockHm) return;
    const now = new Date();
    const rawH = now.getHours();
    const h12 = rawH % 12 || 12;
    const hh = String(h12).padStart(2, '0');
    const mm = String(now.getMinutes()).padStart(2, '0');
    const ss = String(now.getSeconds()).padStart(2, '0');
    const ampm = rawH >= 12 ? 'PM' : 'AM';

    heroClockHm.textContent = `${hh}:${mm}`;
    if (heroClockSec) heroClockSec.textContent = `:${ss}`;
    if (heroClockAmPm) heroClockAmPm.textContent = ampm;
    if (heroDate) {
      const dayName = WEEKDAYS[now.getDay()];
      const dd = String(now.getDate()).padStart(2, '0');
      const mon = MONTHS[now.getMonth()];
      const yyyy = now.getFullYear();
      heroDate.textContent = `${dayName}, ${dd} ${mon} ${yyyy}`;
    }
  }

  updateHeroClock();
  setInterval(updateHeroClock, 1000);

  // ---------------- CONVERSATION HISTORY & USER FILES SYNC ----------------
  const historyDrawer = $('historyDrawer');
  const historyBackdrop = $('historyBackdrop');
  const historyList = $('historyList');
  const historySearch = $('historySearch');
  let historyItems = [];

  async function saveCurrentChat() {
    if (!state.chatId || state.chatTurns.length === 0) return;
    syncUrlForChat(state.chatId, true);
    const lastTurn = state.chatTurns[state.chatTurns.length - 1];
    const payload = {
      id: state.chatId,
      title: state.chatTitle || 'New Chat',
      preview: (lastTurn.assistant || lastTurn.user || '').replace(/\s+/g, ' ').trim().slice(0, 90),
      created_at: state.chatCreatedAt || Date.now(),
      updated_at: Date.now(),
      kvPos: state.kvPos,
      turns: state.chatTurns
    };
    try {
      await fetch('/api/chats', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Id': SYNC_CLIENT_ID },
        body: JSON.stringify(payload)
      });
    } catch (_) {}
  }

  function formatGroupLabel(ts) {
    if (!ts) return 'Older';
    const d = new Date(ts);
    const now = new Date();
    const today0 = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const yest0 = today0 - 86400000;
    if (d.getTime() >= today0) return 'Today';
    if (d.getTime() >= yest0) return 'Yesterday';
    return 'Older';
  }

  function formatChatTime(ts) {
    if (!ts) return '';
    const d = new Date(ts);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function renderHistoryList() {
    if (!historyList) return;
    const countEl = $('historyCount');
    if (countEl) countEl.textContent = historyItems.length > 0 ? String(historyItems.length) : '';
    const q = (historySearch?.value || '').trim().toLowerCase();
    const filtered = q
      ? historyItems.filter(c =>
          (c.title || '').toLowerCase().includes(q) ||
          (c.preview || '').toLowerCase().includes(q))
      : historyItems;

    historyList.innerHTML = '';
    if (filtered.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'history-empty';
      empty.textContent = q ? 'No matching conversations' : 'No saved conversations yet';
      historyList.appendChild(empty);
      return;
    }

    let lastGroup = '';
    for (const chat of filtered) {
      const grp = formatGroupLabel(chat.updated_at || chat.created_at);
      if (grp !== lastGroup) {
        lastGroup = grp;
        const gl = document.createElement('div');
        gl.className = 'history-group-label';
        gl.textContent = grp;
        historyList.appendChild(gl);
      }

      const row = document.createElement('div');
      row.className = 'history-item' + (chat.id === state.chatId ? ' active' : '');
      row.tabIndex = 0;

      const body = document.createElement('div');
      body.className = 'history-item-body';

      const titleEl = document.createElement('div');
      titleEl.className = 'history-item-title';
      titleEl.textContent = chat.title || 'New Chat';

      const metaEl = document.createElement('div');
      metaEl.className = 'history-item-meta';
      metaEl.textContent = formatChatTime(chat.updated_at || chat.created_at);

      body.appendChild(titleEl);
      body.appendChild(metaEl);

      const actions = document.createElement('div');
      actions.className = 'history-item-actions';

      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'history-item-edit';
      editBtn.title = 'Rename conversation';
      editBtn.innerHTML = '&#9998;';
      editBtn.addEventListener('click', ev => {
        ev.stopPropagation();
        startInlineRename(chat, titleEl, row);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'history-item-del';
      delBtn.title = 'Delete conversation';
      delBtn.innerHTML = '&times;';
      delBtn.addEventListener('click', ev => {
        ev.stopPropagation();
        deleteChatById(chat.id);
      });

      actions.appendChild(editBtn);
      actions.appendChild(delBtn);
      row.appendChild(body);
      row.appendChild(actions);
      row.addEventListener('click', () => {
        if (row.dataset.renaming === '1') return;
        loadChatById(chat.id);
      });
      row.addEventListener('keydown', ev => {
        if (row.dataset.renaming === '1') return;
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          loadChatById(chat.id);
        }
      });
      historyList.appendChild(row);
    }
  }

  async function refreshHistoryList() {
    try {
      const res = await fetch('/api/chats');
      const data = await res.json();
      historyItems = Array.isArray(data.chats) ? data.chats : [];
    } catch (_) {
      historyItems = [];
    }
    renderHistoryList();
  }

  function openHistoryDrawer() {
    if (!historyDrawer) return;
    historyDrawer.classList.add('open');
    historyDrawer.setAttribute('aria-hidden', 'false');
    historyBackdrop?.classList.add('open');
    refreshHistoryList();
    setTimeout(() => focusIfDesktop(historySearch), 60);
  }

  function closeHistoryDrawer() {
    if (!historyDrawer) return;
    historyDrawer.classList.remove('open');
    historyDrawer.setAttribute('aria-hidden', 'true');
    historyBackdrop?.classList.remove('open');
  }

  async function loadChatById(id, updateUrl = true, quietSync = false) {
    if (state.busy) return;
    try {
      const res = await fetch(`/api/chats/${encodeURIComponent(id)}`);
      if (!res.ok) {
        if (!quietSync) await startNewChat(true);
        return;
      }
      const chat = await res.json();
      if (!quietSync) {
        await fetch('/api/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ keep_vision: false })
        }).catch(() => {});
      }

      const wasAtBottom = (window.innerHeight + window.scrollY) >= (document.documentElement.scrollHeight - 120);
      thread.innerHTML = '';
      if (!quietSync) clearPendingImages(false);
      state.chatId = chat.id || id;
      if (updateUrl) syncUrlForChat(state.chatId, quietSync);
      state.chatCreatedAt = chat.created_at || Date.now();
      state.chatTitle = chat.title || 'New Chat';
      state.chatTurns = Array.isArray(chat.turns) ? chat.turns : [];
      state.kvPos = typeof chat.kvPos === 'number'
        ? chat.kvPos
        : Math.ceil(state.chatTurns.reduce((sum, t) => sum + (t.user?.length || 0) + (t.assistant?.length || 0), 0) / 4);
      state.needsHistoryPrefill = quietSync ? false : (state.chatTurns.length > 0);
      emitInference('sync');

      const loadedTurns = state.chatTurns.slice();
      for (let turnIdx = 0; turnIdx < loadedTurns.length; turnIdx++) {
        const turn = loadedTurns[turnIdx];
        const turnImgs = Array.isArray(turn.images) && turn.images.length
          ? turn.images.map(im => ({ src: im.url || im.src || '', url: im.url || im.src || '', name: im.name || '' }))
          : (turn.imageUrl ? [{ src: turn.imageUrl, url: turn.imageUrl, name: turn.imageName || '' }] : []);
        const ui = createTurnElements(turn.user || '', 0, turnImgs);
        ui.thinkWrap.classList.remove('streaming', 'open');
        if (Array.isArray(turn.timeline) && turn.timeline.length > 0) {
          ui.thinkWrap.style.display = '';
          ui.thinkLabel.textContent = turn.thoughtLabel || 'Thought trace';
          let seenThoughtSeg = false;
          for (const item of turn.timeline) {
            if (item.type === 'thought') {
              if (!item.text || !item.text.trim()) continue;
              if (seenThoughtSeg || ui.thinkBody.children.length > 0) {
                const sep = document.createElement('div');
                sep.className = 'think-step-sep';
                sep.textContent = 'Continued thinking';
                ui.thinkBody.appendChild(sep);
              }
              const span = document.createElement('span');
              span.className = 'think-seg-text';
              span.textContent = item.text;
              ui.thinkBody.appendChild(span);
              seenThoughtSeg = true;
            } else if (item.type === 'skill') {
              ui.thinkBody.appendChild(ui.createSkillUsedEl(item.name || 'skill'));
            } else if (item.type === 'tool') {
              const cls = item.ok === true ? 'done' : (item.ok === false ? 'err' : '');
              const spec = (item.arg !== undefined || item.preview !== undefined)
                ? { name: item.name, arg: item.arg || '', preview: item.preview || '', duration: item.duration || '' }
                : (item.text || item.name || 'tool');
              ui.thinkBody.appendChild(ui.createToolPillEl(spec, cls));
            }
          }
        } else if (turn.thought && turn.thought.trim()) {
          ui.thinkWrap.style.display = '';
          ui.thinkLabel.textContent = turn.thoughtLabel || 'Thought trace';
          ui.thinkBody.textContent = turn.thought;
        }
        renderProse(ui.proseEl, turn.assistant || '', false);
        if (turn.metrics) {
          renderTurnTelemetry(ui.speedWhisper, turn.metrics, turn.stats || '');
        } else if (turn.stats) {
          ui.speedWhisper.textContent = turn.stats;
        }
        ui.turnEl.classList.add('done');

        ui.footerEl.querySelector('.btn-copy').addEventListener('click', function () {
          navigator.clipboard.writeText((turn.assistant || '').trim());
          this.textContent = 'Copied';
          setTimeout(() => { this.textContent = 'Copy'; }, 1200);
        });
        ui.footerEl.querySelector('.btn-retry').addEventListener('click', () => {
          if (state.busy) return;
          while (ui.turnEl.nextSibling) ui.turnEl.nextSibling.remove();
          ui.turnEl.remove();
          state.chatTurns.length = turnIdx;
          state.needsHistoryPrefill = (turnIdx > 0);
          runTurn(turn.user || '', turnIdx === 0 ? 0 : null, turnImgs);
        });
      }

      if (state.chatTurns.length > 0) mainStage.classList.remove('is-empty');
      else mainStage.classList.add('is-empty');

      if (!quietSync) closeHistoryDrawer();
      if (!quietSync || wasAtBottom) {
        window.scrollTo({ top: document.body.scrollHeight, behavior: quietSync ? 'auto' : 'smooth' });
      }
    } catch (_) {}
  }

  function startInlineRename(chat, titleEl, row) {
    if (row.dataset.renaming === '1') return;
    row.dataset.renaming = '1';
    const origTitle = chat.title || 'New Chat';
    const inp = document.createElement('input');
    inp.type = 'text';
    inp.className = 'history-rename-input';
    inp.value = origTitle;
    inp.maxLength = 80;
    inp.addEventListener('click', e => e.stopPropagation());
    titleEl.replaceWith(inp);
    inp.focus();
    inp.select();

    let finished = false;
    const finish = async (save) => {
      if (finished) return;
      finished = true;
      row.dataset.renaming = '0';
      const next = inp.value.trim();
      if (save && next && next !== origTitle) {
        titleEl.textContent = next;
        inp.replaceWith(titleEl);
        await renameChatById(chat.id, next);
      } else {
        titleEl.textContent = origTitle;
        inp.replaceWith(titleEl);
      }
    };

    inp.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.key === 'Enter') {
        e.preventDefault();
        finish(true);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        finish(false);
      }
    });
    inp.addEventListener('blur', () => finish(true));
  }

  async function renameChatById(id, newTitle) {
    const clean = String(newTitle || '').replace(/\s+/g, ' ').trim().slice(0, 80);
    if (!clean) return;
    try {
      const res = await fetch(`/api/chats/${encodeURIComponent(id)}`);
      if (!res.ok) return;
      const chat = await res.json();
      chat.title = clean;
      if (state.chatId === id) {
        state.chatTitle = clean;
      }
      await fetch('/api/chats', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Id': SYNC_CLIENT_ID },
        body: JSON.stringify(chat)
      });
      await refreshHistoryList();
    } catch (_) {}
  }

  async function deleteChatById(id) {
    try {
      await fetch(`/api/chats/${encodeURIComponent(id)}`, {
        method: 'DELETE',
        headers: { 'X-Client-Id': SYNC_CLIENT_ID }
      });
      if (state.chatId === id) await startNewChat();
      await refreshHistoryList();
    } catch (_) {}
  }

  $('btnHistory')?.addEventListener('click', () => {
    if (historyDrawer?.classList.contains('open')) closeHistoryDrawer();
    else openHistoryDrawer();
  });
  $('btnCloseHistory')?.addEventListener('click', closeHistoryDrawer);
  historyBackdrop?.addEventListener('click', closeHistoryDrawer);
  historySearch?.addEventListener('input', renderHistoryList);
  window.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'h') {
      e.preventDefault();
      if (historyDrawer?.classList.contains('open')) closeHistoryDrawer();
      else openHistoryDrawer();
    } else if (e.key === 'Escape' && historyDrawer?.classList.contains('open')) {
      closeHistoryDrawer();
    }
  });

  // Sync settings from User Files/settings.json on load
  fetch('/api/settings').then(r => r.json()).then(remote => {
    if (remote && typeof remote === 'object' && Object.keys(remote).length > 0) {
      settings = {
        ...settings,
        systemPrompt: typeof remote.systemPrompt === 'string' ? remote.systemPrompt : settings.systemPrompt,
        maxTokens: Number.isFinite(Number(remote.maxTokens)) ? Math.max(512, Math.min(4096, Number(remote.maxTokens))) : settings.maxTokens,
        tempMode: remote.tempMode === 'custom' ? 'custom' : settings.tempMode,
        customTemp: Number.isFinite(Number(remote.customTemp)) ? Math.max(0, Math.min(1.2, Number(remote.customTemp))) : settings.customTemp
      };
      try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (_) {}
    }
  }).catch(() => {});

  function routeFromUrl() {
    const m = window.location.pathname.match(/^\/c\/([A-Za-z0-9_-]+)$/);
    if (m) {
      loadChatById(m[1], false);
    } else {
      startNewChat(false);
    }
  }

  window.addEventListener('popstate', routeFromUrl);

  // ---------------------------------------------------------------------------
  // Terminal Execution Permission Bar (above prompt box, synced across devices)
  // ---------------------------------------------------------------------------
  const termApprovalBar = $('termApprovalBar');
  const termApprovalTitle = $('termApprovalTitle');
  const termApprovalCmd = $('termApprovalCmd');
  const termApprovalCwd = $('termApprovalCwd');
  const termApprovalFeedback = $('termApprovalFeedback');
  const btnTermReply = $('btnTermReply');
  const btnTermAllow = $('btnTermAllow');
  const btnTermDeny = $('btnTermDeny');
  let activeTermApprovalId = '';

  function showTerminalApproval(id, command, cwd, kind = 'run_terminal') {
    if (!termApprovalBar || !id) return;
    activeTermApprovalId = id;
    const isWebModel = kind === 'ask_web_model';
    if (termApprovalTitle) {
      termApprovalTitle.textContent = isWebModel
        ? 'Allow sending prompt to external model?'
        : 'Give permission to execute?';
    }
    if (termApprovalCmd) termApprovalCmd.textContent = command || '';
    if (termApprovalCwd) {
      termApprovalCwd.textContent = isWebModel
        ? (cwd || 'ask_web_model')
        : (cwd ? `cwd: ${cwd}` : '');
    }
    if (termApprovalFeedback) {
      termApprovalFeedback.value = '';
      termApprovalFeedback.placeholder = isWebModel
        ? 'Or tell Flint what to ask instead...'
        : 'Or tell Flint what to run instead...';
    }
    if (btnTermAllow) {
      btnTermAllow.textContent = isWebModel ? 'Allow & Send' : 'Allow & Run';
      btnTermAllow.disabled = false;
    }
    if (btnTermDeny) btnTermDeny.disabled = false;
    if (btnTermReply) btnTermReply.disabled = false;
    termApprovalBar.style.display = 'flex';
  }

  function hideTerminalApproval(id) {
    if (!termApprovalBar) return;
    if (id && activeTermApprovalId && id !== activeTermApprovalId) return;
    activeTermApprovalId = '';
    if (termApprovalFeedback) termApprovalFeedback.value = '';
    termApprovalBar.style.display = 'none';
  }

  async function submitTerminalApproval(allow, feedback = '') {
    const id = activeTermApprovalId;
    if (!id) return;
    const cleanFeedback = String(feedback || '').trim();
    if (btnTermAllow) btnTermAllow.disabled = true;
    if (btnTermDeny) btnTermDeny.disabled = true;
    if (btnTermReply) btnTermReply.disabled = true;
    hideTerminalApproval(id);
    try {
      await fetch('/api/terminal/approve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Id': SYNC_CLIENT_ID },
        body: JSON.stringify({ id, allow: !!allow, feedback: cleanFeedback })
      });
    } catch (_) {}
  }

  btnTermAllow?.addEventListener('click', () => submitTerminalApproval(true));
  btnTermDeny?.addEventListener('click', () => submitTerminalApproval(false, termApprovalFeedback?.value || ''));
  btnTermReply?.addEventListener('click', () => {
    const msg = (termApprovalFeedback?.value || '').trim();
    if (!msg) {
      termApprovalFeedback?.focus();
      return;
    }
    submitTerminalApproval(false, msg);
  });
  termApprovalFeedback?.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const msg = termApprovalFeedback.value.trim();
      if (msg) submitTerminalApproval(false, msg);
    }
  });

  // ---------------------------------------------------------------------------
  // Real-Time Multi-Device Live Sync (SSE /api/events)
  // ---------------------------------------------------------------------------
  let remoteStream = null;
  let syncSource = null;

  function _clearRemoteStream() {
    if (!remoteStream) return;
    if (remoteStream.rafId) cancelAnimationFrame(remoteStream.rafId);
    if (remoteStream.ui) {
      remoteStream.ui.imgGenCard.style.display = 'none';
      remoteStream.ui.thinkWrap.classList.remove('streaming');
      remoteStream.ui.turnEl.classList.add('done');
    }
    remoteStream = null;
    if (!state.busy && sendBtn) {
      sendBtn.disabled = false;
      sendBtn.title = 'Send';
    }
  }

  function _beginRemoteStream(chatId, userText, thinkLevel, images, prefillThought = '', prefillOutput = '') {
    if (state.busy) return;
    const isEmptyLanding = (state.chatTurns.length === 0 && mainStage.classList.contains('is-empty'));
    if (state.chatId !== chatId) {
      if (!isEmptyLanding) return; // Viewing a different conversation — only history list updates
      state.chatId = chatId;
      syncUrlForChat(chatId, true);
    }
    _clearRemoteStream();
    mainStage.classList.remove('is-empty');

    const turnImgs = Array.isArray(images)
      ? images.map(im => ({ src: im.url || '', url: im.url || '', name: im.name || '' })).filter(im => im.url)
      : [];
    const ui = createTurnElements(userText || '', 0, turnImgs);
    ui.thinkWrap.style.display = '';
    ui.thinkWrap.classList.add('streaming');
    ui.thinkLabel.textContent = 'Syncing live from another device...';
    ui.thinkBody.innerHTML = '';

    const rs = {
      chatId,
      ui,
      thinkLevel: thinkLevel || 'low',
      rawThought: prefillThought || '',
      rawOutput: prefillOutput || '',
      thoughtNode: null,
      lastToolPill: null,
      toolStartTime: 0,
      rafId: 0,
      dirty: false
    };

    if (rs.rawThought) {
      rs.thoughtNode = document.createElement('span');
      rs.thoughtNode.className = 'think-seg-text';
      rs.thoughtNode.textContent = rs.rawThought;
      ui.thinkBody.appendChild(rs.thoughtNode);
      ui.thinkWrap.classList.add('open');
    }
    if (rs.rawOutput) {
      renderProse(ui.proseEl, rs.rawOutput, true);
      ui.thinkWrap.classList.remove('open');
    }
    remoteStream = rs;
    if (sendBtn) {
      sendBtn.disabled = true;
      sendBtn.title = 'Another device is generating...';
    }
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
  }

  function _scheduleRemoteRender() {
    if (!remoteStream || remoteStream.rafId) return;
    remoteStream.rafId = requestAnimationFrame(() => {
      if (!remoteStream) return;
      remoteStream.rafId = 0;
      const wasAtBottom = (window.innerHeight + window.scrollY) >= (document.documentElement.scrollHeight - 140);
      if (remoteStream.dirty) {
        remoteStream.dirty = false;
        renderProse(remoteStream.ui.proseEl, remoteStream.rawOutput, true);
      }
      if (wasAtBottom) {
        window.scrollTo({ top: document.body.scrollHeight, behavior: 'auto' });
      }
    });
  }

  function _handleRemoteGenEvent(chatId, ev) {
    if (!remoteStream || remoteStream.chatId !== chatId || !ev) return;
    const rs = remoteStream;
    const ui = rs.ui;
    const t = ev.type;

    if (t === 'prefill') {
      ui.thinkLabel.textContent = rs.thinkLevel === 'off' ? 'Generating...' : 'Thinking (live)...';
    } else if (t === 'tool_call') {
      rs.toolStartTime = performance.now();
      rs.thoughtNode = null;
      if (ev.name === 'read_skill') {
        const sName = ev.args?.name || 'skill';
        ui.thinkWrap.style.display = '';
        ui.thinkBody.appendChild(ui.createSkillUsedEl(sName));
        rs.lastToolPill = null;
      } else {
        const rawArg = ev.args?.command || ev.args?.code || ev.args?.prompt || ev.args?.query || ev.args?.url || ev.args?.question || '';
        const pill = ui.createToolPillEl({ name: ev.name, arg: rawArg });
        ui.timelineEl.appendChild(pill);
        rs.lastToolPill = pill;
      }
      if (ev.name === 'generate_image' || ev.name === 'edit_image') {
        ui.timelineEl.appendChild(ui.imgGenCard);
        ui.imgGenCard.style.display = '';
        ui.imgGenPhase.textContent = ev.name === 'edit_image' ? 'Starting image edit...' : 'Starting image generation...';
        ui.imgGenPct.textContent = '0%';
        ui.imgGenBar.style.width = '0%';
        ui.imgGenPreview.style.display = 'none';
        ui.imgGenPreview.removeAttribute('src');
        ui.imgGenElapsed.textContent = 'Elapsed: 0.0s';
        ui.imgGenEta.textContent = 'Estimating...';
      }
      window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
    } else if (t === 'tool_progress' && ev.data) {
      const d = ev.data;
      if (d.kind === 'stream_text') {
        if (rs.lastToolPill && typeof rs.lastToolPill.updateToolStream === 'function') {
          rs.lastToolPill.updateToolStream(d.phase || 'Streaming...', d.text || '');
        }
        return;
      }
      ui.imgGenCard.style.display = '';
      const pct = Math.max(0, Math.min(100, Number(d.pct ?? 0)));
      const stepLabel = (d.step && d.total_steps) ? ` (step ${d.step}/${d.total_steps})` : '';
      ui.imgGenPhase.textContent = `${d.phase || 'Working...'}${stepLabel}`;
      ui.imgGenPct.textContent = `${Math.round(pct)}%`;
      ui.imgGenBar.style.width = `${pct}%`;
      if (typeof d.elapsed_s === 'number') {
        ui.imgGenElapsed.textContent = `Elapsed: ${d.elapsed_s.toFixed(1)}s`;
      }
      if (typeof d.eta_s === 'number' && d.eta_s > 0) {
        ui.imgGenEta.textContent = `~${d.eta_s.toFixed(1)}s left`;
      } else if (pct >= 100) {
        ui.imgGenEta.textContent = 'Finishing...';
      } else {
        ui.imgGenEta.textContent = 'Estimating...';
      }
      if (d.preview) {
        ui.imgGenPreview.src = d.preview;
        ui.imgGenPreview.style.display = 'block';
      }
    } else if (t === 'terminal_approval') {
      showTerminalApproval(ev.id, ev.command, ev.cwd, ev.kind);
    } else if (t === 'terminal_approval_resolved') {
      hideTerminalApproval(ev.id);
    } else if (t === 'tool_result') {
      if (ev.name !== 'read_skill' && rs.lastToolPill) {
        const durStr = rs.toolStartTime ? `${((performance.now() - rs.toolStartTime) / 1000).toFixed(1)}s` : '';
        const prevStr = String(ev.preview || '').trim();
        if (typeof rs.lastToolPill.updateToolResult === 'function') {
          rs.lastToolPill.updateToolResult(!!ev.ok, durStr, prevStr);
        }
        ui.thinkWrap.style.display = '';
        ui.thinkBody.appendChild(rs.lastToolPill);
        rs.lastToolPill = null;
      }
      if (ev.name === 'generate_image' || ev.name === 'edit_image') {
        ui.imgGenCard.style.display = 'none';
      }
    } else if (t === 'token') {
      const piece = ev.text || '';
      if (!piece) return;
      if (ev.channel === 'thought') {
        ui.thinkWrap.style.display = '';
        if (!rs.rawOutput) ui.thinkWrap.classList.add('open');
        const wasThinkBottom = ui.thinkBody.scrollHeight - ui.thinkBody.scrollTop - ui.thinkBody.clientHeight < 60;
        if (!rs.thoughtNode) {
          rs.thoughtNode = document.createElement('span');
          rs.thoughtNode.className = 'think-seg-text';
          ui.thinkBody.appendChild(rs.thoughtNode);
        }
        rs.rawThought += piece;
        rs.thoughtNode.textContent += piece;
        if (wasThinkBottom) ui.thinkBody.scrollTop = ui.thinkBody.scrollHeight;
      } else if (ev.channel === 'output') {
        if (!rs.rawOutput) {
          ui.thinkWrap.classList.remove('open', 'streaming');
          if (rs.rawThought) ui.thinkLabel.textContent = 'Thought trace';
          else if (ui.thinkBody.children.length === 0) ui.thinkWrap.style.display = 'none';
        }
        rs.rawOutput += piece;
        rs.dirty = true;
        _scheduleRemoteRender();
      }
    } else if (t === 'done') {
      rs.dirty = false;
      renderProse(ui.proseEl, rs.rawOutput, false);
      if (typeof ev.kv_pos === 'number') state.kvPos = ev.kv_pos;
      const metrics = {
        decodeTps: Number(ev.decode_tps || 0),
        peakTps: Number(ev.peak_tps || 0),
        prefillTps: Number(ev.prefill_tps || 0),
        prefillTokens: Number(ev.prefill_tokens || 0),
        outputTokens: Number(ev.output_tokens || 0),
        thoughtTokens: Number(ev.thought_tokens || 0),
        decodeMs: Number(ev.decode_ms || 0),
        toolMs: Number(ev.tool_ms || 0),
        toolCalls: Number(ev.tool_calls || 0),
        wallMs: Number(ev.wall_ms || 0)
      };
      if (metrics.decodeTps > 0) {
        renderTurnTelemetry(ui.speedWhisper, metrics, `${metrics.decodeTps.toFixed(1)} tok/s`);
      }
      _clearRemoteStream();
    }
  }

  function initLiveSync() {
    if (typeof EventSource === 'undefined') return;
    if (syncSource) {
      try { syncSource.close(); } catch (_) {}
    }
    syncSource = new EventSource(`/api/events?client_id=${encodeURIComponent(SYNC_CLIENT_ID)}`);
    syncSource.onmessage = (msg) => {
      let ev;
      try { ev = JSON.parse(msg.data); } catch (_) { return; }
      if (!ev || !ev.type) return;

      if (ev.type === 'sync_connected') {
        const ag = ev.active_gen;
        if (ag && ag.chat_id && ag.client_id !== SYNC_CLIENT_ID) {
          _beginRemoteStream(ag.chat_id, ag.user_text, ag.think_level, ag.images, ag.thought, ag.output);
        }
      } else if (ev.type === 'live_start') {
        if (ev.chat_id) {
          _beginRemoteStream(ev.chat_id, ev.user_text, ev.think_level, ev.images);
        }
      } else if (ev.type === 'live_ev') {
        _handleRemoteGenEvent(ev.chat_id, ev.ev);
      } else if (ev.type === 'terminal_approval_resolved') {
        hideTerminalApproval(ev.id);
      } else if (ev.type === 'live_end') {
        if (remoteStream && remoteStream.chatId === ev.chat_id) {
          _clearRemoteStream();
        }
      } else if (ev.type === 'chat_updated') {
        refreshHistoryList();
        const isEmptyLanding = (state.chatTurns.length === 0 && mainStage.classList.contains('is-empty'));
        if (!state.busy && !remoteStream && (state.chatId === ev.chat_id || isEmptyLanding)) {
          loadChatById(ev.chat_id, isEmptyLanding, true);
        }
      } else if (ev.type === 'chat_deleted') {
        refreshHistoryList();
        if (state.chatId === ev.chat_id && !state.busy) {
          _clearRemoteStream();
          startNewChat(true);
        }
      } else if (ev.type === 'settings_updated') {
        fetch('/api/settings').then(r => r.json()).then(remote => {
          if (remote && typeof remote === 'object' && Object.keys(remote).length > 0) {
            settings = {
              ...settings,
              systemPrompt: typeof remote.systemPrompt === 'string' ? remote.systemPrompt : settings.systemPrompt,
              maxTokens: Number.isFinite(Number(remote.maxTokens)) ? Math.max(512, Math.min(4096, Number(remote.maxTokens))) : settings.maxTokens,
              tempMode: remote.tempMode === 'custom' ? 'custom' : settings.tempMode,
              customTemp: Number.isFinite(Number(remote.customTemp)) ? Math.max(0, Math.min(1.2, Number(remote.customTemp))) : settings.customTemp
            };
            try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (_) {}
          }
        }).catch(() => {});
      }
    };
  }

  function initUiPolish() {
    const fmtBytes = b => {
      const n = Number(b || 0);
      if (n < 1024) return `${n} B`;
      if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
      if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
      return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    };

    async function refreshStorageStats() {
      try {
        const st = await fetch('/api/storage').then(r => r.json());
        if (!st || !st.ok) return;
        const setTxt = (id, v) => { const el = $(id); if (el) el.textContent = v; };
        setTxt('storageTotalMeta', `${st.total_files} files · ${fmtBytes(st.total_bytes)}`);
        setTxt('stChats', `${st.chats.count} · ${fmtBytes(st.chats.bytes)}`);
        setTxt('stWeb', `${st.uploads_web.count} · ${fmtBytes(st.uploads_web.bytes)}`);
        setTxt('stDiscord', `${st.uploads_discord.count} · ${fmtBytes(st.uploads_discord.bytes)}`);
        setTxt('stGenImg', `${st.generated_images.count} · ${fmtBytes(st.generated_images.bytes)}`);
        setTxt('stPlots', `${st.generated_plots.count} · ${fmtBytes(st.generated_plots.bytes)}`);
      } catch (_) {}
    }

    const tabsWrap = $('settingsTabs');
    if (tabsWrap) {
      tabsWrap.addEventListener('click', ev => {
        const btn = ev.target.closest('.win-tab');
        if (!btn) return;
        const tab = btn.getAttribute('data-tab');
        tabsWrap.querySelectorAll('.win-tab').forEach(b => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-selected', on ? 'true' : 'false');
        });
        settingsDialog.querySelectorAll('.win-tab-pane').forEach(p => {
          p.classList.toggle('active', p.getAttribute('data-pane') === tab);
        });
        if (tab === 'storage') refreshStorageStats();
      });
    }

    async function runStorageCleanup(target, btnEl) {
      const hint = $('storageStatusHint');
      if (btnEl) btnEl.disabled = true;
      try {
        const res = await fetch('/api/storage/cleanup', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ target })
        }).then(r => r.json());
        if (hint && res && res.ok) {
          hint.textContent = res.removed > 0
            ? `Cleaned ${res.removed} file(s), freed ${fmtBytes(res.freed_bytes)}.`
            : 'Already spotless — nothing to clean.';
        }
        await refreshStorageStats();
      } catch (_) {
        if (hint) hint.textContent = 'Cleanup failed.';
      } finally {
        if (btnEl) btnEl.disabled = false;
      }
    }

    if ($('btnCleanOrphans')) $('btnCleanOrphans').addEventListener('click', e => runStorageCleanup('orphans', e.currentTarget));
    if ($('btnCleanPlots')) $('btnCleanPlots').addEventListener('click', e => runStorageCleanup('plots', e.currentTarget));

    // Sync mobile backdrop with all floating windows
    const winBackdrop = $('windowBackdrop');
    const allWins = [themesDialog, settingsDialog, toolsDialog, discordDialog].filter(Boolean);
    const syncBackdrop = () => {
      if (!winBackdrop) return;
      const anyOpen = allWins.some(w => w.classList.contains('open'));
      const isNarrow = window.innerWidth <= 680;
      winBackdrop.classList.toggle('open', anyOpen && isNarrow);
    };
    if (typeof MutationObserver !== 'undefined') {
      const mo = new MutationObserver(syncBackdrop);
      allWins.forEach(w => mo.observe(w, { attributes: true, attributeFilter: ['class'] }));
    }
    window.addEventListener('resize', syncBackdrop);
    if (winBackdrop) {
      winBackdrop.addEventListener('click', () => {
        allWins.forEach(w => w.classList.remove('open'));
        syncBackdrop();
      });
    }
  }

  window.FlintApp = {
    openLightbox,
    async attachMediaUrl(url, name) {
      try {
        const resp = await fetch(url);
        const blob = await resp.blob();
        const file = new File([blob], name || 'image.png', { type: blob.type || 'image/png' });
        handleImageFiles([file]);
      } catch (_) {}
    },
    async jumpToChatMedia(chatId, url, fname) {
      if (!chatId) return;
      if (state.chatId !== chatId || thread.children.length === 0) {
        await loadChatById(chatId, true, false);
      }
      const needle = fname || (url ? url.split('/').pop() : '');
      const findAndScroll = () => {
        let targetTurn = null;
        if (needle) {
          const imgs = thread.querySelectorAll('img');
          for (const img of imgs) {
            const src = img.getAttribute('src') || '';
            if (src.includes(needle)) {
              targetTurn = img.closest('.turn');
              break;
            }
          }
        }
        if (!targetTurn) targetTurn = thread.lastElementChild;
        if (targetTurn) {
          targetTurn.scrollIntoView({ behavior: 'smooth', block: 'center' });
          targetTurn.classList.remove('jump-flash');
          void targetTurn.offsetWidth;
          targetTurn.classList.add('jump-flash');
        }
      };
      requestAnimationFrame(() => setTimeout(findAndScroll, 60));
    }
  };

  fetch('/api/status').then(r => r.json()).then(st => {
    if (st.max_ctx || st.n_ctx) state.kvMax = st.max_ctx || st.n_ctx;
  }).catch(() => {}).finally(() => {
    initUiPolish();
    routeFromUrl();
    initLiveSync();
  });
})();
