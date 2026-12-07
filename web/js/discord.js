(() => {
  'use strict';

  // Discord bot configuration pop-out window
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const discordDialog = $('discordDialog');
  let discordWhitelist = [];
  let discordStatusTimer = null;
  let placeWindowFn = () => {};

  function renderWhitelist() {
    const listEl = $('discordWlList');
    const countEl = $('discordWlCount');
    if (!listEl || !countEl) return;
    countEl.textContent = `${discordWhitelist.length} user${discordWhitelist.length === 1 ? '' : 's'}`;
    listEl.innerHTML = '';
    if (!discordWhitelist.length) {
      listEl.innerHTML = '<div class="discord-wl-empty">Only Main Owner can use the bot.</div>';
      return;
    }
    discordWhitelist.forEach((item, idx) => {
      const chip = document.createElement('div');
      chip.className = 'discord-wl-chip';
      const lbl = item.label ? `<strong>${esc(item.label)}</strong> · ` : '';
      chip.innerHTML = `<span>${lbl}<code>${esc(item.id)}</code></span><button type="button" class="discord-wl-rm" title="Remove">&times;</button>`;
      chip.querySelector('.discord-wl-rm').addEventListener('click', () => {
        discordWhitelist.splice(idx, 1);
        renderWhitelist();
      });
      listEl.appendChild(chip);
    });
  }

  function applyStatusUi(st) {
    const badge = $('discordStatusBadge');
    const sum = $('discordSummaryMeta');
    if (!badge || !sum) return;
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

  async function refreshConfig() {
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
      discordWhitelist = Array.isArray(cfg.whitelist)
        ? cfg.whitelist.map(x => ({ id: String(x.id || ''), label: String(x.label || '') })).filter(x => x.id)
        : [];
      renderWhitelist();
      applyStatusUi(cfg.status);
    } catch (_) {
      const sum = $('discordSummaryMeta');
      if (sum) sum.textContent = 'Unavailable';
    }
  }

  function setOpen(open) {
    if (!discordDialog) return;
    discordDialog.classList.toggle('open', open);
    if (discordStatusTimer) { clearInterval(discordStatusTimer); discordStatusTimer = null; }
    if (open) {
      refreshConfig();
      placeWindowFn();
      discordStatusTimer = setInterval(async () => {
        if (!discordDialog.classList.contains('open')) return;
        try {
          const r = await fetch('/api/discord/status');
          applyStatusUi(await r.json());
        } catch (_) {}
      }, 2500);
    }
  }

  function init(placeFn) {
    if (typeof placeFn === 'function') placeWindowFn = placeFn;
    $('btnOpenDiscordWindow')?.addEventListener('click', e => {
      e.stopPropagation();
      setOpen(true);
    });
    $('btnCloseDiscord')?.addEventListener('click', () => setOpen(false));
    $('btnCancelDiscord')?.addEventListener('click', () => setOpen(false));
    $('btnAddDiscordWl')?.addEventListener('click', () => {
      const uid = $('discordWlIdInput').value.replace(/\D+/g, '').trim();
      const lbl = $('discordWlLabelInput').value.trim().slice(0, 32);
      if (!uid) return;
      if (!discordWhitelist.some(x => x.id === uid)) {
        discordWhitelist.push({ id: uid, label: lbl });
        renderWhitelist();
      }
      $('discordWlIdInput').value = '';
      $('discordWlLabelInput').value = '';
    });
    $('btnSaveDiscord')?.addEventListener('click', async () => {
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
        applyStatusUi(out.status);
        $('discordBotToken').value = '';
        if (out.has_token) {
          $('discordBotToken').placeholder = `Saved (${out.token_masked})`;
          $('discordTokenMeta').textContent = 'Saved';
        }
        setTimeout(async () => {
          try {
            const sr = await fetch('/api/discord/status');
            applyStatusUi(await sr.json());
          } catch (_) {}
        }, 2000);
      } catch (err) {
        alert('Failed to save Discord config: ' + err.message);
      }
    });
    refreshConfig();
  }

  window.FlintDiscord = {
    init,
    setOpen,
    refreshConfig,
    applyStatusUi,
  };
})();
