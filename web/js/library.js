(() => {
  const overlay = document.getElementById('libraryOverlay');
  const grid = document.getElementById('libraryGrid');
  const countEl = document.getElementById('libraryCount');
  const tabsWrap = document.getElementById('libraryTabs');
  const btnOpen = document.getElementById('btnLibrary');
  const btnClose = document.getElementById('btnCloseLibrary');
  if (!overlay || !grid || !btnOpen) return;

  let allItems = [];
  let activeCat = 'all';

  const CAT_LABEL = {
    generated: 'Generated',
    web: 'Upload',
    discord: 'Discord',
    plots: 'Plot'
  };

  function setOpen(open) {
    overlay.classList.toggle('open', open);
    overlay.setAttribute('aria-hidden', open ? 'false' : 'true');
    if (open) loadLibrary();
  }

  async function loadLibrary() {
    grid.innerHTML = '<div class="lib-empty">Loading media...</div>';
    try {
      const res = await fetch('/api/library').then(r => r.json());
      allItems = Array.isArray(res?.items) ? res.items : [];
      renderGrid();
    } catch (_) {
      grid.innerHTML = '<div class="lib-empty">Could not load media library.</div>';
    }
  }

  function renderGrid() {
    const filtered = activeCat === 'all'
      ? allItems
      : allItems.filter(it => it.category === activeCat);
    if (countEl) countEl.textContent = String(filtered.length);
    grid.innerHTML = '';

    if (filtered.length === 0) {
      grid.innerHTML = '<div class="lib-empty">No media in this category yet.</div>';
      return;
    }

    const frag = document.createDocumentFragment();
    for (const it of filtered) {
      const card = document.createElement('div');
      card.className = 'lib-card';

      const img = document.createElement('img');
      img.src = it.url;
      img.alt = it.name;
      img.loading = 'lazy';
      img.decoding = 'async';

      const ov = document.createElement('div');
      ov.className = 'lib-overlay';

      const top = document.createElement('div');
      top.className = 'lib-top';

      const badge = document.createElement('span');
      badge.className = 'lib-badge';
      badge.textContent = CAT_LABEL[it.category] || it.category;

      const actions = document.createElement('div');
      actions.className = 'lib-actions';

      const attachBtn = document.createElement('button');
      attachBtn.type = 'button';
      attachBtn.className = 'lib-btn';
      attachBtn.title = 'Attach to chat';
      attachBtn.textContent = '+';
      attachBtn.addEventListener('click', ev => {
        ev.stopPropagation();
        setOpen(false);
        window.FlintApp?.attachMediaUrl?.(it.url, it.name);
      });

      const dlBtn = document.createElement('a');
      dlBtn.className = 'lib-btn';
      dlBtn.href = it.url;
      dlBtn.download = it.name;
      dlBtn.title = 'Download';
      dlBtn.textContent = '↓';
      dlBtn.addEventListener('click', ev => ev.stopPropagation());

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'lib-btn danger';
      delBtn.title = 'Delete file';
      delBtn.textContent = '×';
      delBtn.addEventListener('click', async ev => {
        ev.stopPropagation();
        try {
          const r = await fetch('/api/library', {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: it.url })
          }).then(x => x.json());
          if (r && r.ok) {
            allItems = allItems.filter(x => x.url !== it.url);
            renderGrid();
          }
        } catch (_) {}
      });

      actions.append(attachBtn, dlBtn, delBtn);
      top.append(badge, actions);

      const bottom = document.createElement('div');
      bottom.className = 'lib-bottom';

      if (it.chat_id) {
        const jumpBtn = document.createElement('button');
        jumpBtn.type = 'button';
        jumpBtn.className = 'lib-btn lib-jump';
        jumpBtn.title = `Jump to message in "${it.chat_title || 'Conversation'}"`;
        jumpBtn.textContent = `↗ ${it.chat_title || 'Go to message'}`;
        jumpBtn.addEventListener('click', ev => {
          ev.stopPropagation();
          setOpen(false);
          window.FlintApp?.jumpToChatMedia?.(it.chat_id, it.url, it.name);
        });
        bottom.appendChild(jumpBtn);
      }

      ov.append(top, bottom);
      card.append(img, ov);

      card.addEventListener('click', () => {
        const cap = it.chat_title ? `${it.name} · ${it.chat_title}` : it.name;
        window.FlintApp?.openLightbox?.(it.url, cap, img);
      });

      frag.appendChild(card);
    }
    grid.appendChild(frag);
  }

  btnOpen.addEventListener('click', () => setOpen(true));
  if (btnClose) btnClose.addEventListener('click', () => setOpen(false));
  overlay.addEventListener('click', ev => {
    if (ev.target === overlay) setOpen(false);
  });
  document.addEventListener('keydown', ev => {
    if (ev.key === 'Escape' && overlay.classList.contains('open')) {
      setOpen(false);
    }
  });

  if (tabsWrap) {
    tabsWrap.addEventListener('click', ev => {
      const btn = ev.target.closest('.win-tab');
      if (!btn) return;
      activeCat = btn.getAttribute('data-cat') || 'all';
      tabsWrap.querySelectorAll('.win-tab').forEach(b => b.classList.toggle('active', b === btn));
      renderGrid();
    });
  }
})();
