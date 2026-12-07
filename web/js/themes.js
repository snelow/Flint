(() => {
  const STORAGE_KEY = 'flint_theme_v2';

  const DEFAULT_THEME = {
    fontFamily: 'editorial',
    fontSize: 15,
    chatWidth: 740,
    density: 'cozy',
    accentColor: '#ffffff',
    bgColor: '#000000',
    bgAnimation: 'none'
  };

  const DENSITY_PRESETS = [
    { id: 'compact', label: 'Compact' },
    { id: 'cozy', label: 'Cozy' },
    { id: 'airy', label: 'Airy' }
  ];

  const THEME_PRESETS = [
    { id: 'oled-mono', name: 'OLED Mono', bgColor: '#000000', accentColor: '#ffffff' },
    { id: 'warm-paper', name: 'Warm Paper', bgColor: '#f5f3ef', accentColor: '#ff5500' },
    { id: 'tokyo-night', name: 'Tokyo Night', bgColor: '#0b101b', accentColor: '#8b5cf6' },
    { id: 'emerald', name: 'Emerald', bgColor: '#08100d', accentColor: '#10b981' },
    { id: 'rose-noir', name: 'Rose Noir', bgColor: '#131110', accentColor: '#f43f5e' }
  ];

  const FONT_PRESETS = [
    {
      id: 'editorial',
      label: 'Editorial',
      stack: "'Newsreader', Georgia, Cambria, 'Times New Roman', serif"
    },
    {
      id: 'sans',
      label: 'Sans',
      stack: "'Inter', system-ui, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    },
    {
      id: 'mono',
      label: 'Mono',
      stack: "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    },
    {
      id: 'system',
      label: 'System',
      stack: "system-ui, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    }
  ];

  const ACCENT_PRESETS = [
    { name: 'Pure White', hex: '#ffffff' },
    { name: 'Flint Ember', hex: '#ff5500' },
    { name: 'Crimson Rose', hex: '#f43f5e' },
    { name: 'Cobalt Blue', hex: '#3b82f6' },
    { name: 'Emerald Mint', hex: '#10b981' },
    { name: 'Royal Violet', hex: '#8b5cf6' },
    { name: 'Amber Gold', hex: '#f59e0b' },
    { name: 'Ink Slate', hex: '#475569' }
  ];

  const BG_PRESETS = [
    { id: 'paper', name: 'Warm Paper', hex: '#f5f3ef' },
    { id: 'alabaster', name: 'Alabaster', hex: '#fafafa' },
    { id: 'obsidian', name: 'Obsidian', hex: '#0d0e11' },
    { id: 'espresso', name: 'Espresso', hex: '#131110' },
    { id: 'graphite', name: 'Graphite', hex: '#18191d' },
    { id: 'slate', name: 'Midnight', hex: '#0b101b' },
    { id: 'abyssal', name: 'Abyssal', hex: '#070c14' },
    { id: 'forest', name: 'Forest', hex: '#08100d' },
    { id: 'oled', name: 'OLED', hex: '#000000' }
  ];

  const BG_ANIM_PRESETS = [
    { id: 'none', label: 'None' },
    { id: 'telemetry-pulse', label: 'Telemetry Pulse' },
    { id: 'dot-radar', label: 'Dot Radar' },
    { id: 'constellation', label: 'Constellation' },
    { id: 'flow-field', label: 'Flow Field' },
    { id: 'fluid', label: 'Fluid' },
    { id: 'kv-matrix', label: 'KV Matrix' },
    { id: 'token-stream', label: 'Token Stream' }
  ];

  function normalizeBgAnim(val) {
    return BG_ANIM_PRESETS.some(p => p.id === val) ? val : DEFAULT_THEME.bgAnimation;
  }

  function normalizeDensity(val) {
    return DENSITY_PRESETS.some(p => p.id === val) ? val : DEFAULT_THEME.density;
  }

  function normalizeHex(hex, fallback) {
    if (typeof hex !== 'string') return fallback;
    const clean = hex.trim();
    return /^#[0-9a-fA-F]{6}$/.test(clean) ? clean.toLowerCase() : fallback;
  }

  function clampFontSize(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return DEFAULT_THEME.fontSize;
    return Math.max(15, Math.min(21, Math.round(n)));
  }

  function clampChatWidth(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return DEFAULT_THEME.chatWidth;
    return Math.max(600, Math.min(1200, Math.round(n / 10) * 10));
  }

  function hexToRgb(hex) {
    const h = normalizeHex(hex, DEFAULT_THEME.bgColor).slice(1);
    return {
      r: parseInt(h.slice(0, 2), 16),
      g: parseInt(h.slice(2, 4), 16),
      b: parseInt(h.slice(4, 6), 16)
    };
  }

  function rgbToHex({ r, g, b }) {
    const c = v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
    return `#${c(r)}${c(g)}${c(b)}`;
  }

  function mixRgb(a, b, t) {
    return {
      r: a.r + (b.r - a.r) * t,
      g: a.g + (b.g - a.g) * t,
      b: a.b + (b.b - a.b) * t
    };
  }

  function relLuminance({ r, g, b }) {
    const lin = c => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  }

  function load() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      return {
        fontFamily: FONT_PRESETS.some(f => f.id === saved.fontFamily) ? saved.fontFamily : DEFAULT_THEME.fontFamily,
        fontSize: clampFontSize(saved.fontSize),
        chatWidth: clampChatWidth(saved.chatWidth),
        density: normalizeDensity(saved.density),
        accentColor: normalizeHex(saved.accentColor, DEFAULT_THEME.accentColor),
        bgColor: normalizeHex(saved.bgColor, DEFAULT_THEME.bgColor),
        bgAnimation: normalizeBgAnim(saved.bgAnimation)
      };
    } catch (_) {
      return { ...DEFAULT_THEME };
    }
  }

  let current = load();

  function save(theme) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(theme));
    } catch (_) {}
  }

  function applyCssVars(theme) {
    const root = document.documentElement;
    const set = (k, v) => root.style.setProperty(k, v);

    const fontSize = clampFontSize(theme.fontSize);
    const chatWidth = clampChatWidth(theme.chatWidth);
    set('--font-sans', "'Flint Google Sans Text', 'Flint Google Sans', 'Flint Noto Sans', 'Noto Sans', sans-serif");
    set('--ui-sans', "'Flint Google Sans', 'Flint Google Sans Text', 'Flint Noto Sans', 'Noto Sans', sans-serif");
    set('--mono', "'Flint Google Sans Mono', 'Flint Noto Sans Mono', 'Noto Sans Mono', monospace");
    set('--font-size-base', `${fontSize}px`);
    set('--chat-width', `${chatWidth}px`);

    const bgRgb = hexToRgb(theme.bgColor);
    const acRgb = hexToRgb(theme.accentColor);
    const bgLum = relLuminance(bgRgb);
    const acLum = relLuminance(acRgb);
    const isLight = bgLum > 0.45;
    const white = { r: 255, g: 255, b: 255 };
    const black = { r: 0, g: 0, b: 0 };

    set('--bg', theme.bgColor);
    set('--bg-fade', `rgba(${bgRgb.r}, ${bgRgb.g}, ${bgRgb.b}, 0)`);
    set('--bg-dock-veil', `rgba(${bgRgb.r}, ${bgRgb.g}, ${bgRgb.b}, ${isLight ? 0.45 : 0.48})`);
    set('--topbar-bg', 'transparent');
    set('--ambient-glow-a', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.065 : 0.075})`);
    set('--ambient-glow-b', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.035 : 0.042})`);
    set('--ambient-glow-c', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.014 : 0.016})`);
    set('--ambient-glow-zero', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, 0)`);
    set('--glass-blur', 'blur(24px)');

    if (isLight) {
      set('--glass-surface', 'rgba(255, 255, 255, 0.52)');
      set('--glass-elevated', 'rgba(255, 255, 255, 0.64)');
      set('--glass-composer', 'rgba(255, 255, 255, 0.56)');
      set('--glass-window', 'rgba(255, 255, 255, 0.54)');
      set('--glass-popover', 'rgba(255, 255, 255, 0.52)');
      set('--glass-dock', 'rgba(255, 255, 255, 0.52)');
      set('--glass-card', 'rgba(15, 20, 30, 0.04)');
      set('--glass-card-border', 'transparent');
      set('--glass-pill', 'rgba(15, 20, 30, 0.055)');
      set('--glass-pill-hover', 'rgba(15, 20, 30, 0.095)');
      set('--glass-active', 'rgba(15, 20, 30, 0.12)');
      set('--glass-active-border', 'transparent');
      set('--glass-well', 'rgba(15, 20, 30, 0.06)');
      set('--glass-track', 'rgba(15, 20, 30, 0.12)');
      set('--glass-thumb', '#ffffff');
      set('--scrollbar-thumb', 'rgba(15, 20, 30, 0.16)');
      set('--scrollbar-thumb-hover', 'rgba(15, 20, 30, 0.28)');

      set('--bg-elevated', 'rgba(255, 255, 255, 0.64)');
      set('--bg-panel', 'rgba(255, 255, 255, 0.68)');
      set('--bg-titlebar', 'transparent');
      set('--bg-hover', 'rgba(15, 20, 30, 0.055)');
      set('--bg-code', 'rgba(255, 255, 255, 0.54)');
      set('--bg-code-hdr', 'rgba(15, 20, 30, 0.04)');
      set('--border', 'transparent');
      set('--border-strong', 'transparent');
      set('--border-focus', 'transparent');
      set('--think-border', 'rgba(15, 20, 30, 0.18)');
      set('--text', '#1a1c22');
      set('--text-strong', '#090a0d');
      set('--text-soft', '#525866');
      set('--text-muted', '#788090');
      set('--text-code', '#1f2430');
      set('--hl-keyword', '#cf222e');
      set('--hl-string', '#0a3069');
      set('--hl-number', '#0550ae');
      set('--hl-comment', '#6e7781');
      set('--hl-title', '#8250df');
      set('--hl-built_in', '#953800');
      set('--hl-attr', '#116329');
      set('--shadow-pill', '0 4px 16px rgba(15, 20, 30, 0.06)');
      set('--shadow-composer', '0 10px 32px rgba(15, 20, 30, 0.08)');
      set('--shadow-popover', '0 14px 36px rgba(15, 20, 30, 0.12)');
      set('--shadow-window', '0 20px 54px rgba(15, 20, 30, 0.14)');
      set('--backdrop-bg', 'rgba(15, 18, 25, 0.28)');
    } else {
      const liftRgb = mixRgb(bgRgb, white, bgLum < 0.008 ? 0.11 : 0.08);
      const lr = Math.round(liftRgb.r), lg = Math.round(liftRgb.g), lb = Math.round(liftRgb.b);

      set('--glass-surface', `rgba(${lr}, ${lg}, ${lb}, 0.52)`);
      set('--glass-elevated', `rgba(${lr}, ${lg}, ${lb}, 0.60)`);
      set('--glass-composer', `rgba(${lr}, ${lg}, ${lb}, 0.46)`);
      set('--glass-window', `rgba(${lr}, ${lg}, ${lb}, 0.46)`);
      set('--glass-popover', `rgba(${lr}, ${lg}, ${lb}, 0.42)`);
      set('--glass-dock', `rgba(${lr}, ${lg}, ${lb}, 0.44)`);
      set('--glass-card', 'rgba(255, 255, 255, 0.04)');
      set('--glass-card-border', 'transparent');
      set('--glass-pill', 'rgba(255, 255, 255, 0.06)');
      set('--glass-pill-hover', 'rgba(255, 255, 255, 0.11)');
      set('--glass-active', 'rgba(255, 255, 255, 0.15)');
      set('--glass-active-border', 'transparent');
      set('--glass-well', 'rgba(0, 0, 0, 0.24)');
      set('--glass-track', 'rgba(255, 255, 255, 0.12)');
      set('--glass-thumb', 'rgba(255, 255, 255, 0.16)');
      set('--scrollbar-thumb', 'rgba(255, 255, 255, 0.16)');
      set('--scrollbar-thumb-hover', 'rgba(255, 255, 255, 0.28)');

      set('--bg-elevated', `rgba(${lr}, ${lg}, ${lb}, 0.60)`);
      set('--bg-panel', `rgba(${lr}, ${lg}, ${lb}, 0.58)`);
      set('--bg-titlebar', 'transparent');
      set('--bg-hover', 'rgba(255, 255, 255, 0.08)');
      set('--bg-code', `rgba(${lr}, ${lg}, ${lb}, 0.48)`);
      set('--bg-code-hdr', 'rgba(255, 255, 255, 0.04)');
      set('--border', 'transparent');
      set('--border-strong', 'transparent');
      set('--border-focus', 'transparent');
      set('--think-border', 'rgba(255, 255, 255, 0.18)');
      set('--text', '#eceef2');
      set('--text-strong', '#ffffff');
      set('--text-soft', '#9aa2b1');
      set('--text-muted', '#676f7f');
      set('--text-code', '#dfe4ed');
      set('--hl-keyword', '#ff7b72');
      set('--hl-string', '#a5d6ff');
      set('--hl-number', '#79c0ff');
      set('--hl-comment', '#8b949e');
      set('--hl-title', '#d2a8ff');
      set('--hl-built_in', '#ffa657');
      set('--hl-attr', '#7ee787');
      set('--shadow-pill', '0 6px 20px rgba(0, 0, 0, 0.22)');
      set('--shadow-composer', '0 12px 36px rgba(0, 0, 0, 0.32)');
      set('--shadow-popover', '0 16px 42px rgba(0, 0, 0, 0.42)');
      set('--shadow-window', '0 24px 60px rgba(0, 0, 0, 0.45)');
      set('--backdrop-bg', 'rgba(0, 0, 0, 0.52)');
    }
    set('--accent', theme.accentColor);
    set('--accent-soft', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.12 : 0.15})`);
    set('--accent-border', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.35 : 0.38})`);
    set('--accent-fg', acLum > 0.55 ? '#0d0e11' : '#ffffff');

    let inkRgb = acRgb;
    if (isLight) {
      inkRgb = acLum > 0.45 ? mixRgb(acRgb, black, 0.45) : mixRgb(acRgb, black, 0.18);
    } else {
      inkRgb = acLum < 0.25 ? mixRgb(acRgb, white, 0.30) : mixRgb(acRgb, white, 0.18);
    }
    set('--accent-ink', rgbToHex(inkRgb));
    set('--send-bg', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.16 : 0.20})`);
    set('--send-bg-hover', `rgba(${acRgb.r}, ${acRgb.g}, ${acRgb.b}, ${isLight ? 0.24 : 0.28})`);
    set('--send-fg', rgbToHex(inkRgb));

    root.dataset.bgAnimation = theme.bgAnimation || 'none';
    root.dataset.density = normalizeDensity(theme.density);
  }

  function emitChange() {
    window.dispatchEvent(new CustomEvent('flint:themechange', { detail: { ...current } }));
  }

  function apply(patch) {
    if (patch && typeof patch === 'object') {
      current = {
        ...current,
        ...patch,
        fontSize: clampFontSize(patch.fontSize ?? current.fontSize),
        chatWidth: clampChatWidth(patch.chatWidth ?? current.chatWidth),
        density: normalizeDensity(patch.density ?? current.density),
        accentColor: normalizeHex(patch.accentColor ?? current.accentColor, DEFAULT_THEME.accentColor),
        bgColor: normalizeHex(patch.bgColor ?? current.bgColor, DEFAULT_THEME.bgColor),
        bgAnimation: normalizeBgAnim(patch.bgAnimation ?? current.bgAnimation)
      };
      save(current);
    }
    applyCssVars(current);
    syncControls();
    emitChange();
    return { ...current };
  }

  function reset() {
    current = { ...DEFAULT_THEME };
    save(current);
    applyCssVars(current);
    syncControls();
    emitChange();
    return { ...current };
  }

  function syncControls() {
    const fontGroup = document.getElementById('themeFontGrid');
    const fontSizeSlider = document.getElementById('themeFontSize');
    const fontSizeLabel = document.getElementById('themeFontSizeLabel');
    const chatWidthSlider = document.getElementById('themeChatWidth');
    const chatWidthLabel = document.getElementById('themeChatWidthLabel');
    const accentGrid = document.getElementById('themeAccentGrid');
    const bgGrid = document.getElementById('themeBgGrid');
    const customAccent = document.getElementById('customAccentInput');
    const customBg = document.getElementById('customBgInput');
    const accentLabel = document.getElementById('themeAccentHex');
    const bgLabel = document.getElementById('themeBgHex');
    const bgAnimGrid = document.getElementById('themeBgAnimGrid');
    const densityGrid = document.getElementById('themeDensityGrid');
    const presetGrid = document.getElementById('themePresetGrid');

    if (fontGroup) {
      fontGroup.querySelectorAll('[data-font]').forEach(el => {
        el.classList.toggle('selected', el.dataset.font === current.fontFamily);
      });
    }
    if (fontSizeSlider) fontSizeSlider.value = String(current.fontSize);
    if (fontSizeLabel) {
      fontSizeLabel.textContent = current.fontSize === 15
        ? '15px (Default)'
        : `${current.fontSize}px`;
    }
    if (chatWidthSlider) chatWidthSlider.value = String(current.chatWidth);
    if (chatWidthLabel) {
      chatWidthLabel.textContent = current.chatWidth === 740
        ? '740px (Default)'
        : `${current.chatWidth}px`;
    }
    if (accentGrid) {
      accentGrid.querySelectorAll('[data-accent]').forEach(el => {
        el.classList.toggle('selected', el.dataset.accent === current.accentColor);
      });
    }
    if (bgGrid) {
      bgGrid.querySelectorAll('[data-bg]').forEach(el => {
        el.classList.toggle('selected', el.dataset.bg === current.bgColor);
      });
    }
    if (customAccent) customAccent.value = current.accentColor;
    if (customBg) customBg.value = current.bgColor;
    if (accentLabel) accentLabel.textContent = current.accentColor.toUpperCase();
    if (bgLabel) bgLabel.textContent = current.bgColor.toUpperCase();
    if (bgAnimGrid) {
      bgAnimGrid.querySelectorAll('[data-bg-anim]').forEach(el => {
        el.classList.toggle('selected', el.dataset.bgAnim === current.bgAnimation);
      });
    }
    if (densityGrid) {
      densityGrid.querySelectorAll('[data-density]').forEach(el => {
        el.classList.toggle('selected', el.dataset.density === current.density);
      });
    }
    if (presetGrid) {
      presetGrid.querySelectorAll('[data-preset]').forEach(el => {
        const p = THEME_PRESETS.find(x => x.id === el.dataset.preset);
        const match = p && p.bgColor === current.bgColor && p.accentColor === current.accentColor;
        el.classList.toggle('selected', Boolean(match));
      });
    }
  }

  function mountControls() {
    const fontGroup = document.getElementById('themeFontGrid');
    const fontSizeSlider = document.getElementById('themeFontSize');
    const chatWidthSlider = document.getElementById('themeChatWidth');
    const accentGrid = document.getElementById('themeAccentGrid');
    const bgGrid = document.getElementById('themeBgGrid');
    const bgAnimGrid = document.getElementById('themeBgAnimGrid');
    const densityGrid = document.getElementById('themeDensityGrid');
    const presetGrid = document.getElementById('themePresetGrid');

    if (presetGrid) {
      presetGrid.innerHTML = THEME_PRESETS.map(p => `
        <button type="button" class="preset-pill" data-preset="${p.id}">
          <span class="preset-dots">
            <span class="preset-dot" style="background:${p.bgColor}"></span>
            <span class="preset-dot" style="background:${p.accentColor}"></span>
          </span>
          <span>${p.name}</span>
        </button>
      `).join('');
      presetGrid.addEventListener('click', e => {
        const btn = e.target.closest('[data-preset]');
        const p = btn && THEME_PRESETS.find(x => x.id === btn.dataset.preset);
        if (p) apply({ bgColor: p.bgColor, accentColor: p.accentColor });
      });
    }

    if (densityGrid) {
      densityGrid.innerHTML = DENSITY_PRESETS.map(d =>
        `<button type="button" class="seg-btn" data-density="${d.id}">${d.label}</button>`
      ).join('');
      densityGrid.addEventListener('click', e => {
        const btn = e.target.closest('[data-density]');
        if (btn) apply({ density: btn.dataset.density });
      });
    }

    if (fontGroup) {
      fontGroup.innerHTML = FONT_PRESETS.map(f =>
        `<button type="button" class="seg-btn" data-font="${f.id}">${f.label}</button>`
      ).join('');
      fontGroup.addEventListener('click', e => {
        const btn = e.target.closest('[data-font]');
        if (btn) apply({ fontFamily: btn.dataset.font });
      });
    }

    if (fontSizeSlider) {
      fontSizeSlider.addEventListener('input', e => {
        apply({ fontSize: parseInt(e.target.value, 10) || 15 });
      });
    }

    if (chatWidthSlider) {
      chatWidthSlider.addEventListener('input', e => {
        apply({ chatWidth: parseInt(e.target.value, 10) || 740 });
      });
    }

    if (accentGrid) {
      const swatches = ACCENT_PRESETS.map(a =>
        `<button type="button" class="accent-swatch" data-accent="${a.hex}" title="${a.name}" style="background:${a.hex}"></button>`
      ).join('');
      accentGrid.innerHTML = swatches + `
        <label class="color-well" title="Pick custom accent color">
          <input type="color" id="customAccentInput" value="${current.accentColor}" />
          <span>Custom</span>
        </label>
      `;
      accentGrid.addEventListener('click', e => {
        const sw = e.target.closest('[data-accent]');
        if (sw) apply({ accentColor: sw.dataset.accent });
      });
      document.getElementById('customAccentInput')?.addEventListener('input', e => {
        apply({ accentColor: e.target.value });
      });
    }

    if (bgGrid) {
      bgGrid.innerHTML = BG_PRESETS.map(b => `
        <button type="button" class="surface-opt" data-bg="${b.hex}">
          <span class="surface-chip" style="background:${b.hex}"></span>
          <span>${b.name}</span>
        </button>
      `).join('');
      bgGrid.addEventListener('click', e => {
        const opt = e.target.closest('[data-bg]');
        if (opt) apply({ bgColor: opt.dataset.bg });
      });
      document.getElementById('customBgInput')?.addEventListener('input', e => {
        apply({ bgColor: e.target.value });
      });
    }

    if (bgAnimGrid) {
      bgAnimGrid.innerHTML = BG_ANIM_PRESETS.map(a =>
        `<button type="button" class="anim-opt" data-bg-anim="${a.id}">${a.label}</button>`
      ).join('');
      bgAnimGrid.addEventListener('click', e => {
        const opt = e.target.closest('[data-bg-anim]');
        if (opt) apply({ bgAnimation: opt.dataset.bgAnim });
      });
    }

    document.getElementById('btnResetTheme')?.addEventListener('click', reset);
    syncControls();
  }

  applyCssVars(current);

  window.FlintTheme = {
    DEFAULT_THEME,
    FONT_PRESETS,
    ACCENT_PRESETS,
    BG_PRESETS,
    BG_ANIM_PRESETS,
    get: () => ({ ...current }),
    apply,
    reset,
    mountControls
  };
})();
