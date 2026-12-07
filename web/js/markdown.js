(() => {
  function escapeHtml(s) {
    return String(s).replace(/[&<>"]/g, c => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;'
    }[c]));
  }

  function protectCodeSegments(src, stashCode) {
    const lines = src.split('\n');
    const outLines = [];
    let i = 0;

    while (i < lines.length) {
      const m = lines[i].match(/^[ \t]*(`{3,}|~{3,})(.*)$/);
      if (m) {
        const fence = m[1];
        const fChar = fence[0];
        const info = m[2] || '';
        const validBacktickInfo = fChar !== '`' || !info.includes('`');
        if (validBacktickInfo) {
          const closeRe = new RegExp(`^[ \\t]*${fChar}{${fence.length},}[ \\t]*$`);
          const blockLines = [lines[i]];
          let j = i + 1;
          while (j < lines.length) {
            blockLines.push(lines[j]);
            if (closeRe.test(lines[j])) {
              j++;
              break;
            }
            j++;
          }
          outLines.push(stashCode(blockLines.join('\n')));
          i = j;
          continue;
        }
      }
      outLines.push(lines[i]);
      i++;
    }

    // Protect inline code spans in linear time without crossing blank lines
    const text = outLines.join('\n');
    let res = '';
    let pos = 0;
    while (pos < text.length) {
      const tick = text.indexOf('`', pos);
      if (tick === -1) {
        res += text.slice(pos);
        break;
      }
      res += text.slice(pos, tick);
      let runEnd = tick;
      while (runEnd < text.length && text[runEnd] === '`') runEnd++;
      const tickCount = runEnd - tick;

      let search = runEnd;
      let matchEnd = -1;
      while (search < text.length) {
        const nextTick = text.indexOf('`', search);
        if (nextTick === -1) break;
        const blank = text.indexOf('\n\n', search);
        if (blank !== -1 && blank < nextTick) break;
        let closeEnd = nextTick;
        while (closeEnd < text.length && text[closeEnd] === '`') closeEnd++;
        if (closeEnd - nextTick === tickCount) {
          matchEnd = closeEnd;
          break;
        }
        search = closeEnd;
      }

      if (matchEnd !== -1) {
        res += stashCode(text.slice(tick, matchEnd));
        pos = matchEnd;
      } else {
        res += text.slice(tick, runEnd);
        pos = runEnd;
      }
    }
    return res;
  }

  function renderMathTex(tex, displayMode) {
    const clean = tex.trim();
    if (!clean) return escapeHtml(tex);
    const katexApi = window.katex;
    if (katexApi && typeof katexApi.renderToString === 'function') {
      try {
        return katexApi.renderToString(clean, {
          displayMode: Boolean(displayMode),
          throwOnError: false,
          strict: false
        });
      } catch (_) {}
    }
    return `<code class="inline">${escapeHtml(clean)}</code>`;
  }

  const WIDGET_LANGS = new Set(['widget', 'html-widget', 'html-preview', 'ui', 'svg']);
  let _widgetSeq = 0;
  const _widgetFrames = new Map();

  function _hashStr(s) {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0).toString(36);
  }

  function _b64EncodeUtf8(str) {
    try {
      const bytes = new TextEncoder().encode(str);
      let bin = '';
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      return btoa(bin);
    } catch (_) {
      return '';
    }
  }

  function _b64DecodeUtf8(b64) {
    try {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return new TextDecoder().decode(bytes);
    } catch (_) {
      return '';
    }
  }

  window.addEventListener('message', ev => {
    const d = ev.data;
    if (!d || d.type !== 'flint-widget-resize' || !d.id) return;
    const frame = _widgetFrames.get(d.id);
    if (!frame || !frame.isConnected) {
      _widgetFrames.delete(d.id);
      return;
    }
    const h = Math.max(64, Math.min(720, Math.ceil(Number(d.height || 160))));
    frame.style.height = `${h}px`;
  });

  function _isColorDark(col) {
    if (!col) return false;
    const m = col.match(/rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)/i);
    if (m) return (0.299 * +m[1] + 0.587 * +m[2] + 0.114 * +m[3]) < 140;
    const hex = col.replace('#', '').trim();
    if (hex.length === 3 || hex.length === 6) {
      const h = hex.length === 3 ? hex.split('').map(c => c + c).join('') : hex;
      const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
      return (0.299 * r + 0.587 * g + 0.114 * b) < 140;
    }
    return false;
  }

  function _buildWidgetSrcdoc(rawCode, widgetId, isSvg) {
    const cs = getComputedStyle(document.documentElement);
    const bodyCs = getComputedStyle(document.body);
    const rawText = cs.getPropertyValue('--text').trim() || bodyCs.color || '#18181b';
    // If the active theme's text color is dark, the UI is in a light theme (e.g. Warm Paper)
    const isLight = document.documentElement.getAttribute('data-theme') === 'light' || _isColorDark(rawText);
    const textCol = rawText || (isLight ? '#18181b' : '#e4e4e7');
    const textStrong = cs.getPropertyValue('--text-strong').trim() || (isLight ? '#09090b' : '#fafafa');
    const mutedCol = cs.getPropertyValue('--text-muted').trim() || (isLight ? '#52525b' : '#a1a1aa');
    const accentCol = cs.getPropertyValue('--accent').trim() || (isLight ? '#18181b' : '#e4e4e7');
    const surfaceCol = isLight ? 'rgba(15,20,30,0.035)' : 'rgba(255,255,255,0.04)';
    const surface2Col = isLight ? 'rgba(15,20,30,0.06)' : 'rgba(255,255,255,0.07)';
    const borderCol = isLight ? 'rgba(15,20,30,0.10)' : 'rgba(255,255,255,0.10)';
    const borderStrong = isLight ? 'rgba(15,20,30,0.18)' : 'rgba(255,255,255,0.18)';
    const bodyHtml = isSvg
      ? `<div style="display:flex;justify-content:center;align-items:center;padding:8px;">${rawCode}</div>`
      : rawCode;

    return `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root {
    --bg: transparent;
    --surface: ${surfaceCol};
    --surface-2: ${surface2Col};
    --border: ${borderCol};
    --border-strong: ${borderStrong};
    --text: ${textCol};
    --text-strong: ${textStrong};
    --muted: ${mutedCol};
    --accent: ${accentCol};
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --info: #60a5fa;
    --radius: 12px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color-scheme: ${isLight ? 'light' : 'dark'};
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: transparent;
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13.5px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }
  #flint-root {
    padding: 14px 16px;
    width: 100%;
  }
  svg { max-width: 100%; height: auto; }
  button, input, select {
    font-family: inherit;
    color: inherit;
  }
</style>
</head>
<body>
<div id="flint-root">${bodyHtml}</div>
<script>
(function(){
  var id = ${JSON.stringify(widgetId)};
  var root = document.getElementById('flint-root');
  var lastH = 0;
  function report(){
    var h = Math.max(root ? root.scrollHeight : 0, document.body ? document.body.scrollHeight : 0);
    if (h > 0 && Math.abs(h - lastH) > 1) {
      lastH = h;
      try { parent.postMessage({ type: 'flint-widget-resize', id: id, height: h + 4 }, '*'); } catch(e){}
    }
  }
  if (typeof ResizeObserver !== 'undefined' && root) {
    new ResizeObserver(report).observe(root);
  }
  window.addEventListener('load', report);
  setTimeout(report, 30);
  setTimeout(report, 180);
})();
<\/script>
</body>
</html>`;
  }

  function hydrateWidgets(container) {
    if (!container) return;
    const cards = container.querySelectorAll('.flint-widget-card');
    for (const card of cards) {
      if (card.dataset.hydrated === '1') continue;
      card.dataset.hydrated = '1';
      const stage = card.querySelector('.flint-widget-stage');
      const codeWrap = card.querySelector('.flint-widget-code');
      const toggleBtn = card.querySelector('.widget-toggle');
      const copyBtn = card.querySelector('.widget-copy');
      const rawCode = _b64DecodeUtf8(card.dataset.widgetB64 || '');
      const isSvg = card.dataset.widgetLang === 'svg';

      if (stage && !stage.querySelector('iframe')) {
        const wid = `fw_${++_widgetSeq}`;
        const iframe = document.createElement('iframe');
        iframe.className = 'flint-widget-frame';
        iframe.setAttribute('sandbox', 'allow-scripts');
        iframe.setAttribute('scrolling', 'no');
        iframe.style.height = '140px';
        iframe.dataset.widgetHash = card.dataset.widgetHash || '';
        _widgetFrames.set(wid, iframe);
        iframe.srcdoc = _buildWidgetSrcdoc(rawCode, wid, isSvg);
        stage.appendChild(iframe);
      }

      if (toggleBtn && stage && codeWrap) {
        toggleBtn.addEventListener('click', () => {
          const showingCode = codeWrap.style.display !== 'none';
          codeWrap.style.display = showingCode ? 'none' : 'block';
          stage.style.display = showingCode ? 'block' : 'none';
          toggleBtn.textContent = showingCode ? 'Code' : 'Preview';
        });
      }
      if (copyBtn) {
        copyBtn.addEventListener('click', () => {
          navigator.clipboard.writeText(rawCode);
          copyBtn.textContent = 'Copied';
          setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
        });
      }
    }
  }

  function renderProse(proseEl, raw, streaming = false) {
    if (!proseEl) return;
    // Preserve already-mounted widget iframes by content hash so streaming text below doesn't flicker them
    const preserved = new Map();
    proseEl.querySelectorAll('.flint-widget-card').forEach(card => {
      const h = card.dataset.widgetHash;
      const frame = card.querySelector('iframe.flint-widget-frame');
      if (h && frame) {
        if (!preserved.has(h)) preserved.set(h, []);
        preserved.get(h).push(frame);
      }
    });

    proseEl.innerHTML = renderMarkdown(raw, { streaming });

    if (preserved.size > 0) {
      proseEl.querySelectorAll('.flint-widget-card').forEach(card => {
        const h = card.dataset.widgetHash;
        const list = preserved.get(h);
        if (list && list.length > 0) {
          const frame = list.shift();
          const stage = card.querySelector('.flint-widget-stage');
          if (stage) stage.appendChild(frame);
        }
      });
    }
    hydrateWidgets(proseEl);
  }

  function buildRenderer() {
    const markedApi = window.marked;
    if (!markedApi || typeof markedApi.Renderer !== 'function') return null;

    const renderer = new markedApi.Renderer();

    renderer.code = function (code, infostring) {
      const rawLang = (infostring || '').trim().split(/\s+/)[0] || '';
      const langLow = rawLang.toLowerCase();
      const langLabel = rawLang || 'code';
      const clean = String(code || '').replace(/\n$/, '');
      const hljsApi = window.hljs;
      let highlighted = escapeHtml(clean);

      if (hljsApi && clean) {
        try {
          const hlLang = WIDGET_LANGS.has(langLow) ? 'xml' : rawLang;
          if (hlLang && typeof hljsApi.getLanguage === 'function' && hljsApi.getLanguage(hlLang)) {
            highlighted = hljsApi.highlight(clean, { language: hlLang, ignoreIllegals: true }).value;
          } else if (typeof hljsApi.highlightAuto === 'function') {
            highlighted = hljsApi.highlightAuto(clean).value;
          }
        } catch (_) {
          highlighted = escapeHtml(clean);
        }
      }

      const isVisualHtml = (langLow === 'html' && /<(style|div|section|main|article|table|svg|canvas|button|form|input|h[1-3])\b/i.test(clean));
      if (WIDGET_LANGS.has(langLow) || isVisualHtml) {
        const hash = _hashStr(clean);
        const b64 = _b64EncodeUtf8(clean);
        const badge = langLow === 'svg' ? 'SVG' : 'Interactive Widget';
        return `<div class="flint-widget-card" data-widget-hash="${hash}" data-widget-lang="${escapeHtml(langLow)}" data-widget-b64="${b64}"><div class="flint-widget-hdr"><span class="flint-widget-badge">${badge}</span><div class="flint-widget-btns"><button type="button" class="widget-toggle">Code</button><button type="button" class="widget-copy">Copy</button></div></div><div class="flint-widget-stage"></div><div class="flint-widget-code" style="display:none;"><pre><code class="hljs">${highlighted}</code></pre></div></div>`;
      }

      return `<div class="code-block"><div class="code-hdr"><span>${escapeHtml(langLabel)}</span><button type="button" class="code-copy" onclick="navigator.clipboard.writeText(this.closest('.code-block').querySelector('pre').innerText);this.textContent='Copied';setTimeout(()=>this.textContent='Copy',1200)">Copy</button></div><pre><code class="hljs">${highlighted}</code></pre></div>`;
    };

    renderer.codespan = function (text) {
      return `<code class="inline">${text}</code>`;
    };

    renderer.table = function (header, body) {
      const bodyHtml = body ? `<tbody>${body}</tbody>` : '';
      return `<div class="table-wrap"><table class="md-table"><thead>${header}</thead>${bodyHtml}</table></div>`;
    };

    renderer.html = function (html) {
      return escapeHtml(html);
    };

    const _isAudioUrl = (u) => typeof u === 'string' && /\/uploads\/[^?#]+\.(mp3|wav|ogg|m4a|flac|webm|opus)$/i.test(u.trim());
    const _renderAudioPlayer = (safeHref, label) =>
      `<div class="flint-audio-card"><audio controls preload="metadata" src="${safeHref}"></audio><a class="flint-audio-dl" href="${safeHref}" download>${escapeHtml(label || 'Download')}</a></div>`;

    renderer.image = function (href, title, text) {
      const safeHref = typeof href === 'string' && !/^\s*(javascript|data|vbscript):/i.test(href)
        ? escapeHtml(href)
        : '';
      if (_isAudioUrl(href)) {
        return _renderAudioPlayer(safeHref, 'Download');
      }
      const altAttr = text ? ` alt="${escapeHtml(text)}"` : ' alt=""';
      const titleAttr = title ? ` title="${escapeHtml(title)}"` : '';
      return `<img src="${safeHref}"${altAttr}${titleAttr}>`;
    };

    renderer.link = function (href, title, text) {
      const safeHref = typeof href === 'string' && !/^\s*(javascript|data|vbscript):/i.test(href)
        ? escapeHtml(href)
        : '#';
      if (_isAudioUrl(href)) {
        return _renderAudioPlayer(safeHref, 'Download');
      }
      const titleAttr = title ? ` title="${escapeHtml(title)}"` : '';
      const isExternal = /^https?:\/\//i.test(safeHref);
      const targetAttr = isExternal ? ' target="_blank" rel="noopener noreferrer"' : '';
      return `<a href="${safeHref}"${titleAttr}${targetAttr}>${text}</a>`;
    };

    return renderer;
  }

  let cachedRenderer = null;

  function renderInlineMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/`([^`\n]+)`/g, '<code class="inline">$1</code>');
    html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    return html;
  }

  function renderMarkdown(raw, opts = {}) {
    if (!raw) return '';
    let work = String(raw).replace(/\r\n?/g, '\n');

    // During live streaming, hide an unclosed ```widget / ```svg block behind a clean shimmer placeholder
    let unclosedWidget = false;
    if (opts && opts.streaming) {
      const m = work.match(/(^|\n)(`{3,})(widget|html-widget|html-preview|ui|svg|html)[^\n]*\n[\s\S]*$/i);
      if (m) {
        const fence = m[2];
        const bodyAfterOpen = m[0].slice(m[0].indexOf('\n', m[1].length) + 1);
        const closeRe = new RegExp(`(^|\\n)${fence}\\s*($|\\n)`);
        if (!closeRe.test(bodyAfterOpen)) {
          unclosedWidget = true;
          work = work.slice(0, m.index + m[1].length) + '\nFLINTWIDGETBUILDINGEND\n';
        }
      }
    }

    // 1. Protect code fences & inline code spans so math extraction ignores `$` / `\(` in code
    const codeTokens = [];
    const stashCode = snippet => {
      const idx = codeTokens.length;
      codeTokens.push(snippet);
      return `FLINTCODETOKEN${idx}END`;
    };
    work = protectCodeSegments(work, stashCode);

    // 2. Extract LaTeX display & inline math into alphanumeric placeholders
    const mathTokens = [];
    const stashMath = (tex, display) => {
      const idx = mathTokens.length;
      const raw = String(tex || '').trim();
      mathTokens.push({ html: renderMathTex(tex, display), raw, display });
      return `FLINTMATHTOKEN${idx}END`;
    };

    work = work.replace(/(^|[^\\])\$\$([\s\S]+?)(?<!\\)\$\$/g, (_, pre, body) =>
      pre + stashMath(body, true)
    );
    work = work.replace(/(^|[^\\])\\\[([\s\S]+?)\\\]/g, (_, pre, body) =>
      pre + stashMath(body, true)
    );
    work = work.replace(/(^|[^\\])\\\(([\s\S]+?)\\\)/g, (_, pre, body) =>
      pre + stashMath(body, false)
    );
    work = work.replace(/(^|[^\\$])\$(?!\s|\$)([^\n$]+?)(?<!\s|\\)\$(?!\d|\$)/g, (_, pre, body) =>
      pre + stashMath(body, false)
    );

    // 3. Restore code placeholders before Markdown parsing
    work = work.replace(/FLINTCODETOKEN(\d+)END/g, (_, idx) => codeTokens[Number(idx)] ?? '');

    // 4. Parse full GFM Markdown via offline Marked + Highlight.js
    const markedApi = window.marked;
    let html;
    if (markedApi && typeof markedApi.parse === 'function') {
      if (!cachedRenderer) cachedRenderer = buildRenderer();
      html = markedApi.parse(work, {
        renderer: cachedRenderer,
        gfm: true,
        breaks: true
      });
    } else {
      html = `<p>${renderInlineMarkdown(work).replace(/\n/g, '<br>')}</p>`;
    }

    // 5. Restore rendered KaTeX formulas (unwrapping lone display-math paragraphs)
    const renderMathBlock = entry => {
      const safeTex = escapeHtml(entry.raw);
      if (entry.display) {
        return `<div class="math-display"><div class="math-scroll">${entry.html}</div><button type="button" class="math-copy" data-tex="${safeTex}" title="Copy LaTeX" onclick="navigator.clipboard.writeText(this.dataset.tex);this.textContent='Copied';setTimeout(()=>this.textContent='Copy',1200)">Copy</button></div>`;
      }
      return `<span class="math-inline" data-tex="${safeTex}" title="Click to copy LaTeX" onclick="navigator.clipboard.writeText(this.dataset.tex);this.classList.add('copied');setTimeout(()=>this.classList.remove('copied'),900)">${entry.html}</span>`;
    };

    html = html.replace(/<p>\s*FLINTMATHTOKEN(\d+)END\s*<\/p>/g, (m, idx) => {
      const entry = mathTokens[Number(idx)];
      if (!entry) return m;
      return entry.display ? renderMathBlock(entry) : `<p>${renderMathBlock(entry)}</p>`;
    });
    html = html.replace(/FLINTMATHTOKEN(\d+)END/g, (m, idx) => {
      const entry = mathTokens[Number(idx)];
      if (!entry) return m;
      return renderMathBlock(entry);
    });

    if (unclosedWidget) {
      html = html.replace(
        /<p>\s*FLINTWIDGETBUILDINGEND\s*<\/p>|FLINTWIDGETBUILDINGEND/g,
        '<div class="widget-building"><span class="widget-building-dot"></span>Building interactive widget...</div>'
      );
    }

    return html;
  }

  window.FlintMarkdown = {
    escapeHtml,
    renderInlineMarkdown,
    renderMarkdown,
    renderProse,
    hydrateWidgets
  };
})();
