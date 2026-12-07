(() => {
  'use strict';

  // FLIP Shared-Element Lightbox + Click-to-Zoom, Drag-to-Pan & Wheel Zoom
  const $ = id => document.getElementById(id);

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

  function clampPan(px, py, sc) {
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

  function applyTransform(animate = true) {
    if (!lbImg || !lbEl) return;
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

  function resetOriginOpacity() {
    if (lbState.originEl) {
      lbState.originEl.style.opacity = '';
      lbState.originEl = null;
    }
  }

  function validOriginRect(el) {
    if (!el || !el.isConnected) return null;
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) return null;
    if (r.bottom < 0 || r.top > window.innerHeight || r.right < 0 || r.left > window.innerWidth) return null;
    return r;
  }

  function open(src, caption = '', originEl = null) {
    if (!src || !lbEl || !lbImg) return;
    if (lbState.closeTimer) {
      clearTimeout(lbState.closeTimer);
      lbState.closeTimer = null;
    }
    resetOriginOpacity();

    lbState.open = true;
    lbState.closing = false;
    lbState.scale = 1;
    lbState.panX = 0;
    lbState.panY = 0;
    lbState.originEl = (originEl instanceof Element) ? originEl : null;

    const fromRect = validOriginRect(lbState.originEl);
    if (lbCap) lbCap.textContent = caption || '';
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

  function close() {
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
      resetOriginOpacity();
    };

    const destRect = validOriginRect(lbState.originEl);
    if (destRect && lbImg) {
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
        const clamped = clampPan(lbState.startPanX + dx, lbState.startPanY + dy, lbState.scale);
        lbState.panX = clamped.x;
        lbState.panY = clamped.y;
        applyTransform(false);
      }
    });

    const endDrag = e => {
      if (!lbState.dragging) return;
      lbState.dragging = false;
      lbEl.classList.remove('dragging');
      try { lbImg.releasePointerCapture?.(e.pointerId); } catch (_) {}
      if (!lbState.moved && lbState.open) {
        if (lbState.scale <= 1.02) {
          const rect = lbImg.getBoundingClientRect();
          const cx = rect.left + rect.width / 2;
          const cy = rect.top + rect.height / 2;
          const targetScale = 2.25;
          const rawPanX = (cx - e.clientX) * (targetScale - 1);
          const rawPanY = (cy - e.clientY) * (targetScale - 1);
          const clamped = clampPan(rawPanX, rawPanY, targetScale);
          lbState.scale = targetScale;
          lbState.panX = clamped.x;
          lbState.panY = clamped.y;
          applyTransform(true);
        } else {
          lbState.scale = 1;
          lbState.panX = 0;
          lbState.panY = 0;
          applyTransform(true);
        }
      }
    };
    lbImg.addEventListener('pointerup', endDrag);
    lbImg.addEventListener('pointercancel', endDrag);
  }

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
      const clamped = clampPan(rawX, rawY, nextScale);
      lbState.scale = nextScale;
      lbState.panX = clamped.x;
      lbState.panY = clamped.y;
    }
    applyTransform(false);
  }, { passive: false });

  $('btnCloseLightbox')?.addEventListener('click', close);
  lbEl?.addEventListener('click', e => {
    if (e.target === lbEl || e.target.classList.contains('lightbox-frame')) close();
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && lbState.open) close();
  });

  window.FlintLightbox = {
    open,
    close,
    isOpen: () => lbState.open,
  };
})();
