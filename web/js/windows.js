(() => {
  'use strict';

  // Movable floating windows + mobile bottom-sheet backdrop manager
  let topWindowZ = 60;

  function bringToFront(dialogEl) {
    if (!dialogEl) return;
    dialogEl.style.zIndex = String(++topWindowZ);
  }

  function clampWindowPosition(dialogEl) {
    if (!dialogEl || !dialogEl.classList.contains('open')) return;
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

  window.FlintWindows = {
    bringToFront,
    clampWindowPosition,
    setupMovableWindow,
  };
})();
