// Zero-dependency click-to-zoom image lightbox + Mermaid renderer for Chrono Starlight docs
function initChronoEnhancements() {
  // 1. Click-to-zoom lightbox on content images
  let dlg = document.querySelector('dialog.chrono-lightbox');
  if (!dlg) {
    dlg = document.createElement('dialog');
    dlg.className = 'chrono-lightbox';
    const big = document.createElement('img');
    big.alt = '';
    dlg.appendChild(big);
    dlg.addEventListener('click', () => dlg.close());
    document.body.appendChild(dlg);
  }
  const bigImg = dlg.querySelector('img');
  document.querySelectorAll('.sl-markdown-content img:not(.chrono-banner-logo)').forEach((img) => {
    if (img.dataset.zoomBound) return;
    img.dataset.zoomBound = '1';
    img.title = img.title || 'Click to zoom full-screen';
    img.addEventListener('click', () => {
      bigImg.src = img.currentSrc || img.src;
      bigImg.alt = img.alt || '';
      dlg.showModal();
    });
  });

  // 2. Render any ```mermaid code blocks cleanly
  const mermaidBlocks = Array.from(
    document.querySelectorAll('pre[data-language="mermaid"], code.language-mermaid')
  );
  if (mermaidBlocks.length > 0) {
    import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs')
      .then(({ default: mermaid }) => {
        const isDark = document.documentElement.dataset.theme === 'dark';
        mermaid.initialize({ startOnLoad: false, theme: isDark ? 'dark' : 'neutral' });
        mermaidBlocks.forEach((el) => {
          const pre = el.tagName === 'PRE' ? el : el.closest('pre');
          if (!pre || pre.dataset.mermaidDone) return;
          const wrap = pre.closest('.expressive-code') || pre;
          const div = document.createElement('div');
          div.className = 'mermaid';
          div.textContent = el.textContent || '';
          pre.dataset.mermaidDone = '1';
          wrap.replaceWith(div);
        });
        mermaid.run({ querySelector: '.mermaid' });
      })
      .catch(() => {});
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initChronoEnhancements);
} else {
  initChronoEnhancements();
}
document.addEventListener('astro:page-load', initChronoEnhancements);
