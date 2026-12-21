// The articles are pre-rendered. Only the changing demo readouts need live TeX.
function renderProjectMath(target, source) {
  if (target.dataset.mathSource === source) return;
  const parts = source.split(/\\\((.+?)\\\)/g);
  const nodes = parts.map((part, i) => {
    if (i % 2 === 0) return document.createTextNode(part);
    const formula = document.createElement('span');
    katex.render(part, formula);
    return formula;
  });
  target.replaceChildren(...nodes);
  target.dataset.mathSource = source;
}

(() => {
'use strict';

// Keep anchors and keyboard focus clear of both bars, including when links wrap.
function trackBarHeight(selector, property) {
  const bar = document.querySelector(selector);
  const update = () => document.documentElement.style.setProperty(property, bar.offsetHeight + 'px');
  update();
  new ResizeObserver(update).observe(bar);
}
trackBarHeight('.actions', '--actions-height');
trackBarHeight('.sections', '--sections-height');
trackBarHeight('.site-footer', '--footer-height');

// Keep full equations readable and keyboard-scrollable when a panel is narrow.
for (const equation of document.querySelectorAll('.math-block .katex-display')) {
 const block=equation.closest('.math-block'),hint=block.querySelector('.math-scroll-hint');
 const update=()=>{
  const scrolls=equation.clientWidth>0&&equation.scrollWidth>equation.clientWidth+1;
  hint.hidden=!scrolls;
  if(scrolls){equation.tabIndex=0;equation.setAttribute('role','region');equation.setAttribute('aria-label',block.dataset.equationLabel||'Equation');}
  else{equation.removeAttribute('tabindex');equation.removeAttribute('role');equation.removeAttribute('aria-label');}
 };
 if('ResizeObserver' in window)new ResizeObserver(update).observe(equation);
 window.addEventListener('resize',update);
 document.fonts?.ready.then(update);
 update();
}

for (const hint of document.querySelectorAll('.table-hint')) {
  const table = hint.previousElementSibling;
  const update = () => {
    hint.hidden = table.scrollWidth <= table.clientWidth + 1;
    table.tabIndex = hint.hidden ? -1 : 0;
  };
  new ResizeObserver(update).observe(table);
  document.fonts.ready.then(update);
}

document.querySelector('[data-copy]')?.addEventListener('click', async event => {
  const button = event.currentTarget;
  const citation = document.getElementById(button.dataset.copy);
  const status = button.nextElementSibling;
  try {
    await navigator.clipboard.writeText(citation.textContent);
    status.textContent = 'Citation copied.';
  } catch {
    window.getSelection().selectAllChildren(citation);
    status.textContent = 'Citation selected. Use your browser’s Copy command.';
  }
});
})();
