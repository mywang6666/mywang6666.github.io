(() => {
  const root = document.documentElement;
  const $ = (s) => document.querySelector(s);
  const zh = () => root.lang === 'zh-CN';
  const save = (key, value) => { try { localStorage.setItem('mw-' + key, value); } catch {} };
  const header = $('header'), menu = $('#menu');
  const setMenu = open => {
    header.classList.toggle('open', open);
    menu.setAttribute('aria-expanded', String(open));
  };
  menu.onclick = () => setMenu(!header.classList.contains('open'));
  document.addEventListener('click', e => {
    if (!header.contains(e.target) || e.target.closest('a')) setMenu(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && header.classList.contains('open')) {
      setMenu(false);
      menu.focus();
    }
  });
  const links = [...document.querySelectorAll('#main-nav a')].filter(a => a.hash);
  const home = document.body.dataset.section === 'home';
  const title = document.title;
  function syncNav() {
    if (!home) return;
    const last = window.scrollY + window.innerHeight >= root.scrollHeight - 4;
    let current = links.filter(a => $(a.hash).getBoundingClientRect().top <= 110).pop() || links[0];
    if (last && window.scrollY > 0) current = links[links.length-1];
    for (const a of links) {
      if (a === current) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    }
  }
  window.addEventListener('scroll', syncNav, {passive:true});
  window.addEventListener('resize', syncNav);
  window.addEventListener('load', syncNav);

  // This is the article's 1D launch with a single 256-thread block.
  // Each row represents a warp. The selected thread increments one array element.
  const grid = $('#threads');
  let refreshGrid = () => {};
  if (grid) {
    const cells = Array.from({length:256}, () => {
      const cell = document.createElement('i');
      cell.setAttribute('aria-hidden', 'true');
      grid.append(cell);
      return cell;
    });
    let thread = 108;
    function select(index) {
      thread = Math.max(0, Math.min(255, index));
      const warp = Math.floor(thread / 32);
      cells.forEach((cell, i) => {
        cell.classList.toggle('line', Math.floor(i / 32) === warp);
        cell.classList.toggle('point', i === thread);
      });
      grid.setAttribute('aria-valuenow', thread);
      grid.setAttribute('aria-valuetext', zh() ? '线程 ' + thread + '，线程束 ' + warp : 'Thread ' + thread + ', warp ' + warp);
      $('#warp').textContent = (zh() ? '线程束 ' : 'Warp ') + warp;
      $('#element').textContent = 'a[' + thread + '] = 1 → 2';
    }
    function selectPoint(e) {
      const rect = grid.getBoundingClientRect();
      const x = Math.min(31,Math.max(0,Math.floor((e.clientX-rect.left)*32/rect.width)));
      const y = Math.min(7,Math.max(0,Math.floor((e.clientY-rect.top)*8/rect.height)));
      if (thread !== y*32 + x) select(y*32 + x);
    }
    grid.addEventListener('pointermove', e => { if (e.pointerType !== 'touch') selectPoint(e); });
    grid.addEventListener('pointerdown', selectPoint);
    grid.addEventListener('keydown', e => {
      const keys = {ArrowLeft:thread-1,ArrowRight:thread+1,ArrowUp:thread-32,ArrowDown:thread+32,Home:0,End:255};
      if (Object.hasOwn(keys, e.key)) { e.preventDefault(); select(keys[e.key]); }
    });
    $('.demo').hidden = false;
    refreshGrid = () => select(thread);
  }
  function refresh() {
    const dark = root.dataset.theme === 'dark';
    const label = (el,en,cn) => el.setAttribute('aria-label', zh() ? cn : en);
    label($('nav'),'Main navigation','主导航');
    label(menu,'Navigation menu','导航菜单');
    label($('#language'),'切换到中文','Switch to English');
    label($('#theme'),dark ? 'Use light theme':'Use dark theme',dark ? '切换为浅色':'切换为深色');
    if (grid) label(grid,'CUDA thread index','CUDA 线程编号');
    const university = $('#westlake');
    if (university) university.href = zh() ? 'https://www.westlake.edu.cn/' : 'https://en.westlake.edu.cn/';
    document.title = zh() && document.body.dataset.titleZh ? document.body.dataset.titleZh : title;
    refreshGrid();
    syncNav();
  }
  $('#language').onclick = () => {
    root.lang = zh() ? 'en' : 'zh-CN';
    save('language', root.lang);
    refresh();
  };
  $('#theme').onclick = () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    save('theme', root.dataset.theme);
    refresh();
  };
  refresh();
  const prose = $('.prose');
  if (!prose) return;
  const sections = [...prose.querySelectorAll('h1[id], h2[id]')];
  if (sections.length) {
    const toc = $('.toc');
    const anchors = sections.map(heading => {
      const a = document.createElement('a');
      a.href = '#' + encodeURIComponent(heading.id);
      a.textContent = heading.textContent.trim();
      toc.appendChild(a);
      return a;
    });
    $('.contents').hidden = false;
    const update = () => {
      let active = 0;
      sections.forEach((s,i) => { if (s.getBoundingClientRect().top < 125) active=i; });
      anchors.forEach((a,i) => {
        if (i === active) a.setAttribute('aria-current','location');
        else a.removeAttribute('aria-current');
      });
    };
    window.addEventListener('scroll',update,{passive:true});
    window.addEventListener('load',update);
    update();
  }
  for (const pre of prose.querySelectorAll('pre')) {
    const code = pre.querySelector(':scope > code');
    if (!code || code.querySelector('table') || pre.closest('table')) continue;
    const box = document.createElement('div');
    box.className='code-box';
    const bar = document.createElement('div');
    bar.className='code-bar';
    const name = document.createElement('span');
    const kind = (code.className + ' ' + (pre.closest('.highlighter-rouge')?.className || '')).match(/language-([\w+#-]+)/i)?.[1]?.toLowerCase();
    name.textContent = ({cpp:'C++',bash:'Bash',javascript:'JavaScript','plaintext':'Text'})[kind] || kind || 'Code';
    const copy = document.createElement('button');
    copy.type='button';
    copy.setAttribute('aria-live','polite');
    const reset = () => { copy.textContent=zh() ? '复制代码' : 'Copy code'; };
    reset();
    $('#language').addEventListener('click',reset);
    copy.addEventListener('click',async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = zh() ? '已复制' : 'Copied';
      } catch {
        const range=document.createRange();
        range.selectNodeContents(code);
        const selection=window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = zh() ? '已选中，请复制' : 'Selected for copying';
      }
      setTimeout(reset,1800);
    });
    bar.append(name,copy);
    pre.before(box);
    box.append(bar,pre);
    pre.tabIndex=0;
  }

})();
