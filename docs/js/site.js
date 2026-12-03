(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const root = document.documentElement;
  const pick = v => v.dataset.src;

  const backdrop = $('.backdrop'), hv = $$('.backdrop video'), topbar = $('#topbar'), chaps = $$('#chapters .chap');
  const parts = (backdrop.dataset.parts || '').split(/\s+/).filter(Boolean);
  const OFF = (backdrop.dataset.offsets || '0').split(/\s+/).map(Number);
  let ticking = false, heroWanted = !reduce && parts.length > 0, cur = 0, seg = 0, queued = false;
  const live = () => hv[cur];
  const load = (v, i) => { v.preload = 'auto'; v.src = parts[i]; };
  function onScroll() {
    ticking = false;
    const h = innerHeight, p = Math.min(1, Math.max(0, scrollY / (h * .75)));
    root.style.setProperty('--p', p.toFixed(3));
    topbar.classList.toggle('on', scrollY > h * .8);
    const far = scrollY > h * 1.6, v = live();
    if (heroWanted && v.src) { if (far && !v.paused) v.pause(); else if (!far && v.paused && !document.hidden) v.play().catch(() => {}); }
  }
  addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, {passive: true});
  addEventListener('resize', onScroll);
  onScroll();
  function chapterTick() {
    const t = (OFF[seg] || 0) + (live().currentTime || 0);
    chaps.forEach(c => {
      const a = +c.dataset.a, b = +c.dataset.b, f = Math.min(1, Math.max(0, (t - a) / (b - a)));
      c.classList.toggle('on', t >= a && t < b);
      c.querySelector('s').style.transform = `scaleX(${f.toFixed(3)})`;
    });
  }
  if (heroWanted) {
    load(hv[0], 0); hv[0].play().catch(() => {});
    hv.forEach(v => {
      v.addEventListener('timeupdate', () => {
        if (v !== live()) return;
        if (!queued && v.currentTime > 3 && parts.length > 1) { queued = true; load(hv[1 - cur], (seg + 1) % parts.length); }
        chapterTick();
      });
      v.addEventListener('ended', () => {
        if (v !== live()) return;
        if (parts.length === 1) { v.currentTime = 0; v.play().catch(() => {}); return; }
        const n = hv[1 - cur];
        cur = 1 - cur; seg = (seg + 1) % parts.length; queued = false;
        const swap = () => { n.classList.add('on'); v.classList.remove('on'); };
        n.play().then(swap, swap);
      });
      if ('requestVideoFrameCallback' in v) { const cb = () => { if (v === live()) chapterTick(); v.requestVideoFrameCallback(cb); }; v.requestVideoFrameCallback(cb); }
    });
  }
  document.addEventListener('visibilitychange', () => { if (document.hidden) live().pause(); else onScroll(); });

  const lazy = $$('video.lazy');
  const dress = v => { if (!v.poster && v.dataset.poster) v.poster = v.dataset.poster; };
  const attach = v => { dress(v); if (!v.src && v.dataset.src) { v.preload = 'metadata'; v.src = pick(v); } };
  const wantPlay = v => !reduce && !v.closest('[hidden]') && (!v.classList.contains('sv') || v.classList.contains('on'));
  const visible = new Set();
  const play = v => { if (wantPlay(v)) { attach(v); v.play().catch(() => {}); } };
  if (reduce) lazy.forEach(v => { v.controls = true; v.loop = true; });
  if ('IntersectionObserver' in window) {
    const far = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { dress(e.target); far.unobserve(e.target); } }), {rootMargin: '900px 0px'});
    const near = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { attach(e.target); near.unobserve(e.target); } }), {rootMargin: '250px 0px'});
    lazy.forEach(v => far.observe(v));
    const seen = new IntersectionObserver(es => es.forEach(e => {
      const v = e.target;
      if (e.isIntersecting) { visible.add(v); play(v); } else { visible.delete(v); v.pause(); }
    }), {threshold: .2});
    lazy.forEach(v => { near.observe(v); if (!v.classList.contains('sv')) seen.observe(v); });
  } else lazy.forEach(v => { attach(v); play(v); });

  const wall = $('#wall-video');
  if (wall) {
    const wsteps = $$('.wall-step span'), wtags = $('.wall-tags'), wstats = $('.wall-stats');
    const HOLD = 13;
    const wallTick = () => {
      const t = wall.currentTime || 0;
      wsteps.forEach(s => s.classList.toggle('on', t >= +s.dataset.a && t < +s.dataset.b));
      wtags.classList.toggle('on', t >= +wtags.dataset.a); wstats.classList.toggle('on', t >= +wstats.dataset.a);
    };
    wall.addEventListener('timeupdate', wallTick);
    if ('requestVideoFrameCallback' in wall) { const cb = () => { wallTick(); wall.requestVideoFrameCallback(cb); }; wall.requestVideoFrameCallback(cb); }
    wall.addEventListener('ended', () => { if (!reduce) { wall.currentTime = HOLD; wall.play().catch(() => {}); } });
    const wattach = () => { dress(wall); if (!wall.src) { wall.preload = 'auto'; wall.src = pick(wall); } };
    if (reduce) { wall.controls = true; wall.loop = true; dress(wall); wallTick(); }
    else if ('IntersectionObserver' in window) {
      new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) dress(wall); }), {rootMargin: '900px 0px'}).observe(wall);
      new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) wattach(); }), {rootMargin: '400px 0px'}).observe(wall);
      new IntersectionObserver(es => es.forEach(e => {
        if (e.isIntersecting) { wattach(); try { wall.currentTime = 0; } catch (err) {} wallTick(); wall.play().catch(() => {}); }
        else wall.pause();
      }), {threshold: .35}).observe(wall);
    } else { wattach(); wall.play().catch(() => {}); }
  }

  const stageVids = $$('.stage-frame video'), steps = $$('.scrolly-steps .step');
  let stageVisible = false, active = -1;
  function activate(i) {
    if (i === active) return; active = i;
    steps.forEach((s, j) => s.classList.toggle('on', j === i));
    stageVids.forEach((v, j) => {
      const on = j === i; v.classList.toggle('on', on);
      if (on && stageVisible) { if (v.src) try { v.currentTime = 0; } catch (e) {} play(v); } else if (!on) v.pause();
    });
  }
  activate(0);
  if ('IntersectionObserver' in window) {
    const so = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) activate(+e.target.dataset.step); }), {rootMargin: '-45% 0px -45% 0px'});
    steps.forEach(s => so.observe(s));
    new IntersectionObserver(es => es.forEach(e => {
      stageVisible = e.isIntersecting;
      stageVids.forEach(v => { if (stageVisible && v.classList.contains('on')) play(v); else v.pause(); });
    }), {threshold: .2}).observe($('.stage-frame'));
  }

  const cmp = $('#detail-compare .cmp-stage'), range = $('#detail-compare input');
  const setX = () => cmp.style.setProperty('--x', range.value + '%');
  range.addEventListener('input', setX); setX();
  $('#detail-pick').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    const n = b.dataset.n;
    $$('#detail-pick button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    $('#detail-wide').src = `media/detail-${n}-wide.webp`; $('#detail-tele').src = `media/detail-${n}-tele.webp`;
    $('#detail-context').src = `media/detail-${n}-context.webp`; $('#detail-label').textContent = b.dataset.label;
  });

  const FIXED = [10, 12, 14, 16, 18, 20, 21, 26], TELE = [85, 91, 97, 104, 111, 117, 123];
  const rowF = $('.mg-row[data-row="fixed"]'), rowT = $('.mg-row[data-row="tele"]'), svg = $('.mg-lines');
  const thumb = id => { const im = new Image(); im.loading = 'lazy'; im.decoding = 'async'; im.alt = ''; im.width = 100; im.height = 100; im.src = `media/fw/fw-view-${id}.webp`; return im; };
  FIXED.forEach(id => rowF.appendChild(thumb(id))); TELE.forEach(id => rowT.appendChild(thumb(id)));
  const NS = 'http://www.w3.org/2000/svg', lines = [];
  FIXED.forEach((_, i) => TELE.forEach((_, j) => {
    const l = document.createElementNS(NS, 'line'), x1 = (i + .5) / 8 * 800, x2 = 800 * (1 / 16 + (j + .5) / 7 * (14 / 16));
    l.setAttribute('x1', x1); l.setAttribute('y1', 0); l.setAttribute('x2', x2); l.setAttribute('y2', 200); svg.appendChild(l); lines.push(l);
  }));
  const mgFrame = $('#mg-frame'); let mgOn = false, mgF = 1, mgTimer = 0;
  function mgStep() {
    mgF = mgF % 120 + 1; mgFrame.textContent = mgF;
    lines.forEach((l, k) => l.classList.toggle('hot', (k * 7 + mgF * 13) % 9 < 3));
  }
  if (!reduce && 'IntersectionObserver' in window) {
    new IntersectionObserver(es => es.forEach(e => {
      mgOn = e.isIntersecting; clearInterval(mgTimer); if (mgOn) mgTimer = setInterval(mgStep, 260);
    }), {threshold: .2}).observe($('#matchgraph'));
  }

  const rv = $('#refine-video'), stages = $$('#stages li');
  const stageTick = () => { const t = rv.currentTime || 0; stages.forEach(s => s.classList.toggle('on', t >= +s.dataset.a && t < +s.dataset.b)); };
  rv.addEventListener('timeupdate', stageTick); stageTick();

  $('#table-pick').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $$('#table-pick button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    $('#table-a').hidden = b.dataset.t !== 'a'; $('#table-b').hidden = b.dataset.t !== 'b';
  });
  $('#held-pick').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $$('#held-pick button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    $$('.held-fig').forEach(f => {
      const on = f.dataset.h === b.dataset.h, v = $('video', f); f.hidden = !on;
      if (on) { attach(v); visible.add(v); play(v); } else v.pause();
    });
  });
})();
