/* ============================================================
   个人主页交互脚本
   - 粒子网络背景
   - 个性化设置（主题 / 背景图 / 音乐 / 名字），localStorage 持久化
   - 音乐播放器
   - 滚动进入动画
   ============================================================ */
(function () {
  'use strict';

  const CFG = Object.assign({
    name: '康能能',
    theme: 'aurora',
    backgroundImage: '',
    music: '',
    musicTitle: '背景音乐',
    projects: { mlp: 'mlp/index.html', vowel: 'vowel/index.html' }
  }, window.SITE_CONFIG || {});

  const LS_KEY = 'knn_site_settings';
  const THEMES = {
    aurora: ['#0ea5e9', '#7c3aed'],
    nebula: ['#7c3aed', '#ec4899'],
    cyber: ['#22d3ee', '#16a34a'],
    sunset: ['#f59e0b', '#ef4444']
  };

  const $ = (id) => document.getElementById(id);

  // 读取本地保存的设置（访客自己的设置优先于配置文件的默认值）
  let settings = {};
  try { settings = JSON.parse(localStorage.getItem(LS_KEY)) || {}; } catch (e) { settings = {}; }
  const state = {
    theme: settings.theme || CFG.theme,
    bgImage: settings.bgImage !== undefined ? settings.bgImage : CFG.backgroundImage,
    music: settings.music !== undefined ? settings.music : CFG.music,
    musicTitle: settings.musicTitle || CFG.musicTitle,
    name: settings.name || CFG.name
  };

  function persist() { localStorage.setItem(LS_KEY, JSON.stringify(state)); }

  /* ---------- 应用主题 ---------- */
  function applyTheme() {
    const pair = THEMES[state.theme] || THEMES.aurora;
    document.documentElement.style.setProperty('--t1', pair[0]);
    document.documentElement.style.setProperty('--t2', pair[1]);
    document.querySelectorAll('.swatch').forEach(function (s) {
      s.classList.toggle('active', s.dataset.theme === state.theme);
    });
  }

  /* ---------- 应用背景图 ---------- */
  function applyBackground() {
    const glow = document.querySelector('.bg-glow');
    if (state.bgImage) {
      glow.classList.add('with-image');
      glow.style.backgroundImage = 'url("' + state.bgImage + '")';
    } else {
      glow.classList.remove('with-image');
      glow.style.backgroundImage = '';
    }
  }

  /* ---------- 应用名字 ---------- */
  function applyName() {
    const el = document.querySelector('.gradient-text');
    if (el) {
      el.textContent = state.name;
      el.setAttribute('data-text', state.name);
    }
  }

  /* ---------- 音乐播放器 ---------- */
  const audio = $('audioEl');
  const player = $('musicPlayer');
  const musicTitleEl = $('musicTitle');
  const bar = $('musicBar');

  function applyMusic(autoplay) {
    musicTitleEl.textContent = state.musicTitle || '背景音乐';
    if (state.music) {
      audio.src = state.music;
      audio.loop = true;
      if (autoplay) {
        audio.play().then(function () { updatePlayState(true); }).catch(function () { updatePlayState(false); });
      }
    } else {
      audio.removeAttribute('src');
      audio.load();
      updatePlayState(false);
    }
  }

  function updatePlayState(playing) {
    player.classList.toggle('playing', playing);
  }

  $('musicToggle').addEventListener('click', function () {
    if (!state.music) { openSettings(); toast('先在设置里添加一首音乐'); return; }
    if (audio.paused) {
      audio.play().then(function () { updatePlayState(true); }).catch(function () { toast('浏览器拦截了播放，请再点一次'); });
    } else {
      audio.pause();
      updatePlayState(false);
    }
  });
  audio.addEventListener('timeupdate', function () {
    if (audio.duration) { bar.style.width = (audio.currentTime / audio.duration * 100) + '%'; }
  });
  audio.addEventListener('ended', function () { updatePlayState(false); });

  /* ---------- 设置面板 ---------- */
  const panel = $('settingsPanel');
  const overlay = $('settingsOverlay');
  function openSettings() { panel.classList.add('open'); overlay.classList.add('open'); }
  function closeSettings() { panel.classList.remove('open'); overlay.classList.remove('open'); }
  $('settingsBtn').addEventListener('click', openSettings);
  $('closeSettings').addEventListener('click', closeSettings);
  overlay.addEventListener('click', closeSettings);
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closeSettings(); });

  let toastTimer;
  function toast(msg) {
    const t = $('toast');
    t.textContent = msg; t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 2200);
  }

  // 主题切换
  document.querySelectorAll('.swatch').forEach(function (s) {
    s.addEventListener('click', function () {
      state.theme = s.dataset.theme;
      applyTheme();
    });
  });

  // 背景图：网址
  $('bgUrlApply').addEventListener('click', function () {
    const v = $('bgUrlInput').value.trim();
    if (!v) { toast('请先粘贴图片网址'); return; }
    state.bgImage = v; applyBackground(); toast('背景已更新');
  });
  // 背景图：本地文件（转成 dataURL，仅本机生效）
  $('bgFileInput').addEventListener('change', function (e) {
    const f = e.target.files[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = function () {
      state.bgImage = r.result; applyBackground();
      toast('背景已更新（仅你的浏览器可见）');
    };
    r.readAsDataURL(f);
  });
  $('bgClear').addEventListener('click', function () {
    state.bgImage = ''; applyBackground(); toast('已恢复渐变背景');
  });

  // 音乐：网址
  $('musicUrlApply').addEventListener('click', function () {
    const v = $('musicUrlInput').value.trim();
    if (!v) { toast('请先粘贴音乐网址'); return; }
    state.music = v; state.musicTitle = '我的音乐';
    applyMusic(true); toast('音乐已更新');
  });
  // 音乐：本地文件
  $('musicFileInput').addEventListener('change', function (e) {
    const f = e.target.files[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = function () {
      state.music = r.result; state.musicTitle = f.name.replace(/\.[^.]+$/, '');
      applyMusic(true); toast('音乐已更新（仅你的浏览器可见）');
    };
    r.readAsDataURL(f);
  });

  // 名字
  $('nameApply').addEventListener('click', function () {
    const v = $('nameInput').value.trim();
    if (!v) { toast('请输入名字'); return; }
    state.name = v; applyName(); toast('名字已更新');
  });

  // 保存 / 重置
  $('saveSettings').addEventListener('click', function () {
    persist(); toast('设置已保存到这台设备'); closeSettings();
  });
  $('resetSettings').addEventListener('click', function () {
    localStorage.removeItem(LS_KEY);
    state.theme = CFG.theme; state.bgImage = CFG.backgroundImage;
    state.music = CFG.music; state.musicTitle = CFG.musicTitle; state.name = CFG.name;
    applyTheme(); applyBackground(); applyName(); applyMusic(false);
    toast('已恢复配置文件里的默认设置');
  });

  /* ---------- 粒子网络背景 ---------- */
  function initParticles() {
    const canvas = $('bgCanvas');
    const ctx = canvas.getContext('2d');
    let w, h, particles = [], raf;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const count = Math.min(90, Math.floor(window.innerWidth / 14));

    function resize() {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    }
    function make() {
      particles = [];
      for (let i = 0; i < count; i++) {
        particles.push({
          x: Math.random() * w, y: Math.random() * h,
          vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35,
          r: Math.random() * 1.6 + .6
        });
      }
    }
    function draw() {
      ctx.clearRect(0, 0, w, h);
      const pair = THEMES[state.theme] || THEMES.aurora;
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.x += p.vx; p.y += p.vy;
        if (p.x < 0 || p.x > w) p.vx *= -1;
        if (p.y < 0 || p.y > h) p.vy *= -1;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = pair[0];
        ctx.globalAlpha = .55;
        ctx.fill();
        for (let j = i + 1; j < particles.length; j++) {
          const q = particles[j];
          const dx = p.x - q.x, dy = p.y - q.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < 13000) {
            ctx.beginPath();
            ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
            ctx.strokeStyle = pair[0];
            ctx.globalAlpha = (1 - d2 / 13000) * .16;
            ctx.lineWidth = .7;
            ctx.stroke();
          }
        }
      }
      ctx.globalAlpha = 1;
      raf = requestAnimationFrame(draw);
    }
    resize(); make();
    window.addEventListener('resize', function () { resize(); make(); });
    if (!reduce) draw(); else { ctx.clearRect(0, 0, w, h); }
  }

  /* ---------- 滚动进入动画 ---------- */
  function initReveal() {
    const els = document.querySelectorAll('.section .glass, .section .project-card, .section .tl-item');
    els.forEach(function (el) { el.classList.add('reveal'); });
    if (!('IntersectionObserver' in window)) {
      els.forEach(function (el) { el.classList.add('visible'); });
      return;
    }
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); }
      });
    }, { threshold: .12 });
    els.forEach(function (el) { io.observe(el); });
  }

  /* ---------- 初始化 ---------- */
  applyTheme();
  applyBackground();
  applyName();
  applyMusic(false);
  initParticles();
  initReveal();

  // 首次进入提示音乐可点
  if (!state.music) {
    setTimeout(function () { toast('点右下角齿轮，可以换背景、图片和音乐'); }, 1200);
  }
})();
