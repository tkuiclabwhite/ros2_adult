// =============================================================================
// design_common/index.js — 首頁（實驗室介紹）
// -----------------------------------------------------------------------------
// 純介紹，不連機器人。內容（標題、簡介、頁首輪播、比賽項目的照片與影片、獲獎紀錄）
// 都在 index.html 的 window.HURO_INDEX，大人型 / 小人型共用同一份頁面。
//   - 頁首照片輪播
//   - 獲獎紀錄：只列奪冠年份，由新到舊，次數自動計算
//   - 比賽項目可以自由切換，旁邊的影片 / 照片跟著換；照片點了放大
// 放在 <body> 最後同步載入。
// =============================================================================
(function () {
    'use strict';

    function $(id) { return document.getElementById(id); }

    // ---------- 3. 內容（HURO_INDEX） ----------
    var CFG = window.HURO_INDEX || {};
    var PHOTO_DIR = './resources/TKU_ICLab/web/';
    function photoUrl(name) { return /[\/.]/.test(name) ? name : PHOTO_DIR + name + '.jpg'; }
    function perfOn() { return document.documentElement.getAttribute('data-perf') === 'on'; }

    function initHero() {
        if (CFG.title) { $('ix-title').textContent = CFG.title; document.title = CFG.title; }
        if (CFG.eyebrow) $('ix-eyebrow').textContent = CFG.eyebrow;
        if (CFG.lead) $('ix-lead').innerHTML = CFG.lead;
        var bg = document.querySelector('.ix-hero-bg');
        (CFG.hero || []).forEach(function (n, i) {
            var img = document.createElement('img');
            img.alt = '';
            if (i === 0) { img.src = photoUrl(n); img.className = 'on'; } else img.dataset.src = photoUrl(n);
            bg.appendChild(img);
        });
    }
    function startSlides() {
        var imgs = [].slice.call(document.querySelectorAll('.ix-hero-bg img'));
        if (imgs.length < 2 || (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches)) return;
        var i = 0;
        function load(img) { if (img.dataset.src && !img.getAttribute('src')) img.src = img.dataset.src; }
        load(imgs[1]);
        setInterval(function () {
            if (perfOn() || document.hidden) return;
            var next = imgs[(i + 1) % imgs.length];
            if (!next.complete || !next.naturalWidth) { load(next); return; }   // 下一張還沒載好就等下一輪
            imgs[i].classList.remove('on');
            next.classList.add('on');
            i = (i + 1) % imgs.length;
            load(imgs[(i + 1) % imgs.length]);
        }, 6500);
    }

    // YouTube 嵌入只能在 http(s) 開啟時用；用 file:// 直接點開時沒有來源網址，
    // YouTube 會顯示「錯誤 153（影片播放器設定錯誤）」，所以改成開新分頁。
    var CAN_EMBED = /^https?:$/.test(location.protocol);
    function ytWatch(id) { return 'https://www.youtube.com/watch?v=' + id; }

    // 項目切換：左邊說明、右邊大圖 + 縮圖
    var EVENTS = CFG.events || [];
    var current = null, items = [], shown = 0;
    // 比賽影片的片段：同一支 mp4 加上 #t=開始,結束（瀏覽器會從開始播到結束自動停）
    var FIRA = CFG.fira || {};
    function mediaOf(ev) {
        var list = [];
        if (FIRA.video) (ev.clips || []).forEach(function (c, i) {
            list.push({ type: 'clip', src: PHOTO_DIR + FIRA.video + '#t=' + c[1] + ',' + c[2],
                        poster: PHOTO_DIR + 'clips/' + ev.key + '-' + i + '.jpg', label: c[0] });
        });
        if (ev.video) list.push({ type: 'video', id: ev.video, label: 'YouTube', poster: photoUrl(ev.poster || (ev.photos && ev.photos[0]) || (CFG.hero || [])[0] || '') });
        (ev.photos || []).forEach(function (n) { list.push({ type: 'photo', src: photoUrl(n) }); });
        return list;
    }
    function showItem(k) {
        var stage = $('ix-stage');
        shown = k;
        stage.innerHTML = '';
        stage.className = 'ix-stage';
        var it = items[k];
        if (!it) {
            stage.classList.add('empty');
            stage.innerHTML = '<div class="ix-empty">這個項目還沒有照片或影片<small>在 index.html 的 HURO_INDEX 加上 photos / video</small></div>';
        } else if (it.type === 'clip') {
            // 本機的比賽影片：不用網路，直接在頁面播
            var v = document.createElement('video');
            v.controls = true;
            v.playsInline = true;
            v.preload = 'none';
            v.poster = it.poster;
            v.src = it.src;
            stage.classList.add('is-clip');
            stage.appendChild(v);
            var tag = document.createElement('span');
            tag.className = 'ix-stage-tag';
            tag.textContent = (FIRA.title ? FIRA.title + ' · ' : '') + it.label;
            stage.appendChild(tag);
        } else if (it.type === 'photo') {
            var img = document.createElement('img');
            img.src = it.src;
            img.alt = current.name;
            img.title = '點一下放大';
            img.addEventListener('click', function () { openLightbox(it.src); });
            stage.appendChild(img);
        } else {
            stage.classList.add('is-video');
            stage.innerHTML = '<img src="' + it.poster + '" alt="">' +
                '<span class="ix-play"><svg viewBox="0 0 24 24"><path d="M8 5.5v13l11-6.5z"/></svg></span>' +
                '<span class="ix-video-cap">' + (current.key === 'team' ? 'Video Introduction' : current.name) +
                '<small>' + (CAN_EMBED ? '需要網路' : '在 YouTube 開啟（需要網路）') + '</small></span>';
            stage.tabIndex = 0;
            stage.setAttribute('role', 'button');
            stage.onclick = stage.onkeydown = function (e) {
                if (e.type === 'keydown' && e.key !== 'Enter' && e.key !== ' ') return;
                if (e.preventDefault) e.preventDefault();
                if (!CAN_EMBED) { window.open(ytWatch(it.id), '_blank'); return; }
                stage.onclick = stage.onkeydown = null;
                stage.classList.add('playing');
                var f = document.createElement('iframe');
                f.src = 'https://www.youtube.com/embed/' + it.id + '?autoplay=1&rel=0';
                f.allow = 'autoplay; encrypted-media; fullscreen; picture-in-picture';
                f.referrerPolicy = 'strict-origin-when-cross-origin';
                f.allowFullscreen = true;
                stage.innerHTML = '';
                stage.appendChild(f);
            };
        }
        if (!it || it.type !== 'video') { stage.onclick = stage.onkeydown = null; stage.removeAttribute('role'); stage.removeAttribute('tabindex'); }
        [].forEach.call($('ix-thumbs').children, function (t, j) { t.classList.toggle('on', j === k); });
    }
    function selectEvent(key) {
        current = EVENTS.filter(function (e) { return e.key === key; })[0] || EVENTS[0];
        if (!current) return;
        [].forEach.call($('ix-events').children, function (b) {
            var on = b.dataset.key === current.key;
            b.classList.toggle('on', on);
            b.setAttribute('aria-selected', on ? 'true' : 'false');
        });
        $('ix-ev-name').textContent = current.name;
        $('ix-ev-zh').textContent = current.zh || '';
        $('ix-ev-desc').textContent = current.desc || '';
        items = mediaOf(current);
        var thumbs = $('ix-thumbs');
        thumbs.innerHTML = '';
        items.forEach(function (it, k) {
            var b = document.createElement('button');
            b.type = 'button';
            b.className = 'ix-thumb' + (it.type !== 'photo' ? ' is-video' : '');
            b.style.backgroundImage = 'url("' + (it.type === 'photo' ? it.src : it.poster) + '")';
            b.title = it.label || '照片';
            if (it.label) b.setAttribute('data-label', it.label);
            b.addEventListener('click', function () { showItem(k); });
            thumbs.appendChild(b);
        });
        thumbs.hidden = items.length < 2;
        showItem(0);
    }
    function initEvents() {
        var box = $('ix-events');
        EVENTS.forEach(function (ev) {
            var b = document.createElement('button');
            b.type = 'button';
            b.dataset.key = ev.key;
            b.setAttribute('role', 'tab');
            b.innerHTML = ev.name + (ev.code ? '<small>' + ev.code + '</small>' : '');
            b.addEventListener('click', function () { selectEvent(ev.key); });
            box.appendChild(b);
            if (ev.key === 'team') {   // Team 自己一行
                var br = document.createElement('span');
                br.className = 'ix-events-break';
                box.appendChild(br);
            }
        });
        selectEvent(EVENTS[0] && EVENTS[0].key);
    }

    // 獲獎紀錄：上面兩組的冠軍次數，下面年份由新到舊；兩組都奪冠的年份標「雙冠」
    var TROPHY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4h10v4a5 5 0 0 1-10 0z"/><path d="M7 6H4.5a2.5 2.5 0 0 0 2.6 3.2M17 6h2.5a2.5 2.5 0 0 1-2.6 3.2"/><path d="M12 13v4M8.5 20h7M9.5 17h5"/></svg>';
    function initAwards() {
        var list = (CFG.awards || []).filter(function (a) { return a.kid || a.adult; })
            .sort(function (a, b) { return b.year - a.year; });
        var stats = $('ix-award-stats'), years = $('ix-award-years');
        if (!list.length) { $('awards').hidden = true; return; }
        var kid = list.filter(function (a) { return a.kid; }).length;
        var adult = list.filter(function (a) { return a.adult; }).length;
        var first = list[list.length - 1].year, last = list[0].year;
        function stat(label, n) {
            return '<div class="ix-stat"><span class="ix-stat-ico">' + TROPHY + '</span>' +
                '<div><b>' + n + '</b><span>次冠軍</span></div><small>' + label + '</small></div>';
        }
        $('ix-hero-stats').innerHTML = '<span><b>' + kid + '</b> 次 Kid Size 冠軍</span><span><b>' + adult + '</b> 次 Adult Size 冠軍</span>';
        stats.innerHTML = stat('Kid Size 小型人形組', kid) + stat('Adult Size 大型人形組', adult) +
            '<div class="ix-stat ix-stat-range"><div><b>' + first + '–' + last + '</b></div><small>' + list.length + ' 個年度奪冠</small></div>';
        years.innerHTML = list.map(function (a) {
            var both = a.kid && a.adult;
            return '<div class="ix-year' + (both ? ' both' : '') + '">' +
                '<span class="ix-year-n">' + a.year + '</span>' +
                '<span class="ix-year-tags">' + (a.kid ? '<i>Kid</i>' : '') + (a.adult ? '<i class="adult">Adult</i>' : '') + '</span>' +
                (both ? '<span class="ix-year-both">雙冠</span>' : '') + '</div>';
        }).join('');
    }

    // 機器人：左邊照片，右邊規格
    function esc(t) { return String(t).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
    function initRobots() {
        var box = $('ix-robots');
        var robots = CFG.robots || [];
        if (!box || !robots.length) { if ($('robots')) $('robots').hidden = true; return; }
        box.innerHTML = robots.map(function (r) {
            var photo = r.photo
                ? '<img src="' + esc(r.photo) + '" alt="' + esc(r.name) + '">'
                : '<div class="ix-robot-nophoto">照片之後補</div>';
            // 每一項規格一個方塊：上面欄位名稱、下面值；有細項的佔整排
            var specs = (r.specs || []).map(function (sp) {
                var list = sp[2] || [];
                var short = list.length && list.every(function (x) { return String(x).length <= 6; });
                var sub = !list.length ? ''
                    : short ? '<span class="ix-spec-sub">' + list.map(esc).join('　·　') + '</span>'
                    : '<span class="ix-spec-sub is-list">' + list.map(function (x) { return '<span>' + esc(x) + '</span>'; }).join('') + '</span>';
                return '<div class="ix-spec' + (list.length ? ' wide' : '') + '"><dt>' + esc(sp[0]) + '</dt><dd>' +
                    (sp[1] ? '<span class="ix-spec-main">' + esc(sp[1]) + '</span>' : '') + sub + '</dd></div>';
            }).join('');
            return '<article class="ix-robot m-rise">' +
                '<div class="ix-robot-photo">' + photo + '</div>' +
                '<div class="ix-robot-body">' +
                    '<span class="ix-robot-size">' + esc(r.size) + (r.zh ? ' · ' + esc(r.zh) : '') + '</span>' +
                    '<h3>' + esc(r.name) + '</h3>' +
                    ((r.height || r.weight) ? '<div class="ix-robot-stats">' +
                        (r.height ? '<span><b>' + esc(r.height) + '</b><small>身高</small></span>' : '') +
                        (r.weight ? '<span><b>' + esc(r.weight) + '</b><small>重量</small></span>' : '') + '</div>' : '') +
                    '<dl>' + specs + '</dl>' +
                '</div></article>';
        }).join('');
        box.querySelectorAll('.ix-robot-photo img').forEach(function (img) {
            img.title = '點一下放大';
            img.addEventListener('click', function () { openLightbox(img.src); });
        });
    }

    // 控制台（折疊）：依 js/nav.js 的選單產生跳轉連結，不連機器人。
    //   主頁（Walking / Motion / ImageProcess）大卡片，Hand / Arm 小卡片，Tools 依分組列成小連結；
    //   有新舊兩版的頁面（ROBOT_NAV_DUAL_PAGES）右上角附 Lite。每次開頁預設收合。
    var CONSOLE_DESC = {
        'WalkingInterface.html': '步態參數、連續步態、鍵盤走路、IMU 與 Odom',
        'MotionControlInterface.html': '動作表編輯、Sector 存讀、全身扭力、刻度換算',
        'ImageProcessInterface.html': '顏色 HSV、模型建立、相機參數、頭部馬達',
        'HandControlInterface.html': '即時控制、預設動作、夾持',
        'HandMotionInterface.html': '手部動作表、MotionList',
        'HandTouchInterface.html': '壓感波形、熱力圖、馬達溫度',
        'arm/RobotViewer.html': '雙手臂 3D 檢視與 MoveIt 移動',
    };
    function initConsole() {
        var box = $('ix-console-body'), det = $('ix-console');
        var menu = window.ROBOT_NAV_MENUS && ROBOT_NAV_MENUS.main;
        if (!box || !menu) { if ($('console')) $('console').hidden = true; return; }
        var dual = (window.ROBOT_NAV_DUAL_PAGES || []).map(function (p) { return p.toLowerCase(); });
        function card(it, big) {
            var lite = dual.indexOf(it.href.toLowerCase()) >= 0
                ? '<a class="ix-lite" href="./lite/' + esc(it.href) + '" target="_blank" title="舊版（輕量）">Lite</a>' : '';
            var desc = CONSOLE_DESC[it.href];
            return '<div class="ix-card' + (big ? '' : ' ix-card-sm') + '">' +
                '<a class="ix-card-title" href="./' + esc(it.href) + '" target="_blank">' + esc(it.label) + '</a>' +
                (desc ? '<span class="ix-card-desc">' + esc(desc) + '</span>' : '') + lite + '</div>';
        }
        // 導覽列的項目靠右浮動，畫面上是反過來排的（ImageProcess、Motion、Walking），這裡跟畫面一致
        var main = menu.filter(function (m) { return m.href; }).reverse();
        var drops = menu.filter(function (m) { return m.dropdown; });
        var html = '<div class="ix-cards ix-cards-main">' + main.map(function (m) { return card(m, true); }).join('') + '</div>';
        var groups = drops.filter(function (d) { return d.label !== 'Tools'; });
        if (groups.length) {
            html += '<div class="ix-groups">' + groups.map(function (d) {
                return '<div class="ix-group"><div class="ix-group-cap">' + esc(d.label) + '</div><div class="ix-cards ix-cards-sm">' +
                    d.dropdown.filter(function (x) { return x.href; }).map(function (x) { return card(x, false); }).join('') + '</div></div>';
            }).join('') + '</div>';
        }
        var tools = drops.filter(function (d) { return d.label === 'Tools'; })[0];
        if (tools) {
            var cols = [], cur = null;
            tools.dropdown.forEach(function (x) {
                if (x.group || !cur) { cur = { cap: x.group || 'Tools', items: [] }; cols.push(cur); if (x.group) return; }
                cur.items.push(x);
            });
            html += '<div class="ix-tools">' + cols.map(function (c) {
                return '<div><div class="ix-group-cap">' + esc(c.cap) + '</div><div class="ix-tools-list">' +
                    c.items.map(function (x) { return '<a href="./' + esc(x.href) + '" target="_blank">' + esc(x.label) + '</a>'; }).join('') + '</div></div>';
            }).join('') + '</div>';
        }
        box.innerHTML = html;
        // 每次開頁都是收合的（不記憶）
        // 頁首的「控制台」按鈕：跳過來順便打開
        document.querySelectorAll('[data-open-console]').forEach(function (a) {
            a.addEventListener('click', function () { det.open = true; });
        });
    }

    function openLightbox(src) {
        var box = $('ix-lightbox');
        box.querySelector('img').src = src;
        box.hidden = false;
    }
    function initLightbox() {
        var box = $('ix-lightbox');
        box.addEventListener('click', function () { box.hidden = true; });
        document.addEventListener('keydown', function (e) { if (e.key === 'Escape') box.hidden = true; });
    }

    initHero();   // 越早越好：輪播第一張照片不要等 DOMContentLoaded

    function init() {
        startSlides();
        initAwards();
        initEvents();
        initRobots();
        initConsole();
        if (FIRA.title && $('ix-fira-title')) $('ix-fira-title').textContent = FIRA.title;
        initLightbox();
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
