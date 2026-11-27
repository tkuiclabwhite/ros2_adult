// =============================================================================
// design_common/walking-ux.js — WalkingInterface 畫面增強（只觀察，不改原函式）
// -----------------------------------------------------------------------------
// 1. 方向鍵回饋：頁面原本就有鍵盤控制（document.onkeydown：W/A/S/D 移動、Q/E 轉向、
//    R 歸零；游標在輸入框裡時不觸發，2026-11-25 新舊版一起修），按了畫面卻沒有反應。
//    這裡在旁邊聽 keydown，讓對應的方向鍵亮一下。不攔截、不 preventDefault。
//    滑鼠點方向鍵時也亮一下，回饋一致。
//
// 2. 走路中：讀頁面的 walkingActive（內嵌程式的「走路狀態同步」，會跟
//    /ContinousMode_Topic 與 /walking_state 同步），走路中時
//      - Generate 變綠色「● Walking 12s」並呼吸，再按一下就是停止
//      - 方向鍵區外框亮起
//    沒連線時不顯示（狀態未知）。
//
// 3. Odom 軌跡（ZED Odom 按右上角展開）：讀 ZED Odom 的 X / Y（公分）與 Yaw（度），畫成俯視圖。
//    前方（+X）朝上、左方（+Y）朝左；比例尺自動縮放，至少 ±50 公分。
//    按 Odom reset 或「清除軌跡」會清空；Odom 突然跳回原點也會自動清空。
//    收合時照樣記錄軌跡，展開就看得到。
//
// 4. 展開鈕（2026-11-27）：Xsens / ZED IMU / ZED Odom 標題右邊的 ⌄。
//    Xsens、ZED IMU 彈出水平儀，ZED Odom 彈出軌跡。面板浮在那一塊的左邊（不推擠下面的內容），
//    左邊放不下時改從右邊彈出。開關狀態記在這台瀏覽器（localStorage）。
//
// 5. 水平儀：讀同一區的 Roll / Pitch / Yaw 輸入框（頁面原本就在更新，這裡只讀）。
//    跟飛機的姿態儀一樣：機身往右傾（Roll +）地平線往左轉、往前傾（Pitch +）地平線往下移
//    —— 若實機的正負號跟這個相反，改 ROLL_SIGN / PITCH_SIGN 就好。
//    上緣是滾轉刻度（±10 / 20 / 30 / 45 / 60），下緣是航向帶（Yaw）。
// =============================================================================
(function () {
    'use strict';

    function $(id) { return document.getElementById(id); }
    function typing(t) {
        return t && (t.isContentEditable || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' ||
            (t.tagName === 'INPUT' && !/^(button|submit|reset|radio|checkbox)$/i.test(t.type)));
    }

    // ---------- 1. 方向鍵回饋 ----------
    var timers = {};
    function flash(el) {
        if (!el) return;
        el.classList.remove('wk-hit');
        void el.offsetWidth;
        el.classList.add('wk-hit');
        clearTimeout(timers[el.dataset.key]);
        timers[el.dataset.key] = setTimeout(function () { el.classList.remove('wk-hit'); }, 160);
    }
    function initKeys() {
        // 跟原本的 getKeyboard 用同樣的條件：只看 keyCode；游標在文字輸入框 / 下拉選單裡時不算
        document.addEventListener('keydown', function (e) {
            if (typing(e.target)) return;
            var k = String.fromCharCode(e.keyCode || 0);
            if (!/^[WASDQER]$/.test(k)) return;
            flash(document.querySelector('.wk-pad [data-key="' + k + '"]'));
        }, true);
        document.querySelectorAll('.wk-dir').forEach(function (b) {
            b.addEventListener('click', function () { flash(b); });
        });
    }

    // ---------- 2. 走路中 ----------
    var walkSince = 0;
    function online() { return !window.HuroStatus || HuroStatus.get() === 'online'; }
    function paintWalking() {
        var g = $('Generate_Button'), col = $('walkinggaitcontrol');
        if (!g) return;
        var on = window.walkingActive === true && online();
        if (on && !walkSince) walkSince = Date.now();
        if (!on) walkSince = 0;
        var label = on ? '● Walking ' + Math.floor((Date.now() - walkSince) / 1000) + 's' : 'Generate';
        if (g.value !== label) g.value = label;   // 只改按鈕上的字，onclick 照舊
        if (g.classList.contains('wk-walking') !== on) g.classList.toggle('wk-walking', on);
        var t = on ? '走路中：再按一次停止' : '開始走路';
        if (g.title !== t) g.title = t;
        if (col && col.classList.contains('wk-walking-on') !== on) col.classList.toggle('wk-walking-on', on);
    }

    // ---------- 3. Odom 軌跡 ----------
    var trail = [], canvas, ctx, info, dirty = true, last = null;
    function readOdom() {
        var x = parseFloat($('OdomX') && $('OdomX').value);
        var y = parseFloat($('OdomY') && $('OdomY').value);
        var yaw = parseFloat($('OdomYaw') && $('OdomYaw').value);
        if (isNaN(x) || isNaN(y)) return null;
        return { x: x, y: y, yaw: isNaN(yaw) ? 0 : yaw };
    }
    function clearTrail() { trail = []; last = null; dirty = true; }
    function sample() {
        var p = readOdom();
        if (!p) return;
        if (last) {
            var jump = Math.hypot(p.x - last.x, p.y - last.y);
            // 走著走著突然回到原點附近 → Odom 被重設了（別的地方按了 reset）
            if (jump > 30 && Math.hypot(p.x, p.y) < 2) clearTrail();
        }
        var tail = trail[trail.length - 1];
        if (!tail || Math.hypot(p.x - tail.x, p.y - tail.y) >= 0.8) {
            trail.push({ x: p.x, y: p.y });
            if (trail.length > 3000) trail.splice(0, trail.length - 3000);
            dirty = true;
        }
        if (!last || last.yaw !== p.yaw || last.x !== p.x || last.y !== p.y) dirty = true;
        last = p;
    }

    function css(name, fb) {
        var v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
        return v || fb;
    }
    function niceStep(range) {
        var steps = [10, 25, 50, 100, 200, 500, 1000];
        for (var i = 0; i < steps.length; i++) if (range / steps[i] <= 6) return steps[i];
        return 2000;
    }

    function draw() {
        if (!canvas || !dirty) return;
        var dpr = window.devicePixelRatio || 1;
        var W = canvas.clientWidth, H = canvas.clientHeight;
        if (!W || !H) return;                       // 收合中量不到大小：等展開再畫
        dirty = false;
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr);
            canvas.height = Math.round(H * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);

        var accent = css('--accent', '#3b82f6'), grid = css('--hairline', 'rgba(255,255,255,.1)');
        var muted = css('--text-muted', '#888'), text = css('--text', '#fff');

        // 範圍：包住所有點，至少 ±50 公分，留邊
        var cur = last || { x: 0, y: 0, yaw: 0 };
        var pts = trail.concat([cur]);
        var minX = -50, maxX = 50, minY = -50, maxY = 50;
        pts.forEach(function (p) {
            minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
            minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
        });
        // 畫面：上 = +X（前），左 = +Y（左）
        var pad = 18;
        var spanV = (maxX - minX), spanH = (maxY - minY);
        var scale = Math.min((W - pad * 2) / spanH, (H - pad * 2) / spanV);
        var cx = (minY + maxY) / 2, cy = (minX + maxX) / 2;
        function sx(p) { return W / 2 - (p.y - cx) * scale; }
        function sy(p) { return H / 2 - (p.x - cy) * scale; }

        // 格線
        var step = niceStep(Math.max(W, H) / scale);
        ctx.lineWidth = 1;
        ctx.strokeStyle = grid;
        ctx.beginPath();
        var yLeft = cx + (W / 2) / scale, yRight = cx - (W / 2) / scale;
        var xTop = cy + (H / 2) / scale, xBot = cy - (H / 2) / scale;
        for (var gy = Math.ceil(yRight / step) * step; gy <= yLeft; gy += step) {
            var X = Math.round(sx({ y: gy, x: 0 })) + .5; ctx.moveTo(X, 0); ctx.lineTo(X, H);
        }
        for (var gx = Math.ceil(xBot / step) * step; gx <= xTop; gx += step) {
            var Y = Math.round(sy({ x: gx, y: 0 })) + .5; ctx.moveTo(0, Y); ctx.lineTo(W, Y);
        }
        ctx.stroke();

        // 原點
        ctx.fillStyle = muted;
        ctx.beginPath(); ctx.arc(sx({ x: 0, y: 0 }), sy({ x: 0, y: 0 }), 3, 0, Math.PI * 2); ctx.fill();

        // 軌跡：越舊越淡
        if (trail.length > 1) {
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = accent;
            var n = trail.length, chunk = Math.max(1, Math.ceil(n / 24));
            for (var i = 1; i < n; i += chunk) {
                ctx.globalAlpha = 0.25 + 0.75 * (i / n);
                ctx.beginPath();
                ctx.moveTo(sx(trail[i - 1]), sy(trail[i - 1]));
                for (var j = i; j < Math.min(n, i + chunk); j++) ctx.lineTo(sx(trail[j]), sy(trail[j]));
                ctx.stroke();
            }
            ctx.globalAlpha = 1;
        }

        // 機器人：三角形指向 Yaw（0° 朝上，逆時針為正 = 往左轉）
        var rx = sx(cur), ry = sy(cur), a = -cur.yaw * Math.PI / 180;
        ctx.save();
        ctx.translate(rx, ry);
        ctx.rotate(a);
        ctx.fillStyle = accent;
        ctx.shadowColor = accent;
        ctx.shadowBlur = window.walkingActive ? 14 : 6;
        ctx.beginPath();
        ctx.moveTo(0, -10); ctx.lineTo(7, 7); ctx.lineTo(0, 3.5); ctx.lineTo(-7, 7); ctx.closePath();
        ctx.fill();
        ctx.restore();

        // 比例尺（左下）
        var bar = step * scale;
        ctx.strokeStyle = text; ctx.fillStyle = muted; ctx.globalAlpha = .8;
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(10, H - 12); ctx.lineTo(10 + bar, H - 12);
        ctx.moveTo(10, H - 16); ctx.lineTo(10, H - 8); ctx.moveTo(10 + bar, H - 16); ctx.lineTo(10 + bar, H - 8); ctx.stroke();
        ctx.font = '10px ' + css('--font-code', 'monospace');
        ctx.fillText(step >= 100 ? (step / 100) + ' m' : step + ' cm', 14 + bar, H - 9);
        // 方向提示（右上）
        ctx.fillText('↑ 前 +X   ← 左 +Y', W - 104, 14);
        ctx.globalAlpha = 1;

        if (info) {
            var dist = 0;
            for (var k = 1; k < trail.length; k++) dist += Math.hypot(trail[k].x - trail[k - 1].x, trail[k].y - trail[k - 1].y);
            info.textContent = '走了 ' + (dist >= 100 ? (dist / 100).toFixed(2) + ' m' : dist.toFixed(0) + ' cm');
        }
    }

    function initPath() {
        canvas = document.querySelector('.wk-path-canvas');
        if (!canvas) return;
        ctx = canvas.getContext('2d');
        info = document.querySelector('.wk-path-info');
        var clr = document.querySelector('.wk-path-clear');
        if (clr) clr.addEventListener('click', clearTrail);
        // Odom reset 按鈕（原本的 onclick 照舊）
        document.querySelectorAll('button[onclick="SendOdomReset()"]').forEach(function (b) {
            b.addEventListener('click', clearTrail);
        });
        window.addEventListener('resize', function () { dirty = true; });
        // 換深淺色 / 連線色調時重畫
        new MutationObserver(function () { dirty = true; })
            .observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-mode'] });
    }

    // ---------- 4. 展開鈕 ----------
    var STORE = 'wk-expand', opened = {};
    try { opened = JSON.parse(localStorage.getItem(STORE) || '{}') || {}; } catch (e) { opened = {}; }
    function keyOf(box) {
        var c = box.querySelector('.wk-horizon');
        return c ? c.dataset.src : 'odom';
    }
    var boxes = [];
    // 左邊放得下就往左彈，不然往右
    function side(box) {
        var sec = box.parentNode, r = sec.getBoundingClientRect();
        var need = box.offsetWidth + 36 + 8;
        box.classList.toggle('wk-fly-right', r.left < need);
    }
    // 好幾個一起打開時，下面的往下錯開，不要疊在一起
    function layout() {
        var prevBottom = -Infinity;
        boxes.forEach(function (box) {
            side(box);
            box.style.top = '';
            box.classList.remove('wk-shifted');
            if (!box.classList.contains('open')) return;
            var r = box.getBoundingClientRect(), shift = Math.max(0, prevBottom + 10 - r.top);
            if (shift) {
                box.style.top = (-10 + shift) + 'px';
                box.classList.add('wk-shifted');   // 錯開後對不到自己的標題，小三角收起來
            }
            prevBottom = r.top + shift + r.height;
        });
    }
    function initExpand() {
        window.addEventListener('resize', layout);
        document.querySelectorAll('.wk-sensor').forEach(function (sec) {
            var btn = sec.querySelector('.wk-expand-btn'), box = sec.querySelector('.wk-expand');
            if (!btn || !box) return;
            var key = keyOf(box), what = key === 'odom' ? '軌跡' : '水平儀';
            var title = document.createElement('div');
            title.className = 'wk-expand-title';
            title.textContent = key === 'odom' ? 'Path' : (sec.querySelector('.caption') || {}).textContent + ' 水平儀';
            var bar = box.querySelector('.wk-path-bar');
            if (bar) { title.style.margin = '0'; bar.insertBefore(title, bar.firstChild); }
            else box.querySelector('.wk-expand-in').insertBefore(title, box.querySelector('.wk-expand-in').firstChild);
            boxes.push(box);
            function set(on) {
                box.classList.toggle('open', on);
                layout();
                btn.setAttribute('aria-expanded', on ? 'true' : 'false');
                btn.title = (on ? '收起' : '展開') + what;
                box.querySelector('.wk-expand-in').inert = !on;
                dirty = true; hzDirty = true;
            }
            set(!!opened[key]);
            btn.addEventListener('click', function () {
                var on = !box.classList.contains('open');
                set(on);
                opened[key] = on;
                try { localStorage.setItem(STORE, JSON.stringify(opened)); } catch (e) { /* 沒有也沒關係 */ }
            });
        });
    }

    // ---------- 5. 水平儀 ----------
    var ROLL_SIGN = 1, PITCH_SIGN = 1;
    var hzList = [], hzDirty = true;
    function num(id) { var v = parseFloat($(id) && $(id).value); return isNaN(v) ? null : v; }
    function initHorizon() {
        document.querySelectorAll('.wk-horizon').forEach(function (c) {
            hzList.push({ c: c, ctx: c.getContext('2d'), src: c.dataset.src, key: '' });
        });
        window.addEventListener('resize', function () { hzDirty = true; });
        new MutationObserver(function () { hzDirty = true; })
            .observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-mode'] });
    }
    function drawHorizons() {
        var force = hzDirty;
        hzDirty = false;
        hzList.forEach(function (h) {
            if (!h.c.closest('.wk-expand.open')) return;
            var r = num(h.src + 'Roll'), p = num(h.src + 'Pitch'), y = num(h.src + 'Yaw');
            var W = h.c.clientWidth, H = h.c.clientHeight;
            var key = [r, p, y, W, H].join();
            if (!W || !H) { hzDirty = true; return; }
            if (!force && key === h.key) return;
            h.key = key;
            drawHorizon(h.c, h.ctx, W, H, r, p, y);
        });
    }
    function drawHorizon(cv, ctx, W, H, roll, pitch, yaw) {
        var dpr = window.devicePixelRatio || 1;
        if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
            cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);
        var accent = css('--accent', '#3b82f6'), warn = css('--warn', '#f5a524');
        var muted = css('--text-muted', '#888'), text = css('--text', '#fff'), line = css('--hairline', 'rgba(255,255,255,.12)');
        var mono = css('--font-code', 'monospace');
        var none = roll === null || pitch === null;
        var R0 = roll || 0, P0 = pitch || 0;

        var tapeH = 30, cx = W / 2, cy = (H - tapeH) / 2 + 4;
        var R = Math.max(30, Math.min(cx - 14, cy - 16));
        var k = R / 25;                                  // 每度幾 px：±25° 到圓邊
        var rr = ROLL_SIGN * R0 * Math.PI / 180;

        // --- 圓盤：天空 / 地面，跟著 roll 轉、pitch 移 ---
        ctx.save();
        ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
        ctx.translate(cx, cy);
        ctx.rotate(-rr);
        var off = Math.max(-R * 1.2, Math.min(R * 1.2, PITCH_SIGN * P0 * k));
        ctx.globalAlpha = none ? .25 : 1;
        ctx.fillStyle = accent; ctx.globalAlpha *= .42;
        ctx.fillRect(-R * 2, -R * 3 + off, R * 4, R * 3);
        ctx.globalAlpha = none ? .25 : 1;
        ctx.fillStyle = '#a8662a'; ctx.globalAlpha *= .5;
        ctx.fillRect(-R * 2, off, R * 4, R * 3);
        ctx.globalAlpha = none ? .3 : 1;
        ctx.strokeStyle = text; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(-R * 2, off); ctx.lineTo(R * 2, off); ctx.stroke();
        // 俯仰刻度：每 5°，10° 的寫數字
        ctx.lineWidth = 1; ctx.font = '9px ' + mono; ctx.fillStyle = text; ctx.textBaseline = 'middle';
        for (var d = -40; d <= 40; d += 5) {
            if (!d) continue;
            var yy = off - d * k, half = d % 10 ? R * .14 : R * .28;
            if (Math.abs(yy) > R) continue;
            ctx.globalAlpha = none ? .2 : .75;
            ctx.beginPath(); ctx.moveTo(-half, yy); ctx.lineTo(half, yy); ctx.stroke();
            if (!(d % 10)) { ctx.textAlign = 'left'; ctx.fillText(Math.abs(d), half + 4, yy); }
        }
        ctx.restore();

        // --- 外圈與滾轉刻度 ---
        ctx.strokeStyle = line; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = muted; ctx.lineWidth = 1.2;
        [-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60].forEach(function (a) {
            var t = (a - 90) * Math.PI / 180, l = a % 30 ? 5 : 9;
            ctx.beginPath();
            ctx.moveTo(cx + Math.cos(t) * R, cy + Math.sin(t) * R);
            ctx.lineTo(cx + Math.cos(t) * (R + l), cy + Math.sin(t) * (R + l));
            ctx.stroke();
        });
        // 滾轉指標（跟著地平線轉）
        if (!none) {
            ctx.save();
            ctx.translate(cx, cy); ctx.rotate(-rr);
            ctx.fillStyle = warn;
            ctx.beginPath(); ctx.moveTo(0, -R + 1); ctx.lineTo(-5, -R + 10); ctx.lineTo(5, -R + 10); ctx.closePath(); ctx.fill();
            ctx.restore();
        }

        // --- 固定的機身符號 ---
        ctx.strokeStyle = warn; ctx.fillStyle = warn; ctx.lineWidth = 3; ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(cx - R * .55, cy); ctx.lineTo(cx - R * .18, cy); ctx.lineTo(cx - R * .1, cy + 6);
        ctx.moveTo(cx + R * .55, cy); ctx.lineTo(cx + R * .18, cy); ctx.lineTo(cx + R * .1, cy + 6);
        ctx.stroke();
        ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();

        // --- 數值（左上 / 右上）---
        ctx.font = '10px ' + mono; ctx.textBaseline = 'top'; ctx.fillStyle = muted;
        ctx.textAlign = 'left';
        ctx.fillText(none ? 'NO DATA' : 'R ' + R0.toFixed(1) + '°', 10, 8);
        ctx.textAlign = 'right';
        if (!none) ctx.fillText('P ' + P0.toFixed(1) + '°', W - 10, 8);

        // --- 航向帶（Yaw）：0° 在中間，往左轉（+）刻度往右移 ---
        var ty = H - tapeH, span = 60, pxd = (W - 20) / span, Y0 = yaw || 0;
        ctx.save();
        ctx.beginPath(); ctx.rect(10, ty, W - 20, tapeH - 4); ctx.clip();
        ctx.strokeStyle = muted; ctx.fillStyle = muted; ctx.lineWidth = 1; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.globalAlpha = yaw === null ? .3 : 1;
        var start = Math.ceil((Y0 - span / 2 - 5) / 5) * 5;
        for (var a = start; a <= Y0 + span / 2 + 5; a += 5) {
            var x = cx + (a - Y0) * pxd * -1;
            var big = !(a % 15);
            ctx.beginPath(); ctx.moveTo(x, ty + 2); ctx.lineTo(x, ty + (big ? 10 : 6)); ctx.stroke();
            if (big) {
                var n = ((Math.round(a) % 360) + 540) % 360 - 180;
                ctx.fillText((n > 0 ? '+' : '') + n, x, ty + 12);
            }
        }
        ctx.restore();
        ctx.fillStyle = warn;
        ctx.beginPath(); ctx.moveTo(cx, ty + 9); ctx.lineTo(cx - 5, ty); ctx.lineTo(cx + 5, ty); ctx.closePath(); ctx.fill();
        ctx.fillStyle = muted; ctx.font = '10px ' + mono; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        if (yaw !== null) ctx.fillText('Y ' + Y0.toFixed(1) + '°', 10, ty - 14);
    }

    function init() {
        initKeys();
        initPath();
        initHorizon();
        initExpand();
        setInterval(function () { sample(); draw(); drawHorizons(); paintWalking(); }, 100);
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
