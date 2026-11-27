// =============================================================================
// design_common/image-demo.js — ImageProcess 頁面的展示模式（搭配 demo.js）
// -----------------------------------------------------------------------------
// 只有網址加 ?demo=1 時才動作（demo.js 會建立 window.HuroDemo）。
// 必須在 demo.js 之後、頁面內嵌的 ROS 程式之前同步載入。
//
// 做三件事：
//   1. 假的服務回應：/LoadHSVInfo、/ZedCameraInfo、/LoadDepthInfo、/LoadOverlapInfo、
//      Save / Build 都會回應（跟真的一樣，沒連線時先排隊、連上才送出）
//   2. 觀察頁面送出的 topic（demo.js 已經讓它們送不出去），記下 HSV / 深度 / 疊合 /
//      頭部 / 相機參數，讓假畫面跟著變
//   3. 假的影像：左邊是場景（可被頭部拉條、Zoom、曝光影響），右邊依下拉選單
//      畫出色模遮罩 / 深度遮罩 / 疊合結果；再加上相機溫度
// =============================================================================
(function () {
    'use strict';

    if (!window.HuroDemo || !window.ROSLIB) return;

    function $(id) { return document.getElementById(id); }
    function rand(n) { return Math.floor(Math.random() * n); }
    function num(v, d) { v = Number(v); return isNaN(v) ? d : v; }

    // ---------- 假資料（服務回應與畫面共用）----------
    var COLORS = ['orange', 'yellow', 'blue', 'green', 'black', 'red', 'white', 'others'];
    var store = {
        // OpenCV HSV：H 0~180、S/V 0~255
        hsv: {
            orange: { hmin: 5,  hmax: 22,  smin: 120, smax: 255, vmin: 110, vmax: 255 },
            yellow: { hmin: 22, hmax: 38,  smin: 100, smax: 255, vmin: 120, vmax: 255 },
            blue:   { hmin: 95, hmax: 125, smin: 110, smax: 255, vmin: 60,  vmax: 255 },
            green:  { hmin: 55, hmax: 85,  smin: 90,  smax: 255, vmin: 50,  vmax: 255 },
            black:  { hmin: 0,  hmax: 180, smin: 0,   smax: 255, vmin: 0,   vmax: 45  },
            red:    { hmin: 0,  hmax: 6,   smin: 130, smax: 255, vmin: 90,  vmax: 255 },
            white:  { hmin: 0,  hmax: 180, smin: 0,   smax: 40,  vmin: 200, vmax: 255 },
            others: { hmin: 0,  hmax: 180, smin: 0,   smax: 255, vmin: 0,   vmax: 255 },
        },
        depth: {},
        sets: {},
        cam: {
            auto_exposure_gain: false, exposure: 62, gain: 45, auto_whitebalance: true,
            whitebalance_temperature: 46, saturation: 5, denoising: 50, gamma: 7, zoomin: 1.0,
        },
        head: { 1: 2048, 2: 2048, 3: 2048 },
    };
    for (var d = 1; d <= 8; d++) store.depth['D' + d] = { dmin: 20 + (d - 1) * 100, dmax: 260 + (d - 1) * 100 };
    // 前 5 組啟用，距離錯開，畫面上通常會有幾顆被框到
    var SET_DIST = ['D1', 'D2', 'D3', 'D2', 'D1', 'D4', 'D5', 'D6'];
    for (var s = 1; s <= 8; s++) store.sets[s] = { color: COLORS[(s - 1) % 7], distance: SET_DIST[s - 1], enable: s <= 5 };

    function copy(o) { var r = {}; for (var k in o) r[k] = o[k]; return r; }

    var FAKE = {
        '/LoadHSVInfo': function (req) { return copy(store.hsv[req.colorlabel] || store.hsv.others); },
        '/ZedCameraInfo': function () { return copy(store.cam); },
        '/LoadDepthInfo': function (req) { return copy(store.depth[req.distancelabel] || store.depth.D1); },
        '/LoadOverlapInfo': function (req) { return copy(store.sets[req.setid] || store.sets[1]); },
        '/SaveHSV': function () { return { already: true }; },
        '/BuildModel': function () { return { already: true }; },
        '/SaveDepth': function () { return { already: true }; },
        '/BuildDepthModel': function () { return { already: true }; },
        '/SaveOverlap': function () { return { already: true }; },
        '/BuildOverlapModel': function () { return { already: true }; },
    };

    // ---------- 1. 服務：沒連線時排隊，連上才回應（roslib 真實的行為）----------
    var queue = [];
    function answer(name, req, cb) {
        var fn = FAKE[name];
        if (!fn || typeof cb !== 'function') return;
        // Save / Build 慢一點，看得到按鈕「處理中」
        var delay = /Save|Build/.test(name) ? 900 + rand(700) : 120 + rand(220);
        setTimeout(function () {
            if (!HuroDemo.isConnected()) { queue.push([name, req, cb]); return; }
            try { cb(fn(req || {})); } catch (e) { console.warn('[DEMO] ' + name + ' 回應處理出錯:', e); }
        }, delay);
    }
    ROSLIB.Service.prototype.callService = function (req, cb) {
        if (!HuroDemo.isConnected()) { queue.push([this.name, req, cb]); return; }
        answer(this.name, req, cb);
    };
    HuroDemo.onConnect(function (on) {
        if (!on) return;
        var q = queue;
        queue = [];
        q.forEach(function (x) { answer(x[0], x[1], x[2]); });
    });

    // ---------- 2. 觀察送出的 topic（實際上不會送出）----------
    var origPublish = ROSLIB.Topic.prototype.publish;
    ROSLIB.Topic.prototype.publish = function (msg) {
        try { observe(this.name, msg || {}); } catch (e) { /* 展示用，忽略 */ }
        return origPublish.apply(this, arguments);
    };
    function observe(name, m) {
        if (name === '/HSVValue_Topic') {
            var lab = $('colorlabel') ? $('colorlabel').value : 'orange';
            store.hsv[lab] = { hmin: m.hmin, hmax: m.hmax, smin: m.smin, smax: m.smax, vmin: m.vmin, vmax: m.vmax };
        } else if (name === '/DepthValue_Topic') {
            store.depth[window.DistanceSelect || 'D1'] = { dmin: m.dmin, dmax: m.dmax };
        } else if (name === '/OverlapValue_Topic') {
            store.sets[m.setid] = { color: m.color, distance: m.distance, enable: !!m.enable };
        } else if (name === '/Head_Topic') {
            store.head[m.id] = m.position;
        } else if (name === '/ZedCamera_Topic') {
            for (var k in m) if (k in store.cam) store.cam[k] = m[k];
        }
    }

    // ---------- 3. 假畫面 ----------
    var W = 480, H = 300, HORIZON = 0.42;

    function hsv2rgb(h, s, v) {            // OpenCV 範圍 → [r,g,b]
        h = (h * 2) % 360; s /= 255; v /= 255;
        var c = v * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = v - c, r, g, b;
        if (h < 60) { r = c; g = x; b = 0; } else if (h < 120) { r = x; g = c; b = 0; }
        else if (h < 180) { r = 0; g = c; b = x; } else if (h < 240) { r = 0; g = x; b = c; }
        else if (h < 300) { r = x; g = 0; b = c; } else { r = c; g = 0; b = x; }
        return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
    }
    function rgb(a, k) { k = k || 1; return 'rgb(' + Math.min(255, a[0] * k | 0) + ',' + Math.min(255, a[1] * k | 0) + ',' + Math.min(255, a[2] * k | 0) + ')'; }

    // 場景裡的物件：顏色（OpenCV HSV）+ 地板上的位置 u（左右 -1~1）、d（遠 0 ~ 近 1）
    var BALLS = [
        { color: 'orange', hsv: [12, 215, 235] },
        { color: 'yellow', hsv: [29, 190, 240] },
        { color: 'blue',   hsv: [108, 205, 175] },
        { color: 'green',  hsv: [68, 170, 150] },
        { color: 'red',    hsv: [2, 215, 205] },
        { color: 'white',  hsv: [0, 12, 238] },
        { color: 'black',  hsv: [0, 10, 32] },
    ];
    BALLS.forEach(function (b, i) {
        b.u = -0.8 + i * 0.27;
        b.d = 0.2 + Math.random() * 0.7;
        b.vu = (Math.random() - 0.5) * 0.006;
        b.vd = (Math.random() - 0.5) * 0.004;
        b.rgb = hsv2rgb(b.hsv[0], b.hsv[1], b.hsv[2]);
    });
    var FLOOR_HSV = [52, 70, 95], WALL_HSV = [105, 40, 60];
    var SET_COLORS = ['#ff5577', '#22c55e', '#0099ff', '#ffd24d', '#d44df0', '#ff7a3d', '#00e5ff', '#ffffff'];

    function distOf(d) { return Math.round(30 + (1 - d) * 650); }           // cm
    function screen(b) {
        var y = H * HORIZON + H * (1 - HORIZON) * b.d;
        var spread = 0.25 + 0.75 * b.d;
        return { x: W / 2 + b.u * W * 0.5 * spread, y: y, r: 5 + 24 * b.d };
    }
    function step() {
        BALLS.forEach(function (b) {
            b.u += b.vu; b.d += b.vd;
            if (b.u < -0.95 || b.u > 0.95) b.vu = -b.vu;
            if (b.d < 0.08 || b.d > 0.95) b.vd = -b.vd;
            if (Math.random() < 0.01) b.vu += (Math.random() - 0.5) * 0.002;
        });
    }
    function inRange(hsv, r) {
        return hsv[0] >= r.hmin && hsv[0] <= r.hmax && hsv[1] >= r.smin && hsv[1] <= r.smax && hsv[2] >= r.vmin && hsv[2] <= r.vmax;
    }
    function inDepth(cm, label) { var r = store.depth[label]; return !!r && cm >= r.dmin && cm <= r.dmax; }

    // 頭部拉條 → 視角：水平平移、垂直平移、Roll 旋轉
    function applyHead(ctx) {
        var px = (num(store.head[1], 2048) - 2048) / 1024 * W * 0.35;
        var py = (num(store.head[2], 2048) - 2048) / 1024 * H * 0.35;
        var roll = (num(store.head[3], 2048) - 2048) / 4096 * Math.PI * 2;
        var z = Math.max(1, num(window.CamZoomInValue, 1));
        ctx.translate(W / 2, H / 2);
        ctx.rotate(roll);
        ctx.scale(z, z);
        ctx.translate(-W / 2 + px, -H / 2 + py);
    }

    function drawCamera(ctx, t) {
        ctx.save();
        // 曝光 / 增益 / 飽和度 / gamma → 畫面亮度與色彩
        var c = store.cam;
        var bright = c.auto_exposure_gain ? 1 : 0.45 + num(c.exposure, 60) / 100 * 0.7 + num(c.gain, 40) / 100 * 0.45;
        var sat = num(c.saturation, 4) / 4;
        var gam = 0.8 + (9 - num(c.gamma, 7)) * 0.06;
        ctx.filter = 'brightness(' + (bright * gam).toFixed(2) + ') saturate(' + sat.toFixed(2) + ')';
        ctx.fillStyle = '#111';
        ctx.fillRect(0, 0, W, H);
        applyHead(ctx);
        var ext = 400;   // 平移 / 旋轉時邊緣也要有東西
        var g = ctx.createLinearGradient(0, -ext, 0, H * HORIZON);
        g.addColorStop(0, '#1d2228'); g.addColorStop(1, rgb(hsv2rgb(WALL_HSV[0], WALL_HSV[1], WALL_HSV[2])));
        ctx.fillStyle = g;
        ctx.fillRect(-ext, -ext, W + ext * 2, H * HORIZON + ext);
        g = ctx.createLinearGradient(0, H * HORIZON, 0, H + ext);
        g.addColorStop(0, rgb(hsv2rgb(FLOOR_HSV[0], FLOOR_HSV[1], FLOOR_HSV[2]), 0.75));
        g.addColorStop(1, rgb(hsv2rgb(FLOOR_HSV[0], FLOOR_HSV[1], FLOOR_HSV[2]), 1.3));
        ctx.fillStyle = g;
        ctx.fillRect(-ext, H * HORIZON, W + ext * 2, H * (1 - HORIZON) + ext);
        // 地板透視線
        ctx.strokeStyle = 'rgba(255,255,255,0.10)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (var i = -8; i <= 8; i++) { ctx.moveTo(W / 2 + i * 14, H * HORIZON); ctx.lineTo(W / 2 + i * 150, H + ext); }
        for (var k = 1; k <= 9; k++) { var y = H * HORIZON + H * (1 - HORIZON) * Math.pow(k / 8, 1.8); ctx.moveTo(-ext, y); ctx.lineTo(W + ext, y); }
        ctx.stroke();
        // 球：遠的先畫
        BALLS.slice().sort(function (a, b) { return a.d - b.d; }).forEach(function (b) {
            var p = screen(b);
            ctx.fillStyle = 'rgba(0,0,0,0.35)';
            ctx.beginPath(); ctx.ellipse(p.x, p.y + p.r * 0.9, p.r * 0.9, p.r * 0.25, 0, 0, Math.PI * 2); ctx.fill();
            var rg = ctx.createRadialGradient(p.x - p.r * 0.35, p.y - p.r * 0.4, p.r * 0.1, p.x, p.y, p.r);
            rg.addColorStop(0, rgb(b.rgb, 1.35)); rg.addColorStop(0.6, rgb(b.rgb)); rg.addColorStop(1, rgb(b.rgb, 0.55));
            ctx.fillStyle = rg;
            ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
        });
        ctx.restore();
        noise(ctx, 0.05);
    }

    function drawDepthRaw(ctx) {
        ctx.save();
        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, W, H);
        applyHead(ctx);
        var g = ctx.createLinearGradient(0, H * HORIZON, 0, H);
        g.addColorStop(0, '#1a1a1a'); g.addColorStop(1, '#d0d0d0');
        ctx.fillStyle = g;
        ctx.fillRect(-400, H * HORIZON, W + 800, H);
        ctx.fillStyle = '#121212';
        ctx.fillRect(-400, -400, W + 800, H * HORIZON + 400);
        BALLS.slice().sort(function (a, b) { return a.d - b.d; }).forEach(function (b) {
            var p = screen(b), v = Math.round(40 + 215 * b.d);
            ctx.fillStyle = 'rgb(' + v + ',' + v + ',' + v + ')';
            ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
        });
        ctx.restore();
        noise(ctx, 0.04);
    }

    // 遮罩類畫面：黑底，符合條件的地方塗色
    function drawMask(ctx, test) {
        ctx.save();
        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, W, H);
        applyHead(ctx);
        // 牆與地板也算進去（範圍開太大會整片變白，跟真的一樣）
        var wall = test({ hsv: WALL_HSV, wall: true });
        if (wall) { ctx.fillStyle = wall; ctx.fillRect(-400, -400, W + 800, H * HORIZON + 400); }
        // 地板逐列判斷（深度遮罩只塗距離範圍內的那幾列）
        for (var y = Math.ceil(H * HORIZON); y < H + 200; y += 3) {
            var dd = (y - H * HORIZON) / (H * (1 - HORIZON));
            var f = test({ hsv: FLOOR_HSV, floor: true, cm: distOf(Math.min(1, dd)) });
            if (f) { ctx.fillStyle = f; ctx.fillRect(-400, y, W + 800, 3); }
        }
        BALLS.slice().sort(function (a, b) { return a.d - b.d; }).forEach(function (b) {
            var col = test({ hsv: b.hsv, color: b.color, cm: distOf(b.d) });
            if (!col) return;
            var p = screen(b);
            ctx.fillStyle = col;
            ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
            if (col.label) {
                ctx.font = '600 11px Inter, system-ui, sans-serif';
                ctx.fillText(col.label, p.x + p.r + 4, p.y - p.r * 0.4);
            }
        });
        ctx.restore();
    }

    function currentHsv() {
        function v(id, dflt) { var el = $(id); return el ? num(el.value, dflt) : dflt; }
        return { hmin: v('hminRange', 0), hmax: v('hmaxRange', 180), smin: v('sminRange', 0), smax: v('smaxRange', 255), vmin: v('bminRange', 0), vmax: v('bmaxRange', 255) };
    }

    function drawRight(ctx, mode) {
        if (mode === 'color') {
            var r = currentHsv();
            drawMask(ctx, function (o) { return inRange(o.hsv, r) ? '#fff' : null; });
            noise(ctx, 0.03);
        } else if (mode === 'depth') {
            drawMask(ctx, function (o) {
                if (o.wall || o.cm === undefined) return null;
                return inDepth(o.cm, window.DistanceSelect || 'D1') ? '#fff' : null;
            });
        } else {
            // 疊合：每個啟用的 Set = 顏色 ∩ 距離，用各自的顯示色畫
            drawMask(ctx, function (o) {
                if (!o.color) return null;
                for (var n = 1; n <= 8; n++) {
                    var st = store.sets[n];
                    if (st && st.enable && st.color === o.color && inDepth(o.cm, st.distance)) {
                        var c = new String(SET_COLORS[n - 1]);
                        c.label = 'Set' + n + ' · ' + o.cm + 'cm';
                        return c;
                    }
                }
                return null;
            });
        }
    }

    function noise(ctx, a) {
        ctx.fillStyle = 'rgba(255,255,255,' + a + ')';
        for (var i = 0; i < 140; i++) ctx.fillRect(rand(W), rand(H), 1, 1);
    }

    // ---------- 畫面與頁面接線 ----------
    var streamsDown = false;
    var frames = [];
    function setupFrames() {
        [['div_orign_image', 'orign_image', 'left-view-select', 'left'],
         ['div_color_image', 'color_image', 'right-view-select', 'right']].forEach(function (x) {
            var frame = $(x[0]), img = $(x[1]);
            if (!frame || !img) return;
            var cv = document.createElement('canvas');
            cv.width = W; cv.height = H;
            cv.className = 'demo-cam';
            frame.appendChild(cv);
            frames.push({ frame: frame, img: img, cv: cv, ctx: cv.getContext('2d'), sel: $(x[2]), side: x[3] });
        });
    }
    var last = 0;
    function loop(t) {
        requestAnimationFrame(loop);
        if (t - last < 50) return;      // 約 20 fps
        last = t;
        var live = HuroDemo.isConnected() && !streamsDown;
        if (live) step();
        frames.forEach(function (f) {
            var on = live && f.img.style.display !== 'none';
            f.cv.style.display = on ? 'block' : 'none';
            if (on) f.frame.dataset.demo = 'live'; else delete f.frame.dataset.demo;
            if (!on) return;
            var mode = f.sel ? f.sel.value : '';
            if (f.side === 'left') { if (mode === 'depth') drawDepthRaw(f.ctx); else drawCamera(f.ctx, t); }
            else drawRight(f.ctx, mode);
        });
    }

    // ---------- 相機溫度（真的 topic 是 1Hz）----------
    var temp = 47 + Math.random() * 3, tempTarget = null;
    function tempTick() {
        if (!HuroDemo.isConnected() || typeof window.updateZedTemp !== 'function') return;
        if (tempTarget !== null) temp += (tempTarget - temp) * 0.35;
        else temp += (Math.random() - 0.45) * 0.4;
        temp = Math.max(30, Math.min(80, temp));
        window.ZedTempLastMsgTime = Date.now();
        window.updateZedTemp(temp);
    }
    function heat(target) { tempTarget = target; if (!HuroDemo.isConnected()) return; for (var i = 0; i < 4; i++) tempTick(); }

    HuroDemo.extend({
        sections: [
            { title: '影像（假畫面會跟著滑桿、下拉選單、頭部拉條變化）', buttons: [
                ['影像中斷', function () { streamsDown = true; }],
                ['恢復影像', function () { streamsDown = false; }],
            ] },
            { title: '相機溫度', buttons: [
                ['正常', function () { heat(48); }],
                ['偏高 65°C', function () { heat(65); }],
                ['過熱 73°C', function () { heat(73.5); }],
            ] },
        ],
        auto: [tempTick],
    });

    function start() {
        setupFrames();
        requestAnimationFrame(loop);
        setInterval(tempTick, 1000);
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
