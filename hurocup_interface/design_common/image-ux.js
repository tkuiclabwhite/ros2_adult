// =============================================================================
// design_common/image-ux.js — ImageProcess 頁面的畫面增強（搭配 image-process.css）
// -----------------------------------------------------------------------------
// 跟其他 design_common 腳本一樣：只「看」畫面狀態、加 class / CSS 變數，
// 不改任何既有函式、不送任何 ROS 訊息。拿掉這支頁面功能完全不受影響。
//
//   1. 影像框：未連線 / 等待影像 / 沒有影像 / LIVE 四種狀態 + 目前的 topic 名稱
//      「沒有影像」時可以按「重新載入」（呼叫原本的 changeLeftView / changeRightView）
//   2. 滑桿：軌道畫出實際意義
//        Hue / Saturation / Brightness —— 對應的色彩漸層，範圍外變暗
//        深度 dmin~dmax —— 選取的區間亮起來
//        頭部位置 —— 從 2048 中心往外長
//      另外 HSV 範圍做一條「預覽色帶」
//   3. 相機溫度：依溫度分級（正常 / 偏高 / 過熱）上色，過熱會閃
//   4. 右側面板切換時的過場
//   5. 按鈕狀態：頭部扭力開著時亮綠色、Topic Hz 面板開著時亮起、
//      Save / Build 等待回應時顯示「處理中」
//   6. 數值框被程式改掉（讀取參數）時閃一下；自己拖滑桿造成的不閃
// =============================================================================
(function () {
    'use strict';

    function $(id) { return document.getElementById(id); }
    function num(v, d) { v = Number(v); return isNaN(v) ? d : v; }
    var root = document.documentElement;
    function online() { return root.classList.contains('conn-online'); }

    function replay(el, cls, ms) {
        el.classList.remove(cls);
        void el.offsetWidth;
        el.classList.add(cls);
        clearTimeout(el['_m_' + cls]);
        el['_m_' + cls] = setTimeout(function () { el.classList.remove(cls); }, ms);
    }

    // ---------- 1. 影像框 ----------
    var TITLES = { off: '未連線', wait: '等待影像…', err: '沒有影像', live: '' };
    function topicOf(src) {
        var m = /[?&]topic=([^&]+)/.exec(src || '');
        return m ? decodeURIComponent(m[1]) : '';
    }
    function setupFrame(frameId, imgId, selectId, reloadFn) {
        var frame = $(frameId), img = $(imgId);
        if (!frame || !img) return null;
        frame.classList.add('ip-frame');

        var ov = document.createElement('div');
        ov.className = 'vf-overlay';
        ov.innerHTML = '<div class="vf-state"><span class="vf-icon"></span>' +
            '<b class="vf-title"></b><span class="vf-sub"></span>' +
            '<button type="button" class="vf-reload">重新載入</button></div>';
        var chip = document.createElement('span');
        chip.className = 'vf-topic';
        chip.innerHTML = '<i></i><span class="vf-live">LIVE</span><span class="vf-name"></span>';
        frame.appendChild(ov);
        frame.appendChild(chip);

        ov.querySelector('.vf-reload').addEventListener('click', function () {
            var sel = $(selectId);
            if (!sel || typeof window[reloadFn] !== 'function') return;
            // 同一個網址重設不一定會重新抓，先清空再交給原本的切換函式
            img.removeAttribute('src');
            window[reloadFn](sel.value);
        });

        var lastSrc = null, changedAt = 0, errored = false;
        img.addEventListener('error', function () { errored = true; tick(); });
        img.addEventListener('load', function () { errored = false; tick(); });

        function tick() {
            var src = img.getAttribute('src') || '';
            if (src !== lastSrc) {
                lastSrc = src;
                changedAt = Date.now();
                errored = false;
                var t = topicOf(src);
                chip.querySelector('.vf-name').textContent = t || '—';
                ov.querySelector('.vf-sub').textContent = t;
                replay(frame, 'vf-switch', 500);
            }
            var st;
            if (frame.dataset.demo === 'live') st = 'live';
            else if (!online() || img.style.display === 'none') st = 'off';
            else if (errored) st = 'err';
            else if (img.naturalWidth > 0 && Date.now() - changedAt > 300) st = 'live';
            else st = 'wait';
            if (frame.dataset.state !== st) {
                frame.dataset.state = st;
                ov.querySelector('.vf-title').textContent = TITLES[st];
            }
        }
        return tick;
    }

    // ---------- 2. 滑桿軌道 ----------
    function hsv2rgb(h, s, v) {
        h = (h * 2) % 360; s /= 255; v /= 255;
        var c = v * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = v - c, r, g, b;
        if (h < 60) { r = c; g = x; b = 0; } else if (h < 120) { r = x; g = c; b = 0; }
        else if (h < 180) { r = 0; g = c; b = x; } else if (h < 240) { r = 0; g = x; b = c; }
        else if (h < 300) { r = x; g = 0; b = c; } else { r = c; g = 0; b = x; }
        return 'rgb(' + Math.round((r + m) * 255) + ',' + Math.round((g + m) * 255) + ',' + Math.round((b + m) * 255) + ')';
    }
    // 漸層上的位置要對齊滑桿圓點的中心（左右各縮 7px）
    function at(f) { return 'calc(7px + (100% - 14px) * ' + Math.max(0, Math.min(1, f)).toFixed(4) + ')'; }
    function frac(el, v) {
        var lo = num(el.min, 0), hi = num(el.max, 100);
        return hi > lo ? (v - lo) / (hi - lo) : 0;
    }
    function isRtl(el) { return getComputedStyle(el).direction === 'rtl'; }

    var HUE = (function () {
        var stops = [];
        for (var h = 0; h <= 180; h += 15) stops.push(hsv2rgb(h, 255, 255) + ' ' + at(h / 180));
        return 'linear-gradient(90deg,' + stops.join(',') + ')';
    })();
    var DIM = 'rgba(0,0,0,0.68)';
    function bandMask(f1, f2) {
        if (f1 > f2) return 'linear-gradient(' + DIM + ',' + DIM + ')';   // min > max：沒有任何範圍
        return 'linear-gradient(90deg,' + DIM + ' 0,' + DIM + ' ' + at(f1) + ',transparent ' + at(f1) + ',transparent ' + at(f2) + ',' + DIM + ' ' + at(f2) + ',' + DIM + ' 100%)';
    }

    var PAIRS = {
        h: ['hminRange', 'hmaxRange'],
        s: ['sminRange', 'smaxRange'],
        v: ['bminRange', 'bmaxRange'],
        d: ['dminRange', 'dmaxRange'],
    };
    var HEAD = ['HorizontalPositionRange', 'VerticalPositionRange', 'RollPositionRange'];
    var lastKey = '';

    function paintSliders() {
        var all = document.querySelectorAll('#container input[type=range]');
        var key = '';
        for (var i = 0; i < all.length; i++) key += all[i].value + (all[i].disabled ? 'x' : '') + ',';
        if (key === lastKey) return;
        lastKey = key;

        var done = {};
        function val(id) { var el = $(id); return el ? num(el.value, 0) : 0; }
        var hmin = val('hminRange'), hmax = val('hmaxRange'),
            smin = val('sminRange'), smax = val('smaxRange'),
            vmin = val('bminRange'), vmax = val('bmaxRange');
        var hm = (hmin + hmax) / 2, sm = (smin + smax) / 2, vm = (vmin + vmax) / 2;

        function set(id, bg) {
            var el = $(id);
            if (!el) return;
            el.style.setProperty('--rt', bg);
            el.classList.add('ip-track');
            done[id] = 1;
        }
        // HSV 三組：色彩漸層 + 範圍外變暗
        var hBand = bandMask(hmin / 180, hmax / 180);
        PAIRS.h.forEach(function (id) { set(id, hBand + ',' + HUE); });
        var sGrad = 'linear-gradient(90deg,' + hsv2rgb(hm, 0, Math.max(vm, 140)) + ' ' + at(0) + ',' + hsv2rgb(hm, 255, Math.max(vm, 140)) + ' ' + at(1) + ')';
        var sBand = bandMask(smin / 255, smax / 255);
        PAIRS.s.forEach(function (id) { set(id, sBand + ',' + sGrad); });
        var vGrad = 'linear-gradient(90deg,#000 ' + at(0) + ',' + hsv2rgb(hm, sm, 255) + ' ' + at(1) + ')';
        var vBand = bandMask(vmin / 255, vmax / 255);
        PAIRS.v.forEach(function (id) { set(id, vBand + ',' + vGrad); });

        // 深度：選取區間用主色
        var dl = $(PAIRS.d[0]);
        if (dl) {
            var f1 = frac(dl, val(PAIRS.d[0])), f2 = frac(dl, val(PAIRS.d[1]));
            var dBand = f1 <= f2
                ? 'linear-gradient(90deg,var(--surface-3) ' + at(f1) + ',var(--accent) ' + at(f1) + ',var(--accent) ' + at(f2) + ',var(--surface-3) ' + at(f2) + ')'
                : 'linear-gradient(var(--off-soft),var(--off-soft))';
            PAIRS.d.forEach(function (id) { set(id, dBand); });
        }

        // 頭部位置：從 2048 中心往外長（Horizontal / Roll 的拉條是左右翻過來的）
        HEAD.forEach(function (id) {
            var el = $(id);
            if (!el) return;
            var fc = frac(el, 2048), fv = frac(el, num(el.value, 2048));
            if (isRtl(el)) { fc = 1 - fc; fv = 1 - fv; }
            var a = Math.min(fc, fv), b = Math.max(fc, fv);
            set(id, 'linear-gradient(90deg,transparent ' + at(fc) + ',var(--text-faint) ' + at(fc) + ',var(--text-faint) calc(' + at(fc) + ' + 2px),transparent calc(' + at(fc) + ' + 2px)),' +
                'linear-gradient(90deg,var(--surface-3) ' + at(a) + ',var(--accent) ' + at(a) + ',var(--accent) ' + at(b) + ',var(--surface-3) ' + at(b) + ')');
        });

        // 其他：從左邊填到目前值
        for (var k = 0; k < all.length; k++) {
            var el = all[k];
            if (!el.id || done[el.id]) continue;
            var f = frac(el, num(el.value, 0));
            if (isRtl(el)) f = 1 - f;
            set(el.id, 'linear-gradient(90deg,var(--accent) ' + at(f) + ',var(--surface-3) ' + at(f) + ')');
        }

        // HSV 預覽色帶 + 色條遮罩
        var pv = $('hsv-preview'), pt = $('hsv-preview-text');
        var empty = hmin > hmax || smin > smax || vmin > vmax;
        if (pv) {
            if (empty) {
                pv.style.background = '';
                pv.classList.add('empty');
            } else {
                var stops = [];
                for (var n = 0; n <= 6; n++) {
                    var h = hmin + (hmax - hmin) * n / 6;
                    stops.push(hsv2rgb(h, sm, vm));
                }
                pv.style.background = 'linear-gradient(90deg,' + stops.join(',') + ')';
                pv.classList.remove('empty');
            }
        }
        if (pt) pt.textContent = empty ? '範圍無效（min > max）' : 'H ' + hmin + '–' + hmax + ' · S ' + smin + '–' + smax + ' · V ' + vmin + '–' + vmax;
        var hl = document.querySelector('.hue-strip .hs-l'), hr = document.querySelector('.hue-strip .hs-r');
        if (hl && hr) {
            hl.style.width = (Math.min(hmin, hmax) / 180 * 100) + '%';
            hr.style.width = ((180 - Math.max(hmin, hmax)) / 180 * 100) + '%';
        }
    }

    // ---------- 3. 相機溫度 ----------
    function paintTemp() {
        var el = $('ZedTemp');
        if (!el) return;
        var c = parseFloat(el.textContent);
        var lv = isNaN(c) ? 'none' : c > 70 ? 'hot' : c > 60 ? 'warm' : 'ok';
        if (el.dataset.level !== lv) el.dataset.level = lv;
    }

    // ---------- 4. 右側面板切換 ----------
    function watchPanels() {
        if (!window.MutationObserver) return;
        ['HSV_Range', 'Depth_Range', 'Overlap_Range'].forEach(function (id) {
            var el = $(id);
            if (!el) return;
            var shown = el.style.display !== 'none';
            new MutationObserver(function () {
                var now = el.style.display !== 'none';
                if (now && !shown) replay(el, 'm-panel-in', 450);
                shown = now;
            }).observe(el, { attributes: true, attributeFilter: ['style'] });
        });
    }

    // ---------- 5. 按鈕狀態 ----------
    var BUSY = ['SaveColorModel', 'BuildColorModel', 'SaveDepthModel', 'BuildDepthModel', 'SaveOverlapModel', 'BuildOverlapModel'];
    function paintButtons() {
        var tq = $('B_ColorModelForm');
        if (tq) tq.classList.toggle('on', window.isHeadTorqueOn === true);
        var hz = $('B_TopicHz'), fl = $('topic-hz-float');
        if (hz && fl) hz.classList.toggle('on', fl.style.display === 'block');
        BUSY.forEach(function (id) {
            var b = $(id);
            if (b) b.classList.toggle('is-busy', b.disabled && online());
        });
    }

    // ---------- 6. 數值框閃一下 ----------
    var userInputAt = 0;
    document.addEventListener('input', function () { userInputAt = Date.now(); }, true);
    document.addEventListener('change', function () { userInputAt = Date.now(); }, true);
    function watchValueBoxes() {
        var boxes = Array.prototype.slice.call(document.querySelectorAll('#container .ValueText'));
        var prev = boxes.map(function (b) { return b.value; });
        setInterval(function () {
            var quiet = Date.now() - userInputAt > 600;
            for (var i = 0; i < boxes.length; i++) {
                var v = boxes[i].value;
                if (v === prev[i]) continue;
                prev[i] = v;
                if (quiet && document.activeElement !== boxes[i] && !root.matches('[data-perf="on"]')) replay(boxes[i], 'm-flash', 700);
            }
        }, 150);
    }

    function init() {
        var ticks = [
            setupFrame('div_orign_image', 'orign_image', 'left-view-select', 'changeLeftView'),
            setupFrame('div_color_image', 'color_image', 'right-view-select', 'changeRightView'),
        ].filter(Boolean);
        document.querySelectorAll('#container input[type=range]').forEach(function (el) {
            el.addEventListener('input', paintSliders);
        });
        watchPanels();
        watchValueBoxes();
        paintSliders();
        setInterval(function () {
            ticks.forEach(function (t) { t(); });
            paintSliders();
            paintTemp();
            paintButtons();
        }, 200);
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
