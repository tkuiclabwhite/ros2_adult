// =============================================================================
// design_common/motor-table.js — 馬達位置表的條狀圖 + 人形圖連動
// -----------------------------------------------------------------------------
// 1. 馬達規格（window.HuroMotors）
//    型號與刻度一律取自 js/motor_spec.js（window.MOTOR_SPEC），這裡不再寫死。
//    目前：手與腰 XM540-W270、頭 XM430-W210、
//          腳 16/19/22/25 H54-100-S500-R、其餘腳 H42-20-S300-R
//    條狀圖一律換算成角度（相對各型號的中心）。
//
// 2. 條狀圖：右側 30 個位置欄位下方一條細線，從中間（0°）往左右長，
//    長度 = 偏離中心的角度（±180° 為滿格），超出範圍顯示警告色。
//
// 3. 連動：
//    - 滑過人形圖的馬達點 → 右邊對應那一列亮起來，並顯示小標籤（ID、部位、型號、刻度、角度）
//    - 滑過右邊某一列     → 人形圖上那顆點亮起來
//    - 滑過部位按鈕 / 部位標題（LEFT LEG…）→ 整組點一起亮
//
// 只讀取畫面上的數值，不呼叫任何會送出指令的函式。
// =============================================================================
(function () {
    'use strict';

    // ---------- 1. 馬達規格 ----------
    var MS = window.MOTOR_SPEC;
    var FALLBACK = { name: 'X 系列', series: 'X', center: 2048, ticksPerRev: 4096, min: 0, max: 4095 };
    var PART_NAME = {
        left_hand: '左手', right_hand: '右手', waist: '腰',
        left_leg: '左腳', right_leg: '右腳', head: '頭',
    };

    function spec(id) { return MS ? MS.model(id) : FALLBACK; }
    function isPro(id) { return spec(id).series === 'PRO'; }
    function toDeg(id, v) {
        var s = spec(id);
        return (v - s.center) * 360 / s.ticksPerRev;
    }
    function partOf(id) {
        if (typeof robotConfig !== 'object') return null;
        for (var p in robotConfig) {
            if (robotConfig[p].some(function (m) { return m.id === id; })) return p;
        }
        return null;
    }

    window.HuroMotors = {
        PRO_IDS: MS ? MS.PRO_IDS : [],
        spec: spec,
        isPro: isPro,
        toDeg: toDeg,
        partOf: partOf,
        // 數值閃爍的門檻：約 0.7° 以內的抖動不算變化（motion.js 使用）
        noise: function (id) { return Math.max(1, Math.round(spec(id).ticksPerRev * 0.7 / 360)); },
    };

    function $(id) { return document.getElementById(id); }
    function fmtDeg(d) { return (d > 0 ? '+' : '') + d.toFixed(1) + '°'; }

    // ---------- 2. 條狀圖 ----------
    var bars = {};      // id -> { input, fill, last }

    function buildBars() {
        for (var id = 1; id <= 30; id++) {
            var input = $('motor_val_' + id);
            if (!input || !input.parentNode) continue;
            var td = input.parentNode;
            td.classList.add('mbar-cell');
            var bar = document.createElement('span');
            bar.className = 'mbar' + (isPro(id) ? ' pro' : '');
            var fill = document.createElement('span');
            fill.className = 'mbar-fill';
            bar.appendChild(fill);
            td.appendChild(bar);
            bars[id] = { input: input, fill: fill, bar: bar, last: null };
        }
    }

    function updateBars() {
        for (var id in bars) {
            var b = bars[id];
            var raw = b.input.value;
            if (raw === b.last) continue;
            b.last = raw;
            var v = parseFloat(raw);
            if (isNaN(v)) continue;
            var n = +id;
            var deg = toDeg(n, v);
            var s = spec(n);
            var over = v < s.min || v > s.max;
            var pct = Math.max(-50, Math.min(50, deg / 360 * 100));
            b.fill.style.left = (pct >= 0 ? 50 : 50 + pct) + '%';
            b.fill.style.width = Math.abs(pct) + '%';
            b.bar.classList.toggle('over', over);
            b.input.title = 'ID ' + n + ' · ' + s.name + ' · ' + fmtDeg(deg) + (over ? '（超出範圍）' : '');
        }
    }

    // ---------- 3. 連動 ----------
    var tip;
    function rowOf(id) {
        var input = $('motor_val_' + id);
        return input ? input.closest('tr') : null;
    }
    function dotOf(id) { return $('pos-btn-' + id); }

    function light(ids, on) {
        ids.forEach(function (id) {
            var d = dotOf(id), r = rowOf(id);
            if (d) d.classList.toggle('m-link', on);
            if (r) r.classList.toggle('m-link', on);
        });
    }

    function showTip(id) {
        var d = dotOf(id);
        if (!d || !tip) return;
        // 編號已經寫在標籤上，這裡只補「部位 · 型號」。
        // 刻度與角度只有真的收到過回授（Interface.js 標 data-live）才顯示，
        // 否則欄位上的 0 會被換算成 −180°，看起來像馬達真的轉到那裡。
        var input = $('motor_val_' + id);
        var live = input && input.dataset.live === '1';
        var v = live ? parseFloat(input.value) : NaN;
        var part = partOf(id);
        var s = spec(id);
        tip.innerHTML =
            '<span>' + (PART_NAME[part] ? PART_NAME[part] + ' · ' : '') + (s.key || s.name) + '</span>' +
            (isNaN(v) ? '' : '<span class="mt-val">' + v + '<em>' + fmtDeg(toDeg(id, v)) + '</em></span>');
        // 放在點的上方，太靠上就改放下方
        var top = d.offsetTop - 8;
        tip.classList.toggle('below', top < 60);
        // 左右兩排的標籤靠近圖邊，提示框以標籤為中心會超出去，往內收
        var half = tip.offsetWidth / 2, boxW = tip.parentNode.clientWidth;
        var cx = d.offsetLeft + d.offsetWidth / 2;
        tip.style.left = Math.max(half + 4, Math.min(boxW - half - 4, cx)) + 'px';
        tip.style.top = (top < 60 ? d.offsetTop + d.offsetHeight + 8 : top) + 'px';
        tip.classList.add('show');
    }
    function hideTip() { if (tip) tip.classList.remove('show'); }

    function idsOfPart(part) {
        return (typeof robotConfig === 'object' && robotConfig[part])
            ? robotConfig[part].map(function (m) { return m.id; })
            : [];
    }

    function bindLinks() {
        var holder = document.querySelector('.robot-overlay-container');
        if (holder) {
            tip = document.createElement('div');
            tip.className = 'motor-tip';
            holder.appendChild(tip);
        }

        // 人形圖的點
        for (var id = 1; id <= 30; id++) {
            (function (id) {
                var d = dotOf(id);
                if (!d) return;
                d.addEventListener('mouseenter', function () { light([id], true); showTip(id); });
                d.addEventListener('mouseleave', function () { light([id], false); hideTip(); });
                var r = rowOf(id);
                if (r) {
                    r.addEventListener('mouseenter', function () { light([id], true); });
                    r.addEventListener('mouseleave', function () { light([id], false); });
                }
            })(id);
        }

        // 部位按鈕與部位標題
        Object.keys(PART_NAME).forEach(function (part) {
            var targets = [$('btn_' + part), $('header_' + part)];
            var group = $('div_wrapper_' + part);
            targets.forEach(function (el) {
                if (!el) return;
                el.addEventListener('mouseenter', function () {
                    light(idsOfPart(part), true);
                    if (group) group.classList.add('m-link');
                });
                el.addEventListener('mouseleave', function () {
                    light(idsOfPart(part), false);
                    if (group) group.classList.remove('m-link');
                });
            });
        });
    }

    function init() {
        buildBars();
        bindLinks();
        updateBars();
        setInterval(updateBars, 100);   // 資料是 50Hz，畫面 10Hz 更新就夠順
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
