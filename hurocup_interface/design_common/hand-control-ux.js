// =============================================================================
// design_common/hand-control-ux.js — HandControl 畫面增強（只有新版，只觀察，不改原函式）
// -----------------------------------------------------------------------------
// 1. 滑桿已填的部分上色：把每條滑桿的值換成 CSS 變數 --fill（hand-control.css 用它畫軌道）。
//    原本的程式會直接改 slider.value（跟著節點回報的 target 走），不會觸發事件，
//    所以除了 input 事件之外，每 150ms 再檢查一次。
//
// 2. 馬達狀態：原本每隻手下面有一張 Version / Temp / Fault / Torque / TouchType 的表
//    （數字一排，看不出意思）。新版把那張表藏起來（hand-control.css），改成：
//      - 關節表多兩欄「溫度」「故障」：每顆馬達一個值，跟那一軸放在同一列
//          溫度 ≥ 60°C 紅（跟原本標紅的門檻一樣）、≥ 50 橘
//          故障 = 硬體回報的故障碼（SDK 0x35），0 = 正常，其他顯示紅色代碼
//      - 平常不會變的資訊不佔位置，只在異常時出現（2026-11-25 使用者意見）：
//          韌體版本：放在 ONLINE 標籤的提示文字
//          觸覺：-1 = 沒有感測器 → 標題旁出現「沒有觸覺感測，不能夾持」
//                （2 = 矩陣式、1 = 點式，正常就不顯示）
//          扭矩上限回讀（硬體回讀的設定值，不是負載）：跟設定不同時，Torque 列後面出現「硬體 250」
//    資料另外訂一次 /hand/status，不改頁面原本的 onStatus。
//
// 3. 夾持「目前壓力」：原本是一長串文字（thu 64/250 ind 57/250…），改成五指壓力條，
//    跟 HandMotion 的壓力欄一樣：直線是門檻、到門檻變橘、已觸發的手指加橘框。
//    原本的 #hc-mass 還在（原函式照樣寫），只是用 CSS 藏起來。
//
// 4. 壓力門檻快捷鈕：輕觸 50／輕握 100／紮實 200，按了把值填進 All 旁的格子再按 All
//    （呼叫原本的 setAllThreshold）。數值是使用者指定的（2026-11-26）。
// =============================================================================
(function () {
    'use strict';

    function $(id) { return document.getElementById(id); }
    var SIDES = ['left', 'right'], NJ = 6;

    // ---------- 1. 滑桿填色 ----------
    function paint(r) {
        var min = +r.min || 0, max = +r.max || 100;
        var p = ((+r.value - min) / (max - min || 1) * 100).toFixed(1) + '%';
        if (r.style.getPropertyValue('--fill') !== p) r.style.setProperty('--fill', p);
    }
    function paintAll() {
        document.querySelectorAll('#container input[type=range]').forEach(paint);
    }

    // ---------- 2. 馬達狀態 ----------
    var cells = {}, chips = {};   // cells[side][j] = { temp, fault }；chips[side] = { fw, touch, trq }
    function build(side) {
        var tbl = $('hc-joints-' + side);
        if (!tbl || !$('hc-jn-' + side + '-0')) return false;
        var head = tbl.querySelector('tr');
        if (head && !head.querySelector('.hc-st-th')) {
            head.insertAdjacentHTML('beforeend',
                '<th class="hc-st-th" title="馬達溫度（°C）。60 以上紅、50 以上橘">溫度</th>' +
                '<th class="hc-st-th" title="硬體回報的故障碼。0 = 正常">故障</th>');
        }
        cells[side] = [];
        for (var j = 0; j < NJ; j++) {
            var tr = $('hc-jn-' + side + '-' + j).parentNode;
            var a = document.createElement('td'), b = document.createElement('td');
            a.className = 'hc-st hc-temp'; b.className = 'hc-st hc-fault';
            a.textContent = '--'; b.textContent = '--';
            tr.appendChild(a); tr.appendChild(b);
            cells[side].push({ temp: a, fault: b });
        }
        var pill = $('hc-online-' + side), trqRow = $('hc-trq-' + side);
        if (pill && trqRow) {
            var touch = document.createElement('span');
            touch.className = 'hc-chip is-warn';
            touch.hidden = true;
            touch.textContent = '沒有觸覺感測，不能夾持';
            touch.title = 'touch_type = -1：這隻手沒有壓感，Grip To Pressure 不會啟動';
            pill.parentNode.insertBefore(touch, pill.nextSibling);
            var note = document.createElement('td');
            note.className = 'hc-trq-note';
            trqRow.parentNode.appendChild(note);
            chips[side] = { pill: pill, touch: touch, trq: note };
        }
        setOffline(side);
        return true;
    }
    function set(el, txt, cls, tip) {
        if (el.textContent !== txt) el.textContent = txt;
        var c = el.className.replace(/\s*\bis-\w+/g, '') + (cls ? ' is-' + cls : '');
        if (el.className !== c) el.className = c;
        if (tip !== undefined && el.title !== tip) el.title = tip;
    }
    function setOffline(side) {
        (cells[side] || []).forEach(function (c) { set(c.temp, '--', 'none', ''); set(c.fault, '--', 'none', ''); });
        var ch = chips[side];
        if (ch) { ch.touch.hidden = true; set(ch.trq, '', '', ''); ch.pill.title = ''; }
    }
    function same(a) { return a.every(function (v) { return v === a[0]; }); }
    function render(side, h) {
        if (!cells[side]) return;
        if (!h || !h.online) return setOffline(side);
        var temp = h.temperature || [], fault = h.fault || [];
        cells[side].forEach(function (c, j) {
            var t = temp[j];
            if (typeof t !== 'number' || t < 0) set(c.temp, '--', 'none', '');
            else set(c.temp, t + '°', t >= 60 ? 'bad' : (t >= 50 ? 'warn' : ''), '馬達溫度 ' + t + '°C');
            var f = fault[j];
            if (typeof f !== 'number' || f < 0) set(c.fault, '--', 'none', '');
            else if (f === 0) set(c.fault, '正常', 'ok', '故障碼 0（正常）');
            else set(c.fault, 'E' + f, 'bad', '故障碼 ' + f + '（硬體回報，0 = 正常）');
        });
        var ch = chips[side];
        if (!ch) return;
        var fw = h.version && h.version.length ? 'v' + h.version.join('.') : '--';
        var tt = h.touch_type, ttTxt = tt === 2 ? '矩陣式' : tt === 1 ? '點式' : tt === -1 ? '沒有' : '--';
        var tip = '韌體 ' + fw + '　觸覺感測 ' + ttTxt;
        if (ch.pill.title !== tip) ch.pill.title = tip;
        ch.touch.hidden = tt !== -1;
        var rb = h.torque || [], cmd = h.torque_cmd || [];
        var valid = rb.length && rb.every(function (v) { return typeof v === 'number' && v >= 0; });
        var diff = valid && cmd.length === rb.length && rb.some(function (v, i) { return v !== cmd[i]; });
        if (diff) set(ch.trq, '硬體 ' + (same(rb) ? rb[0] : rb.join(' ')), 'warn',
                      '硬體回讀的扭矩上限 [' + rb.join(', ') + ']，跟目前的設定 [' + cmd.join(', ') + '] 不同\n（剛按 Set 還沒生效，或設定沒送到）');
        else set(ch.trq, '', '', '');
    }

    // ---------- 3. 夾持壓力條 ----------
    var FN = ['thu', 'ind', 'mid', 'rin', 'lit'], bars = null;
    function buildBars() {
        var old = $('hc-mass');
        if (!old || bars) return !!bars;
        var box = document.createElement('div');
        box.id = 'hc-massbars';
        var hint = document.createElement('div');
        hint.className = 'hc-mb-hint';
        hint.textContent = '夾持未啟動時不訂壓感（避免拖慢 SDK 的控制迴路）';
        box.appendChild(hint);
        bars = { box: box, hint: hint, rows: {} };
        SIDES.forEach(function (side) {
            var row = document.createElement('div');
            row.className = 'hc-mb-row';
            row.hidden = true;
            row.innerHTML = '<span class="hc-mb-side">' + (side === 'left' ? 'L' : 'R') + '</span>';
            var cs = [];
            for (var f = 0; f < 5; f++) {
                var c = document.createElement('span');
                c.className = 'hc-mb-cell';
                c.innerHTML = '<span class="hc-mb-name">' + FN[f] + '</span>' +
                    '<span class="hc-mb-bar"><span class="fill"></span><span class="tick"></span></span>' +
                    '<span class="hc-mb-val">0</span>';
                row.appendChild(c);
                cs.push({ el: c, fill: c.querySelector('.fill'), tick: c.querySelector('.tick'), val: c.querySelector('.hc-mb-val') });
            }
            box.appendChild(row);
            bars.rows[side] = { el: row, cells: cs };
        });
        old.classList.add('hc-replaced');
        old.parentNode.appendChild(box);
        return true;
    }
    function thOf(g, side, f) {
        var ph = g.per_hand && g.per_hand[side];
        var t = ph && ph.threshold != null ? ph.threshold : g.threshold;
        if (Array.isArray(t)) t = t[f];
        if (typeof t !== 'number') t = parseFloat(($('hc-gth-' + f) || {}).value);
        return isFinite(t) && t > 0 ? t : 250;
    }
    function paintBars(st) {
        if (!bars) return;
        var g = st.grip || {}, any = false;
        SIDES.forEach(function (side) {
            var m = ((st.hands || {})[side] || {}).mass, r = bars.rows[side];
            var on = Array.isArray(m) && m.length > 0;
            r.el.hidden = !on;
            if (!on) return;
            any = true;
            var hit = (g.hit || {})[side] || [];
            r.cells.forEach(function (c, f) {
                var v = typeof m[f] === 'number' ? m[f] : 0, th = thOf(g, side, f);
                var max = Math.max(th * 1.6, v, 100);
                c.fill.style.width = Math.min(100, v / max * 100) + '%';
                c.tick.style.left = Math.min(100, th / max * 100) + '%';
                if (c.val.textContent !== String(v)) c.val.textContent = v;
                c.el.classList.toggle('over', v >= th);
                c.el.classList.toggle('hit', !!hit[f]);
                var tip = (FINGERS_TIP[f]) + '　壓力 ' + v + '　門檻 ' + th + (hit[f] ? '　已觸發' : '');
                if (c.el.title !== tip) c.el.title = tip;
            });
        });
        bars.hint.hidden = any;
    }
    var FINGERS_TIP = ['拇指', '食指', '中指', '無名指', '小指'];

    // ---------- 4. 壓力門檻快捷鈕 ----------
    var TH_PRESETS = [['輕觸', 50], ['輕握', 100], ['紮實', 200]];
    function initThPresets() {
        var all = $('hc-grip-thall');
        if (!all || typeof window.setAllThreshold !== 'function') return;
        var btn = all.nextElementSibling, at = btn;
        TH_PRESETS.forEach(function (p) {
            var b = document.createElement('input');
            b.type = 'button';
            b.className = 'Button hc-thpre';
            b.value = p[0];
            b.title = '五指門檻都填 ' + p[1];
            b.disabled = !window.connOk;
            b.addEventListener('click', function () { all.value = p[1]; window.setAllThreshold(); });
            at.parentNode.insertBefore(b, at.nextSibling);
            at = b;
        });
    }

    function initStatus() {
        var n = 0;
        (function tryBuild() {
            var ok = SIDES.every(function (s) { return cells[s] || build(s); });
            ok = buildBars() && ok;
            if (!ok && ++n < 30) setTimeout(tryBuild, 150);
        })();
        if (!window.ROSLIB || !window.ros) return;
        new ROSLIB.Topic({ ros: ros, name: '/hand/status', messageType: 'std_msgs/String' })
            .subscribe(function (m) {
                var st;
                try { st = JSON.parse(m.data); } catch (e) { return; }
                SIDES.forEach(function (s) { render(s, (st.hands || {})[s]); });
                paintBars(st);
            });
        ros.on('close', function () { SIDES.forEach(setOffline); paintBars({}); });
    }

    function init() {
        document.addEventListener('input', function (e) {
            if (e.target && e.target.type === 'range') paint(e.target);
        }, true);
        setInterval(paintAll, 150);
        paintAll();
        initThPresets();
        initStatus();
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
