// =============================================================================
// design_common/hand-motion-ux.js — HandMotion 畫面增強（只有新版，只觀察，不改原函式）
// -----------------------------------------------------------------------------
// 未存檔提醒（跟 Motion / Image / Walking 一樣）：
//   動作表格（頁面的 model）改過、還沒存檔時，Save 右上角亮橘點；關分頁前先問一次。
//   - 直接比對頁面全域的 model（JSON），打字、Add / Delete / Copy / Merge、
//     Copy To Absolute、停止條件、Import Sector 等任何改動都算得到
//   - 存檔視窗按 Yes（真的送出存檔）後重設基準
//   - Read 成功（#label 顯示「已讀入」）後重設基準
// 介面：window.HandMotionUnsaved.isDirty() / markClean()
//
// 手部圖連動：滑過 L1~R6 標籤 → 目前刻度那一格亮；滑過刻度那一列 → 圖上的標籤與引線亮
// 存檔視窗：打開時填入檔名與策略
// History：內容有變才播淡入（頁面每次 /hand/status 都重畫，不處理會一直閃）
// 目前刻度：數值變化時閃一下（跟 Motion 一樣），圖上的標籤也一起閃
// 播放進度條（Play MotionList 下方，左右手各一條，每一步一格）
// 壓力：目前刻度表多一欄（五指壓力 + 門檻線；夾持期間才有值），觸發的手指在圖上亮警告色
// =============================================================================
(function () {
    'use strict';

    function $(id) { return document.getElementById(id); }

    var CSS = [
        '.hm-dot {',
        '  position: absolute; width: 9px; height: 9px; margin: 0;',
        '  border-radius: 50%; background: #f59e0b; box-shadow: 0 0 0 2px var(--bg, #fff);',
        '  pointer-events: none; z-index: 2; display: none;',
        '}',
        '.hm-dot.on { display: inline-block; }',
        '@media (prefers-reduced-motion: no-preference) {',
        '  .hm-dot.on { animation: hm-pulse 1.8s ease-in-out infinite; }',
        '}',
        '@keyframes hm-pulse { 50% { box-shadow: 0 0 0 2px var(--bg, #fff), 0 0 0 5px rgba(245, 158, 11, .35); } }',
        'html[data-perf="on"] .hm-dot.on { animation: none; }',
    ].join('\n');

    var baseline = null, save, dot, lastLabel = '', baseTitle = '';

    function snap() {
        try { return JSON.stringify(window.model || null); } catch (e) { return ''; }
    }
    function isDirty() { return baseline !== null && snap() !== baseline; }
    function markClean() { baseline = snap(); paint(); }

    // 疊在按鈕右上角：父層是 flex，用畫面座標校正
    function place() {
        if (!dot.classList.contains('on')) return;
        var br = save.getBoundingClientRect(), dr = dot.getBoundingClientRect();
        var dx = (br.right - 7) - dr.left, dy = (br.top - 3) - dr.top;
        if (Math.abs(dx) > 0.5) dot.style.left = (dot.offsetLeft + dx) + 'px';
        if (Math.abs(dy) > 0.5) dot.style.top = (dot.offsetTop + dy) + 'px';
    }
    function paint() {
        if (!dot) return;
        // Read 成功：原本的 readInto 會把 #label 寫成「已讀入 N 筆」
        var lb = $('label'), t = lb ? lb.textContent : '';
        if (t !== lastLabel) {
            lastLabel = t;
            if (/^已讀入/.test(t)) baseline = snap();
        }
        var d = isDirty();
        if (dot.classList.contains('on') !== d) dot.classList.toggle('on', d);
        place();
        var tip = d ? '動作表格有未儲存的變更' : baseTitle;
        if (save.title !== tip) save.title = tip;
    }

    function init() {
        save = $('SaveButton');
        if (!save) return;
        baseTitle = save.title || '';   // ux.js 會先寫上「儲存動作檔（Ctrl+S）」
        var st = document.createElement('style');
        st.id = 'hand-motion-ux-style';
        st.textContent = CSS;
        document.head.appendChild(st);

        dot = document.createElement('span');
        dot.className = 'hm-dot';
        save.parentNode.insertBefore(dot, save.nextSibling);

        // 頁面在 DOMContentLoaded 才 render()，model 一開始就是空表；等一下再取基準
        setTimeout(markClean, 0);
        var yes = $('saveYes');
        if (yes) yes.addEventListener('click', function () { setTimeout(markClean, 0); });

        document.addEventListener('input', function () { setTimeout(paint, 0); }, true);
        document.addEventListener('click', function () { setTimeout(paint, 0); }, true);
        window.addEventListener('resize', paint);
        window.addEventListener('beforeunload', function (e) {
            if (!isDirty()) return;
            e.preventDefault();
            e.returnValue = '';
            return '';
        });
        setInterval(paint, 500);
    }

    // ---------- 存檔視窗：打開時填入檔名與策略（跟 Motion 的 ux.js 一樣） ----------
    function initSaveDialog() {
        var dlg = $('saveModal');
        if (!dlg || !window.MutationObserver) return;
        new MutationObserver(function () {
            if (!dlg.open) return;
            var f = $('hm-dlg-file'), s = $('hm-dlg-strategy'), st = $('current-strategy-name');
            if (f) f.textContent = (($('hm-filename') || {}).value || '').trim() || '（未命名）';
            var name = st ? st.textContent.trim() : '';
            if (s) s.textContent = name && name !== '---' ? name : '目前策略';
        }).observe(dlg, { attributes: true, attributeFilter: ['open'] });
    }

    // ---------- History：內容真的變了才播淡入動畫 ----------
    // 頁面每收到一次 /hand/status 就重寫整個清單（一秒好幾次），motion.css 的淡入每次都重播會一直閃。
    // hand-motion.css 先關掉 #history-list 的動畫，這裡比對文字，有變才加 .hp-anim 播一次
    function initHistory() {
        var list = $('history-list');
        if (!list || !window.MutationObserver) return;
        var last = list.textContent, timer;
        new MutationObserver(function () {
            var t = list.textContent;
            if (t === last) return;
            last = t;
            list.classList.remove('hp-anim');
            void list.offsetWidth;
            list.classList.add('hp-anim');
            clearTimeout(timer);
            timer = setTimeout(function () { list.classList.remove('hp-anim'); }, 600);
        }).observe(list, { childList: true });
    }

    // ---------- 目前刻度：數值變化時閃一下（跟 Motion 的馬達欄位同一套，motion.css 的 .m-flash） ----------
    // motion.js 只監看全身那頁的 motor_val_N，手的欄位在這裡處理。
    //   - 跟「上次閃的時候」比，變化 >= 3 刻度才閃（O6 的回讀會小幅跳動）
    //   - 同一格 1 秒內最多閃一次；使用者正在打字的欄位不閃；'--'（離線）不閃
    //   - 圖上對應的標籤也一起閃
    var FLASH_MIN = 3, FLASH_GAP = 1000;
    function replay(el, cls, ms) {
        el.classList.remove(cls);
        void el.offsetWidth;
        el.classList.add(cls);
        clearTimeout(el['_hm_' + cls]);
        el['_hm_' + cls] = setTimeout(function () { el.classList.remove(cls); }, ms);
    }
    function initFlash() {
        var cells = [];
        for (var n = 0; n < 12; n++) {
            var e = $('hm-lv-' + n);
            if (e) cells.push({ el: e, j: (n < 6 ? 'L' : 'R') + ((n % 6) + 1), ref: e.value, at: 0 });
        }
        if (!cells.length) { setTimeout(initFlash, 300); return; }   // 刻度格由頁面在 DOMContentLoaded 才建立
        setInterval(function () {
            var now = Date.now();
            cells.forEach(function (c) {
                var v = c.el.value;
                if (v === c.ref) return;
                var a = parseFloat(v), b = parseFloat(c.ref);
                if (isNaN(a)) { c.ref = v; return; }                 // 離線變成 '--'
                if (!isNaN(b) && Math.abs(a - b) < FLASH_MIN) return;
                if (now - c.at < FLASH_GAP) return;
                c.ref = v;
                c.at = now;
                if (document.activeElement === c.el) return;
                // 頁面每次收到狀態都會重設輸入框的 className，class 加在外層 td 才不會被洗掉
                if (c.el.parentNode) replay(c.el.parentNode, 'hm-flash', 700);
                document.querySelectorAll('#hm-handpic .hand-joint[data-j="' + c.j + '"]')
                    .forEach(function (chip) { replay(chip, 'hm-chip-flash', 700); });
            });
        }, 150);
    }

    // ---------- 手部圖 ↔ 目前刻度：滑過標籤，表格那一格亮；滑過表格那一格，標籤亮 ----------
    // 標籤由 js/hand_figure.js 產生（span.hand-joint[data-j="L3"]），刻度格是 #hm-lv-0 ~ 11
    function lvIndex(j) { return (j.charAt(0) === 'L' ? 0 : 6) + (+j.charAt(1)) - 1; }
    function setHl(j, on) {
        var box = $('hm-lv-' + lvIndex(j));
        if (box) {
            box.classList.toggle('hm-lv-hl', on);
            var td = box.closest('tr') && box.closest('tr').firstElementChild;
            if (td) td.classList.toggle('hm-lv-hl', on);
        }
        document.querySelectorAll('#hm-handpic [data-j="' + j + '"]').forEach(function (e) { e.classList.toggle('hl', on); });
    }
    function initHandLink() {
        var fig = $('hm-handpic'), area = $('hm-motor-area');
        if (!fig || !area) return;
        fig.addEventListener('mouseover', function (e) {
            var c = e.target.closest && e.target.closest('.hand-joint');
            if (c) setHl(c.getAttribute('data-j'), true);
        });
        fig.addEventListener('mouseout', function (e) {
            var c = e.target.closest && e.target.closest('.hand-joint');
            if (c) setHl(c.getAttribute('data-j'), false);
        });
        function rowJ(t) {
            var tr = t.closest && t.closest('tr'), inp = tr && tr.querySelector('input[id^="hm-lv-"]');
            if (!inp) return null;
            var n = +inp.id.slice(6);
            return (n < 6 ? 'L' : 'R') + ((n % 6) + 1);
        }
        area.addEventListener('mouseover', function (e) { var j = rowJ(e.target); if (j) setHl(j, true); });
        area.addEventListener('mouseout', function (e) { var j = rowJ(e.target); if (j) setHl(j, false); });
    }

    // =========================================================================
    // 從 /hand/status 讀資料：播放進度、壓力（另外訂一次，不改頁面原本的 onStatus）
    // =========================================================================
    // 五指壓力：/hand/status 的 hands.<side>.mass（thumb, index, middle, ring, little，0~10200）。
    // 後端平常不訂壓感（會讓手的控制迴路變慢），只有夾持期間或有人開了常駐（touch_hold）才有值。
    var FINGER_OF_JOINT = [0, 0, 1, 2, 3, 4];   // L1/L2 拇指共用 thumb
    var SIDES = [{ side: 'left', tag: 'L', base: 0 }, { side: 'right', tag: 'R', base: 6 }];

    // ---------- 播放進度條 ----------
    var prog;
    function buildProgress() {
        var stat = $('hm-playstat');
        if (!stat) return;
        prog = document.createElement('div');
        prog.className = 'hm-prog';
        prog.hidden = true;
        prog.innerHTML = SIDES.map(function (d) {
            return '<div class="hm-prog-row" data-side="' + d.side + '">' +
                '<span class="hm-prog-name">' + (d.tag === 'L' ? '左' : '右') + '</span>' +
                '<div class="hm-prog-steps"></div>' +
                '<span class="hm-prog-meta"></span></div>';
        }).join('');
        stat.parentNode.insertBefore(prog, stat);
    }
    function paintProgress(play) {
        if (!prog) return;
        var on = !!(play && play.active);
        if (prog.hidden === on) prog.hidden = !on;
        if (!on) return;
        SIDES.forEach(function (d) {
            var row = prog.querySelector('[data-side="' + d.side + '"]');
            var q = play[d.side] || {};
            var active = !!q.active;
            row.classList.toggle('idle', !active);
            var steps = row.querySelector('.hm-prog-steps'), meta = row.querySelector('.hm-prog-meta');
            var total = Math.max(0, q.total | 0), step = q.step | 0;
            if (!active) {
                if (steps.childElementCount) steps.innerHTML = '';
                meta.textContent = '—';
                return;
            }
            // 每一步一格；步數太多就改成一條連續的進度條
            var seg = total > 0 && total <= 24;
            var want = seg ? total : 1;
            if (steps.childElementCount !== want || steps.classList.contains('bar') === seg) {
                steps.classList.toggle('bar', !seg);
                steps.innerHTML = new Array(want + 1).join('<i></i>');
            }
            if (seg) {
                [].forEach.call(steps.children, function (c, i) {
                    c.className = i + 1 < step ? 'done' : (i + 1 === step ? 'cur' : '');
                });
            } else {
                steps.firstChild.style.width = (total ? Math.min(100, step / total * 100) : 0) + '%';
            }
            var loopTxt = q.loop <= 0 ? '∞' : (q.loop | 0);
            meta.textContent = '#' + q.name + '　' + step + '/' + total + '　圈 ' + ((q.done_loops | 0) + 1) + '/' + loopTxt;
        });
    }

    // ---------- 壓力：目前刻度表多一欄 ----------
    var massCells = [];   // index 0~11 → { td, fill, tick }
    function buildMass() {
        var area = $('hm-motor-area');
        if (!area) return false;
        var groups = area.querySelectorAll('.motor-group');
        if (groups.length < 2) return false;
        groups.forEach(function (g) {
            var hr = g.querySelector('thead tr');
            if (hr && !hr.querySelector('.hm-mass-th')) {
                var th = document.createElement('th');
                th.className = 'hm-mass-th';
                th.textContent = '壓力';
                th.title = '五指壓力（矩陣 40 格總和，0~10200）。直線是門檻。\n' +
                    '夾持期間才有值：後端平常不訂壓感，訂了會讓手的控制迴路變慢。';
                hr.appendChild(th);
            }
        });
        for (var n = 0; n < 12; n++) {
            var box = $('hm-lv-' + n), tr = box && box.closest('tr');
            if (!tr) return false;
            var td = document.createElement('td');
            td.className = 'hm-mass-td';
            td.innerHTML = '<span class="hm-mass"><i class="fill"></i><i class="tick"></i></span>';
            tr.appendChild(td);
            massCells[n] = { td: td, fill: td.querySelector('.fill'), tick: td.querySelector('.tick'), tr: tr };
        }
        return true;
    }
    function thresholdOf(grip, side, f) {
        var t = null;
        if (grip) {
            var ph = grip.per_hand && grip.per_hand[side];
            t = ph && ph.threshold != null ? ph.threshold : grip.threshold;
        }
        if (Array.isArray(t)) t = t[f];
        if (typeof t !== 'number') {
            // 沒在夾持：用下方「停止條件」那一列正在設定的門檻，方便對照
            t = parseFloat(($('hm-stopth') || {}).value);
        }
        return isNaN(t) ? 250 : t;
    }
    function paintMass(st) {
        if (!massCells.length) return;
        var grip = st.grip || {};
        SIDES.forEach(function (d) {
            var hh = (st.hands || {})[d.side] || {};
            var mass = Array.isArray(hh.mass) ? hh.mass : null;
            var hit = (grip.hit || {})[d.side] || [], frozen = (grip.frozen || {})[d.side] || [];
            for (var j = 0; j < 6; j++) {
                var c = massCells[d.base + j], f = FINGER_OF_JOINT[j];
                var v = mass && typeof mass[f] === 'number' ? mass[f] : null;
                var th = thresholdOf(grip, d.side, f);
                var max = Math.max(th * 1.6, v || 0, 100);
                c.fill.style.width = v == null ? '0%' : Math.min(100, v / max * 100) + '%';
                c.tick.style.left = Math.min(100, th / max * 100) + '%';
                c.td.classList.toggle('none', v == null);
                c.td.classList.toggle('over', v != null && v >= th);
                c.td.classList.toggle('hit', !!hit[f]);
                c.tr.classList.toggle('hm-frozen', !!frozen[j]);
                var tip = v == null ? '目前沒有壓力值（夾持期間才有）' :
                    '壓力 ' + v + '　門檻 ' + th + (hit[f] ? '　已觸發' : '') + (frozen[j] ? '　這軸已停住' : '');
                if (c.td.title !== tip) c.td.title = tip;
                // 圖上的標籤：觸發的手指亮警告色
                document.querySelectorAll('#hm-handpic .hand-joint[data-j="' + d.tag + (j + 1) + '"]')
                    .forEach(function (chip) { chip.classList.toggle('hm-hit', !!hit[f]); });
            }
        });
    }

    function initStatus() {
        buildProgress();
        (function tryMass(n) { if (!buildMass() && n < 20) setTimeout(function () { tryMass(n + 1); }, 150); })(0);
        if (!window.ROSLIB || !window.ros) return;
        new ROSLIB.Topic({ ros: ros, name: '/hand/status', messageType: 'std_msgs/String' })
            .subscribe(function (m) {
                var st;
                try { st = JSON.parse(m.data); } catch (e) { return; }
                paintProgress(st.play);
                paintMass(st);
            });
        // 斷線：進度條收起、壓力清空
        ros.on('close', function () { paintProgress(null); paintMass({ hands: {}, grip: {} }); });
    }

    function initOthers() { initHandLink(); initSaveDialog(); initHistory(); initFlash(); initStatus(); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initOthers);
    else setTimeout(initOthers, 0);

    window.HandMotionUnsaved = { isDirty: isDirty, markClean: markClean };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
