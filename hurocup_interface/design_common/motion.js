// =============================================================================
// design_common/motion.js — 動畫層的 JS 部分（搭配 motion.css）
// -----------------------------------------------------------------------------
// 只「觀察」畫面變化然後加 class，不碰任何既有函式、不攔截事件，
// 拿掉這支頁面功能完全不受影響。
//
//   1. 進場：依序給卡片加 .m-enter / .m-enter-fade 與延遲序號 --i
//   2. 數值更新：馬達位置欄位的值被程式改掉時閃一下（.m-flash）
//      —— Interface.js 是直接寫 input.value，不會觸發事件，所以用輪詢比對
//   3. 扭力切換：人形圖馬達點的 torque-on 變化時擴散一圈光波（.m-ripple）
//   4. 狀態訊息（#label）內容換掉時滑入（.m-text-in）
//
// 作業系統開了「減少動態效果」就什麼都不做。
// =============================================================================
(function () {
    'use strict';

    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    // 重新觸發同一個動畫 class（先拿掉、強制 reflow、再加回去）
    function replay(el, cls, ms) {
        el.classList.remove(cls);
        void el.offsetWidth;
        el.classList.add(cls);
        clearTimeout(el['_m_' + cls]);
        el['_m_' + cls] = setTimeout(function () { el.classList.remove(cls); }, ms);
    }

    // ---------- 1. 進場 ----------
    // 會位移的只挑「裡面沒有絕對定位子元素」的元件；
    // 有的（#leftbox 內含 CheckSumBox）只淡入，避免動畫期間跳位。
    var RISE = [
        '#page-header > *',
        '#history-panel',
        '#TorqueButton',
        '.robot-overlay-container',
        '#robotpic.card',
        '#motor_area > *',
        '.m-rise',            // 其他頁面自己標記要進場的元件
    ];
    var FADE = [
        '#leftbox',
        '#list-switch',
        '#label', '#stand_label',
    ];

    function enter() {
        var i = 0;
        function tag(sel, cls) {
            document.querySelectorAll(sel).forEach(function (el) {
                el.style.setProperty('--i', i++);
                el.classList.add(cls);
                // 動畫結束後拿掉，之後元件的 transform（hover 等）不受影響
                el.addEventListener('animationend', function done(e) {
                    if (e.target !== el) return;
                    el.classList.remove(cls);
                    el.removeEventListener('animationend', done);
                });
                // 保險：如果進場動畫被別的動畫蓋掉（例如扭力全開的光暈），animationend 不會觸發，
                // class 留著會在之後「重播進場」—— 時間到一律拿掉
                setTimeout(function () { el.classList.remove(cls); }, i * 45 + 700);
            });
        }
        RISE.forEach(function (s) { tag(s, 'm-enter'); });
        FADE.forEach(function (s) { tag(s, 'm-enter-fade'); });
    }

    // ---------- 2. 數值更新閃一下（有降噪）----------
    // 真機的 /joint_states 是 50Hz，數值會一直小幅抖動，所以：
    //   - 馬達欄位：跟「上次閃的時候」比，變化超過門檻才閃（約 0.7°，見 motor-table.js）
    //   - 同一格 1 秒內最多閃一次
    var FLASH_GAP = 1000;
    function watchValues() {
        var cells = [];
        for (var id = 1; id <= 30; id++) {
            var el = document.getElementById('motor_val_' + id);
            if (el) cells.push({ el: el, motor: id });
        }
        ['X_series_position', 'Pro_series_position', 'H54_series_position',
         'X_series_speed', 'Pro_series_speed', 'H54_series_speed']
            .forEach(function (id) { var el = document.getElementById(id); if (el) cells.push({ el: el, motor: 0 }); });

        cells.forEach(function (c) { c.ref = c.el.value; c.at = 0; });
        setInterval(function () {
            var now = Date.now();
            for (var k = 0; k < cells.length; k++) {
                var c = cells[k];
                var v = c.el.value;
                if (v === c.ref) continue;
                var changed;
                if (c.motor && window.HuroMotors) {
                    var a = parseFloat(v), b = parseFloat(c.ref);
                    changed = isNaN(a) || isNaN(b) || Math.abs(a - b) >= HuroMotors.noise(c.motor);
                } else {
                    changed = true;
                }
                if (!changed || now - c.at < FLASH_GAP) continue;
                c.ref = v;
                c.at = now;
                // 使用者自己正在打字的欄位不閃
                if (document.activeElement !== c.el) replay(c.el, 'm-flash', 700);
            }
        }, 150);
    }

    // ---------- 5. 動作表格：新增 / 刪除 / 上下移動的列動畫 ----------
    // 表格每一列是兩個相鄰的 div：.inthesmallbox2（ID 欄）+ .inthesmallbox4（資料欄）。
    // 原本的 Add / Delete / MoveRow 直接改 DOM，這裡用 MutationObserver 事後補動畫：
    //   新增：從左側滑入 + 底色亮一下
    //   刪除：下面的列從原位置往上滑補位
    //   移動：被移動的兩列互相滑過去換位（insertBefore 會同時出現在 removed 與 added）
    var ROW_H = 25;
    function rowAnim(el, cls, dy) {
        if (!el || el.nodeType !== 1) return;
        if (dy !== undefined) el.style.setProperty('--m-dy', dy + 'px');
        replay(el, cls, 450);
    }
    function watchTables() {
        if (!window.MutationObserver) return;
        ['MotionTable', 'RelativePositionTable', 'RelativeSpeedTable', 'AbsolutePositionTable', 'AbsoluteSpeedTable']
            .forEach(function (tid) {
                var table = document.getElementById(tid);
                if (!table) return;
                new MutationObserver(function (records) {
                    var removed = [], added = [];
                    records.forEach(function (r) {
                        Array.prototype.forEach.call(r.removedNodes, function (n) { if (n.nodeType === 1) removed.push({ n: n, next: r.nextSibling }); });
                        Array.prototype.forEach.call(r.addedNodes, function (n) { if (n.nodeType === 1) added.push(n); });
                    });
                    var moved = added.filter(function (n) { return removed.some(function (x) { return x.n === n; }); });

                    if (moved.length) {
                        // 移動：被搬上去的那一列從下面滑上來，被擠下去的那一列從上面滑下來
                        moved.forEach(function (n) { rowAnim(n, 'm-row-swap', ROW_H); n.classList.add('m-row-hl'); setTimeout(function () { n.classList.remove('m-row-hl'); }, 700); });
                        var after = moved[moved.length - 1].nextElementSibling;
                        for (var k = 0; k < 2 && after; k++, after = after.nextElementSibling) rowAnim(after, 'm-row-swap', -ROW_H);
                        return;
                    }
                    if (added.length) {
                        added.forEach(function (n, i) {
                            n.style.setProperty('--i', Math.floor(i / 2));
                            replay(n, 'm-row-in', 900);
                        });
                    }
                    if (removed.length) {
                        // 刪除：從「被刪的位置」之後的每一列都往上滑補位
                        var start = null;
                        removed.forEach(function (x) { if (!start && x.next && x.next.isConnected) start = x.next; });
                        for (var el = start; el; el = el.nextElementSibling) rowAnim(el, 'm-row-swap', ROW_H * Math.ceil(removed.length / 2));
                    }
                }).observe(table, { childList: true });
            });
    }

    // ---------- 3. 扭力切換光波 ----------
    function watchTorque() {
        var dots = document.querySelectorAll('.pos-motor-btn');
        if (!dots.length || !window.MutationObserver) return;
        var mo = new MutationObserver(function (records) {
            records.forEach(function (r) {
                var el = r.target;
                var was = (r.oldValue || '').split(/\s+/).indexOf('torque-on') >= 0;
                var now = el.classList.contains('torque-on');
                if (was !== now) {
                    // 同一批切換的點錯開一點時間，看起來像波浪
                    var delay = (parseInt(el.textContent, 10) || 0) % 10 * 18;
                    setTimeout(function () { replay(el, 'm-ripple', 650); }, delay);
                }
            });
        });
        dots.forEach(function (el) {
            mo.observe(el, { attributes: true, attributeFilter: ['class'], attributeOldValue: true });
        });
    }

    // ---------- 4. 狀態訊息滑入 ----------
    function watchText() {
        if (!window.MutationObserver) return;
        ['label', 'stand_label', 'import_status'].forEach(function (id) {
            var el = document.getElementById(id);
            if (!el) return;
            new MutationObserver(function () { replay(el, 'm-text-in', 300); })
                .observe(el, { childList: true, characterData: true, subtree: true });
        });
    }

    // ---------- 分段按鈕的滑塊（#list-switch.seg）----------
    // 底色是一個獨立的 .seg-glider，滑到被選的那顆下面。
    // 選取也可能由程式直接改 .checked（例如 Copy To Absolute 自動切到 Absolute），
    // 不會觸發事件，所以除了 change 之外再每 200ms 檢查一次。
    function segGlider() {
        document.querySelectorAll('.seg').forEach(function (seg) {
            var glider = document.createElement('span');
            glider.className = 'seg-glider';
            seg.insertBefore(glider, seg.firstChild);
            var last = null;
            function move(animate) {
                var on = seg.querySelector('.seg-item input:checked');
                var item = on && on.closest('.seg-item');
                if (!item) { glider.style.opacity = '0'; last = null; seg.querySelectorAll('.seg-item.on').forEach(function (it) { it.classList.remove('on'); }); return; }
                if (item !== last) seg.querySelectorAll('.seg-item').forEach(function (it) { it.classList.toggle('on', it === item); });
                // 選的項目沒變也要比對位置與寬度：其他選項出現 / 消失（例如 Walking 切到 sr 策略）
                // 會讓這格變寬變窄，只看「選哪一個」的話底色會停在舊的大小
                var w = item.offsetWidth + 'px', tf = 'translateX(' + item.offsetLeft + 'px)';
                if (item === last && glider.style.width === w && glider.style.transform === tf) return;
                if (!animate) glider.classList.add('no-anim');
                glider.style.opacity = '1';
                glider.style.width = w;
                glider.style.transform = tf;
                if (!animate) { glider.offsetWidth; glider.classList.remove('no-anim'); }
                last = item;
            }
            move(false);
            seg.addEventListener('change', function () { move(true); });
            setInterval(function () { move(true); }, 200);
            // 字型載入後寬度會變，重新對齊一次
            if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { last = null; move(false); });
            window.addEventListener('resize', function () { last = null; move(false); });
        });
    }

    function init() {
        enter();
        watchValues();
        watchTorque();
        watchText();
        watchTables();
        segGlider();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
