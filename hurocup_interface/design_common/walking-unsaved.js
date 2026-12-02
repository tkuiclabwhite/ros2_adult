// =============================================================================
// design_common/walking-unsaved.js — Walking：步態參數未存檔提醒（只有新版）
// -----------------------------------------------------------------------------
// 四組步態參數（Continuous / SR Up / SR Down / SR Continuous）改過但還沒送出時：
//   - 每一區分兩組各自判斷（2026-12-01）：
//       步態欄位改了 → Send Gait 右上角亮橘點；站姿欄位（.wk-posture 裡的）改了 → Send Posture 亮橘點
//     看橘點就知道該按哪一顆。SR Continuous 沒有獨立的站姿區，只有 Send Gait 一組。
//   - Save 按鈕已隱藏：Send Gait / Send Posture 送出後會自動呼叫 Save()，所以按了就算存檔
//   - 關分頁或重新整理時，瀏覽器會先問一次
//
// 不改任何既有程式，只看輸入框的值：
//   - 使用者還沒在那一組打字之前，基準點一直跟著目前的值走（Load 讀回來的值就是基準）
//   - 打過字之後，值跟基準不同就亮。按 Send Gait 只清 Send Gait 的點；
//     按 Send Posture 連同一區 Send Gait 的點一起清
//   - 按 Load、切換步態模式、策略改變時，原本的程式會重新讀參數，全部重設
// 介面：window.WalkingUnsaved.isDirty() / markClean(區的 id)
// =============================================================================
(function () {
    'use strict';

    var SECTIONS = ['continuousstep', 'lcupstep', 'lcdownstep', 'lccontinuousstep'];

    var CSS = [
        '.wu-dot {',
        '  position: absolute; width: 9px; height: 9px; margin: 0;',
        '  border-radius: 50%; background: #f59e0b; box-shadow: 0 0 0 2px var(--bg, #fff);',
        '  pointer-events: none; z-index: 2; display: none;',
        '}',
        '.wu-dot.on { display: inline-block; }',
        '@media (prefers-reduced-motion: no-preference) {',
        '  .wu-dot.on { animation: wu-pulse 1.8s ease-in-out infinite; }',
        '}',
        '@keyframes wu-pulse { 50% { box-shadow: 0 0 0 2px var(--bg, #fff), 0 0 0 5px rgba(245, 158, 11, .35); } }',
    ].join('\n');

    // groups：[{ key, el, inputs(), btn, dot, touched, baseline }]，el 是所在的區（section）
    var groups = [];

    function snapshot(g) { return g.inputs().map(function (i) { return i.value; }).join('|'); }
    function dirty(g) { return g.touched && snapshot(g) !== g.baseline; }
    function isDirty() { return groups.some(dirty); }

    // 疊在按鈕右上角：父層可能是 flex，絕對定位的「原本位置」不可靠，所以用畫面座標算
    function place(dot, b) {
        if (!dot.classList.contains('on')) return;
        var br = b.getBoundingClientRect(), dr = dot.getBoundingClientRect();
        var dx = (br.right - 7) - dr.left, dy = (br.top - 3) - dr.top;
        if (Math.abs(dx) > 0.5) dot.style.left = (dot.offsetLeft + dx) + 'px';
        if (Math.abs(dy) > 0.5) dot.style.top = (dot.offsetTop + dy) + 'px';
    }
    function paint() {
        groups.forEach(function (g) {
            if (!g.touched) g.baseline = snapshot(g);   // 還沒打字：跟著 Load 讀回來的值走
            var d = dirty(g);
            if (g.dot.classList.contains('on') !== d) g.dot.classList.toggle('on', d);
            place(g.dot, g.btn);
            var t = d ? '有改過還沒送出（按這顆會送出並存檔）' : '';
            if (g.btn.title !== t) g.btn.title = t;
        });
    }
    function resetAll() {
        groups.forEach(function (g) { g.touched = false; });
        paint();
    }
    function markClean(g) {
        g.touched = false;
        g.baseline = snapshot(g);
        paint();
    }

    // also：按了這顆之後，同一區還要一起清掉的組（Send Posture 會連 Send Gait 的點一起清）
    function addGroup(key, el, btn, pick, also) {
        if (!btn) return;
        var dot = document.createElement('span');
        dot.className = 'wu-dot';
        btn.parentNode.insertBefore(dot, btn.nextSibling);
        var g = { key: key, el: el, btn: btn, dot: dot, touched: false, inputs: pick };
        g.baseline = snapshot(g);
        groups.push(g);
        // 等原本的程式（送出 + 自動 Save()）跑完再重設基準
        btn.addEventListener('click', function () {
            setTimeout(function () {
                markClean(g);
                (also || []).forEach(markClean);
            }, 0);
        });
        return g;
    }

    function init() {
        var st = document.createElement('style');
        st.id = 'walking-unsaved-style';
        st.textContent = CSS;
        document.head.appendChild(st);

        SECTIONS.forEach(function (id) {
            var el = document.getElementById(id);
            if (!el) return;
            var posture = el.querySelector('.wk-posture');
            function all() { return [].slice.call(el.querySelectorAll('input[type=text]')); }
            function inPosture(i) { return posture && posture.contains(i); }
            // 步態：站姿區以外的欄位；站姿：站姿區裡的欄位
            // Send Gait 只清自己的點；Send Posture 連同一區 Send Gait 的點一起清
            var gait = addGroup(id + ':gait', el, el.querySelector('button[onclick="SendGaitParam()"]') || el.querySelector('button[onclick="Save()"]'),
                function () { return all().filter(function (i) { return !inPosture(i); }); });
            if (posture) {
                addGroup(id + ':posture', el, posture.querySelector('button[onclick="SendPostureParam()"]'),
                    function () { return all().filter(inPosture); }, gait ? [gait] : []);
            }
        });

        document.addEventListener('input', function (e) {
            groups.forEach(function (g) {
                if (g.inputs().indexOf(e.target) >= 0) g.touched = true;
            });
            setTimeout(paint, 0);
        }, true);

        // 原本的程式會重新讀參數的時機：Load 按鈕、切換步態模式、策略改變
        document.querySelectorAll('button[onclick="Load()"], input[name="gender"]').forEach(function (b) {
            b.addEventListener('click', resetAll);
        });
        var strat = document.getElementById('current-strategy-name');
        if (strat && window.MutationObserver) {
            // /locationBack 每收到一次就重寫一次文字（內容可能沒變），真的換策略才重設
            var lastStrat = strat.textContent;
            new MutationObserver(function () {
                if (strat.textContent === lastStrat) return;
                lastStrat = strat.textContent;
                resetAll();
            }).observe(strat, { childList: true, characterData: true, subtree: true });
        }

        window.addEventListener('resize', paint);
        window.addEventListener('beforeunload', function (e) {
            if (!isDirty()) return;
            e.preventDefault();
            e.returnValue = '';
            return '';
        });
        setInterval(paint, 1000);
    }

    window.WalkingUnsaved = { isDirty: isDirty, markClean: function (id) { groups.forEach(function (g) { if (g.el.id === id) markClean(g); }); } };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
