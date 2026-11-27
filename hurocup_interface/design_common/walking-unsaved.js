// =============================================================================
// design_common/walking-unsaved.js — Walking：步態參數未存檔提醒（只有新版）
// -----------------------------------------------------------------------------
// 四組步態參數（Continuous / SR Up / SR Down / SR Continuous）改過但還沒按 Save 時：
//   - 那一組的 Save 按鈕右上角亮一個橘點（跟 Motion / Image 一樣）
//   - 關分頁或重新整理時，瀏覽器會先問一次
//
// 不改任何既有程式，只看輸入框的值：
//   - 使用者還沒在那一組打字之前，基準點一直跟著目前的值走（Load 讀回來的值就是基準）
//   - 打過字之後，值跟基準不同就算未存檔；按那一組的 Save 後重設
//   - 按 Load、切換步態模式、策略改變時，原本的程式會重新讀參數，全部重設
// 介面：window.WalkingUnsaved.isDirty() / markClean()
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

    var state = {};   // id → { el, save, dot, touched, baseline }

    function snapshot(sec) {
        return [].map.call(sec.querySelectorAll('input[type=text]'), function (i) { return i.value; }).join('|');
    }
    function dirty(s) { return s.touched && snapshot(s.el) !== s.baseline; }
    function isDirty() { return SECTIONS.some(function (id) { return state[id] && dirty(state[id]); }); }

    // 疊在按鈕右上角：父層可能是 flex，絕對定位的「原本位置」不可靠，所以用畫面座標算
    function place(dot, b) {
        if (!dot.classList.contains('on')) return;
        var br = b.getBoundingClientRect(), dr = dot.getBoundingClientRect();
        var dx = (br.right - 7) - dr.left, dy = (br.top - 3) - dr.top;
        if (Math.abs(dx) > 0.5) dot.style.left = (dot.offsetLeft + dx) + 'px';
        if (Math.abs(dy) > 0.5) dot.style.top = (dot.offsetTop + dy) + 'px';
    }
    function paint() {
        SECTIONS.forEach(function (id) {
            var s = state[id];
            if (!s) return;
            if (!s.touched) s.baseline = snapshot(s.el);   // 還沒打字：跟著 Load 讀回來的值走
            var d = dirty(s);
            if (s.dot.classList.contains('on') !== d) s.dot.classList.toggle('on', d);
            place(s.dot, s.save);
            var t = d ? '參數有未儲存的變更' : '';
            if (s.save.title !== t) s.save.title = t;
        });
    }
    function resetAll() {
        SECTIONS.forEach(function (id) { if (state[id]) state[id].touched = false; });
        paint();
    }
    function markClean(id) {
        var s = state[id];
        if (!s) return;
        s.touched = false;
        s.baseline = snapshot(s.el);
        paint();
    }

    function init() {
        var st = document.createElement('style');
        st.id = 'walking-unsaved-style';
        st.textContent = CSS;
        document.head.appendChild(st);

        SECTIONS.forEach(function (id) {
            var el = document.getElementById(id);
            var save = el && el.querySelector('button[onclick="Save()"]');
            if (!save) return;
            var dot = document.createElement('span');
            dot.className = 'wu-dot';
            save.parentNode.insertBefore(dot, save.nextSibling);
            state[id] = { el: el, save: save, dot: dot, touched: false, baseline: snapshot(el) };
            // Save：等原本的 Save() 跑完再重設基準
            save.addEventListener('click', function () { setTimeout(function () { markClean(id); }, 0); });
        });

        document.addEventListener('input', function (e) {
            SECTIONS.forEach(function (id) {
                var s = state[id];
                if (s && s.el.contains(e.target)) s.touched = true;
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

    window.WalkingUnsaved = { isDirty: isDirty, markClean: markClean };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
