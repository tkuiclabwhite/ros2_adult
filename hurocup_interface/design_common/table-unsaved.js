// =============================================================================
// design_common/table-unsaved.js — Motion 動作表格：未存檔提醒（只有新版）
// -----------------------------------------------------------------------------
// 表格內容跟「上次存檔 / 讀檔」不同時：
//   - Save 按鈕右上角亮一個橘點
//   - 關分頁或重新整理時，瀏覽器會先問一次
// 基準點：開頁時、#label 出現 "Save file is successful" 或 "Read file is successful" 時。
//
// 不改任何既有程式與 onclick，只在旁邊看五個表格的值。
// （Image 頁的相機參數用 design_common/cam-unsaved.js，做法相同）
// 介面：window.TableUnsaved.isDirty() / markClean()
// =============================================================================
(function () {
    'use strict';

    var TABLES = ['MotionTable', 'RelativePositionTable', 'RelativeSpeedTable', 'AbsolutePositionTable', 'AbsoluteSpeedTable'];

    var CSS = [
        '.tg-dot {',
        '  position: absolute; width: 9px; height: 9px; margin: 0;',
        '  border-radius: 50%; background: #f59e0b; box-shadow: 0 0 0 2px var(--bg, #fff);',
        '  pointer-events: none; z-index: 2; display: none;',
        '}',
        '.tg-dot.on { display: inline-block; }',
        '@media (prefers-reduced-motion: no-preference) {',
        '  .tg-dot.on { animation: tg-pulse 1.8s ease-in-out infinite; }',
        '}',
        '@keyframes tg-pulse { 50% { box-shadow: 0 0 0 2px var(--bg, #fff), 0 0 0 5px rgba(245, 158, 11, .35); } }',
    ].join('\n');

    function $(id) { return document.getElementById(id); }

    var baseline = null, dot = null;
    function signature() {
        var parts = [];
        TABLES.forEach(function (id) {
            var t = $(id);
            if (!t) return;
            var boxes = t.getElementsByClassName('textbox');
            parts.push(id + ':' + boxes.length);
            for (var i = 0; i < boxes.length; i++) parts.push(boxes[i].value);
        });
        return parts.join('\u0001');
    }
    function isDirty() { return baseline !== null && signature() !== baseline; }
    function markClean() { baseline = signature(); paint(); }

    // 疊在按鈕右上角：父層可能是 flex 或表格，絕對定位的「原本位置」不可靠，所以自己算
    function place(dotEl, b) {
        if (!dotEl || !b || !dotEl.classList.contains('on')) return;
        // 用畫面座標的差距去修正：按鈕的 offsetParent 可能是 <td>，跟點的定位基準不同
        var br = b.getBoundingClientRect(), dr = dotEl.getBoundingClientRect();
        var dx = (br.right - 7) - dr.left, dy = (br.top - 3) - dr.top;
        if (Math.abs(dx) > 0.5) dotEl.style.left = (dotEl.offsetLeft + dx) + 'px';
        if (Math.abs(dy) > 0.5) dotEl.style.top = (dotEl.offsetTop + dy) + 'px';
    }

    function paint() {
        var d = isDirty();
        if (dot && dot.classList.contains('on') !== d) dot.classList.toggle('on', d);
        var sb = $('SaveButton');
        place(dot, sb);
        if (sb) {
            if (d && !sb._tgDirty) { sb._tgTitle = sb.title; sb.title = '有未儲存的變更' + (sb.title ? '｜' + sb.title : ''); sb._tgDirty = true; }
            else if (!d && sb._tgDirty) { sb.title = sb._tgTitle || ''; sb._tgDirty = false; }
        }
    }

    function init() {
        var st = document.createElement('style');
        st.id = 'table-unsaved-style';
        st.textContent = CSS;
        document.head.appendChild(st);

        var sb = $('SaveButton');
        if (sb && sb.parentNode) {
            dot = document.createElement('span');
            dot.className = 'tg-dot';
            sb.parentNode.insertBefore(dot, sb.nextSibling);   // 絕對定位、不佔位置，疊在 Save 右上角
        }

        // 打字時立刻更新，其他情況（讀檔、Add、Reverse、Copy…）靠每秒掃一次
        document.addEventListener('input', function (e) {
            if (e.target && e.target.classList && e.target.classList.contains('textbox')) paint();
        }, true);

        var label = $('label');
        if (label && window.MutationObserver) {
            new MutationObserver(function () {
                if (/(Save|Read) file is successful/.test(label.textContent)) markClean();
            }).observe(label, { childList: true, characterData: true, subtree: true });
        }

        window.addEventListener('resize', paint);
        window.addEventListener('beforeunload', function (e) {
            if (!isDirty()) return;
            e.preventDefault();
            e.returnValue = '';   // 舊版瀏覽器需要
            return '';
        });

        setTimeout(function () {
            markClean();
            setInterval(paint, 1000);
        }, 800);
    }

    window.TableUnsaved = { isDirty: isDirty, markClean: markClean };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
