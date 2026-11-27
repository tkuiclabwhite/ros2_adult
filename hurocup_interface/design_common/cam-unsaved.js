// =============================================================================
// design_common/cam-unsaved.js — ImageProcess：相機參數未存檔提醒（只有新版）
// -----------------------------------------------------------------------------
// 曝光、增益、白平衡、飽和度、降噪、Gamma、Zoom、兩個 Auto 開關改過但還沒按 SaveAll 時：
//   - SaveAll 按鈕右上角亮一個橘點（跟 Motion 的 Save 一樣）
//   - 關分頁或重新整理時，瀏覽器會先問一次
//
// 不改任何既有程式，只讀頁面上的全域變數（CamExposureValue 等）：
//   - 使用者還沒動過相機控制項之前，基準點一直跟著目前的值走
//     （連線後 /ZedCameraInfo 載入的值就是基準，不會被當成「改過」）
//   - 動過之後，值跟基準不同就算未存檔；按 SaveAll 後重設基準
// 介面：window.CamUnsaved.isDirty() / markClean()
// =============================================================================
(function () {
    'use strict';

    var VARS = ['CamAutoExpGainValue', 'CamExposureValue', 'CamGainValue', 'CamAutoWBValue', 'CamWBTempValue',
        'CamSaturationValue', 'CamDenoisingValue', 'CamGammaValue', 'CamZoomInValue'];
    var CONTROL = /^(Cam(Exposure|Gain|WBTemp|Saturation|Denoising|Gamma)(Value)?|ZoomIn(Value)?|AutoExposureGain|AutoWhitBlance)$/;

    var CSS = [
        '.cu-dot {',
        '  position: absolute; width: 9px; height: 9px; margin: 0;',
        '  border-radius: 50%; background: #f59e0b; box-shadow: 0 0 0 2px var(--bg, #fff);',
        '  pointer-events: none; z-index: 2; display: none;',
        '}',
        '.cu-dot.on { display: inline-block; }',
        '@media (prefers-reduced-motion: no-preference) {',
        '  .cu-dot.on { animation: cu-pulse 1.8s ease-in-out infinite; }',
        '}',
        '@keyframes cu-pulse { 50% { box-shadow: 0 0 0 2px var(--bg, #fff), 0 0 0 5px rgba(245, 158, 11, .35); } }',
    ].join('\n');

    var touched = false, baseline = null, dot = null, btn = null, origTitle = null;

    function snapshot() {
        return VARS.map(function (n) { return String(window[n]); }).join('|');
    }
    function isDirty() { return touched && baseline !== null && snapshot() !== baseline; }
    function markClean() { touched = false; baseline = snapshot(); paint(); }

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
        place(dot, btn);
        if (btn) {
            if (d && origTitle === null) { origTitle = btn.title; btn.title = '相機參數有未儲存的變更' + (origTitle ? '｜' + origTitle : ''); }
            else if (!d && origTitle !== null) { btn.title = origTitle; origTitle = null; }
        }
    }

    function onControl(e) {
        var t = e.target;
        if (t && t.id && CONTROL.test(t.id)) {
            touched = true;
            setTimeout(paint, 0);   // 等原本的 oninput / onclick 把全域變數更新完
        }
    }

    function init() {
        btn = document.getElementById('saveAllButton');
        if (!btn) return;

        var st = document.createElement('style');
        st.id = 'cam-unsaved-style';
        st.textContent = CSS;
        document.head.appendChild(st);

        dot = document.createElement('span');
        dot.className = 'cu-dot';
        btn.parentNode.insertBefore(dot, btn.nextSibling);   // 絕對定位、不佔位置，疊在 SaveAll 右上角

        ['input', 'change', 'click'].forEach(function (ev) { document.addEventListener(ev, onControl, true); });
        // SaveAll：等原本的 saveAll() 跑完再重設基準
        btn.addEventListener('click', function () { setTimeout(markClean, 0); });

        window.addEventListener('resize', function () { paint(); });
        window.addEventListener('beforeunload', function (e) {
            if (!isDirty()) return;
            e.preventDefault();
            e.returnValue = '';
            return '';
        });

        baseline = snapshot();
        setInterval(function () {
            if (!touched) baseline = snapshot();   // 還沒動過：跟著連線後載入的值走
            paint();
        }, 1000);
    }

    window.CamUnsaved = { isDirty: isDirty, markClean: markClean };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
