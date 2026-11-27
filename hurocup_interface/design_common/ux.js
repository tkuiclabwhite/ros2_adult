// =============================================================================
// design_common/ux.js — 鍵盤快捷鍵 + 儲存確認視窗
// -----------------------------------------------------------------------------
// 快捷鍵一律「代按」頁面上原本的按鈕（button.click()），
// 所以按鈕停用時快捷鍵也不會有作用，邏輯完全沿用原本的程式。
// 刻意不提供會讓機器人動作的快捷鍵（Send / execute / stand / 扭力），避免誤觸。
// Undo / Redo 也不提供：HISTORY 是機器人刻度的動作歷史，按錯很危險，
// 而且 Ctrl+Z 大家習慣拿來復原打錯的字，不能被攔截（2026-11-24 移除）。
//
//   Ctrl+S            儲存（開啟原本的確認視窗）
//   Alt+1 ~ Alt+5     切換表格：MotionList / RelativePosition / RelativeSpeed / AbsolutePosition / AbsoluteSpeed
//   Alt+C             計算機
//   ?                 顯示快捷鍵一覽（不在輸入框時）
// 也用在 HandMotion（2026-11-25）：Save 的 id 一樣是 SaveButton；分頁照順序切；沒有計算機就不列 Alt+C。
//
// 儲存確認視窗：開啟時把檔名、要存的東西填進去（原本只寫「確認是否儲存!!!!!」）。
// =============================================================================
(function () {
    'use strict';

    var isMac = /Mac|iPhone|iPad/.test(navigator.platform || '');
    var MOD = isMac ? '⌘' : 'Ctrl';

    var KEYS = [
        { keys: [MOD, 'S'], desc: '儲存動作檔', btn: 'SaveButton' },
        { keys: ['Alt', '1 ~ 5'], desc: '切換表格（MotionList … AbsoluteSpeed）' },
        { keys: ['Alt', 'C'], desc: '開關計算機' },
        { keys: ['?'], desc: '顯示這個說明' },
        { keys: ['Esc'], desc: '關閉視窗 / 選單' },
    ];

    function $(id) { return document.getElementById(id); }
    function toast(kind, msg) { if (window.HuroToast) HuroToast.show(kind, msg); }

    function typing(e) {
        var t = e.target;
        if (!t) return false;
        var tag = (t.tagName || '').toLowerCase();
        return (tag === 'input' && /^(text|number|search)$/.test(t.type)) || tag === 'textarea' || t.isContentEditable;
    }

    // 代按原本的按鈕；停用時提示原因
    function press(id, label) {
        var b = $(id);
        if (!b) return;
        if (b.disabled) { toast('info', label + '目前無法使用' + (document.documentElement.classList.contains('conn-online') ? '' : '（未連線）')); return; }
        b.classList.add('m-kbd-press');
        setTimeout(function () { b.classList.remove('m-kbd-press'); }, 180);
        b.click();
    }

    // 照順序找第 n 顆（Motion 的 value 是 0~4、HandMotion 是 list / relpos…，順序一樣）
    function switchTable(n) {
        var r = document.querySelectorAll('input[name=List]')[n];
        if (r) r.click();   // 原本 radio 的 onclick（MotionList(this.value) / switchTab(this.value)）
    }

    // ---------- 快捷鍵一覽 ----------
    var overlay;
    function keycaps(arr) {
        return arr.map(function (k) { return '<kbd>' + k + '</kbd>'; }).join('<i>+</i>');
    }
    function buildOverlay() {
        // 沒有計算機的頁面（例如 HandMotion）不列 Alt+C
        if (typeof window.toggleCalc !== 'function') KEYS = KEYS.filter(function (k) { return k.keys[1] !== 'C'; });
        overlay = document.createElement('div');
        overlay.id = 'kbd-overlay';
        var rows = KEYS.map(function (k) {
            return '<div class="kb-row"><span class="kb-desc">' + k.desc + '</span><span class="kb-keys">' +
                keycaps(k.keys) + (k.alt ? '<em>或</em>' + keycaps(k.alt) : '') + '</span></div>';
        }).join('');
        overlay.innerHTML = '<div class="kb-card" role="dialog" aria-label="鍵盤快捷鍵">' +
            '<div class="kb-head">鍵盤快捷鍵<button type="button" class="kb-close" aria-label="關閉">✕</button></div>' +
            rows +
            '<div class="kb-note">會讓機器人動作的操作（Send、execute、扭力）刻意不設快捷鍵，避免誤觸。</div></div>';
        overlay.addEventListener('mousedown', function (e) { if (e.target === overlay) hide(); });
        overlay.querySelector('.kb-close').addEventListener('click', hide);
        document.body.appendChild(overlay);
    }
    function show() { overlay.classList.add('show'); }
    function hide() { overlay.classList.remove('show'); }
    window.HuroShortcuts = { show: show, hide: hide };

    // 頁首的「?」按鈕
    function buildHeaderButton() {
        var host = $('page-header');
        if (!host) return;
        var b = document.createElement('button');
        b.type = 'button';
        b.id = 'kbd-btn';
        b.title = '鍵盤快捷鍵（?）';
        b.innerHTML = '<kbd>?</kbd>';
        b.addEventListener('click', show);
        // 放在色調按鈕前面（色調按鈕由 palette.js 加，可能比這裡晚）
        var pal = $('pal-wrap');
        if (pal) host.insertBefore(b, pal); else host.appendChild(b);
    }

    // 在原本按鈕的提示文字補上快捷鍵
    function addTitles() {
        KEYS.forEach(function (k) {
            var b = k.btn && $(k.btn);
            if (b) b.title = k.desc + '（' + k.keys.join('+') + '）';
        });
    }

    function onKey(e) {
        var mod = isMac ? e.metaKey : e.ctrlKey;
        var key = (e.key || '').toLowerCase();

        if (key === 'escape' && overlay && overlay.classList.contains('show')) { hide(); return; }

        if (mod && !e.altKey && key === 's') {
            e.preventDefault();               // 不要跳出瀏覽器的「另存網頁」
            press('SaveButton', '儲存');
            return;
        }
        if (e.altKey && !mod && /^[1-5]$/.test(e.key)) {
            e.preventDefault();
            switchTable(+e.key - 1);
            return;
        }
        if (e.altKey && !mod && key === 'c') {
            e.preventDefault();
            if (typeof toggleCalc === 'function') toggleCalc();
            return;
        }
        if (e.key === '?' && !typing(e) && !mod) {
            e.preventDefault();
            overlay.classList.contains('show') ? hide() : show();
        }
    }

    // ---------- 儲存確認視窗 ----------
    function enhanceDialogs() {
        var d2 = $('infoModal2');   // Save（動作檔）
        var d1 = $('infoModal');    // SaveStand（站姿）
        function onOpen(dlg, fill) {
            if (!dlg || !window.MutationObserver) return;
            new MutationObserver(function () { if (dlg.open) fill(); })
                .observe(dlg, { attributes: true, attributeFilter: ['open'] });
        }
        function strategy() {
            var s = $('current-strategy-name');
            return s && s.textContent.trim() !== '---' ? s.textContent.trim() : '目前策略';
        }
        onOpen(d2, function () {
            var f = $('dlg-save-file');
            var name = ($('filename') || {}).value || '';
            if (f) f.textContent = name || '（未命名）';
            var s = $('dlg-save-strategy');
            if (s) s.textContent = strategy();
        });
        onOpen(d1, function () {
            var s = $('dlg-stand-strategy');
            if (s) s.textContent = strategy();
            // SaveStand() 在 Locked Stand 勾選時會跳 alert 擋下，先在視窗裡提醒
            var w = $('dlg-stand-warn');
            var locked = $('Lockedstand');
            if (w) w.hidden = !(locked && locked.checked);
        });
    }

    function init() {
        buildOverlay();
        buildHeaderButton();
        addTitles();
        enhanceDialogs();
        document.addEventListener('keydown', onKey);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
