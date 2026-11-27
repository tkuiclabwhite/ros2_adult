// =============================================================================
// design_common/palette.js — 外觀設定：淺色模式、效能模式（搭配 palettes.css）
// -----------------------------------------------------------------------------
// 放在 <head> 裡同步載入，頁面畫出來之前就套好設定，不會先閃一下。
//
// 色調不再手動選：整頁色調跟著連線狀態自動切換（palettes.css 的 conn-* 區塊，
// 由 status.js 在 <html> 標上 conn-offline / conn-connecting / conn-online / conn-lost）。
//   已連線 → 深海藍、連線中斷 → 紅、未連線 / 連線中 → 黑白灰
// 動畫強度固定「標準」。
//
// 頁首右側（#page-header）放兩顆開關：
//   淺色   <html data-mode="light">   比賽場地很亮、深色看不清楚時用
//   效能   <html data-perf="on">      關掉毛玻璃、背景光暈與循環動畫，舊電腦會順很多
// 設定存在 localStorage，換頁、重新整理都會記住。
// =============================================================================
(function () {
    'use strict';

    var root = document.documentElement;

    var SETTINGS = {
        mode: { key: 'hurocup-mode', on: 'light', off: 'dark', label: '淺色', title: '淺色模式：比賽場地很亮、深色畫面看不清楚時用' },
        perf: { key: 'hurocup-perf', on: 'on',    off: 'off',  label: '效能', title: '效能模式：關掉毛玻璃、背景光暈與循環動畫，舊電腦會順很多' },
    };

    function get(name) {
        var s = SETTINGS[name], v = null;
        try { v = localStorage.getItem(s.key); } catch (e) { /* 私密模式等情況 */ }
        return v === s.on;
    }
    function apply(name, on) {
        if (on) root.setAttribute('data-' + name, SETTINGS[name].on);
        else root.removeAttribute('data-' + name);
    }
    function set(name, on) {
        // 換設定時整頁顏色用 0.4 秒漸變過去（motion.css 的 .m-palette-fade）
        root.classList.add('m-palette-fade');
        clearTimeout(root._mPal);
        root._mPal = setTimeout(function () { root.classList.remove('m-palette-fade'); }, 600);
        apply(name, on);
        try { localStorage.setItem(SETTINGS[name].key, on ? SETTINGS[name].on : SETTINGS[name].off); } catch (e) { /* ignore */ }
    }

    Object.keys(SETTINGS).forEach(function (n) { apply(n, get(n)); });

    // 舊版本留下的設定：手動色調、動畫強度，一律不再套用
    root.removeAttribute('data-palette');
    root.removeAttribute('data-motion');

    window.HuroAppearance = {
        get: get,
        set: set,
    };

    // ---------- 頁首的兩顆開關 ----------
    function build() {
        var host = document.getElementById('page-header');
        if (!host || document.getElementById('pal-wrap')) return;

        var wrap = document.createElement('div');
        wrap.id = 'pal-wrap';
        Object.keys(SETTINGS).forEach(function (name) {
            var s = SETTINGS[name];
            var b = document.createElement('button');
            b.type = 'button';                 // 頁面包在 <form> 裡，避免 submit
            b.className = 'pal-toggle pal-' + name;
            b.title = s.title;
            b.setAttribute('aria-pressed', String(get(name)));
            b.innerHTML = '<i></i><span>' + s.label + '</span>';
            b.addEventListener('click', function () {
                var on = !get(name);
                set(name, on);
                b.setAttribute('aria-pressed', String(on));
            });
            wrap.appendChild(b);
        });
        host.appendChild(wrap);
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', build);
    else build();
})();
