// =============================================================================
// design_common/select.js — 把原生 <select> 換成可以自訂外觀 / 動畫的下拉框
// -----------------------------------------------------------------------------
// 原生 select 的展開清單由作業系統畫，CSS 幾乎改不動，所以：
//   - 原生 <select> 留在原位，只是隱藏（.xsel-native），值仍然存在它身上
//   - 上面蓋一顆按鈕 + 自己畫的清單
//   - 選了選項 → 設定 select.value 並觸發 change 事件
// 既有 JS 用 document.getElementById('addressSelect').value 讀值完全不受影響。
// 選項若被程式動態新增 / 改值（例如 config.js 填 IP 清單），這裡會自動同步。
//
// 鍵盤：Enter / Space / ↓ 開啟，↑↓ 移動，Enter 選擇，Esc 關閉。
// =============================================================================
(function () {
    'use strict';

    var openOne = null;

    // ---------- 滑動高亮塊（glider）----------
    // 選單裡放一個絕對定位的色塊，滑鼠移到哪個項目就滑過去，
    // 自訂下拉框與導覽列的下拉選單共用。
    function moveGlider(container, item) {
        var g = container.querySelector(':scope > .glider');
        if (!g || !item) return;
        g.style.width = item.offsetWidth + 'px';
        g.style.height = item.offsetHeight + 'px';
        g.style.transform = 'translate(' + item.offsetLeft + 'px,' + item.offsetTop + 'px)';
        if (!container.classList.contains('gliding')) {
            // 第一次出現：先瞬間定位再淡入，不要從左上角滑過來
            g.style.transition = 'none';
            void g.offsetWidth;
            g.style.transition = '';
            container.classList.add('gliding');
        }
    }

    function attachGlider(container, itemSelector) {
        if (!container.querySelector(':scope > .glider')) {
            var g = document.createElement('span');
            g.className = 'glider';
            container.appendChild(g);   // 放最後，不影響 li:nth-child 的依序動畫
        }
        container.addEventListener('mouseover', function (e) {
            // 導覽列的分組標題（nav.js 的 .dm-group）不是選項：不框、高亮也收起來
            if (e.target.closest('.dm-group')) { container.classList.remove('gliding'); return; }
            var item = e.target.closest(itemSelector);
            if (item && container.contains(item)) moveGlider(container, item);
        });
        container.addEventListener('mouseleave', function () { container.classList.remove('gliding'); });
    }

    function enhance(sel) {
        if (sel.dataset.xsel) return;
        sel.dataset.xsel = '1';

        // 先量原本的寬度（含 inline style），新元件沿用
        // 在隱藏的面板裡（display:none）量不到寬度，改用 CSS 設定的寬度
        var width = Math.max(sel.offsetWidth || parseFloat(getComputedStyle(sel).width) || 0, 64);

        var wrap = document.createElement('span');
        wrap.className = 'xsel';
        wrap.style.width = width + 'px';
        // 沿用原本的左右 margin（例如 margin-right:5px）
        var cs = getComputedStyle(sel);
        wrap.style.marginLeft = cs.marginLeft;
        wrap.style.marginRight = cs.marginRight;

        sel.parentNode.insertBefore(wrap, sel);
        wrap.appendChild(sel);
        sel.classList.add('xsel-native');
        sel.tabIndex = -1;

        var btn = document.createElement('button');
        btn.type = 'button';                      // 頁面包在 <form> 裡，避免 submit
        btn.className = 'xsel-btn';
        btn.setAttribute('aria-haspopup', 'listbox');
        btn.innerHTML = '<span class="xsel-label"></span><span class="xsel-caret"></span>';
        wrap.appendChild(btn);

        var menu = document.createElement('div');
        menu.className = 'xsel-menu';
        menu.setAttribute('role', 'listbox');
        wrap.appendChild(menu);
        attachGlider(menu, '.xsel-option');

        var label = btn.querySelector('.xsel-label');
        var kbdIndex = -1;

        function sync() {
            var opt = sel.options[sel.selectedIndex];
            label.textContent = opt ? opt.text : '';
            btn.disabled = sel.disabled;
        }

        function build() {
            menu.innerHTML = '';
            var glider = document.createElement('span');
            glider.className = 'glider';
            Array.prototype.forEach.call(sel.options, function (opt, i) {
                var item = document.createElement('div');
                item.className = 'xsel-option' + (i === sel.selectedIndex ? ' selected' : '');
                item.setAttribute('role', 'option');
                item.textContent = opt.text;
                item.addEventListener('mousedown', function (e) { e.preventDefault(); });
                item.addEventListener('click', function () { choose(i); });
                menu.appendChild(item);
            });
            menu.appendChild(glider);   // 放最後，不影響 :nth-child 的依序動畫
        }

        function highlight(i) {
            var items = menu.querySelectorAll('.xsel-option');
            if (!items.length) return;
            kbdIndex = (i + items.length) % items.length;
            for (var k = 0; k < items.length; k++) items[k].classList.toggle('kbd', k === kbdIndex);
            items[kbdIndex].scrollIntoView({ block: 'nearest' });
            moveGlider(menu, items[kbdIndex]);
        }

        // 下方空間不夠就往上開（原生 select 的行為），並限制高度不超出視窗
        function place() {
            var r = wrap.getBoundingClientRect();
            var nav = document.getElementById('mainnav');
            var topLimit = nav ? nav.getBoundingClientRect().bottom : 0;
            var below = window.innerHeight - r.bottom - 12;
            var above = r.top - topLimit - 12;
            var want = Math.min(menu.scrollHeight, 320);
            var up = below < want && above > below;
            wrap.classList.toggle('up', up);
            menu.style.maxHeight = Math.max(120, Math.min(320, up ? above : below)) + 'px';
        }

        function open() {
            if (sel.disabled) return;
            if (openOne && openOne !== close) openOne();
            build();
            place();
            wrap.classList.add('open');
            btn.setAttribute('aria-expanded', 'true');
            kbdIndex = sel.selectedIndex;
            openOne = close;
        }

        function close() {
            wrap.classList.remove('open');
            menu.classList.remove('gliding');
            btn.setAttribute('aria-expanded', 'false');
            kbdIndex = -1;
            if (openOne === close) openOne = null;
        }

        function choose(i) {
            var changed = sel.selectedIndex !== i;
            sel.selectedIndex = i;
            sync();
            close();
            btn.focus();
            if (changed) {
                sel.dispatchEvent(new Event('input', { bubbles: true }));
                sel.dispatchEvent(new Event('change', { bubbles: true }));
            }
        }

        btn.addEventListener('click', function () {
            wrap.classList.contains('open') ? close() : open();
        });

        btn.addEventListener('keydown', function (e) {
            var isOpen = wrap.classList.contains('open');
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault();
                if (!isOpen) { open(); highlight(sel.selectedIndex); return; }
                highlight(kbdIndex + (e.key === 'ArrowDown' ? 1 : -1));
            } else if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                if (isOpen && kbdIndex >= 0) choose(kbdIndex);
                else if (!isOpen) open();
            } else if (e.key === 'Escape' && isOpen) {
                e.preventDefault();
                close();
            } else if (e.key === 'Tab' && isOpen) {
                close();
            }
        });

        // 選項被程式改掉（新增 IP、改 value）時同步
        if (window.MutationObserver) {
            new MutationObserver(function () {
                sync();
                if (wrap.classList.contains('open')) build();
            }).observe(sel, { childList: true, subtree: true, attributes: true, attributeFilter: ['disabled'] });
        }
        sel.addEventListener('change', sync);
        // 程式直接寫 sel.value 不會觸發任何事件，低頻檢查一下
        var lastIndex = sel.selectedIndex;
        setInterval(function () {
            if (sel.selectedIndex !== lastIndex) { lastIndex = sel.selectedIndex; sync(); }
            if (btn.disabled !== sel.disabled) sync();
        }, 400);

        sync();
    }

    // 點外面關閉
    document.addEventListener('mousedown', function (e) {
        if (openOne && !e.target.closest('.xsel.open')) openOne();
    });

    function init() {
        document.querySelectorAll('body select').forEach(enhance);
        // 導覽列的下拉選單也加滑動高亮（nav.js 已經在 DOMContentLoaded 畫好選單）
        document.querySelectorAll('#mainnav .dropdown-menu').forEach(function (m) {
            if (!m.dataset.glider) { m.dataset.glider = '1'; attachGlider(m, 'li:not(.dm-group)'); }
        });
    }

    // config.js 在 DOMContentLoaded 才把 IP 清單填進 addressSelect，
    // 要等它填完再量寬度，所以排在 DOMContentLoaded 所有 handler 之後（setTimeout 0）。
    // load 是保險：enhance() 會跳過已處理過的。
    if (document.readyState === 'complete') {
        init();
    } else {
        document.addEventListener('DOMContentLoaded', function () { setTimeout(init, 0); });
        window.addEventListener('load', init);
    }
})();
