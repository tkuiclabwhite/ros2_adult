// =============================================================================
// design_common/hand-touch-ux.js — HandTouch 畫面增強（只有新版，只觀察，不改原函式）
// -----------------------------------------------------------------------------
// 監看中提醒：「開始監看壓感」按下後（#ht-watch 有 .on），旁邊出現
//   「監看中：手的控制會變慢，看完記得停止」。原因見頁面內嵌程式 syncTouch() 上面的註解。
// =============================================================================
(function () {
    'use strict';

    function init() {
        var btn = document.getElementById('ht-watch');
        if (!btn) return;
        var note = document.createElement('span');
        note.className = 'ht-watch-note';
        note.hidden = true;
        note.textContent = '監看中：手的控制會變慢，看完記得停止';
        btn.parentNode.insertBefore(note, btn);
        function paint() {
            var on = btn.classList.contains('on');
            if (note.hidden === on) note.hidden = !on;
        }
        new MutationObserver(paint).observe(btn, { attributes: true, attributeFilter: ['class'] });
        paint();
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
