// =============================================================================
// design_common/torque-hold.js — 全身扭力「關閉」要長按確認
// -----------------------------------------------------------------------------
// 誤按一下就讓機器人全身洩力倒下，代價太高，所以：
//   - 下一步是「關閉」（目前 30 顆全開，isTorqueOn === true）→ 要按住 0.2 秒
//     按住期間按鈕從左到右填滿紅色，放開太早就取消，並提示要按久一點
//   - 下一步是「開啟」→ 跟原本一樣點一下就執行
//
// 做法：在 document 的「捕捉階段」攔下 #TorqueButton 的 click，
// 讓它到不了按鈕上原本的 onclick="TorqueSwitch();"；
// 長按完成後才自己呼叫原本的 TorqueSwitch()。原本的函式完全沒改。
// 鍵盤（Space / Enter）也一樣要按住。
// =============================================================================
(function () {
    'use strict';

    var HOLD_MS = 200;

    function btn() { return document.getElementById('TorqueButton'); }
    function needsHold() { return window.isTorqueOn === true; }

    function hint(msg) {
        if (window.HuroToast) HuroToast.show('off', msg);
    }

    var timer = null, holding = false, fired = false;
    // 長按完成後放開滑鼠，瀏覽器還是會補一個 click；那時扭力已經關了（不需長按），
    // 那個 click 會穿過去執行原本的 TorqueSwitch() 把扭力又打開 —— 所以完成後短時間內全部擋掉
    var suppressUntil = 0;

    function start() {
        var b = btn();
        if (!b || b.disabled || !needsHold() || holding) return;
        holding = true;
        fired = false;
        b.classList.add('m-holding');
        timer = setTimeout(function () {
            fired = true;
            suppressUntil = Date.now() + 1500;
            b.classList.remove('m-holding');
            b.classList.add('m-hold-done');
            setTimeout(function () { b.classList.remove('m-hold-done'); }, 500);
            holding = false;
            if (typeof TorqueSwitch === 'function') TorqueSwitch();
        }, HOLD_MS);
    }

    function cancel(showHint) {
        var b = btn();
        if (!holding) return;
        clearTimeout(timer);
        holding = false;
        if (b) {
            b.classList.remove('m-holding');
            if (showHint && !fired) {
                b.classList.remove('m-hold-cancel');
                void b.offsetWidth;
                b.classList.add('m-hold-cancel');
                setTimeout(function () { b.classList.remove('m-hold-cancel'); }, 450);
            }
        }
        if (showHint && !fired) hint('按住 0.2 秒才會關閉全身扭力');
    }

    function init() {
        var b = btn();
        if (!b) return;

        // 提示文字（滑鼠停在按鈕上時）
        b.addEventListener('mouseenter', function () {
            b.title = needsHold() ? '按住 0.2 秒關閉全身扭力' : '點一下開啟全身扭力';
        });

        // 攔下 click：需要長按的時候，原本的 onclick 不會執行
        document.addEventListener('click', function (e) {
            if (!e.target.closest || !e.target.closest('#TorqueButton')) return;
            var justFired = Date.now() < suppressUntil;
            if (justFired) suppressUntil = 0;    // 只吃掉緊接著的那一個 click
            if (!needsHold() && !justFired) return;   // 開啟：照原本流程
            e.stopPropagation();
            e.preventDefault();
        }, true);

        // 滑鼠 / 觸控
        b.addEventListener('pointerdown', function (e) {
            if (e.button !== 0) return;
            start();
        });
        ['pointerup', 'pointerleave', 'pointercancel'].forEach(function (ev) {
            b.addEventListener(ev, function () { cancel(ev === 'pointerup'); });
        });

        // 鍵盤
        b.addEventListener('keydown', function (e) {
            if ((e.key === ' ' || e.key === 'Enter') && needsHold()) {
                e.preventDefault();
                if (!e.repeat) start();
            }
        });
        b.addEventListener('keyup', function (e) {
            if (e.key === ' ' || e.key === 'Enter') {
                // Space 的 click 是在放開時才觸發，長按中或剛完成都要擋
                if (holding || Date.now() < suppressUntil) e.preventDefault();
                cancel(true);
            }
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
