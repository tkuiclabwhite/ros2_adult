// =============================================================================
// design_common/status.js — 連線狀態：未連線 / 連線中 / 已連線 / 連線中斷 + 自動重連
// -----------------------------------------------------------------------------
// 原本頁面只有「Connected」綠字顯示 / 隱藏（斷線後背景也不會換回來），
// 這支在旁邊聽同一個 ros 物件的事件，把狀態做成整頁都看得出來：
//
//   offline     未連線   灰色燈、背景光暈變暗、控制區稍微褪色
//   connecting  連線中   燈號轉圈、導覽列下方跑進度條
//   online      已連線   綠燈呼吸、背景全亮、上方掃過一道綠光 + 提示
//   lost        連線中斷 紅燈閃、畫面四周紅色脈衝、提示 + 自動重連倒數
//
// 判斷方式：
//   - ros.on('connection')            → online
//   - ros.on('close' / 'error')       → 連上過就是 lost，沒連上過就是 offline
//   - ros.socket.readyState === 0     → connecting（輪詢，roslib 沒有「開始連線」事件）
//
// 自動重連：連上過之後斷線，會倒數 3 → 5 → 10 秒（之後每 10 秒）重試，
// 重連用 ros.connect(原本的網址)，跟手動按 Enter Address 一樣只是重新開 websocket，
// 原本訂閱的 topic 由 roslib 在連上時自動重新訂閱。狀態標籤上可以「立即重連」或「停止」。
//
// 不改任何既有程式；#connected 綠字由 status.css 隱藏，改用這裡的狀態標籤。
// 介面：
//   window.HuroStatus.get() / set(state) / reset() / reconnect()
//   window.HuroStatus.connectImpl  —— demo.js 用來替換「重連」的實作
//   window.HuroToast.show(kind, msg) —— kind: online / lost / offline / off / info
// =============================================================================
(function () {
    'use strict';

    var root = document.documentElement;
    var state = null;
    var everOnline = false;
    var attempted = false;      // 曾經嘗試連線過（用來區分「尚未連線」與「連不到」）
    var since = Date.now();
    var pill, text, sub, actions, bar, vignette, toast, toastTimer;

    var RETRY = [3, 5, 10];     // 秒；超過就一直用最後一個
    var retryN = 0, retryAt = 0, retryTimer = null, retryStopped = false;
    var lostTimer = null;

    var LABEL = {
        offline: '未連線',
        connecting: '連線中',
        online: '已連線',
        lost: '連線中斷',
    };

    function lastUrl() {
        try {
            if (window.ros && ros.socket && ros.socket.url) return ros.socket.url;
        } catch (e) { /* ignore */ }
        var sel = document.getElementById('addressSelect');
        return sel ? 'ws://' + sel.value + ':9090' : '';
    }
    function address() {
        return lastUrl().replace(/^wss?:\/\//, '').replace(/:9090\/?$/, '');
    }

    function clock(ms) {
        var s = Math.floor(ms / 1000);
        var m = Math.floor(s / 60);
        s %= 60;
        return (m < 10 ? '0' : '') + m + ':' + (s < 10 ? '0' : '') + s;
    }

    function renderSub() {
        if (!sub) return;
        var t = clock(Date.now() - since);
        if (state === 'online') {
            sub.textContent = address() + ' · ' + t;
        } else if (state === 'lost') {
            if (retryTimer) {
                var left = Math.max(0, Math.ceil((retryAt - Date.now()) / 1000));
                sub.textContent = '已中斷 ' + t + ' · ' + left + ' 秒後重試' + (retryN > 0 ? '（第 ' + (retryN + 1) + ' 次）' : '');
            } else {
                sub.textContent = '已中斷 ' + t + (retryStopped ? ' · 已停止自動重連' : '');
            }
        } else if (state === 'connecting') {
            sub.textContent = address() + ' …';
        } else {
            sub.textContent = attempted ? '連不到 ' + address() : '選擇位址後按 Enter Address';
        }
        if (actions) {
            actions.querySelector('.cs-now').hidden = state !== 'lost';
            actions.querySelector('.cs-stop').hidden = !(state === 'lost' && retryTimer);
        }
    }

    // ---------- 提示 ----------
    function showToast(kind, msg) {
        if (!toast) return;
        toast.className = 'conn-toast-' + kind;
        toast.querySelector('.ct-text').textContent = msg;
        toast.classList.remove('show');
        void toast.offsetWidth;
        toast.classList.add('show');
        clearTimeout(toastTimer);
        toastTimer = setTimeout(function () { toast.classList.remove('show'); }, 2600);
    }
    window.HuroToast = { show: showToast };

    // ---------- 自動重連 ----------
    function clearRetry() {
        clearTimeout(retryTimer);
        retryTimer = null;
    }
    function scheduleRetry() {
        clearRetry();
        if (retryStopped) return;
        var sec = RETRY[Math.min(retryN, RETRY.length - 1)];
        retryAt = Date.now() + sec * 1000;
        retryTimer = setTimeout(function () {
            retryTimer = null;
            retryN++;
            reconnect();
        }, sec * 1000);
        renderSub();
    }
    function reconnect() {
        clearRetry();
        if (typeof window.HuroStatus.connectImpl === 'function') {
            window.HuroStatus.connectImpl();
            return;
        }
        var url = lastUrl();
        if (!url || !window.ros || typeof ros.connect !== 'function') return;
        set('connecting');
        try { ros.connect(url); } catch (e) { console.warn('[status] 重連失敗', e); set('lost'); }
    }

    // ---------- 狀態切換 ----------
    function set(next) {
        if (next !== 'lost') clearTimeout(lostTimer);
        if (next === state) return;
        var prev = state;
        state = next;
        since = Date.now();
        if (next === 'connecting') attempted = true;
        if (next === 'online') { everOnline = true; retryN = 0; retryStopped = false; }
        if (next !== 'lost') clearRetry();

        // 整頁色調跟著狀態換（palettes.css 的 conn-*），用 0.4 秒漸變過去，不要硬切
        if (prev !== null) {
            root.classList.add('m-palette-fade');
            clearTimeout(root._mPal);
            root._mPal = setTimeout(function () { root.classList.remove('m-palette-fade'); }, 600);
        }
        ['offline', 'connecting', 'online', 'lost'].forEach(function (s) {
            root.classList.toggle('conn-' + s, s === next);
        });
        if (pill) {
            pill.setAttribute('data-state', next);
            text.textContent = LABEL[next];
        }

        // 狀態轉換的一次性效果
        if (next === 'online' && prev !== null) {
            showToast('online', '已連線到 ' + address());
            if (bar) { bar.classList.remove('sweep'); void bar.offsetWidth; bar.classList.add('sweep'); }
        } else if (next === 'lost' && prev === 'online') {
            showToast('lost', '連線中斷，' + RETRY[0] + ' 秒後自動重連');
        } else if (next === 'offline' && prev === 'connecting') {
            showToast('offline', '連不到 ' + address());
        }
        if (next === 'lost') scheduleRetry();
        renderSub();
    }

    // 斷線延遲 0.7 秒才顯示：手動按 Enter Address 會「先斷再連」，
    // 這段時間內開始重連就不顯示「連線中斷」
    function lostSoon() {
        clearTimeout(lostTimer);
        lostTimer = setTimeout(function () { set('lost'); }, 700);
    }

    function build() {
        // 狀態標籤：放在頁首 Strategy 旁邊（#connected 的位置）
        pill = document.createElement('div');
        pill.id = 'conn-status';
        pill.innerHTML = '<span class="cs-dot"></span><span class="cs-body">' +
            '<span class="cs-text"></span><span class="cs-sub"></span></span>' +
            '<span class="cs-actions">' +
            '<button type="button" class="cs-now" hidden>立即重連</button>' +
            '<button type="button" class="cs-stop" hidden title="停止自動重連">✕</button>' +
            '</span>';
        text = pill.querySelector('.cs-text');
        sub = pill.querySelector('.cs-sub');
        actions = pill.querySelector('.cs-actions');
        actions.querySelector('.cs-now').addEventListener('click', function () {
            retryStopped = false;
            reconnect();
        });
        actions.querySelector('.cs-stop').addEventListener('click', function () {
            retryStopped = true;
            clearRetry();
            renderSub();
        });
        var anchor = document.getElementById('connected');
        if (anchor && anchor.parentNode) anchor.parentNode.insertBefore(pill, anchor);
        else document.body.appendChild(pill);

        // 導覽列下方的進度條 / 成功掃光
        bar = document.createElement('div');
        bar.id = 'conn-bar';
        document.body.appendChild(bar);

        // 斷線時畫面四周的紅色脈衝
        vignette = document.createElement('div');
        vignette.id = 'conn-vignette';
        document.body.appendChild(vignette);

        // 提示
        toast = document.createElement('div');
        toast.id = 'conn-toast';
        toast.innerHTML = '<span class="ct-dot"></span><span class="ct-text"></span>';
        document.body.appendChild(toast);
    }

    function hook() {
        if (!window.ros || typeof ros.on !== 'function') return;
        ros.on('connection', function () { set('online'); });
        function down() {
            if (!everOnline) { set('offline'); return; }
            // 自動重連中失敗：直接回到 lost 繼續倒數；第一次斷線則延遲判斷
            if (state === 'connecting' || state === 'lost') { state = null; set('lost'); }
            else lostSoon();
        }
        ros.on('close', down);
        ros.on('error', down);
        // roslib 沒有「開始連線」事件，用 socket 狀態判斷
        setInterval(function () {
            var rs = ros.socket ? ros.socket.readyState : -1;
            if (rs === 0) set('connecting');
            else if (rs === 1 && state !== 'online') set('online');
        }, 250);
    }

    function init() {
        build();
        set('offline');
        hook();
        setInterval(renderSub, 500);
    }

    window.HuroStatus = {
        get: function () { return state; },
        set: set,
        reset: function () { everOnline = false; attempted = false; retryN = 0; clearRetry(); set('offline'); },
        reconnect: reconnect,
        connectImpl: null,
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
