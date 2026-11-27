// =============================================================================
// design_common/demo.js — 展示模式：沒有機器人也能看動畫
// -----------------------------------------------------------------------------
// 用法：網址後面加 ?demo=1，例如
//     MotionControlInterface.html?demo=1
// 沒加參數時這支什麼都不做。
//
// 安全性：展示模式會把 roslib 的「連線」與「送出」換成空函式，
// 所以就算機器人在同一個網路上，也不會連線、不會送出任何指令。
// 因此這支必須放在 roslib.min.js 之後、Interface.js 之前載入
// （Interface.js 一載入就會建立連線）。
//
// 模擬的方式：直接改畫面狀態，再呼叫頁面原本的「純畫面」函式重繪，例如
//   motorTorqueStates + refreshTorqueUI()   扭力狀態（Interface.js）
//   renderHistoryPanel()                    歷史紀錄（頁面內的 script）
// =============================================================================
(function () {
    'use strict';

    if (!/[?&]demo(=1|=true|=auto)?(&|$)/.test(location.search)) return;

    // ---------- 1. 切斷 ROS（要在 Interface.js 建立連線之前）----------
    if (window.ROSLIB && ROSLIB.Ros) {
        ROSLIB.Ros.prototype.connect = function () { this.isConnected = false; };
        ROSLIB.Ros.prototype.callOnConnection = function () { /* 展示模式：不送出 */ };
    } else {
        // roslib 沒載到就不要冒險，直接放棄展示模式
        console.warn('demo.js: 找不到 ROSLIB，展示模式未啟用');
        return;
    }
    console.info('%c[DEMO] 展示模式：ROS 連線已停用，不會送出任何指令', 'color:#0099ff;font-weight:bold');

    // ---------- 2. 模擬動作 ----------
    function $(id) { return document.getElementById(id); }
    function rand(n) { return Math.floor(Math.random() * n); }
    function pick(arr) { return arr[rand(arr.length)]; }
    function hasTorqueApi() {
        return typeof refreshTorqueUI === 'function' && typeof motorTorqueStates === 'object';
    }

    var disabledByDemo = [];
    var connected = false;

    // ---------- 給其他頁面擴充用 ----------
    // 各頁面的模擬腳本（例如 image-demo.js）在這支之後同步載入，呼叫：
    //   HuroDemo.extend({ sections: [{ title, buttons: [[label, fn], ...] }], auto: [fn, ...] })
    //   HuroDemo.onConnect(function (on) { ... })   模擬連線 / 斷線時通知
    var extras = [];
    var connectListeners = [];
    function notifyConnect() {
        connectListeners.forEach(function (fn) {
            try { fn(connected); } catch (e) { console.warn('[DEMO] onConnect 出錯:', e); }
        });
    }
    window.HuroDemo = {
        active: true,
        extend: function (o) { extras.push(o || {}); },
        onConnect: function (fn) { connectListeners.push(fn); },
        isConnected: function () { return connected; },
    };

    // 觸發頁面原本的 ros 事件：Interface.js、頁面 script、status.js 都會照真實情況反應
    // （送出指令的部分已經在上面被停用，所以只有畫面變化）
    function emitRos(name, arg) {
        try {
            if (window.ros && typeof ros.emit === 'function') ros.emit(name, arg);
        } catch (e) {
            console.warn('[DEMO] ros.' + name + ' 處理時出錯（展示模式可忽略）:', e);
        }
    }

    var connectTimer = null;
    function setConnected(on, opts) {
        opts = opts || {};
        clearTimeout(connectTimer);
        if (on) {
            // 先顯示「連線中」1.2 秒，再連上（或失敗）
            if (window.HuroStatus) {
                if (opts.fail) HuroStatus.reset();
                HuroStatus.set('connecting');
            }
            refreshButtons('connecting');
            connectTimer = setTimeout(function () {
                if (opts.fail) {
                    emitRos('error', { type: 'demo' });
                    emitRos('close');
                    connected = false;
                    refreshButtons();
                    return;
                }
                connected = true;
                emitRos('connection');
                // 讓所有按鈕都能按，才看得到 hover / 按壓動畫（按了也不會送出）
                document.querySelectorAll('input[type=button]:disabled, button:disabled').forEach(function (b) {
                    b.disabled = false;
                    disabledByDemo.push(b);
                });
                say('Connection made! (demo)');
                refreshButtons();
                notifyConnect();
            }, opts.instant ? 0 : 1200);
        } else {
            connected = false;
            emitRos('close');
            disabledByDemo.forEach(function (b) { b.disabled = true; });
            disabledByDemo = [];
            refreshButtons();
            notifyConnect();
        }
    }

    function torqueAll(on) {
        if (!hasTorqueApi()) return;
        for (var id = 1; id <= 30; id++) motorTorqueStates[id] = on ? 1 : 0;
        refreshTorqueUI();
    }

    function torquePart() {
        if (!hasTorqueApi() || typeof robotConfig !== 'object') return;
        var part = pick(Object.keys(robotConfig));
        var motors = robotConfig[part];
        var turnOn = motors.some(function (m) { return motorTorqueStates[m.id] !== 1; });
        motors.forEach(function (m) { motorTorqueStates[m.id] = turnOn ? 1 : 0; });
        refreshTorqueUI();
        say('Torque ' + (turnOn ? 'ON' : 'OFF') + ' : ' + part);
    }

    function torqueRandom() {
        if (!hasTorqueApi()) return;
        for (var k = 0; k < 3; k++) {
            var id = 1 + rand(30);
            motorTorqueStates[id] = motorTorqueStates[id] === 1 ? 0 : 1;
        }
        refreshTorqueUI();
    }

    var base = {};
    function jiggleValues() {
        for (var id = 1; id <= 30; id++) {
            var el = $('motor_val_' + id);
            if (!el) continue;
            // 依型號（js/motor_spec.js）取中心與每度刻度：X 中心 2048、PRO 中心 0
            // 全部模擬在中心 ±60° 附近、每次動 ±2° 左右
            var m = window.MOTOR_SPEC ? MOTOR_SPEC.model(id) : { center: 2048, ticksPerRev: 4096 };
            var center = m.center, perDeg = m.ticksPerRev / 360;
            var first = base[id] === undefined;
            if (first) base[id] = Math.round(center + (rand(121) - 60) * perDeg);
            // 第一次全部填值，之後每次隨機挑一半的馬達動
            if (first || Math.random() < 0.5) {
                base[id] += Math.round((rand(41) - 20) / 10 * perDeg);
                el.value = base[id];
                el.dataset.live = '1';   // 跟真的回授一樣標記，Copy To Absolute 才會用這個值
            }
        }
    }

    var messages = [
        'Read [ar] Parameter success!',
        'Send sector 29 done',
        'Undo: Delete row 3',
        'Execute motion 17 ...',
        'Import Sector [12] from [bb] done! (8 entries)',
        'Locked stand applied',
    ];
    function say(text) {
        var el = $('label');
        if (el) el.innerHTML = text || pick(messages);
    }

    var historyStep = 0;
    function history() {
        if (typeof renderHistoryPanel !== 'function') return;
        var all = ['Add row', 'Edit A3', 'Copy 2→5', 'Merge 1→4', 'Delete 6', 'Reverse 2', 'Move up 3'];
        historyStep = (historyStep + 1) % 6;
        var past = all.slice(0, 2 + historyStep % 4);
        var future = historyStep % 3 === 0 ? [] : all.slice(5, 5 + historyStep % 3);
        renderHistoryPanel(past, future);
    }

    function addRow() {
        // NewAbsolutePosition 是 InterfaceTable.js 的純畫面函式（只新增表格列）
        var radio = document.querySelector('input[name=List][value="3"]');
        if (radio && !radio.checked && typeof MotionList === 'function') { radio.checked = true; MotionList('3'); }
        if (typeof NewAbsolutePosition === 'function') NewAbsolutePosition();
    }

    var autoTimer = null;
    function toggleAuto() {
        if (autoTimer) {
            clearInterval(autoTimer);
            autoTimer = null;
        } else {
            if (!connected) setConnected(true);
            // MotionControl 的動作只在該頁面有對應功能時加入，其他頁面由 extend() 提供
            var actions = [];
            if (hasTorqueApi()) actions.push(torquePart, torquePart, torqueRandom);
            if ($('motor_val_1')) actions.push(jiggleValues, jiggleValues);
            if ($('label')) actions.push(say);
            if (typeof renderHistoryPanel === 'function') actions.push(history);
            extras.forEach(function (o) { actions = actions.concat(o.auto || []); });
            if (actions.length) autoTimer = setInterval(function () { pick(actions)(); }, 1300);
            jiggleValues();
        }
        refreshButtons();
    }

    // ---------- 3. 控制面板 ----------
    var CSS = [
        '#demo-panel{position:fixed;left:16px;bottom:16px;z-index:9998;width:268px;',
        '  background:var(--surface,#141414);color:var(--text,#fff);border:1px solid var(--hairline-strong,#3a3a3a);',
        '  border-radius:var(--r-card,16px);box-shadow:rgba(0,0,0,.6) 0 24px 48px -12px;',
        '  font:13px/1.4 var(--font-ui,system-ui);overflow:hidden}',
        '#demo-panel .dp-head{display:flex;align-items:center;gap:8px;padding:10px 12px;cursor:pointer;',
        '  border-bottom:1px solid var(--hairline,#262626);user-select:none}',
        '#demo-panel .dp-badge{background:var(--accent,#0099ff);color:#fff;font-weight:700;font-size:10px;',
        '  letter-spacing:.6px;padding:2px 8px;border-radius:100px}',
        '#demo-panel .dp-note{color:var(--text-muted,#999);font-size:11px;flex:1}',
        '#demo-panel .dp-toggle{color:var(--text-muted,#999);font-size:11px}',
        '#demo-panel .dp-body{padding:10px 12px 12px;max-height:calc(100vh - 90px);overflow-y:auto}',
        '#demo-panel.collapsed .dp-body{display:none}',
        '#demo-panel .dp-sec{font-size:10px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;',
        '  color:var(--text-muted,#999);margin:10px 0 6px}',
        '#demo-panel .dp-sec:first-child{margin-top:0}',
        '#demo-panel .dp-row{display:flex;flex-wrap:wrap;gap:6px}',
        '#demo-panel .dp-row button{flex:1 1 auto;padding:6px 10px;font-size:12px}',
        '#demo-panel button.dp-on{background:var(--accent,#0099ff)!important;color:var(--accent-fg,#fff)!important}',
        '#demo-panel .dp-pals{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}',
        '#demo-panel .dp-pal{display:flex;flex-direction:column;align-items:center;gap:4px;padding:6px 2px;',
        '  border-radius:10px;cursor:pointer;color:var(--text-muted,#999);font-size:11px;',
        '  border:1px solid transparent;transition:background-color .15s,border-color .15s,color .15s}',
        '#demo-panel .dp-pal:hover{background:var(--surface-3,#262626);color:var(--text,#fff)}',
        '#demo-panel .dp-pal.on{border-color:var(--accent,#0099ff);color:var(--text,#fff)}',
        '#demo-panel .dp-dots{display:flex}',
        '#demo-panel .dp-dots i{width:14px;height:14px;border-radius:50%;margin-left:-4px;',
        '  box-shadow:0 0 0 2px var(--surface,#141414)}',
        '#demo-panel .dp-dots i:first-child{margin-left:0}',
        '#demo-panel input[type=range]{width:100%;accent-color:var(--accent,#0099ff)}',
        '#demo-panel .dp-speed{display:flex;justify-content:space-between;color:var(--text-muted,#999);font-size:11px}',
    ].join('\n');

    var btnConnect, btnAuto;
    function refreshButtons(phase) {
        if (btnConnect) {
            btnConnect.textContent = phase === 'connecting' ? '連線中…' : (connected ? '斷線' : '模擬連線');
            btnConnect.classList.toggle('dp-on', connected);
        }
        if (btnAuto) {
            btnAuto.textContent = autoTimer ? '■ 停止自動播放' : '▶ 自動播放';
            btnAuto.classList.toggle('dp-on', !!autoTimer);
        }
    }

    function button(label, fn) {
        var b = document.createElement('button');
        b.type = 'button';               // 頁面內容包在 <form> 裡，避免 submit
        b.textContent = label;
        b.addEventListener('click', fn);
        return b;
    }
    function section(title, buttons) {
        var h = document.createElement('div');
        h.className = 'dp-sec';
        h.textContent = title;
        var row = document.createElement('div');
        row.className = 'dp-row';
        buttons.forEach(function (b) { row.appendChild(b); });
        return [h, row];
    }

    function buildPanel() {
        var style = document.createElement('style');
        style.textContent = CSS;
        document.head.appendChild(style);

        var panel = document.createElement('div');
        panel.id = 'demo-panel';

        var head = document.createElement('div');
        head.className = 'dp-head';
        head.innerHTML = '<span class="dp-badge">DEMO</span><span class="dp-note">不連線、不送出任何指令</span><span class="dp-toggle"></span>';
        // 預設收合（展開會擋住左下角的元件），展開/收合狀態記在 localStorage
        var COLLAPSE_KEY = 'hurocup-demo-collapsed';
        var collapsed = true;
        try { collapsed = localStorage.getItem(COLLAPSE_KEY) !== '0'; } catch (e) { /* 用預設值 */ }
        function applyCollapse() {
            panel.classList.toggle('collapsed', collapsed);
            head.querySelector('.dp-toggle').textContent = collapsed ? '展開 ▴' : '收合 ▾';
        }
        head.addEventListener('click', function () {
            collapsed = !collapsed;
            applyCollapse();
            try { localStorage.setItem(COLLAPSE_KEY, collapsed ? '1' : '0'); } catch (e) { /* 不記憶也沒關係 */ }
        });
        applyCollapse();
        panel.appendChild(head);

        var body = document.createElement('div');
        body.className = 'dp-body';

        btnConnect = button('', function () { setConnected(!connected); });
        btnAuto = button('', toggleAuto);

        var parts = [].concat(
            section('連線狀態（未連線 → 連線中 → 已連線 / 中斷）', [
                btnConnect,
                button('意外中斷', function () {
                    if (autoTimer) toggleAuto();
                    if (!connected) { setConnected(true, { instant: true }); }
                    setTimeout(function () { setConnected(false); }, 50);
                }),
                button('連線失敗', function () {
                    if (autoTimer) toggleAuto();
                    if (connected) setConnected(false);
                    setTimeout(function () { setConnected(true, { fail: true }); }, 50);
                }),
            ]),
            section('播放', [btnAuto])
        );
        // 以下是 MotionControl 的功能，頁面上有才顯示
        if (hasTorqueApi()) {
            parts = parts.concat(section('扭力（馬達點光波、全開光暈）', [
                button('全開', function () { torqueAll(true); }),
                button('全關', function () { torqueAll(false); }),
                button('隨機部位', torquePart),
            ]));
        }
        if ($('MotionTable')) {
            parts = parts.concat(section('資料更新', [
                button('數值跳動', jiggleValues),
                button('狀態訊息', function () { say(); }),
                button('歷史紀錄', history),
                button('新增一列', addRow),
            ]));
        }
        // 其他頁面擴充的區塊
        extras.forEach(function (o) {
            (o.sections || []).forEach(function (s) {
                parts = parts.concat(section(s.title, s.buttons.map(function (b) { return button(b[0], b[1]); })));
            });
        });
        var floats = [];
        if (typeof toggleCalc === 'function') floats.push(button('計算機', function () { toggleCalc(); }));
        if ($('infoModal2')) floats.push(button('確認視窗', function () { var d = $('infoModal2'); if (d.showModal) d.showModal(); }));
        floats.push(button('重播進場', function () { location.reload(); }));
        parts = parts.concat(section('浮出元件', floats));
        parts.forEach(function (n) { body.appendChild(n); });

        // 色調不在這裡選：整頁色調跟著連線狀態自動切換（palettes.css 的 conn-*），
        // 上面「連線」那一區的按鈕就能看到三種色調。

        // 背景速度：直接改 motion.css 的 --m-drift-duration
        var sec = document.createElement('div');
        sec.className = 'dp-sec';
        sec.textContent = '背景速度';
        var cur = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--m-drift-duration')) || 38;
        var range = document.createElement('input');
        range.type = 'range';
        range.min = '3';
        range.max = '40';
        range.step = '1';
        range.value = String(cur);
        var lab = document.createElement('div');
        lab.className = 'dp-speed';
        lab.innerHTML = '<span>快</span><span class="v">一輪 ' + cur + ' 秒</span><span>慢</span>';
        range.addEventListener('input', function () {
            document.documentElement.style.setProperty('--m-drift-duration', range.value + 's');
            lab.querySelector('.v').textContent = '一輪 ' + range.value + ' 秒';
        });
        body.appendChild(sec);
        body.appendChild(range);
        body.appendChild(lab);

        panel.appendChild(body);
        document.body.appendChild(panel);
        refreshButtons();
    }

    function start() {
        buildPanel();
        // 自動重連 / 立即重連 在展示模式改走模擬連線（真的 ros.connect 已被停用）
        if (window.HuroStatus) HuroStatus.connectImpl = function () { setConnected(true); };
        // ?demo=auto：打開就自動連線並開始播放
        if (/[?&]demo=auto(&|$)/.test(location.search)) {
            // 等進場動畫跑完再開始
            setTimeout(function () { setConnected(true); toggleAuto(); }, 900);
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', start);
    } else {
        start();
    }
})();
