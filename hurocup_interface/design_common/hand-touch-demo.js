// =============================================================================
// design_common/hand-touch-demo.js — HandTouchInterface 的展示模式（搭配 demo.js）
// -----------------------------------------------------------------------------
// 只有網址加 ?demo=1 時才動作（demo.js 會建立 window.HuroDemo）。
// 必須在 demo.js 之後、頁面內嵌的 ROS 程式之前同步載入。
//
// 模擬 linker_hand SDK：
//   1. /cb_*_hand_info（10 Hz）：motor_temperature、torque（扭矩上限回讀，不是負載）
//   2. /cb_*_hand_matrix_touch（10x4 矩陣，跟 test/fake_hands.py 一樣）與 _mass（40 格總和）
//      跟真的 SDK 一樣：**有人訂閱才發**。沒按「開始監看壓感」就不會有壓感資料。
//   3. 展示面板：握住東西 / 放開 / 只有食指碰 / 用力捏、溫度升高、右手離線
// =============================================================================
(function () {
    'use strict';

    if (!window.HuroDemo || !window.ROSLIB) return;

    var SIDES = ['left', 'right'], NJ = 6, ROWS = 10, COLS = 4;
    var MATRIX_KEYS = ['thumb_matrix', 'index_matrix', 'middle_matrix', 'ring_matrix', 'little_matrix'];
    var MASS_KEYS = ['thumb_mass', 'index_mass', 'middle_mass', 'ring_mass', 'little_mass'];

    function emit(topic, obj) {
        try { if (window.ros && typeof ros.emit === 'function') ros.emit(topic, { data: JSON.stringify(obj) }); }
        catch (e) { console.warn('[DEMO] ' + topic + ' 處理時出錯:', e); }
    }
    // 跟 SDK 一樣：沒人訂閱就不發
    function subscribed(topic) {
        try { return !!(window.ros && ros.listeners && ros.listeners(topic).length); } catch (e) { return false; }
    }
    function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

    // 每隻手每指的目標握力 0~1；press 慢慢追上目標
    var goal = { left: [0, 0, 0, 0, 0], right: [0, 0, 0, 0, 0] };
    var press = { left: [0, 0, 0, 0, 0], right: [0, 0, 0, 0, 0] };
    var temp = { left: [33, 34, 33, 34, 33, 32], right: [34, 33, 34, 33, 32, 33] };
    var hot = false, rightOffline = false, t0 = Date.now(), n = 0;

    function matrixFor(side, f) {
        var p = press[side][f];
        var out = [];
        var t = (Date.now() - t0) / 1000;
        var phase = t * 0.7 + (side === 'left' ? 0 : Math.PI) + f * 0.5;
        var cr = (ROWS - 1) * (0.5 + 0.45 * Math.sin(phase)), cc = (COLS - 1) * 0.5;
        for (var r = 0; r < ROWS; r++) {
            var row = [];
            for (var c = 0; c < COLS; c++) {
                var d2 = Math.pow((r - cr) / 2.2, 2) + Math.pow((c - cc) / 1.4, 2);
                var v = p <= 0.01 ? 0 : 255 * p * Math.exp(-d2) + (Math.random() - 0.5) * 6 * p;
                row.push(Math.round(clamp(v, 0, 255)));
            }
            out.push(row);
        }
        return out;
    }

    function tick() {
        if (!HuroDemo.isConnected()) return;
        n++;
        SIDES.forEach(function (s) {
            if (s === 'right' && rightOffline) return;
            for (var f = 0; f < 5; f++) press[s][f] += (goal[s][f] - press[s][f]) * 0.12;
            var mats = MATRIX_KEYS.map(function (k, f) { return matrixFor(s, f); });
            if (subscribed('/cb_' + s + '_hand_matrix_touch')) {
                var d = { stamp: { secs: Math.floor(Date.now() / 1000), nsecs: 0 }, palm_matrix: [-1] };
                MATRIX_KEYS.forEach(function (k, f) { d[k] = mats[f]; });
                emit('/cb_' + s + '_hand_matrix_touch', d);
            }
            if (subscribed('/cb_' + s + '_hand_matrix_touch_mass')) {
                var m = { palm_mass: [-1] };              // 注意是 list 不是數字（頁面會跳過）
                MASS_KEYS.forEach(function (k, f) {
                    m[k] = mats[f].reduce(function (a, row) { return a + row.reduce(function (x, y) { return x + y; }, 0); }, 0);
                });
                emit('/cb_' + s + '_hand_matrix_touch_mass', m);
            }
            if (n % 3 === 0) {
                for (var j = 0; j < NJ; j++) {
                    var base = hot && (j === 2 || j === 3) ? 64 : 33 + (j % 2);
                    temp[s][j] += (base - temp[s][j]) * 0.04 + (Math.random() - 0.5) * 0.3;
                }
                emit('/cb_' + s + '_hand_info', {
                    motor_temperature: temp[s].map(function (v) { return Math.round(v); }),
                    torque: [250, 250, 250, 250, 250, 250],
                });
            }
        });
    }

    function setGoal(arr, side) {
        (side ? [side] : SIDES).forEach(function (s) { goal[s] = arr.slice(); });
    }

    HuroDemo.extend({
        sections: [
            { title: '壓感（要先按「開始監看壓感」才會有資料，跟真機一樣）', buttons: [
                ['握住東西', function () { setGoal([0.45, 0.55, 0.6, 0.5, 0.35]); }],
                ['用力捏', function () { setGoal([0.95, 1, 0.9, 0.8, 0.6]); }],
                ['只有食指碰', function () { setGoal([0, 0.4, 0, 0, 0]); }],
                ['只有右手握', function () { setGoal([0, 0, 0, 0, 0], 'left'); setGoal([0.5, 0.6, 0.6, 0.5, 0.4], 'right'); }],
                ['放開', function () { setGoal([0, 0, 0, 0, 0]); }],
            ] },
            { title: '馬達', buttons: [
                ['溫度升高 / 恢復', function () { hot = !hot; }],
                ['右手離線 / 上線', function () { rightOffline = !rightOffline; }],
            ] },
        ],
        auto: [
            function () { setGoal([0.45, 0.55, 0.6, 0.5, 0.35].map(function (v) { return v * (0.4 + Math.random()); })); },
            function () { setGoal([0, 0, 0, 0, 0]); },
        ],
    });

    function start() { setInterval(tick, 33); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
