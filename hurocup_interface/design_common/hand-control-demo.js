// =============================================================================
// design_common/hand-control-demo.js — HandControlInterface 的展示模式（搭配 demo.js）
// -----------------------------------------------------------------------------
// 只有網址加 ?demo=1 時才動作（demo.js 會建立 window.HuroDemo）。
// 必須在 demo.js 之後、頁面內嵌的 ROS 程式之前同步載入。
//
// 模擬 handpackage 節點：
//   1. /hand/status（20 Hz）：位置、目標、速度 / 扭矩命令值、溫度、故障、版本、壓力、夾持狀態
//      /hand/config（1 Hz）：關節中文名、角度上限、手指名稱
//   2. 觀察 /hand/cmd（demo.js 已經讓它送不出去）：
//      manual（拖滑桿 / 預設動作）、speed、torque、sync（雙手同步，動一隻另一隻跟著）、
//      stop、grip（夾持：往目標收、壓力升到門檻 → 觸發 → 停住；each / any / anyhand / hold；逾時）
//   3. 展示面板：策略、手離線、溫度過高、故障、手在抖、壓感常駐、夾持示範
// =============================================================================
(function () {
    'use strict';

    if (!window.HuroDemo || !window.ROSLIB) return;

    function emit(topic, msg) {
        try { if (window.ros && typeof ros.emit === 'function') ros.emit(topic, msg); }
        catch (e) { console.warn('[DEMO] ' + topic + ' 處理時出錯:', e); }
    }
    function emitJson(topic, obj) { emit(topic, { data: JSON.stringify(obj) }); }
    function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
    function rnd(n) { return Math.round((Math.random() - 0.5) * 2 * n); }

    var NJ = 6, SIDES = ['left', 'right'];
    var FINGER_OF_JOINT = [0, 0, 1, 2, 3, 4];
    var CONFIG = {
        joint_names: ['thumb_cmc_pitch', 'thumb_cmc_yaw', 'index_mcp_pitch', 'middle_mcp_pitch', 'ring_mcp_pitch', 'pinky_mcp_pitch'],
        joint_names_zh: ['大拇指彎曲', '大拇指橫擺', '食指彎曲', '中指彎曲', '無名指彎曲', '小拇指彎曲'],
        arc_max: [0.58, 1.36, 1.6, 1.6, 1.6, 1.6],
        finger_names: ['thumb', 'index', 'middle', 'ring', 'little'],
    };

    function newHand() {
        return {
            online: true, pos: [250, 250, 250, 250, 250, 250], target: [250, 250, 250, 250, 250, 250],
            speed: [200, 200, 200, 200, 200, 200], torque: [250, 250, 250, 250, 250, 250], trqHw: [250, 250, 250, 250, 250, 250],
            temp: [34, 35, 33, 34, 33, 32], fault: [0, 0, 0, 0, 0, 0], mass: null,
        };
    }
    var hands = { left: newHand(), right: newHand() };
    var strategyName = 'ar', syncOn = false;
    var mode = { jitter: false, hot: false, fault: false, touchHold: false, noTouch: false };
    var grip = { active: false };

    // ---------- 觀察送出的指令 ----------
    var origPublish = ROSLIB.Topic.prototype.publish;
    ROSLIB.Topic.prototype.publish = function (msg) {
        try { if (this.name === '/hand/cmd') onCmd(JSON.parse((msg || {}).data || '{}')); }
        catch (e) { console.warn('[DEMO] observe', e); }
        return origPublish.apply(this, arguments);
    };
    function sidesOf(h) { return h === 'both' ? SIDES : (hands[h] ? [h] : []); }
    function other(s) { return s === 'left' ? 'right' : 'left'; }

    function onCmd(c) {
        var sides = sidesOf(c.hand);
        if (c.cmd === 'manual') {
            // 雙手同步：動哪隻，另一隻就跟著（左右手數值相同，不用鏡像）
            if (syncOn && sides.length === 1) sides = SIDES;
            sides.forEach(function (s) {
                if (c.speed) hands[s].speed = c.speed.slice();
                (c.position || []).forEach(function (v, j) { hands[s].target[j] = clamp(v, 0, 255); });
            });
        } else if (c.cmd === 'speed') {
            sides.forEach(function (s) { hands[s].speed = c.speed.map(function (v, j) { return v === 0 ? hands[s].speed[j] : v; }); });
        } else if (c.cmd === 'torque') {
            // 命令值馬上變；硬體回讀 1.5 秒後才跟上（看得到「回讀跟設定不同」的提醒）
            sides.forEach(function (s) {
                hands[s].torque = c.torque.slice();
                setTimeout(function () { hands[s].trqHw = hands[s].torque.slice(); }, 1500);
            });
        } else if (c.cmd === 'sync') {
            syncOn = !!c.on;
        } else if (c.cmd === 'stop') {
            SIDES.forEach(function (s) { hands[s].target = hands[s].pos.slice(); });
            if (grip.active) endGrip('停止');
        } else if (c.cmd === 'grip') {
            if (c.action === 'stop') { if (grip.active) endGrip('網頁要求停止'); return; }
            simStartGrip(c);
        }
    }

    // ---------- 夾持 ----------
    function simStartGrip(c) {
        var hs = sidesOf(c.hand);
        grip = {
            active: true, phase: 'wait_touch', mode: c.mode || 'each', hands: hs,
            threshold: (c.threshold || [250, 250, 250, 250, 250]).slice(),
            target: (c.target || [0, 0, 0, 0, 0, 0]).slice(), step: c.step || 4, timeout: c.timeout || 10,
            release: c.release_margin || 80, t0: Date.now(), hit: {}, frozen: {}, origin: {},
        };
        hs.forEach(function (s) {
            grip.hit[s] = [false, false, false, false, false];
            grip.frozen[s] = [false, false, false, false, false, false];
            grip.origin[s] = hands[s].pos.slice();
        });
        // 「等壓力資料」0.4 秒後開始收
        setTimeout(function () { if (grip.active) grip.phase = 'closing'; }, 400);
    }
    function endGrip(reason) {
        grip = { active: false, reason: reason, mode: grip.mode, hands: grip.hands, threshold: grip.threshold,
                 hit: grip.hit, frozen: grip.frozen, elapsed: +((Date.now() - grip.t0) / 1000).toFixed(1) };
        setTimeout(function () { if (!grip.active && !mode.touchHold) SIDES.forEach(function (s) { hands[s].mass = null; }); }, 2000);
    }
    function stepGrip() {
        if (!grip.active) return;
        var el = (Date.now() - grip.t0) / 1000;
        if (el > grip.timeout) return endGrip('逾時');
        if (grip.phase !== 'closing') return;
        var anyHitAll = false;
        grip.hands.forEach(function (s) {
            var h = hands[s], m = [0, 0, 0, 0, 0];
            for (var j = 0; j < NJ; j++) {
                if (!grip.frozen[s][j]) h.target[j] = clamp(h.target[j] - grip.step * 1.5, grip.target[j], 255);
                // 收到一半以上才「碰到東西」，壓力隨著收的程度上升
                var o = grip.origin[s][j], span = Math.max(1, o - grip.target[j]);
                var p = clamp((o - h.pos[j]) / span, 0, 1);
                var f = FINGER_OF_JOINT[j];
                m[f] = Math.max(m[f], p < 0.45 ? 0 : Math.round(grip.threshold[f] * 1.15 * (p - 0.45) / 0.4));
            }
            m = m.map(function (v) { return v ? v + Math.round(Math.random() * 8) : 0; });
            h.mass = m;
            m.forEach(function (v, f) { if (v >= grip.threshold[f]) grip.hit[s][f] = true; });
            if (grip.hit[s].some(Boolean)) anyHitAll = true;
        });
        grip.hands.forEach(function (s) {
            var handHit = grip.hit[s].some(Boolean);
            for (var j = 0; j < NJ; j++) {
                var f = FINGER_OF_JOINT[j];
                var fz = grip.mode === 'each' || grip.mode === 'hold' ? grip.hit[s][f]
                       : grip.mode === 'any' ? handHit : anyHitAll;
                if (fz && !grip.frozen[s][j]) { grip.frozen[s][j] = true; hands[s].target[j] = hands[s].pos[j]; }
            }
        });
        // 全部停住或都收到目標 → 結束（hold 模式會一直維持，直到按停止或逾時）
        if (grip.mode !== 'hold') {
            var done = grip.hands.every(function (s) {
                return hands[s].target.every(function (t, j) { return grip.frozen[s][j] || t <= grip.target[j]; }) &&
                       hands[s].pos.every(function (p, j) { return Math.abs(p - hands[s].target[j]) < 2; });
            });
            if (done) endGrip(anyHitAll ? '到達門檻' : '收到閉合目標，沒碰到東西');
        }
    }

    // ---------- 狀態 ----------
    var t = 0;
    function tick() {
        if (!HuroDemo.isConnected()) return;
        t++;
        SIDES.forEach(function (s) {
            var h = hands[s];
            for (var j = 0; j < NJ; j++) {
                var d = h.target[j] - h.pos[j], v = Math.max(2, h.speed[j] / 255 * 22);
                h.pos[j] = Math.abs(d) <= v ? h.target[j] : Math.round(h.pos[j] + Math.sign(d) * v);
                if (mode.jitter) h.pos[j] = clamp(h.pos[j] + rnd(2), 0, 255);
                // 溫度：動的時候慢慢升，停的時候慢慢降
                var base = mode.hot && j >= 2 && j <= 3 ? 66 : 33;
                h.temp[j] = clamp(Math.round(h.temp[j] + (Math.abs(d) > 2 ? 0.2 : 0) + (base - h.temp[j]) * 0.05), 25, 80);
                h.fault[j] = mode.fault && j === 4 ? 4 : 0;
            }
            if (!grip.active && mode.touchHold) h.mass = [0, 0, 0, 0, 0].map(function () { return Math.round(Math.random() * 16); });
        });
        stepGrip();
        var out = { strategy: strategyName, mode: grip.active ? 'grip' : 'manual', sync: { on: syncOn }, touch_hold: mode.touchHold, hands: {} };
        SIDES.forEach(function (s) {
            var h = hands[s];
            out.hands[s] = !h.online ? { online: false } : {
                online: true, position: h.pos.slice(), target: h.target.slice(),
                speed_cmd: h.speed.slice(), torque_cmd: h.torque.slice(),
                temperature: h.temp.slice(), fault: h.fault.slice(),
                torque: h.trqHw.slice(),   // 硬體回讀的扭矩上限設定（不是負載）
                version: [1, 0, 6], touch_type: mode.noTouch && s === 'right' ? -1 : 2, mass: h.mass,
            };
        });
        if (grip.active) {
            out.grip = { active: true, phase: grip.phase, mode: grip.mode, hands: grip.hands, threshold: grip.threshold,
                         hit: grip.hit, frozen: grip.frozen, timeout: grip.timeout,
                         elapsed: +((Date.now() - grip.t0) / 1000).toFixed(1) };
        } else {
            out.grip = grip;
        }
        emitJson('/hand/status', out);
        if (t % 20 === 0) emitJson('/hand/config', CONFIG);
    }
    HuroDemo.onConnect(function (on) { if (on) setTimeout(function () { emitJson('/hand/config', CONFIG); }, 50); });

    // ---------- 展示面板 ----------
    function $(id) { return document.getElementById(id); }
    function setVal(id, v) { var e = $(id); if (e) { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); } }
    function say(x) { if (typeof msg === 'function') msg('[DEMO] ' + x, 'info'); }
    function toggle(k, on, off) { mode[k] = !mode[k]; say(mode[k] ? on : off); }

    HuroDemo.extend({
        sections: [
            { title: '策略', buttons: [
                ['ar', function () { strategyName = 'ar'; }],
                ['sr', function () { strategyName = 'sr'; }],
                ['bb', function () { strategyName = 'bb'; }],
            ] },
            { title: '手的狀態', buttons: [
                ['右手離線 / 上線', function () { hands.right.online = !hands.right.online; }],
                ['左手離線 / 上線', function () { hands.left.online = !hands.left.online; }],
                ['溫度過高', function () { toggle('hot', '中指 / 食指溫度升到 60°C 以上（Temp 會標紅）', '溫度恢復'); }],
                ['馬達故障', function () { toggle('fault', '無名指回報故障碼 4（Fault 會標紅）', '故障排除'); }],
                ['手在抖', function () { toggle('jitter', 'Actual 會一直小幅跳動', '停止抖動'); }],
                ['右手沒有觸覺感測', function () { toggle('noTouch', '右手 touch_type = -1（標題旁會出現提醒）', '右手觸覺感測恢復'); }],
                ['壓感常駐', function () { toggle('touchHold', '壓感常駐：沒夾持也有壓力值（真機會讓控制變慢）', '壓感常駐關閉'); if (!mode.touchHold) SIDES.forEach(function (s) { hands[s].mass = null; }); }],
            ] },
            { title: '夾持示範（填好參數後按開始夾持）', buttons: [
                ['each 輕握 250', function () { demoGrip('each', 250, 'both'); }],
                ['any 紮實 600', function () { demoGrip('any', 600, 'both'); }],
                ['hold 右手 300', function () { demoGrip('hold', 300, 'right'); }],
                ['逾時（門檻太高）', function () { setVal('hc-grip-timeout', 3); demoGrip('each', 9000, 'both'); }],
            ] },
        ],
        auto: [
            function () { if (typeof onPreset === 'function') onPreset(['張開', '握拳', 'OK', '點贊', '二', '三'][Math.floor(Math.random() * 6)]); },
        ],
    });
    function demoGrip(m, th, hand) {
        if (typeof window.onPreset === 'function') { var r = document.querySelector('input[name="hc-scope"][value="both"]'); if (r) r.click(); onPreset('張開'); }
        var sel = $('hc-grip-mode'); if (sel) { sel.value = m; sel.dispatchEvent(new Event('change', { bubbles: true })); }
        var hs = $('hc-grip-hand'); if (hs) { hs.value = hand; hs.dispatchEvent(new Event('change', { bubbles: true })); }
        setVal('hc-grip-thall', th); if (typeof window.setAllThreshold === 'function') window.setAllThreshold();
        setVal('hc-grip-tgall', 0); if (typeof window.setAllTarget === 'function') window.setAllTarget();
        if (m !== 'each' || th < 9000) setVal('hc-grip-timeout', 10);
        setTimeout(function () { if (typeof window.startGrip === 'function') window.startGrip(); }, 1200);   // 頁面的 startGrip（按「開始夾持」）
    }

    function start() { setInterval(tick, 50); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
