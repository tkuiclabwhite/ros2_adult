// =============================================================================
// design_common/walking-demo.js — WalkingInterface 頁面的展示模式（搭配 demo.js）
// -----------------------------------------------------------------------------
// 只有網址加 ?demo=1 時才動作（demo.js 會建立 window.HuroDemo）。
// 必須在 demo.js 之後、頁面內嵌的 ROS 程式之前同步載入。
//
// 做三件事：
//   1. 假的服務回應：三種步態參數的 Load、Odom reset（沒連線時排隊，連上才回應）
//   2. 觀察送出的 topic（demo.js 已經讓它們送不出去）：
//      Save 存進假資料，下次 Load 讀得回來；X / Y / Theta 與 Generate 讓假的 Odom 跟著走；
//      模擬 walking_node 回報 /walking_state（每秒重發）
//   3. 假的感測器：Xsens、ZED IMU 每 0.1 秒更新，Odom 依步態積分
//   4. 假的延遲 / 傳輸量：/latency_pong、/motor_timing 每秒一次，傳輸量直接加進頁面的 xferStat
// =============================================================================
(function () {
    'use strict';

    if (!window.HuroDemo || !window.ROSLIB) return;

    function rand(a, b) { return a + Math.random() * (b - a); }
    function emit(topic, msg) {
        try { if (window.ros && typeof ros.emit === 'function') ros.emit(topic, msg); }
        catch (e) { console.warn('[DEMO] ' + topic + ' 處理時出錯:', e); }
    }

    // ---------- 假資料 ----------
    var store = {
        // width_size / stand_height 是相對調好 stand 的調整量（0 = 維持 stand）
        0: { com_y_swing: 0.6, width_size: 0, period_t: 360, t_dsp: 0.1, lift_height: 2.5, stand_height: 0, com_height: 40, hip_roll: 0, ankle_roll: 0 },
        1: { period_t: 480, com_y_swing: 0.8, width_size: 0.3, t_dsp: 0.15, stand_height: -1, com_height: 39, board_high: 3.5, clearance: 3.0 },
        2: { period_t: 480, com_y_swing: 0.8, width_size: 0.3, t_dsp: 0.15, stand_height: -1, com_height: 39, board_high: 3.5, clearance: 3.0 },
        3: { period_t: 420, com_y_swing: 0.7, width_size: 0.1, t_dsp: 0.12, stand_height: -1, com_height: 39, board_high: 3.5, clearance: 3.0,
             imukp: 0.8, imukd: 0.05, target_pitch: 0, target_roll: 0, yaw_kp: 0.4, max_correction: 5 },
    };
    function copy(o) { var r = {}; for (var k in o) r[k] = o[k]; return r; }

    var FAKE = {
        '/web/LoadWalkingGaitParameter': function () { return copy(store[0]); },
        '/web/LoadLCWalkingGaitParameter': function (req) { return copy(store[req.mode === 2 ? 2 : 1]); },
        '/web/LoadSRContinuousParameter': function () { return copy(store[3]); },
        '/zed/zed_node/reset_odometry': function () { odom.x = odom.y = odom.yaw = 0; return { success: true, message: 'demo' }; },
    };

    // ---------- 1. 服務 ----------
    var queue = [];
    function answer(name, req, cb) {
        var fn = FAKE[name];
        if (!fn || typeof cb !== 'function') return;
        setTimeout(function () {
            if (!HuroDemo.isConnected()) { queue.push([name, req, cb]); return; }
            try { cb(fn(req || {})); } catch (e) { console.warn('[DEMO] ' + name + ' 回應處理出錯:', e); }
        }, 120 + Math.random() * 200);
    }
    ROSLIB.Service.prototype.callService = function (req, cb) {
        if (!HuroDemo.isConnected()) { queue.push([this.name, req, cb]); return; }
        answer(this.name, req, cb);
    };
    HuroDemo.onConnect(function (on) {
        if (!on) return;
        var q = queue;
        queue = [];
        q.forEach(function (x) { answer(x[0], x[1], x[2]); });
    });

    // ---------- 2. 觀察送出的 topic ----------
    var gait = { x: 0, y: 0, theta: 0, walking: false };
    var xsensZero = { roll: 0, pitch: 0, yaw: 0 }, zedZero = { roll: 0, pitch: 0, yaw: 0 };
    var origPublish = ROSLIB.Topic.prototype.publish;
    ROSLIB.Topic.prototype.publish = function (msg) {
        try { observe(this.name, msg || {}); } catch (e) { /* 展示用，忽略 */ }
        return origPublish.apply(this, arguments);
    };
    function observe(name, m) {
        if (name === '/web/parameter_Topic') {
            for (var k in store[0]) if (k in m) store[0][k] = m[k];
        } else if (name === '/web/lc_parameter_Topic') {
            var s = store[m.mode === 2 ? 2 : 1];
            for (var k2 in s) if (k2 in m) s[k2] = m[k2];
        } else if (name === '/web/src_parameter_Topic') {
            for (var k3 in store[3]) if (k3 in m) store[3][k3] = m[k3];
        } else if (name === '/ChangeContinuousValue_Topic' || name === '/SendBodyAuto_Topic') {
            gait.x = Number(m.x) || 0;
            gait.y = Number(m.y) || 0;
            gait.theta = Number(m.theta) || 0;
        } else if (name === '/ContinousMode_Topic') {
            // 模擬 walking_node：收到 1 開始、0 停止，並回報 /walking_state
            setWalking(m.data === 1);
        } else if (name === '/sensorset') {
            if (m.reset) { xsensZero = copy(att.xsens); xsensZeroed = true; }
        } else if (name === '/zed_sensorset') {
            if (m.reset) zedZero = copy(att.zed);
        }
    }

    // ---------- 3. 假的感測器 ----------
    var att = { xsens: { roll: 1.2, pitch: -0.8, yaw: 12.0 }, zed: { roll: 1.0, pitch: -0.6, yaw: 11.5 } };
    var odom = { x: 0, y: 0, yaw: 0 };
    var xsensAlive = true, xsensZeroed = false, t = 0;
    var lean = { roll: 0, pitch: 0 };                          // 展示水平儀：讓機身歪一點

    function tick() {
        if (!HuroDemo.isConnected()) return;
        t += 0.1;
        var sway = gait.walking ? 2.2 : 0.3;
        var turn = gait.walking ? gait.theta * 0.6 : 0;          // 度 / 秒
        ['xsens', 'zed'].forEach(function (k) {
            var a = att[k];
            a.roll = lean.roll + Math.sin(t * 3.1) * sway + rand(-0.15, 0.15);
            a.pitch = lean.pitch + Math.sin(t * 6.2) * sway * 0.4 - 0.7 + rand(-0.15, 0.15);
            a.yaw += turn * 0.1 + rand(-0.03, 0.03);
        });
        if (gait.walking) {
            var r = odom.yaw * Math.PI / 180;
            var vx = gait.x * 0.0001, vy = gait.y * 0.0001;       // 公尺 / 秒（X 2000 ≈ 0.2 m/s）
            odom.x += (vx * Math.cos(r) - vy * Math.sin(r)) * 0.1;
            odom.y += (vx * Math.sin(r) + vy * Math.cos(r)) * 0.1;
            odom.yaw += turn * 0.1;
        }
        var gyro = function () { return [rand(-2, 2) + (gait.walking ? Math.cos(t * 3.1) * 8 : 0), rand(-2, 2), turn + rand(-1, 1)]; };
        var acc = function () { return [rand(-0.2, 0.2) + (gait.walking ? Math.sin(t * 6.2) * 0.8 : 0), rand(-0.2, 0.2), rand(-0.3, 0.3)]; };

        var xs = att.xsens;
        emit('/xsens_imu/data', {
            roll: xs.roll - xsensZero.roll, pitch: xs.pitch - xsensZero.pitch, yaw: xs.yaw - xsensZero.yaw,
            angular_velocity: gyro(), free_acceleration: acc(),
            rate_hz: xsensAlive ? 100 + rand(-1.5, 1.5) : 0, alive: xsensAlive, zeroed: xsensZeroed,
        });
        var zd = att.zed;
        emit('/zed_imu/data', {
            roll: zd.roll - zedZero.roll, pitch: zd.pitch - zedZero.pitch, yaw: zd.yaw - zedZero.yaw,
            angular_velocity: gyro(), linear_acceleration: acc(),
        });
        var half = odom.yaw * Math.PI / 360;
        emit('/zed/zed_node/odom', { pose: { pose: {
            position: { x: odom.x, y: odom.y, z: 0.004 * Math.sin(t * 6.2) },
            orientation: { x: 0, y: 0, z: Math.sin(half), w: Math.cos(half) },
        } } });
    }

    function strategy(s) { emit('/locationBack', { data: s + '/Parameter' }); }
    // 模擬 walking_node 的 /walking_state（latched + 每秒重發）
    function setWalking(on) {
        gait.walking = !!on;
        setTimeout(function () { emit('/walking_state', { data: gait.walking }); }, 60);
    }

    HuroDemo.extend({
        sections: [
            { title: '策略（sr 才會出現 SR_up / SR_down / SR_Continuous）', buttons: [
                ['ar', function () { strategy('ar'); }],
                ['sr', function () { strategy('sr'); }],
                ['bb', function () { strategy('bb'); }],
            ] },
            { title: 'Xsens（State 欄會變色）', buttons: [
                ['正常', function () { xsensAlive = true; }],
                ['斷線 NO DATA', function () { xsensAlive = false; }],
            ] },
            { title: '機身姿態（展開水平儀看；兩個 IMU 一起變）', buttons: [
                ['站直', function () { lean.roll = 0; lean.pitch = 0; }],
                ['往右傾 12°', function () { lean.roll = 12; lean.pitch = 0; }],
                ['往前傾 10°', function () { lean.roll = 0; lean.pitch = 10; }],
                ['左後歪', function () { lean.roll = -8; lean.pitch = -6; }],
            ] },
            { title: '延遲面板（右下角）', buttons: [
                ['正常', function () { link.mode = 'ok'; }],
                ['USB 變慢', function () { link.mode = 'slow'; }],
                ['讀取失敗', function () { link.mode = 'fail'; }],
                ['driver 沒回報', function () { link.mode = 'none'; }],
                ['driver 模擬模式', function () { link.mode = 'sim'; }],
            ] },
            { title: '走路（模擬別的網頁 / 策略送出開始停止；Odom 會跟著 X / Y / Theta 移動）', buttons: [
                ['開始', function () { if (!gait.x && !gait.y && !gait.theta) gait.x = 1500; emit('/ContinousMode_Topic', { data: 1 }); setWalking(true); }],
                ['停止', function () { emit('/ContinousMode_Topic', { data: 0 }); setWalking(false); }],
            ] },
        ],
    });

    // ---------- 4. 延遲 / 傳輸量 ----------
    var link = { mode: 'ok' };
    function stat(avg, spread) { return { avg: avg, max: avg + Math.random() * spread }; }
    function linkTick() {
        if (!HuroDemo.isConnected()) return;
        // 傳輸量：頁面每秒把 xferStat 換算成速率再歸零，這裡每秒加一次
        if (window.xferStat) {
            xferStat.rxMsgs += Math.round(rand(38, 46)); xferStat.rxBytes += Math.round(rand(9000, 12500));
            xferStat.txMsgs += Math.round(rand(1, 4));   xferStat.txBytes += Math.round(rand(150, 900));
        }
        var slow = link.mode === 'slow';
        var rtt = rand(2.5, 4.5) * (slow ? 3 : 1), now = performance.now();
        var wall = performance.timeOrigin + now;
        emit('/latency_pong', { data: JSON.stringify({ seq: 0, t_web: now - rtt, t_web_wall: wall - rtt,
                                                       t_robot: (wall - rtt * rand(0.4, 0.6)) / 1000 }) });
        if (link.mode === 'none') return;
        var w = slow ? 4.8 : 1.1, r = slow ? 6.2 : 1.6;
        var t = {
            cmd_age: stat(rand(0.6, 1.2), 0.8), cmd_wait: stat(rand(4, 9), 6),
            loop_period: stat(rand(9.8, 10.3), slow ? 8 : 1.2), loop_busy: stat(slow ? 13 : 3.4, 2),
            ports: {}, sim: link.mode === 'sim',
        };
        if (!t.sim) {
            t.ports['/dev/ttyUSB0'] = { write: stat(w, 0.6), read: stat(r, 0.9), fail: link.mode === 'fail' ? 3 : 0 };
            t.ports['/dev/ttyUSB1'] = { write: stat(w * 0.9, 0.5), read: stat(r * 1.1, 0.8), fail: 0 };
        }
        emit('/motor_timing', { data: JSON.stringify(t) });
    }

    function start() {
        setInterval(linkTick, 1000);
        setInterval(tick, 100);
        setInterval(function () { if (HuroDemo.isConnected()) emit('/walking_state', { data: gait.walking }); }, 1000);
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
