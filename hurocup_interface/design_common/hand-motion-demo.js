// =============================================================================
// design_common/hand-motion-demo.js — HandMotionInterface 的展示模式（搭配 demo.js）
// -----------------------------------------------------------------------------
// 只有網址加 ?demo=1 時才動作（demo.js 會建立 window.HuroDemo）。
// 必須在 demo.js 之後、頁面內嵌的 ROS 程式之前同步載入。
//
// 模擬 handpackage 節點：
//   1. 假的服務：InterfaceReadSaveMotion（讀檔 / 匯入 sector）、InterfaceCheckSector
//   2. 觀察送出的 topic（demo.js 已經讓它們送不出去）：
//      Save 存進假檔案（Read 讀得回來）、Send 存 sector、/hand/Sector 執行（手會動、
//      記進 History、回 /hand/Callback）、/hand/cmd 的張開 / undo / redo / 播放
//   3. /hand/status 每 0.2 秒、/hand/config 每 2 秒
//   4. 展示面板：手勢（讓目前刻度變化）、一鍵流程（讀檔 → Send → execute、CheckSum、播放、History）、
//      異常情況（執行失敗、不回 Callback、回應變慢）、停止條件（夾到東西停在半路）、手離線、沒有 tku_msgs
//   5. 壓力：有停止條件的動作執行時，往內收的手指壓力升到門檻 → 觸發 → 那幾軸停住（/hand/status 的 mass、grip）；
//      「壓感常駐」模擬後端開了 touch_hold，平常也有小壓力
// =============================================================================
(function () {
    'use strict';

    if (!window.HuroDemo || !window.ROSLIB) return;

    function emit(topic, msg) {
        try { if (window.ros && typeof ros.emit === 'function') ros.emit(topic, msg); }
        catch (e) { console.warn('[DEMO] ' + topic + ' 處理時出錯:', e); }
    }
    function emitJson(topic, obj) { emit(topic, { data: JSON.stringify(obj) }); }
    function clone(o) { return JSON.parse(JSON.stringify(o)); }

    var NJ = 12, MS = { LIST: 0, RELPOS: 1, RELSPD: 2, ABSPOS: 3, ABSSPD: 4 };

    // ---------- 手的狀態 ----------
    var hands = {
        left:  { online: true, pos: [250, 250, 250, 250, 250, 250], target: [250, 250, 250, 250, 250, 250] },
        right: { online: true, pos: [250, 250, 250, 250, 250, 250], target: [250, 250, 250, 250, 250, 250] },
    };
    var history = { past: [], future: [] };   // 每筆：{ label, before:{left,right}, after }
    var strategyName = 'ar';
    var play = null;                          // { left:{...}, right:{...} }
    var sectors = {};                         // sectorname → { opcode, spd[], pos[], stop } 或 { list:[...] }
    var mode = { lag: false, fail: false, noCallback: false, jitter: false, touchHold: false };
    // 夾持模擬：有停止條件的 sector 執行時，往內收的手指壓力一路升到門檻、觸發、停住
    var GRIP_MODES = { 1: 'each', 2: 'any', 3: 'anyhand', 4: 'hold' };
    var FINGER_OF_JOINT = [0, 0, 1, 2, 3, 4];
    var grip = { active: false };
    var massVal = { left: null, right: null }, massClearAt = 0;

    function setTarget(side, arr) {
        for (var j = 0; j < 6; j++) if (arr[j] >= 0) hands[side].target[j] = Math.max(0, Math.min(255, arr[j]));
    }
    function snapshot() { return { left: hands.left.target.slice(), right: hands.right.target.slice() }; }

    // ---------- 假檔案 ----------
    // name → [{ motionstate, id, name, motionlist[], motordata[] }]
    function poseRows(ms, id, name, stop, data) { return { motionstate: ms, id: id, name: name, motionlist: stop || [0, 0, 0], motordata: data }; }
    function fill(v) { var a = []; for (var i = 0; i < NJ; i++) a.push(typeof v === 'function' ? v(i) : v); return a; }
    var files = {};
    files.Your_File_Name = [
        { motionstate: MS.LIST, id: 100, name: '抓取', motionlist: [1, 400, 2, 600, 3, 300].concat(fill(0), fill(0), fill(0)).slice(0, 40), motordata: [] },
        poseRows(MS.ABSPOS, 1, '張開', null, fill(250)),
        poseRows(MS.ABSSPD, 1, '張開', null, fill(200)),
        poseRows(MS.ABSPOS, 2, '握拳', [2, 250, 4], fill(function (i) { return i % 6 === 0 ? 102 : (i % 6 === 1 ? 18 : 10); })),
        poseRows(MS.ABSSPD, 2, '握拳', [2, 250, 4], fill(150)),
        poseRows(MS.RELPOS, 3, '食指放鬆', null, fill(function (i) { return i % 6 === 2 ? 60 : 0; })),
        poseRows(MS.RELSPD, 3, '食指放鬆', null, fill(200)),
        poseRows(MS.RELPOS, 4, '三指收', [1, 300, 4], fill(function (i) { return i % 6 >= 3 ? -80 : 0; })),
        poseRows(MS.RELSPD, 4, '三指收', [1, 300, 4], fill(160)),
        poseRows(MS.RELPOS, 5, '拇指內收', null, fill(function (i) { return i % 6 === 1 ? -120 : (i % 6 === 0 ? -40 : 0); })),
        poseRows(MS.RELSPD, 5, '拇指內收', null, fill(220)),
        { motionstate: MS.LIST, id: 101, name: '慢慢握起來', motionlist: [5, 400, 4, 500, 3, 300].concat(fill(0), fill(0), fill(0)).slice(0, 40), motordata: [] },
    ];

    function buildRead(rows) {
        var r = { readcheck: true, vectorcnt: rows.length, motionstate: [], id: [], item_names: [],
                  motionlist: [], relativedata: [], absolutedata: [] };
        rows.forEach(function (x) {
            r.motionstate.push(x.motionstate);
            r.id.push(x.id);
            r.item_names.push(x.name || '');
            r.motionlist = r.motionlist.concat(x.motionlist || []);
            if (x.motionstate === MS.RELPOS || x.motionstate === MS.RELSPD) r.relativedata = r.relativedata.concat(x.motordata);
            else if (x.motionstate !== MS.LIST) r.absolutedata = r.absolutedata.concat(x.motordata);
        });
        return r;
    }

    var pending = [];   // Save 送來的列，等 saveflag 才寫進檔案

    var FAKE = {
        '/hand/InterfaceReadSaveMotion': function (req) {
            var name = req.name || '';
            var m = /^sector\/(\d+)$/.exec(name);
            if (m) {
                // 匯入 sector：speed / pos 交錯 12 對
                var n = +m[1], data = [];
                for (var j = 0; j < NJ; j++) data.push(180, (n * 37 + j * 23) % 240 + 10);
                return { readcheck: true, vectorcnt: 1, motionstate: [MS.ABSPOS], id: [n], item_names: [''],
                         motionlist: [], relativedata: [], absolutedata: data };
            }
            if (!files[name]) return { readcheck: false, vectorcnt: 0 };
            return buildRead(files[name]);
        },
        '/hand/InterfaceCheckSector': function (req) { return { checkflag: !!sectors[String(req.data)] }; },
    };

    // ---------- 1. 服務 ----------
    var queue = [];
    function answer(name, req, cb) {
        var fn = FAKE[name];
        if (!fn || typeof cb !== 'function') return;
        setTimeout(function () {
            if (!HuroDemo.isConnected()) { queue.push([name, req, cb]); return; }
            try { cb(fn(req || {})); } catch (e) { console.warn('[DEMO] ' + name + ' 回應處理出錯:', e); }
        }, (mode.lag ? 1500 : 150) + Math.random() * 200);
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
        setTimeout(sendConfig, 50);
    });

    // ---------- 2. 觀察送出的 topic ----------
    var origPublish = ROSLIB.Topic.prototype.publish;
    ROSLIB.Topic.prototype.publish = function (msg) {
        try { observe(this.name, msg || {}); } catch (e) { console.warn('[DEMO] observe', e); }
        return origPublish.apply(this, arguments);
    };

    function observe(name, m) {
        if (name === '/hand/InterfaceSaveMotion') {
            if (m.saveflag) {
                files[m.name] = pending.filter(function (x) { return x.file === m.name; });
                pending = pending.filter(function (x) { return x.file !== m.name; });
            } else {
                pending.push({ file: m.name, motionstate: m.motionstate, id: m.id, name: m.item_name,
                               motionlist: (m.motionlist || []).slice(), motordata: (m.motordata || []).slice() });
            }
        } else if (name === '/hand/InterfaceSend2Sector') {
            var pkt = m.package || [], op = pkt[2], body = pkt.slice(3, pkt.length - 2);
            var s = { opcode: op };
            if (op === 244) s.list = body;
            else { s.spd = []; s.pos = []; for (var j = 0; j < NJ; j++) { s.spd.push(body[j * 2]); s.pos.push(body[j * 2 + 1]); } }
            // 停止條件：cnt = 1 時 delay = [模式編號, 門檻, 步長]
            if (m.cnt === 1 && m.delay && m.delay.length >= 3) s.stop = { mode: m.delay[0], th: m.delay[1] };
            sectors[String(m.sectorname)] = s;
        } else if (name === '/hand/Sector') {
            runSector(String(m.data));
        } else if (name === '/hand/cmd') {
            var c = {};
            try { c = JSON.parse(m.data); } catch (e) { return; }
            onCmd(c);
        }
    }

    function applySector(s) {
        if (!s || s.list) return;
        var rel = s.opcode === 243;
        var gs = { left: { start: [], goal: [] }, right: { start: [], goal: [] } };
        ['left', 'right'].forEach(function (side, k) {
            var arr = [];
            for (var j = 0; j < 6; j++) {
                var cur = hands[side].target[j], v = s.pos[k * 6 + j];
                var goal = rel ? cur + v : v;
                // 有停止條件：往內收的手指「夾到東西」停在半路（門檻越高停得越裡面）
                if (s.stop && goal < cur) {
                    var frac = Math.min(0.85, 0.35 + s.stop.th / 2000);
                    goal = Math.round(cur + (goal - cur) * frac);
                }
                if (s.stop) { gs[side].start.push(cur); gs[side].goal.push(Math.max(0, Math.min(255, goal))); }
                arr.push(Math.max(0, Math.min(255, goal)));   // 相對位移超出範圍就停在邊界（-1 是「不動」，不能傳負數）
            }
            setTarget(side, arr);
        });
        if (s.stop) {
            var th = [0, 0, 0, 0, 0].map(function () { return s.stop.th; });
            grip = { active: true, mode: GRIP_MODES[s.stop.mode] || 'each', hands: ['left', 'right'], threshold: th,
                     phase: 'closing', hit: { left: [0, 0, 0, 0, 0].map(no), right: [0, 0, 0, 0, 0].map(no) },
                     frozen: { left: [0, 0, 0, 0, 0, 0].map(no), right: [0, 0, 0, 0, 0, 0].map(no) },
                     sim: gs, t0: Date.now() };
        }
    }
    function no() { return false; }
    function runSector(name) {
        var s = sectors[name];
        var before = snapshot();
        if (s && s.list) {
            // MotionList：照順序做每個子動作（簡化：間隔用 delay）
            var steps = [];
            for (var i = 0; i + 1 < s.list.length; i += 2) if (s.list[i]) steps.push([s.list[i], s.list[i + 1]]);
            var t = 0;
            steps.forEach(function (st) {
                setTimeout(function () { applySector(sectors[String(st[0])]); }, t);
                t += Math.max(200, st[1] || 300);
            });
            setTimeout(function () { finish(name, before, true); }, t + 200);
        } else {
            if (!mode.fail) applySector(s);
            setTimeout(function () { finish(name, before, !!s); }, 700);
        }
    }
    // 執行結束：模擬失敗 / 不回 Callback（測按鈕鎖住 6 秒後自動解開）
    function finish(name, before, ok) {
        if (mode.noCallback) { mode.noCallback = false; return; }
        if (mode.fail) { mode.fail = false; emit('/hand/Callback', { data: false }); return; }
        record('sector ' + name, before);
        emit('/hand/Callback', { data: ok });
    }
    function simMass() {
        var now = Date.now();
        ['left', 'right'].forEach(function (side) {
            var h = hands[side];
            if (grip.active && grip.sim) {
                var g = grip.sim[side], m = [0, 0, 0, 0, 0];
                for (var j = 0; j < 6; j++) {
                    var a = g.start[j], b = g.goal[j];
                    if (a == null || b >= a) continue;                     // 這軸沒往內收
                    var p = Math.max(0, Math.min(1, (a - h.pos[j]) / (a - b)));
                    // 前 40% 還沒碰到東西，之後壓力一路升到門檻多一點
                    var v = p < 0.4 ? 0 : Math.round(grip.threshold[0] * 1.08 * (p - 0.4) / 0.6);
                    var f = FINGER_OF_JOINT[j];
                    m[f] = Math.max(m[f], v + Math.round(Math.random() * 6));
                }
                m.forEach(function (v, f) { if (v >= grip.threshold[f]) grip.hit[side][f] = true; });
                for (var k = 0; k < 6; k++) grip.frozen[side][k] = grip.hit[side][FINGER_OF_JOINT[k]];
                massVal[side] = m;
            } else if (mode.touchHold) {
                massVal[side] = [0, 0, 0, 0, 0].map(function () { return Math.round(Math.random() * 18); });
            } else if (massClearAt && now > massClearAt) {
                massVal[side] = null;
            }
        });
        // 手都到位了 → 夾持結束（狀態留著給網頁看是哪根手指觸發），壓力 2 秒後清掉
        if (grip.active && now - grip.t0 > 2500) {
            grip = { active: false, reason: '到達門檻', mode: grip.mode, hands: grip.hands, threshold: grip.threshold,
                     hit: grip.hit, frozen: grip.frozen };
            massClearAt = now + 2000;
        }
        if (massClearAt && now > massClearAt && !mode.touchHold) { massVal.left = massVal.right = null; massClearAt = 0; }
    }

    function record(label, before) {
        history.past.push({ label: label, before: before, after: snapshot() });
        if (history.past.length > 20) history.past.shift();
        history.future = [];
    }

    function onCmd(c) {
        if (c.cmd === 'manual') {
            var sides = c.hand === 'both' ? ['left', 'right'] : [c.hand];
            sides.forEach(function (s) { if (hands[s]) setTarget(s, c.position || []); });
        } else if (c.cmd === 'undo' && history.past.length) {
            var h = history.past.pop();
            history.future.push(h);
            setTarget('left', h.before.left); setTarget('right', h.before.right);
        } else if (c.cmd === 'redo' && history.future.length) {
            var f = history.future.pop();
            history.past.push(f);
            setTarget('left', f.after.left); setTarget('right', f.after.right);
        } else if (c.cmd === 'clear_history') {
            history = { past: [], future: [] };
        } else if (c.cmd === 'play') {
            if (c.action === 'stop') { play = null; return; }
            play = {};
            [['left', c.left], ['right', c.right]].forEach(function (x) {
                if (!x[1]) return;
                play[x[0]] = { active: true, name: String(x[1]), step: 1, total: 4, done_loops: 0, loop: c.loop };
            });
        }
    }

    // ---------- 3. 狀態 ----------
    var t = 0;
    function tick() {
        if (!HuroDemo.isConnected()) return;
        t++;
        ['left', 'right'].forEach(function (s) {
            var h = hands[s];
            for (var j = 0; j < 6; j++) {
                var d = h.target[j] - h.pos[j];
                h.pos[j] = Math.abs(d) < 2 ? h.target[j] : Math.round(h.pos[j] + d * 0.35);
                if (mode.jitter) h.pos[j] = Math.max(0, Math.min(255, h.pos[j] + Math.round((Math.random() - 0.5) * 6)));
            }
        });
        simMass();
        // 播放：每 0.8 秒換一步
        if (play && t % 4 === 0) {
            var any = false;
            ['left', 'right'].forEach(function (s) {
                var q = play[s];
                if (!q || !q.active) return;
                any = true;
                var pose = [[250, 250, 250, 250, 250, 250], [102, 18, 10, 10, 10, 10], [139, 91, 103, 250, 250, 250], [250, 250, 10, 10, 10, 10]][q.step - 1];
                setTarget(s, pose);
                q.step++;
                if (q.step > q.total) {
                    q.step = 1; q.done_loops++;
                    if (q.loop > 0 && q.done_loops >= q.loop) q.active = false;
                }
            });
            if (!any) play = null;
        }
        var st = {
            strategy: strategyName,
            hands: {
                left:  { online: hands.left.online,  position: hands.left.online ? hands.left.pos.slice() : null, mass: hands.left.online ? massVal.left : null },
                right: { online: hands.right.online, position: hands.right.online ? hands.right.pos.slice() : null, mass: hands.right.online ? massVal.right : null },
            },
            touch_hold: mode.touchHold,
            grip: grip.active ? { active: true, phase: grip.phase, mode: grip.mode, hands: grip.hands, threshold: grip.threshold, hit: grip.hit, frozen: grip.frozen }
                              : (grip.mode ? grip : { active: false }),
            history: {
                past: history.past.map(function (h) { return h.label; }),
                future: history.future.map(function (h) { return h.label; }),
            },
            play: play ? { active: true, left: play.left || { active: false }, right: play.right || { active: false } } : { active: false },
        };
        emitJson('/hand/status', st);
    }

    // ---------- 展示面板 ----------
    function $(id) { return document.getElementById(id); }
    function setVal(id, v) { var e = $(id); if (e) { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); } }
    function click(id) { var e = $(id); if (e && !e.disabled) e.click(); }
    function preset(name, side) {
        var p = (window.HAND_PRESETS || {})[name];
        if (!p) return;
        (side ? [side] : ['left', 'right']).forEach(function (s) { setTarget(s, p.pos); });
    }
    function say(t) { if (typeof msg === 'function') msg('[DEMO] ' + t, 'info'); }
    function toggle(k, on, off) { mode[k] = !mode[k]; say(mode[k] ? on : off); }

    // 讀範例檔 → 等讀完再做下一步
    function afterRead(fn) {
        if (typeof doRead !== 'function') return;
        setVal('hm-filename', 'Your_File_Name');
        doRead();
        var n = 0, iv = setInterval(function () {
            if (/^已讀入/.test(($('label') || {}).textContent || '') || ++n > 40) { clearInterval(iv); fn(); }
        }, 100);
    }
    function sendExec(id, sector, tab) {
        afterRead(function () {
            if (typeof switchTab === 'function') switchTab(tab);
            setVal('hm-sendid', id); setVal('hm-sector', sector);
            click('SendButton');
            setTimeout(function () { click('executeButton'); }, 400);
        });
    }

    HuroDemo.extend({
        sections: [
            { title: '策略', buttons: [
                ['ar', function () { strategyName = 'ar'; }],
                ['sr', function () { strategyName = 'sr'; }],
                ['bb', function () { strategyName = 'bb'; }],
            ] },
            { title: '手勢（模擬別的頁面讓手動，可接著測 Copy To Absolute）', buttons: [
                ['張開', function () { preset('張開'); }],
                ['握拳', function () { preset('握拳'); }],
                ['OK', function () { preset('OK'); }],
                ['點贊', function () { preset('點贊'); }],
                ['左握右開', function () { preset('握拳', 'left'); preset('張開', 'right'); }],
                ['手在抖', function () { toggle('jitter', '目前刻度會一直小幅跳動', '停止抖動'); }],
                ['壓感常駐', function () { toggle('touchHold', '壓感常駐：平常也有壓力值（真機會讓控制變慢）', '壓感常駐關閉'); if (!mode.touchHold) massClearAt = Date.now(); }],
            ] },
            { title: '一鍵流程（讀範例檔 Your_File_Name）', buttons: [
                ['讀範例檔', function () { afterRead(function () {}); }],
                ['握拳：Send + execute', function () { sendExec(2, 12, 'abspos'); }],
                ['三指收（有停止條件）', function () { sendExec(4, 14, 'relpos'); }],
                ['握拳（有停止條件）', function () {
                    afterRead(function () {
                        if (typeof switchTab === 'function') switchTab('abspos');
                        setVal('hm-stopid', 2); var m = $('hm-stopmode'); if (m) { m.value = 'each'; m.dispatchEvent(new Event('change', { bubbles: true })); }
                        setVal('hm-stopth', 300);
                        if (typeof applyStop === 'function') applyStop();
                        setVal('hm-sendid', 2); setVal('hm-sector', 12);
                        click('SendButton');
                        setTimeout(function () { click('executeButton'); }, 400);
                    });
                }],
                ['序列 101：Send + execute', function () { sendExec(101, 120, 'list'); }],
                ['CheckSum 101', function () { afterRead(function () { setVal('hm-sumid', 101); click('CheckSumButton'); }); }],
                ['播放 左100 右101 ×2', function () {
                    var s = $('hm-playsync'); if (s && s.checked) s.click();
                    setVal('hm-playl', 100); setVal('hm-playr', 101); setVal('hm-playloop', 2);
                    if (typeof doPlay === 'function') doPlay();
                }],
                ['History 範例', function () {
                    var b = snapshot();
                    ['sector 10', 'sector 12', 'sector 14', 'sector 120'].forEach(function (l) { history.past.push({ label: l, before: b, after: b }); });
                    history.future = [{ label: 'sector 16', before: b, after: b }];
                }],
            ] },
            { title: '異常情況（只影響下一次 execute）', buttons: [
                ['執行失敗', function () { mode.fail = true; say('下一次 execute 會回報失敗'); }],
                ['節點沒回應', function () { mode.noCallback = true; say('下一次 execute 不會回 Callback，6 秒後按鈕自動解開'); }],
                ['回應變慢', function () { toggle('lag', '服務回應變成 1.5 秒', '服務回應恢復正常'); }],
            ] },
            { title: '手的連線（離線的手顯示 --）', buttons: [
                ['右手離線 / 上線', function () { hands.right.online = !hands.right.online; }],
                ['左手離線 / 上線', function () { hands.left.online = !hands.left.online; }],
            ] },
            { title: '節點（沒有 tku_msgs 時會出現提示）', buttons: [
                ['沒有 tku_msgs', function () { motionOk = false; sendConfig(); }],
                ['恢復', function () { motionOk = true; sendConfig(); }],
            ] },
        ],
        // ?demo=auto：隨機換手勢、偶爾抖一下
        auto: [
            function () { preset(['張開', '握拳', 'OK', '點贊', '二', '三'][Math.floor(Math.random() * 6)]); },
            function () { preset(['握拳', '張開'][Math.floor(Math.random() * 2)], Math.random() < 0.5 ? 'left' : 'right'); },
        ],
    });

    var motionOk = true;
    function sendConfig() {
        emitJson('/hand/config', motionOk ? { motion_available: true }
                                          : { motion_available: false, motion_error: 'No module named tku_msgs' });
    }

    function start() {
        setInterval(tick, 200);
        setInterval(function () { if (HuroDemo.isConnected()) sendConfig(); }, 2000);
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
