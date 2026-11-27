// 全站導覽列（新版、lite 舊版、tools、mobile 全部共用這一份）：
// 要加頁、改順序、改名稱，只改這個檔案。
//
// ── 資料夾 ────────────────────────────────────────────────────────────────
//   hurocup_interface/        新版主頁（Walking、Motion、ImageProcess、Hand×3）＋ 首頁 index（舊版首頁在 lite/）
//   ├─ lite/                  上面 6 頁的舊版（輕量）
//   ├─ tools/                 只有一個版本的工具頁
//   ├─ mobile/                手機用的頁面
//   └─ arm/                   手臂 RobotViewer
//
// ── 用法 ──────────────────────────────────────────────────────────────────
//   <script src="./js/nav.js"></script>                       舊版外觀（底線）
//   <script src="./js/nav.js" data-style="framer"></script>   新版外觀
//   <ul id="mainnav"></ul>                                    body 裡放空容器
//   <ul id="mainnav" data-nav="mobile"></ul>                  手機那組選單
//   （在 lite/、tools/ 這種子資料夾就寫 ../js/nav.js）
//
// 下面選單的 href 一律寫「從 hurocup_interface 算起」的路徑；
// nav.js 從自己被載入的位置推算出根目錄，再接上去，所以在哪一層都能用。
//
// ── 新版 / lite ───────────────────────────────────────────────────────────
//   DUAL_PAGES 裡的頁面有兩個版本：根目錄是新版，lite/ 是舊版。
//   - 在新版頁面：選單連新版，右邊多一個「Lite」可以切到同一頁的舊版
//   - 在 lite 頁面：選單連 lite，右邊多一個「NewVer」
//   - 在 tools / mobile / arm：連到最後用過的那個版本（記在 localStorage，預設新版）

// ===========================================================================
// 導覽列內容 —— 要改的就是這裡
// ===========================================================================
window.ROBOT_NAV_MENUS = {

    // 桌面版。css/style.css 裡 li 是 float:right，所以「排在前面的會靠右」。
    // 呈現出來（左→右）是：logo ... Tools, Arm, Hand, ImageProcess, Motion, Walking
    main: [
        { logo: true },
        { label: 'Walking', href: 'WalkingInterface.html' },
        { label: 'Motion', href: 'MotionControlInterface.html' },
        { label: 'ImageProcess', href: 'ImageProcessInterface.html' },
        {
            label: 'Hand', dropdown: [
                { label: 'HandControl', href: 'HandControlInterface.html' },
                { label: 'HandTouch', href: 'HandTouchInterface.html' },
                { label: 'HandMotion', href: 'HandMotionInterface.html' },
            ]
        },
        {
            label: 'Arm', dropdown: [
                { label: 'RobotViewer（手臂）', href: 'arm/RobotViewer.html' },
            ]
        },
        {
            // { group: '...' } 是分組標題，不是連結
            label: 'Tools', dropdown: [
                { group: '監看' },
                { label: 'ImuMonitor', href: 'tools/ImuMonitor.html' },
                { label: 'MotorMonitor', href: 'tools/MotorMonitor.html' },
                { label: 'WaveformMonitor', href: 'tools/WaveformMonitor.html' },
                { label: 'NodeMonitor', href: 'tools/NodeMonitor.html' },
                { group: '工具' },
                { label: 'RecordInterface', href: 'tools/RecordInterface.html' },
                { label: 'RobotViewer（全身）', href: 'tools/RobotViewer.html' },
                { label: 'USB_ImageProcess', href: 'tools/USB_ImageProcessInterface.html' },
                { label: 'ROS2API', href: 'tools/API.html' },
                { label: 'miniDRC', href: 'tools/miniDRC.html' },
                { group: '手機' },
                { label: 'MobileJoystick', href: 'mobile/MobileJoystick.html' },
                { label: 'HotspotManager', href: 'mobile/HotspotManager.html' },
            ]
        },
    ],

    // 手機版：MobileJoystick 自己那組。沒有 logo、沒有下拉（連結同樣開新分頁）。
    mobile: [
        { label: 'HotspotManager', href: 'mobile/HotspotManager.html' },
        { label: 'ImageProcess', href: 'ImageProcessInterface.html' },
        { label: 'Motion', href: 'MotionControlInterface.html' },
        { label: 'Walking', href: 'WalkingInterface.html' },
    ],
};

// 有新版（根目錄）和舊版（lite/）兩份的頁面
window.ROBOT_NAV_DUAL_PAGES = [
    'index.html',
    'WalkingInterface.html', 'MotionControlInterface.html', 'ImageProcessInterface.html',
    'HandControlInterface.html', 'HandTouchInterface.html', 'HandMotionInterface.html',
];

// logo 圖片與連結，兩組選單共用（路徑同樣從根目錄算）
window.ROBOT_NAV_LOGO = {
    href: 'index.html',
    img: 'resources/TKU_ICLab/iclablogo-02.png',
    width: '226px',
};

// ===========================================================================
// 以下是產生 DOM 的部分，平常不用動
// ===========================================================================
(function () {
    var me = document.currentScript;
    var STYLE = (me && me.getAttribute('data-style')) || 'classic';
    var FRAMER = STYLE === 'framer';
    var LITE = 'lite/';
    var STORE = 'huro-nav-edition';

    // 根目錄 = 這支 nav.js 所在位置往上一層（…/hurocup_interface/）
    var ROOT = (function () {
        var m = ((me && me.src) || '').match(/^(.*\/)js\/nav\.js/);
        return m ? m[1] : './';
    })();

    function lower(s) { return String(s).toLowerCase(); }
    function baseName(p) { return lower(String(p).split('/').pop()); }

    // 目前頁面「從根目錄算起」的路徑（小寫），例如 'lite/walkinginterface.html'。
    // 用 sftp 掛載以 file:// 開啟時路徑很長，但頁面與 nav.js 在同一棵目錄下，
    // 去掉 ROOT 前綴即可；對不上時退回只比對檔名。
    var CUR = (function () {
        var here = decodeURIComponent(String(location.href).split(/[?#]/)[0]);
        var root = decodeURIComponent(ROOT);
        var rel = here.indexOf(root) === 0 ? here.slice(root.length) : baseName(here);
        return lower(rel || 'index.html');
    })();
    var CUR_NAME = baseName(CUR);

    function isDual(href) {
        var n = lower(href);
        return window.ROBOT_NAV_DUAL_PAGES.some(function (p) { return lower(p) === n; });
    }

    // 這頁屬於哪個版本；不是主頁（tools/mobile/arm）就沿用最後一次用的版本
    var onLite = CUR.indexOf(LITE) === 0 && isDual(CUR_NAME);
    var onNew = CUR.indexOf('/') < 0 && isDual(CUR_NAME);
    var edition;
    try {
        if (onLite || onNew) localStorage.setItem(STORE, onLite ? 'lite' : 'new');
        edition = onLite ? 'lite' : onNew ? 'new' : (localStorage.getItem(STORE) || 'new');
    } catch (e) {
        edition = onLite ? 'lite' : 'new';
    }

    // 選單裡的 href → 實際連結
    function target(href) {
        var p = (edition === 'lite' && isDual(href)) ? LITE + href : href;
        return ROOT + p;
    }
    // 這個選單項目是不是目前這一頁（版本不同也算，例如在 lite/Walking 時 Walking 要亮）
    function isCurrent(href) {
        var p = lower(href);
        if (isDual(href)) return (onLite || onNew) && CUR_NAME === p;
        return CUR === p;
    }

    function markCurrent(a) {
        if (FRAMER) a.classList.add('nav-current');
        else a.style.textDecoration = 'underline';
    }

    function makeLogo() {
        var cfg = window.ROBOT_NAV_LOGO;
        var li = document.createElement('li');
        li.className = 'logo';
        li.style.width = cfg.width;
        var a = document.createElement('a');
        a.target = '_blank';
        a.href = target(cfg.href);      // lite 頁面的 logo 回 lite/index.html
        a.className = 'logo';
        var img = document.createElement('img');
        img.id = 'logoimg';
        img.src = ROOT + cfg.img;
        a.appendChild(img);
        li.appendChild(a);
        return li;
    }

    function makeLink(item) {
        var a = document.createElement('a');
        a.target = '_blank';
        a.className = 'navbarright';
        a.href = target(item.href);
        a.textContent = item.label;
        var li = document.createElement('li');
        li.appendChild(a);
        if (isCurrent(item.href)) markCurrent(a);
        return li;
    }

    function makeDropdown(item) {
        var li = document.createElement('li');
        li.className = 'dropdown';

        var label = document.createElement('a');
        label.className = 'navbarright';
        label.href = '#';
        label.textContent = item.label;
        if (FRAMER) {
            var caret = document.createElement('span');   // 箭頭獨立出來才能旋轉（樣式在 design_common）
            caret.className = 'nav-caret';
            caret.textContent = '▾';
            label.appendChild(caret);
        }
        li.appendChild(label);

        var links = item.dropdown.filter(function (s) { return !s.group; }).length;
        var menu = document.createElement('ul');
        menu.className = 'dropdown-menu' + (FRAMER && links > 6 ? ' wide' : '');   // 項目多就排兩欄
        var hit = false;
        item.dropdown.forEach(function (sub) {
            var subLi = document.createElement('li');
            if (sub.group) {
                subLi.className = 'dm-group';
                subLi.textContent = sub.group;
            } else {
                var subA = document.createElement('a');
                subA.target = '_blank';
                subA.href = target(sub.href);
                subA.textContent = sub.label;
                if (isCurrent(sub.href)) {
                    subA.className = 'dm-active';
                    hit = true;
                }
                subLi.appendChild(subA);
            }
            menu.appendChild(subLi);
        });
        li.appendChild(menu);

        // 目前頁在下拉裡時，下拉標籤本身也要標示
        if (hit) markCurrent(label);
        return li;
    }

    // 主頁才有：切到同一頁的另一個版本（同一個分頁開，網址參數如 ?demo=1 一起帶過去）
    function makeEditionSwitch() {
        var toLite = onNew;
        var a = document.createElement('a');
        a.className = 'navbarright nav-edition';
        var name = window.ROBOT_NAV_DUAL_PAGES.filter(function (p) { return lower(p) === CUR_NAME; })[0];
        a.href = ROOT + (toLite ? LITE : '') + name + location.search;
        a.textContent = toLite ? 'Lite' : 'NewVer';
        a.title = toLite ? '切到這一頁的舊版（輕量）' : '切到這一頁的新版';
        var li = document.createElement('li');
        li.appendChild(a);
        return li;
    }

    function render() {
        var ul = document.getElementById('mainnav');
        if (!ul) return;   // 這頁沒有導覽列（例如 API.html）

        var which = ul.getAttribute('data-nav') || 'main';
        var items = window.ROBOT_NAV_MENUS[which];
        if (!items) {
            console.warn('nav.js: 找不到選單 "' + which + '"');
            return;
        }

        ul.innerHTML = '';
        items.forEach(function (item) {
            if (item.logo) ul.appendChild(makeLogo());
            else if (item.dropdown) ul.appendChild(makeDropdown(item));
            else ul.appendChild(makeLink(item));
        });
        // 排在最後 = float:right 的最左邊，緊接在 Tools 左邊
        if (which === 'main' && (onLite || onNew)) ul.appendChild(makeEditionSwitch());
    }

    // 這支通常放在 <head>，但萬一被改成 defer 或動態載入，DOM 可能已經好了
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', render);
    } else {
        render();
    }
})();
