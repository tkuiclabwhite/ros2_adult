# HuroCup 介面設計規範（Framer 版）

這份文件記錄 `hurocup_interface` 新版介面**實際採用**的設計與開發規則，給之後製作或更新頁面的人（或 AI）照著做。

- **風格來源**：同資料夾的 `DESIGN.framer.md`。那份是從 Framer 官網分析出來的原始範本，描述的是行銷網站，**不要修改**，只當參考。
- **兩份衝突時**：以這份為準。
- **已完成的頁面**：`MotionControlInterface.html`、`ImageProcessInterface.html`、`WalkingInterface.html`、`HandMotionInterface.html`、`HandControlInterface.html`、`HandTouchInterface.html`。可以當範例照抄結構（內嵌程式多的頁面看 Walking / HandMotion）。

---

## 1. 最重要的規則（先讀）

1. **不改原本的程式行為。** 原頁面的 JS 函式、`onclick` / `onchange`、元素 `id`、ROS topic / service 一律照原樣保留。
   - 新功能只用「觀察 DOM、輪詢狀態、監看 class」的方式疊上去。
   - 新功能需要觸發原功能時，只呼叫原本的「純畫面」函式（例如 `refreshTorqueUI()`、`changeLeftView()`），或對原按鈕呼叫 `.click()`。
2. **新版放在根目錄，舊版放 `lite/`**。舊版是保留下來的輕量版，兩份都要能用（見規則 3）。
3. **新舊版要一起改的情況**：
   - 會影響實際使用的修正，例如 bug 修正、馬達規格、版面重疊、人形圖與座標，新舊版都要改。
   - 純外觀的改動只做新版。
   - 共用的 `js/` 檔案（如 `Interface.js`）改一次，新舊版會同時生效。
4. **不做**「操作回饋（toast）」與「訊息分色」。使用者明確不要。
5. **demo 模式絕對不能送出任何 ROS 指令。** 詳見第 8 節。
6. **保留原檔的換行格式。** `MotionControlInterface.html`、`js/Interface.js`、`js/InterfaceTable.js` 是 CRLF，編輯時不能整個變成 LF，否則 git diff 會變成整檔修改。

---

## 2. 檔案結構

```
hurocup_interface/
├── *.html                      ★ 新版主頁（Walking、Motion、ImageProcess、Hand×3）+ index.html
├── lite/                       上面 6 頁的舊版（輕量，仍在使用，見規則 3）
├── tools/                      只有一個版本的工具頁（Monitor 類、Record、全身 RobotViewer、API、miniDRC…）
├── mobile/                     手機頁（MobileJoystick、HotspotManager）
├── arm/                        手臂 RobotViewer（armpackage 產生）
├── js/                         原本的 JS（新舊版共用）
│   ├── Interface.js            ROS 連線與主要功能（原檔，只做必要修正）
│   ├── InterfaceTable.js       動作表格（原檔，只做必要修正）
│   ├── motor_spec.js           ★ 馬達型號與刻度換算的單一來源
│   ├── robot_callouts.js       ★ 人形圖：標籤引線、可點的關節、聚光燈
│   ├── conv_copy.js            ★ 換算表每格的「複製」小圖示（點格子本身是換算，所以另加按鈕）
│   ├── hand_figure.js          ★ HandMotion 手部圖：L1~R6 標籤與引線（關節座標也在這支）
│   ├── motor_masks.js          ★ 人形圖每顆馬達的範圍（自動產生，不要手改）
│   └── nav.js                  ★ 全站導覽列（新版 / lite / tools / mobile 共用一份）
├── picture/
│   ├── robot_front.png         人形圖（正常外觀，900×1410 = 介面 300×470 的 3 倍）
│   ├── robot_xray.png          人形圖（透視，與上一張同一個鏡頭）
│   └── hand_o6.png             HandMotion 手部圖（官方 URDF 渲染，左手在左，見第 6 節最後）
└── design_common/              ★ 新版的外觀與功能（舊版完全不引用）
    ├── framer.css              只放主題變數 + 少數招牌細節
    ├── DESIGN.framer.md        原始風格範本（不要改）
    └── DESIGN.hurocup.md       這份
```

**路徑**：根目錄的頁面用 `./js`、`./css`、`./picture`、`./design_common`、`../src/strategy/...`；
`lite/`、`tools/`、`mobile/` 裡的頁面多一層：`../js`、`../picture`、`../../src/strategy/...`。
`js/Interface.js`、`js/nav.js` 會從自己被載入的位置推算根目錄，放哪一層都能用。

**導覽列**（`js/nav.js`）：選單只寫一份，href 從根目錄算。新版頁面用 `<script src="./js/nav.js" data-style="framer">`，
舊版不加 `data-style`。`ROBOT_NAV_DUAL_PAGES` 列出有新舊兩版的頁面：在新版頁面會連新版、右邊有「Lite」切到同一頁的舊版；
在 lite 頁面會連 lite、右邊有「NewVer」；tools / mobile / arm 的頁面連到最後用過的版本（localStorage）。

### design_common 各檔用途

| 檔案 | 用途 |
|---|---|
| `base.css` | 通用元件外觀：按鈕、輸入框、表格、卡片、導覽列。**只用變數，不寫死顏色** |
| `motion-control.css` / `image-process.css` / `walking.css` / `hand-motion.css` / `hand-control.css` / `hand-touch.css` | 各頁面專屬外觀（只用變數）。HandTouch 的圖面（canvas 深色底）是頁面內嵌程式畫的，淺色主題也維持深色 |
| `palettes.css` + `palette.js` | 連線狀態色調（自動）、淺色模式、效能模式 |
| `motion.css` + `motion.js` | 動畫層：背景光暈、進場、數值閃爍、表格列動畫、分段按鈕滑塊 |
| `status.css` + `status.js` | 連線四種狀態（未連線 / 連線中 / 已連線 / 中斷）與自動重連 |
| `select.js` | 原生 `<select>` 換成自訂外觀的下拉框（原 select 仍在，值同步） |
| `enhance.css` / `ux.js` / `torque-hold.js` | 鍵盤快捷鍵、儲存確認、全身扭力關閉要長按、馬達提示框（`ux.js` 的快捷鍵 Motion 與 HandMotion 共用：分頁照順序切、沒有計算機就不列 Alt+C） |
| `table-unsaved.js` / `cam-unsaved.js` / `walking-unsaved.js` | 未存檔提醒：Motion 表格 → Save、Image 相機參數 → SaveAll、Walking 步態參數 → 該組的 Save 亮橘點；關分頁前先問 |
| `motor-table.js` | 右側馬達表的條狀圖、人形圖與表格連動、提示框 |
| `image-ux.js` | ImageProcess 的畫面增強（影像框狀態、滑桿色帶、溫度分級…） |
| `walking-ux.js` | Walking 的畫面增強：方向鍵按下時亮一下、走路中 Generate 變綠色「● Walking 12s」；Xsens / ZED IMU / ZED Odom 標題右邊有展開鈕（⌄，開關記在 localStorage）：面板浮在那一塊左邊彈出（左邊放不下就往右，幾個一起開會自動往下錯開），兩個 IMU 彈出水平儀（姿態儀＋航向帶，讀同一區的 Roll / Pitch / Yaw；正負號不對就改 `ROLL_SIGN` / `PITCH_SIGN`），ZED Odom 彈出 Odom 軌跡小地圖。（2026-12-01：Save 按鈕隱藏，Send Gait / Send Posture 送出後自動呼叫 `Save()`；SR_up / SR_down 的 width_size / STAND_HEIGHT 移到 Posture 區；`walking-unsaved.js` 的橘點分兩組：步態欄位改了亮在 Send Gait、站姿欄位改了亮在 Send Posture，按 Send Gait 只清自己的點，按 Send Posture 連 Send Gait 的點一起清。2026-11-27 起比照小人型：Send 拆成 Send Gait / Send Posture，width_size / STAND_HEIGHT 是相對 stand 的調整量、Continuous 的 COM_HEIGHT 固定 40；右下角延遲面板 `#latency-panel` 與傳輸量 `#xfer-rate` 是兩版共用的內嵌程式，新版的樣式在 `walking.css`，預設收合） |
| `hand-motion-ux.js` | HandMotion 的畫面增強：未存檔橘點（比對頁面的 `model`）、存檔視窗填檔名、目前刻度數值閃爍、手部圖 ↔ 刻度連動、播放進度條、壓力欄（讀 `/hand/status` 的 `mass` / `grip`，夾持期間才有值，**不要另外訂 `/cb_*_hand_matrix_touch_mass`，會讓手的控制迴路變慢**） |
| `hand-control-ux.js` | HandControl 的畫面增強：滑桿已填的部分上色；關節表多「溫度」「故障」兩欄（取代原本的 Version / Temp / Fault / Torque / TouchType 表）；不會變的資訊只在異常時出現（沒有觸覺感測、扭矩上限回讀跟設定不同），韌體版本放在 ONLINE 的提示文字；夾持「目前壓力」改成五指壓力條（原本的文字藏起來）；壓力門檻旁加「輕觸 50／輕握 100／紮實 200」快捷鈕 |
| `hand-touch-ux.js` | HandTouch 的畫面增強：監看壓感中，按鈕旁出現「監看中：手的控制會變慢」提醒（壓感 topic 只在監看中才訂閱，新舊版內嵌程式 `syncTouch()`；SDK 有人訂閱壓感就會每週期讀矩陣） |
| `index.css` / `index.js` | 首頁＝實驗室介紹（不連機器人、大小人形共用、可縮到手機寬度）：頁首輪播 → 控制台（折疊，每次開頁都收合；不連機器人，只是依 `js/nav.js` 的選單產生跳轉連結，有新舊兩版的頁面附 Lite）→ 比賽項目（可自由切換；右邊播 `web/2026FIRA.mp4` 裡該項目的片段 `#t=開始,結束`，縮圖在 `web/clips/<key>-<n>.jpg`，另有照片與舊的 YouTube 介紹，file:// 開啟時 YouTube 改開新分頁以免錯誤 153）→ 機器人（照片＋規格，冠軍次數從獲獎紀錄算）→ 相關連結 → 獲獎紀錄（只列奪冠年份，由新到舊）。內容都在 `index.html` 的 `window.HURO_INDEX`。影片片段要跳到中間需要伺服器支援 Range，`http_server.py` 已加上。舊版首頁在 `lite/index.html` |
| `demo.js` / `image-demo.js` / `walking-demo.js` / `hand-motion-demo.js` / `hand-control-demo.js` / `hand-touch-demo.js` | 展示模式（見第 8 節） |

### 載入順序（以 MotionControl 為例）

順序有意義，照抄即可。

1. `config.js` → jQuery → `eventemitter2` → `roslib`
2. **`demo.js`**：必須在 roslib 之後、`Interface.js` 之前，才能在連線前攔截。
3. `motor_spec.js` → `Interface.js` → `InterfaceTable.js` → `motor_masks.js` → `robot_callouts.js` → `conv_copy.js` → `../design_common/table-unsaved.js`
4. CSS：原本的 `style.css` → 頁面原本的 CSS → `base.css` → 頁面專屬 CSS → `./design_common/framer.css` → `palettes.css`
5. **`palette.js`（同步載入，放在 `<head>`）**：畫面出來前就套好色調，不會閃一下原色。
6. `motion.css` → `status.css` → `enhance.css` → Google Fonts（Inter）
7. 其餘 JS 一律 `defer`：`motion.js`、`select.js`、`status.js`、`motor-table.js`、`torque-hold.js`、`ux.js`
8. `strategy.js` → `./js/nav.js`（加 `data-style="framer"`）

**CSS 權重原則**：後載入的同權重規則會贏。只有在要蓋過 inline style 時才用 `!important`。

---

## 3. 設計變數（tokens）

所有顏色、圓角、字型都用 CSS 變數。主題值定義在 `design_common/framer.css` 的 `:root`，色調與淺色模式在 `palettes.css` 覆寫。**元件 CSS 裡不准寫死顏色。**

| 類別 | 變數 | Framer 預設 |
|---|---|---|
| 底色 / 表面 | `--bg` `--surface` `--surface-2` `--surface-3` | `#090909` `#141414` `#1c1c1c` `#262626` |
| 細線 | `--hairline` `--hairline-strong` | `#262626` `#3a3a3a` |
| 文字 | `--text` `--text-body` `--text-muted` `--text-faint` | `#fff` `#e0e0e0` `#999` `#5c5c5c` |
| 強調色 | `--accent` `--accent-soft` `--accent-fg` | `#0099ff`，實際由連線狀態決定（藍 / 紅 / 灰） |
| 狀態 | `--on` / `--on-soft`（扭力開）、`--off` / `--off-soft`（扭力關）、`--warn` | 綠 `#22c55e`、珊瑚 `#ff5577`、橘 |
| 主要按鈕 | `--primary-bg` `--primary-fg` `--primary-hover` | 白底黑字 |
| 次要按鈕 | `--btn-bg` `--btn-hover` `--btn-fg` | `#1c1c1c` |
| 圓角 | `--r-card` `--r-btn` `--r-input` `--r-chip` | 20 / 100（膠囊）/ 10 / 100 |
| 字型 | `--font-ui` `--font-display` `--font-code` | Inter / Inter / 系統等寬 |
| 漸層三色 | `--grad-1` `--grad-2` `--grad-3` | 洋紅 / 紫 / 橘（背景光暈、標題字） |
| 動畫層 | `--m-glow-mix`、`--panel-opacity`、`--m-drift-duration`、`--m-drift-amp`、`--m-flash` | 46% / 74% / 3s / 7% |

### 與 DESIGN.framer.md 不同的地方

- **字型**：GT Walsheim 是商用字，改用 **Inter** 加緊字距（標題 `--title-tracking: -1.8px`）。
- **藍色強調色**：範本只用在連結與選取。這裡也用在焦點框、描邊、聚光燈、滑桿，且**跟著連線狀態變色**。
- **漸層光**：範本是「展示卡片」。這裡變成**背景流動光暈**（`motion.css`）與**頁面標題漸層字**。
- **狀態色**：範本只有 success。扭力「關」借用色盤裡的 coral `#ff5577`。**扭力的綠 / 紅任何色調都不能改**，避免看錯開關。
- **圓角**：卡片 20px，但動作表格外框用 **14px**（20px 會切到表頭直角）。

---

## 4. 外觀設定（palettes.css / palette.js）

### 色調：跟著連線狀態自動切換（不能手動選）
`status.js` 會在 `<html>` 標上 `conn-offline` / `conn-connecting` / `conn-online` / `conn-lost`。`palettes.css` 的 conn 區塊依此換整頁色調，包括強調色、漸層三色、背景光暈、表面色。轉換時有 0.4 秒漸變。

| 連線狀態 | 色調 | 說明 |
|---|---|---|
| 已連線 | 深海藍 | 表面帶藍、光暈全亮 |
| 連線中斷 | 紅 | 表面帶紅、光暈全亮，加上狀態列的紅色脈衝 |
| 未連線 / 連線中 | 黑白灰 | 光暈淡 |

- 扭力的綠 / 紅（`--on` / `--off`）不受色調影響。
- `palettes.css` 裡其他色調（aurora、sunset…）的定義還留著，但介面已經不會套用。要換狀態色調，直接改 conn 區塊。
- 淺色模式下，三種狀態的強調色另外有一組較深的版本（檔案下方的 `[data-mode="light"].conn-*`）。

### 頁首的兩顆開關
palette.js 會在 `#page-header` 右側產生這兩顆開關。設定存在 `localStorage`，換頁、重新整理都會記住。

| 開關 | 寫在 `<html>` 的屬性 | localStorage key |
|---|---|---|
| 淺色 | `data-mode="light"` | `hurocup-mode` |
| 效能 | `data-perf="on"` | `hurocup-perf` |

- **淺色模式**：
  - 底色要帶一點目前狀態的色調（不是純白）；
  - 光暈濃度降到 30%；
  - 標題漸層用 `--title-grad-*` 壓深；
  - 強調色換成較深的版本。
- **效能模式**：關掉毛玻璃、背景光暈、循環動畫，面板改成不透明。新增的動畫都要在 `[data-perf="on"]` 下關閉。
- **動畫強度**：固定「標準」，沒有設定選項。

## 5. 版面與元件

### 頁面骨架
- **頁首**：`#page-header`。小標（eyebrow，例如「HuroCup · Motion」）＋ 大標題 `#page-title`（`.title-text` 會套漸層；不換行）＋ 連線狀態標籤 ＋ 淺色 / 效能開關。
- **導覽列**：`#mainnav`，半透明毛玻璃（`--nav-bg`）。選單與新舊版切換見第 2 節「導覽列」；新頁面完成後記得加進 `js/nav.js` 的 `ROBOT_NAV_DUAL_PAGES`。
- **頁面寬度**：不要寫死 body 寬度，用 `width: auto; min-width` 讓內容置中。原頁面寫死 1520px 會讓導覽列被切掉。
- **大面板**（`.card` `.panel` `.box` 等）：用 `color-mix(var(--surface) var(--panel-opacity), transparent)` 半透明，讓背景光暈透出來。
  - **例外**：會蓋住其他元素的面板要維持不透明，例如 `#CheckSumBox`。
  - 輸入框、按鈕、下拉選單、浮動視窗一律不透明。

### 元件規則
- **按鈕**：全部膠囊形（`--r-btn`）。主要動作用白底（`.btn-primary`），其他用 `--btn-bg`。disabled 降低透明度。
- **開關**：勾選框包成 `label.ip-switch`。
- **分段切換鈕**：一組 radio 用 `section.seg` ＋ 每個 `label.seg-item` 包住 radio 與文字，原 `onclick` 留在 radio 上。
  - 選取底色是 `motion.js` 產生的 `.seg-glider`，會滑動過去。
  - 程式直接改 `.checked` 不會觸發事件，所以滑塊每 200ms 會檢查一次。
  - 選中的那顆由 JS 加上 `.on`。不要用 `:has(input:checked)`，程式改值時不會即時更新。
  - **分段鈕比原本的 radio 列高**，要確認下方的浮動元素沒有被擠開。
- **下拉選單**：`select.js` 自動處理。在隱藏的面板裡量不到寬度時，會退回 computed style。
- **動作表格**：外框圓角 14px，表頭一整條 `--surface-2`，資料格透明底加細格線。
  - 格子邊框維持 1px、只改顏色，否則表頭與資料會錯位。
  - 凍結的 ID 欄要不透明。
- **提示框**（`.motor-tip`）：小而短，只放「部位 · 型號」。
  - **刻度與角度只在真的收到回授時才顯示**：`Interface.js` 會在欄位加上 `data-live="1"`。沒有回授時，欄位的 0 會被換算成 −180°，看起來像馬達真的轉到那裡。
  - 位置要夾在容器內，不能超出邊界。
- **數值**：等寬字（`--font-code`）。

### 動畫原則（motion.css）
- **時間**：一般 150–450ms，不拖慢操作。只有背景光暈與「全開」光暈是長循環。
- **進場**：只加在葉節點卡片上（`.m-enter` / `.m-rise`）。有絕對定位子元素的容器不能加 transform，否則子元素會在動畫期間跳位。
- **數值閃爍**：只在程式改值時閃，使用者自己操作造成的變化不閃。馬達欄位小於約 0.7° 的抖動不算變化。
- **減少動態**：`prefers-reduced-motion` 開啟時全部關閉，新動畫一律包在 `@media (prefers-reduced-motion: no-preference)` 裡。

---

## 6. 人形圖（MotionControl）

### 結構
- **圖**：300×470 的容器 `.robot-overlay-container`。新版加了 `data-spotlight` 與 `data-xray="../picture/robot_xray.png"`。
- **30 顆馬達標籤**：仍是原本的 `div#pos-btn-N.pos-motor-btn`，`onclick="toggleTorqueAtPosition(N)"` 不變。
  - `style` 的 `top / left` 是**標籤左上角**的 %。新版點寬 26px、舊版 28px，同一個位置兩版的數字不同。
  - `data-anchor="x,y"` 是**關節中心**的 %。
- **`robot_callouts.js` 自動處理**：
  - 引線：扭力關紅、開綠，滑過變粗；
  - 關節點也能點，點下去等於按標籤；
  - 聚光燈：只在 `data-spotlight` 時開啟。滑過標籤 / 關節 / 右側表格那一列 / 部位按鈕時，那顆馬達周圍局部換成透視圖，加上描邊，其他地方變暗。

### 調整位置
用 `dev/人形圖座標工具.html`（開發用工具都在 `hurocup_interface/dev/`）。

1. 拖曳標籤與關節點到正確位置。
2. 輸出時選對版本（新版 26px / 舊版 28px），或選「座標表」貼給 Claude 套用到兩版。
3. **對齊原則**：
   - 左右兩排 x = 8.5 / 91.5，y 每格間距 7%；
   - 頭部標籤左右對稱；
   - 線條不交叉；
   - 只有一顆時，標籤與關節同一條垂直線，引線是直的（例如 15 號）。

### 換新的機器人圖
三張圖必須**同一個鏡頭、同一個尺寸、平行投影**：

| 檔案 | 內容 |
|---|---|
| 正常外觀 | 成為 `robot_front.png` |
| 透視 | 馬達不透明、其他半透明，成為 `robot_xray.png` |
| 只有馬達 | 黑底；用來切出每顆馬達、算出關節中心 |

產生方式是從三張原圖裁成 300:470 比例（3 倍解析度），用「只有馬達」那張切出 30 顆，產生 `motor_masks.js` 與關節點座標。

- **對應順序**：
  - 手臂由上往下：8–14（畫面左）/ 1–7（畫面右）；
  - 肩膀那排：靠內的水平馬達是 8 / 1；
  - 腳由上往下：22–27 / 16–21；
  - 頭由上往下：30、29、28；
  - 軀幹中間：15。
- 換圖後要用座標工具確認，並請使用者核對編號。

### 手部圖（HandMotion）
- 圖：`picture/hand_o6.png`，用官方 URDF（linker-bot/linkerhand-urdf，Apache-2.0）渲染：張開姿勢、從手背看、銀色，左手在左、右手在右（跟「目前刻度」表同順序）。
- 標籤與引線：`js/hand_figure.js`，新舊版共用。四指的標籤上下錯開兩排，拇指的兩個在圖下方。關節座標寫在這支的 `ANCHORS`。
- 新版另外有「標籤 ↔ 目前刻度」連動（`hand-motion-ux.js`）。
- 重新渲染（換姿勢、角度、顏色）：`dev/手部圖渲染工具/`（附 README）。

---

## 7. 馬達規格

**唯一來源是 `js/motor_spec.js`**，換馬達只改這個檔案。

| 型號 | ID | 一圈刻度 | 範圍 | 中心 | 速度單位 |
|---|---|---|---|---|---|
| XM540-W270 | 1–15（雙手、腰） | 4096 | 0 ~ 4095 | 2048 | 0.229 rpm |
| XM430-W210 | 28–30（頭） | 4096 | 0 ~ 4095 | 2048 | 0.229 rpm |
| H54-100-S500-R | 16、19、22、25 | 501,923 | ±250,961 | 0 | 0.00199234 rpm |
| H42-20-S300-R | 17、18、20、21、23、24、26、27 | 303,750 | ±151,875 | 0 | 0.00329218 rpm |

- **介面用到的地方**：
  - X / H42 / H54 換算框與計算機；
  - 條狀圖角度、提示框型號；
  - MotorMonitor 條狀圖；
  - RecordInterface 預設位置；
  - Copy To Absolute 預設值、新增速度列預設值、速度上限、reset motor。
- **共用函式**（`Interface.js`）：
  - `motorCenter(id)`；
  - `motorSpeedLikeX(id, x)`：跟 X 系列速度 x 同轉速；
  - `motorSpeedForRpm(id, rpm)`。

  沒載入 `motor_spec.js` 的頁面會用內建的同一組配置。
- **網頁以外**：後端各自寫了一份馬達型號配置，換馬達時要一起改（2026-12-02 已跟 `motor_spec.js` 同步）：`driver_node.py` 的 `is_p_series`、`walking/Inverse_kinematic.py` 的 `_H54_IDS` / `_H42_IDS`、`motionpackage.py` 的 `_special_undo_speeds`；`walking/Parameter.py` 的 `STAND_GP` 是站姿刻度，要用新機實測值。

---

## 8. 展示模式（demo）

- **用法**：網址加 `?demo=1`。要「一打開就自動連線並播放」用 `?demo=auto`。只有新版頁面有。
- **安全性**：
  - `demo.js` 會把 `ROSLIB.Ros.prototype.connect` 與 `callOnConnection` 換成空函式，所以就算機器人在同一個網路上也不會連線、不會送出任何指令。
  - 因此 `demo.js` 必須在 `Interface.js`（或頁面的 ROS 程式）之前載入。
- **擴充**：用 `window.HuroDemo.extend({ sections, auto })` 加頁面專屬的展示按鈕。可參考 `image-demo.js`：用假的 service 回應、canvas 假影像，沒連線時會先排隊，連上才回應，跟 roslib 一樣。
- **假數值**：寫入馬達欄位時也要加 `data-live="1"`，模擬真的回授。

---

## 9. 製作新頁面的流程

1. **原頁面搬到 `lite/`**（路徑加一層 `../`），**再複製一份到根目錄**當新版（路徑維持 `./js`、`./css`、`./picture`、`../src/strategy/...`）。
2. **照第 2 節的順序**接上 `design_common/` 的 CSS / JS。
3. **只改 HTML 結構與 class**：加頁首、卡片、分組標題、開關、分段鈕等。原本的 JS 與 handler 一個字都不動。
   - 內嵌 JS 很多的頁面（像 ImageProcess）：用腳本把原檔的 `<script>` 與 `<style>` 區塊原封不動複製過來，只重寫外層 HTML。
4. **頁面專屬外觀**寫在 `design_common/<page>.css`，只用變數。
5. **頁面專屬的增強功能**寫在 `design_common/<page>-ux.js`，只觀察、不改原函式。
6. **需要的話**做 `design_common/<page>-demo.js`，讓沒有機器人也能測試。
7. **把頁面加進** `js/nav.js` 的 `ROBOT_NAV_DUAL_PAGES`，選單的 href 也改成根目錄的檔名。
8. **驗證**（見第 10 節）。

---

## 10. 驗證

- **完整性檢查**（每次都要做）：比對新舊頁面的
  - 內嵌 `<script>` 內容；
  - 所有 `on*` 屬性（排序後）；
  - 所有 `id`。

  除了刻意移除且沒有 JS 使用的元素（例如舊標題），必須完全相同。
- **截圖**：用 headless Chrome。

  ```bash
  google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars \
    --window-size=1600,1000 --virtual-time-budget=3000 \
    --screenshot=out.png "file://$PWD/MotionControlInterface.html?demo=1"
  ```

  - 要量元素位置或讀值，用 `--dump-dom` 搭配一段暫時注入的 `<script>`，把結果寫進 `<pre>`。測試用的暫存頁面用完要刪。
  - **headless 的 virtual time 不會播放 CSS transition**：要確認最終顏色，在測試頁加 `*{transition:none!important}`。
  - 有 canvas 動畫的頁面截不到圖時，加 `--run-all-compositor-stages-before-draw`。
- **要檢查的情況**：
  - 深色、淺色模式；
  - 三種連線狀態：未連線、已連線、連線中斷。在 demo 模式用 `HuroStatus.set('online' | 'lost' | 'offline')` 切換。
    沒加 `?demo=1` 時頁面會真的去連線，狀態會一直被改回「連線中」；
  - 效能模式開啟。
- **git**：`git status` 應該只看到預期的檔案變動，原檔不應出現整檔的換行或權限變更。
