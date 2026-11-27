# 手部圖渲染工具（HandMotion 的 picture/hand_o6.png）

用官方 URDF 把 Linker Hand O6 渲染成透明底的圖，並算出每個關節在圖上的位置。
放在 `hurocup_interface/dev/`，開發用，網頁不會讀它。

- 模型：`O6/`，來自 https://github.com/linker-bot/linkerhand-urdf（Apache-2.0，授權在 `O6/LICENSE`）。
- three.js 0.160.0：`three/`（離線可用）。

## 用法

```bash
cd ~/Desktop/code/ros2_adult/hurocup_interface/dev/手部圖渲染工具
python3 -m http.server 8765 --bind 127.0.0.1      # 另開一個終端機
G="google-chrome --headless=new --no-sandbox --use-angle=swiftshader --enable-unsafe-swiftshader --hide-scrollbars --default-background-color=00000000"
U="http://127.0.0.1:8765/render.html?side=left&w=900&h=810&fitw=0.26&cx=0&cy=0.0885&az=180&metal=0.75&rough=0.4&usemap=0&col=%23e4e7eb&crease=30&ss=2"
$G --force-device-scale-factor=2 --window-size=900,810 --virtual-time-budget=90000 --screenshot=$PWD/f_left.png "$U"
$G --window-size=900,810 --virtual-time-budget=90000 --dump-dom "$U" | grep -o '<pre id="geo"[^>]*>.*</pre>' | sed 's/<[^>]*>//g' > f_left.json
# 右手同上，left 換成 right；兩張都好了之後：
python3 compose.py 990      # 輸出 hand_o6.png，並印出 js/hand_figure.js 要用的 ANCHORS
```

右手把 `side=left` 改成 `side=right`。

## 參數

| 參數 | 意思 |
|---|---|
| `side` | `left` / `right` |
| `az` / `el` | 相機方位角 / 仰角（度）。`az=180` 是從手背看，`0` 是從掌心看 |
| `fitw` `cx` `cy` | 取景寬度（公尺）與中心 |
| `q` | 關節角度（弧度，JSON），例如 `{"index_mcp_pitch":1.2}`；連動關節依 URDF 的 mimic 自動算 |
| `crease` | 折角（度，預設 30）：小於這個角度的面平滑，大於的保留稜角。45 以上會出現尖刺 |
| `ss` | 超取樣倍數（搭配 `--force-device-scale-factor`），2 倍渲染再縮小，邊緣比較細 |
| `metal` `rough` `col` `usemap` | 材質：金屬度、粗糙度、顏色；`usemap=0` 不用原廠貼圖（銀色），`mat=orig` 用原廠藍色材質 |

## 換成介面用的圖

1. 照上面渲染 `f_left.png` / `f_right.png` 與 `f_left.json` / `f_right.json`。
2. `python3 compose.py 990`：裁切、並排（左手在左）、縮成 990px 寬，存成 `hand_o6.png`，並印出新的 `ANCHORS`。
3. 把 `hand_o6.png` 複製到 `../../picture/`（hurocup_interface/picture/），`ANCHORS` 貼進 `../../js/hand_figure.js`。

## 備註

- 模型沒有法線，而且是 CAD 匯出（很多細長三角形）。`render.html` 用「夾角加權 + 折角 30°」自己算法線；用 three.js 內建的 computeVertexNormals（面積加權）會出現一塊塊的斑與尖刺。
- headless Chrome 要加 `--use-angle=swiftshader --enable-unsafe-swiftshader` 才有 WebGL。
- 介面用的是 6 個主動關節都 = 0 的張開姿勢。之後新版要做手指動畫，可以改用 `q` 渲染多張，或直接在網頁用 three.js 載入這組模型。
