# dev/ —— 改網頁時用的工具

網頁不會讀這個資料夾裡的任何東西。

| 工具 | 用途 |
|---|---|
| `check_pages.py` | 靜態檢查頁面：JS 括號平衡、onclick 指到的函式、寫死的 id、標籤開關。`python3 dev/check_pages.py`（預設查 lite/ 三個手部頁） |
| `apply_nav.py` | 把寫死導覽列的舊頁面轉成用 `js/nav.js`（換到別台機器時用）。`python3 dev/apply_nav.py` 先預覽，加 `--write` 才寫檔 |
| `人形圖座標工具.html` | 拖曳調整 Motion 人形圖的標籤與關節點位置，產生 `js/robot_callouts.js` 用的座標。直接用瀏覽器開 |
| `手部圖渲染工具/` | 用官方 URDF 渲染 HandMotion 的 `picture/hand_o6.png` 並算出 `js/hand_figure.js` 的 ANCHORS。步驟見裡面的 README（約 32MB，大多是 O6 模型） |
