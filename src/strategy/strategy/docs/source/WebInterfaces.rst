網頁操作介面教學
================

點選圖片中虛線匡內可直接跳轉至該功能說明。

----

.. _shared-elements:

共用介面元素
------------

各介面頁面共用以下控制項，操作方式一致。

.. _strategy:

策略狀態顯示
^^^^^^^^^^^^^

左上角的 Strategy 框顯示目前載入的策略名稱，訂閱自 ``/locationBack`` 話題，連線後自動更新。

正常狀態顯示策略簡稱（例如 ``us``、``ar``、``lc``）；未連線時顯示 ``---``。

.. _shared-address:

連線地址（Address）
^^^^^^^^^^^^^^^^^^^^

下拉選單選擇機器人 IP，點擊 **Enter Address** 後重新建立 WebSocket 連線（``ws://{IP}:9090``）。

預設 IP：``172.17.121.10``

連線成功後頁面顯示 **Connected**\ （綠色），背景切換為正常背景圖；連線中斷則切換為紅色背景。

----

.. _interface-image:

ImageProcessInterface
--------------------------------------

右上角的下拉選單可切換 **疊合 / 色模 / 深度** 三種檢視，
切換時右側影像與下方的參數面板會一起換，**左半邊與頂部不受影響**\ 。

.. tabs::

   .. tab:: 疊合

      .. raw:: html

         <div class="iface-map-wrap">
           <img src="_static/screenshots/ImageProcess_overlap.png" alt="ImageProcess 介面截圖（疊合）">

           <!-- ======== 左半邊與頂部：三種檢視都一樣 ======== -->

           <!-- Address(各網頁共用) -->
           <a class="area-overlay" href="#shared-address"
           style="top:17%;left:31.5%;width:21.25%;height:3%;color:#ffcc00"></a>

           <!-- 策略選擇 -->
           <a class="area-overlay" href="#image-strategy-select"
           style="top:17%;left:52.75%;width:10.75%;height:3%;color:#ffcc00"></a>

           <!-- SaveAll -->
           <a class="area-overlay" href="#image-save-all"
           style="top:17%;left:63.75%;width:4.5%;height:3%;color:#ffcc00"></a>

           <!-- 策略指撥開關 -->
           <a class="area-overlay" href="#image-strategy-toggle"
           style="top:20.5%;left:46%;width:8%;height:3%;color:#ffcc00"></a>

           <!-- 左邊影像 -->
           <a class="area-overlay" href="#image-camera"
           style="top:29%;left:21.75%;width:27.5%;height:25.75%;color:#ffcc00"></a>

           <!-- 右邊影像 -->
           <a class="area-overlay" href="#image-right-image"
           style="top:29%;left:50.25%;width:27.5%;height:25.75%;color:#ffcc00"></a>

           <!-- 溫度 -->
           <a class="area-overlay" href="#image-temperature"
           style="top:29%;left:45.5%;width:3.75%;height:2.5%;color:#ffcc00"></a>

           <!-- 頭部馬扭力 -->
           <a class="area-overlay" href="#image-head-torque"
           style="top:56%;left:22%;width:10%;height:3%;color:#ffcc00"></a>

           <!-- hz指令面板 -->
           <a class="area-overlay" href="#image-hz-cmd"
           style="top:56%;left:32.25%;width:3.25%;height:3%;color:#ffcc00"></a>         
           <a class="area-overlay" href="#image-hz-cmd"
           style="top:12.25%;left:76%;width:22%;height:9.5%;color:#ffcc00"></a>              

           <!-- 線條作畫清除 -->
           <a class="area-overlay" href="#image-draw-clear"
           style="top:56%;left:35.75%;width:6.5%;height:3%;color:#ffcc00"></a>                              

           <!-- 儲存相機參數 -->
           <a class="area-overlay" href="#image-save-camera"
           style="top:56%;left:42.5%;width:6.5%;height:3%;color:#ffcc00"></a>

           <!-- 頭部馬達控制 -->
           <a class="area-overlay" href="#image-head-motor"
           style="top:59%;left:22%;width:27%;height:11.75%;color:#ffcc00"></a>

           <!-- 相機參數設定 -->
           <a class="area-overlay" href="#image-camera-settings"
           style="top:70.5%;left:22%;width:27%;height:24.5%;color:#ffcc00"></a>

           <!-- 檢視切換下拉（左眼畫面 / 深度畫面）-->
           <a class="area-overlay" href="#image-left-view"
           style="top:25.75%;left:21.75%;width:27.75%;height:3%;color:#03e9f4"></a>

           <!-- 檢視切換下拉（疊合 / 色模 / 深度）-->
           <a class="area-overlay" href="#image-right-view"
             style="top:25.75%;left:50.25%;width:27.75%;height:3%;color:#03e9f4"></a>

           <!-- ======== 右半邊：疊合模式 ======== -->
           <!-- TODO: 換上實際截圖後，依實際控制項把下面兩個大框拆細 -->

           <!-- Build table -->
           <a class="area-overlay" href="#image-overlap-build-table"
             style="top:56.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>

           <!-- Overlap Select -->
           <a class="area-overlay" href="#image-overlap-select"
             style="top:59.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>     

           <!-- Color Select -->
           <a class="area-overlay" href="#image-overlap-select"
             style="top:62.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>        

           <!-- Distance Select -->
           <a class="area-overlay" href="#image-overlap-select"
             style="top:65.5%;left:52%;width:23%;height:3%;color:#ffcc00"></a>   

           <!-- Reset/Close -->
           <a class="area-overlay" href="#image-reset-close"
           style="top:59.5%;left:70%;width:6.5%;height:3%;color:#ffcc00"></a>          

           <!-- SaveOverlap -->
           <a class="area-overlay" href="#image-save-overlap"
           style="top:68.5%;left:53%;width:9.5%;height:4%;color:#ffcc00"></a>

           <!-- BuildOverlap -->
           <a class="area-overlay" href="#image-build-overlap"
           style="top:68.5%;left:66.5%;width:9.5%;height:4%;color:#ffcc00"></a>                                                                   
         </div>

   .. tab:: 色模

      .. raw:: html

         <div class="iface-map-wrap">
           <img src="_static/screenshots/ImageProcess_color.png" alt="ImageProcess 介面截圖（色模）">

           <!-- ======== 左半邊與頂部：三種檢視都一樣 ======== -->

           <!-- Address(各網頁共用) -->
           <a class="area-overlay" href="#shared-address"
           style="top:17%;left:31.5%;width:21.25%;height:3%;color:#ffcc00"></a>

           <!-- 策略選擇 -->
           <a class="area-overlay" href="#image-strategy-select"
           style="top:17%;left:52.75%;width:10.75%;height:3%;color:#ffcc00"></a>

           <!-- SaveAll -->
           <a class="area-overlay" href="#image-save-all"
           style="top:17%;left:63.75%;width:4.5%;height:3%;color:#ffcc00"></a>

           <!-- 策略指撥開關 -->
           <a class="area-overlay" href="#image-strategy-toggle"
           style="top:20.5%;left:46%;width:8%;height:3%;color:#ffcc00"></a>

           <!-- 左邊影像 -->
           <a class="area-overlay" href="#image-camera"
           style="top:29%;left:21.75%;width:27.5%;height:25.75%;color:#ffcc00"></a>

           <!-- 右邊影像 -->
           <a class="area-overlay" href="#image-right-image"
           style="top:29%;left:50.25%;width:27.5%;height:25.75%;color:#ffcc00"></a>

           <!-- 溫度 -->
           <a class="area-overlay" href="#image-temperature"
           style="top:29%;left:45.5%;width:3.75%;height:2.5%;color:#ffcc00"></a>

           <!-- 頭部馬扭力 -->
           <a class="area-overlay" href="#image-head-torque"
           style="top:56%;left:22%;width:10%;height:3%;color:#ffcc00"></a>

           <!-- hz指令面板 -->
           <a class="area-overlay" href="#image-hz-cmd"
           style="top:56%;left:32.25%;width:3.25%;height:3%;color:#ffcc00"></a>         
           <a class="area-overlay" href="#image-hz-cmd"
           style="top:12.25%;left:76%;width:22%;height:9.5%;color:#ffcc00"></a>              

           <!-- 線條作畫清除 -->
           <a class="area-overlay" href="#image-draw-clear"
           style="top:56%;left:35.75%;width:6.5%;height:3%;color:#ffcc00"></a>                              

           <!-- 儲存相機參數 -->
           <a class="area-overlay" href="#image-save-camera"
           style="top:56%;left:42.5%;width:6.5%;height:3%;color:#ffcc00"></a>

           <!-- 頭部馬達控制 -->
           <a class="area-overlay" href="#image-head-motor"
           style="top:59%;left:22%;width:27%;height:11.75%;color:#ffcc00"></a>

           <!-- 相機參數設定 -->
           <a class="area-overlay" href="#image-camera-settings"
           style="top:70.5%;left:22%;width:27%;height:24.5%;color:#ffcc00"></a>

           <!-- 檢視切換下拉（左眼畫面 / 深度畫面）-->
           <a class="area-overlay" href="#image-left-view"
           style="top:25.75%;left:21.75%;width:27.75%;height:3%;color:#03e9f4"></a>

           <!-- 檢視切換下拉（疊合 / 色模 / 深度）-->
           <a class="area-overlay" href="#image-right-view"
             style="top:25.75%;left:50.25%;width:27.75%;height:3%;color:#03e9f4"></a>

           <!-- ======== 右半邊：色模模式 ======== -->

           <!-- Build table -->
           <a class="area-overlay" href="#image-build-table"
           style="top:56.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>

           <!-- Color Select -->
           <a class="area-overlay" href="#image-color-labels"
           style="top:59.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>

           <!-- Reset/Close -->
           <a class="area-overlay" href="#image-reset-close"
           style="top:59.5%;left:70%;width:6.5%;height:3%;color:#ffcc00"></a>

           <!-- 色模參數設定 -->
           <a class="area-overlay" href="#image-hsv"
           style="top:62.5%;left:50.5%;width:27.5%;height:18%;color:#ffcc00"></a>

           <!-- SaveHsv -->
           <a class="area-overlay" href="#image-save-hsv"
           style="top:80.75%;left:53%;width:9.5%;height:4%;color:#ffcc00"></a>

           <!-- BuildHsv -->
           <a class="area-overlay" href="#image-build-hsv"
           style="top:80.75%;left:66.5%;width:9.5%;height:4%;color:#ffcc00"></a>


         </div>

   .. tab:: 深度

      .. raw:: html

         <div class="iface-map-wrap">
           <img src="_static/screenshots/ImageProcess_depth.png" alt="ImageProcess 介面截圖（深度）">

           <!-- ======== 左半邊與頂部：三種檢視都一樣 ======== -->
           <!-- Address(各網頁共用) -->
           <a class="area-overlay" href="#shared-address"
           style="top:17%;left:31.5%;width:21.25%;height:3%;color:#ffcc00"></a>

           <!-- 策略選擇 -->
           <a class="area-overlay" href="#image-strategy-select"
           style="top:17%;left:52.75%;width:10.75%;height:3%;color:#ffcc00"></a>

           <!-- SaveAll -->
           <a class="area-overlay" href="#image-save-all"
           style="top:17%;left:63.75%;width:4.5%;height:3%;color:#ffcc00"></a>

           <!-- 策略指撥開關 -->
           <a class="area-overlay" href="#image-strategy-toggle"
           style="top:20.5%;left:46%;width:8%;height:3%;color:#ffcc00"></a>

           <!-- 左邊影像 -->
           <a class="area-overlay" href="#image-camera"
           style="top:29%;left:21.75%;width:27.5%;height:25.75%;color:#ffcc00"></a>

           <!-- 右邊影像 -->
           <a class="area-overlay" href="#image-right-image"
           style="top:29%;left:50.25%;width:27.5%;height:25.75%;color:#ffcc00"></a>

           <!-- 溫度 -->
           <a class="area-overlay" href="#image-temperature"
           style="top:29%;left:45.5%;width:3.75%;height:2.5%;color:#ffcc00"></a>

           <!-- 頭部馬扭力 -->
           <a class="area-overlay" href="#image-head-torque"
           style="top:56%;left:22%;width:10%;height:3%;color:#ffcc00"></a>

           <!-- hz指令面板 -->
           <a class="area-overlay" href="#image-hz-cmd"
           style="top:56%;left:32.25%;width:3.25%;height:3%;color:#ffcc00"></a>         
           <a class="area-overlay" href="#image-hz-cmd"
           style="top:12.25%;left:76%;width:22%;height:9.5%;color:#ffcc00"></a>              

           <!-- 線條作畫清除 -->
           <a class="area-overlay" href="#image-draw-clear"
           style="top:56%;left:35.75%;width:6.5%;height:3%;color:#ffcc00"></a>                              

           <!-- 儲存相機參數 -->
           <a class="area-overlay" href="#image-save-camera"
           style="top:56%;left:42.5%;width:6.5%;height:3%;color:#ffcc00"></a>

           <!-- 頭部馬達控制 -->
           <a class="area-overlay" href="#image-head-motor"
           style="top:59%;left:22%;width:27%;height:11.75%;color:#ffcc00"></a>

           <!-- 相機參數設定 -->
           <a class="area-overlay" href="#image-camera-settings"
           style="top:70.5%;left:22%;width:27%;height:24.5%;color:#ffcc00"></a>

           <!-- 檢視切換下拉（左眼畫面 / 深度畫面）-->
           <a class="area-overlay" href="#image-left-view"
           style="top:25.75%;left:21.75%;width:27.75%;height:3%;color:#03e9f4"></a>

           <!-- 檢視切換下拉（疊合 / 色模 / 深度）-->
           <a class="area-overlay" href="#image-right-view"
             style="top:25.75%;left:50.25%;width:27.75%;height:3%;color:#03e9f4"></a>

           <!-- ======== 右半邊：深度模式 ======== -->
           <!-- TODO: 換上實際截圖後，依實際控制項把下面兩個大框拆細 -->

           <!-- Build table -->
           <a class="area-overlay" href="#image-depth-build-table"
           style="top:56.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>

           <!-- Distance Select -->
           <a class="area-overlay" href="#image-distance-select"
           style="top:59.5%;left:52%;width:15.5%;height:3%;color:#ffcc00"></a>

           <!-- Reset/Close -->
           <a class="area-overlay" href="#image-reset-close"
           style="top:59.5%;left:70%;width:6.5%;height:3%;color:#ffcc00"></a>

           <!-- 深度參數設定 -->
           <a class="area-overlay" href="#image-depth-params"
           style="top:62.5%;left:50.5%;width:27.5%;height:6%;color:#ffcc00"></a>

           <!-- SaveDistance -->
           <a class="area-overlay" href="#image-save-distance"
           style="top:68.5%;left:53%;width:9.5%;height:4%;color:#ffcc00"></a>

           <!-- BuildDistance -->
           <a class="area-overlay" href="#image-build-distance"
           style="top:68.5%;left:66.5%;width:9.5%;height:4%;color:#ffcc00"></a>
         </div>

.. _image-strategy-select:

策略選擇
^^^^^^^^

下拉選單，選擇目前要使用的策略模組。選定後點擊 ``location_load`` 按鈕，載入該策略所有參數。

``ar``\ （射箭）、``bb``\ （籃球）、``sp``\ （競走）、``obs``\ （避障）、``sr``\ （斯巴達）、``wl``\ （舉重）、``mar``\ （馬拉松）、``pk``\ （罰踢）、``rc``\ （攀岩）

.. _image-save-all:

SaveAll
^^^^^^^

一鍵儲存所有設定的快捷按鈕，等同於同時執行 :ref:`image-save-camera` 與 :ref:`image-save-hsv`。
調整完相機參數與 HSV 色模後，按此確保所有變更都寫入檔案。

.. _image-strategy-toggle:

策略指撥開關
^^^^^^^^^^^^^

模擬實體 DIO 撥動開關，控制 API.py 內的 ``is_start`` 旗標。

- **開（Start）**：發送 ``true``
- **關（Stop）**：發送 ``false``

.. _image-camera:

原始影像
^^^^^^^^

顯示相機的原始影像。

畫面大小 **960 x 600**\ 。左側顯示內容可用
:ref:`image-left-view` 在「左眼畫面」與「深度畫面」之間切換。

.. _image-model-view:

HSV 色模顯示
^^^^^^^^^^^^^

顯示經過 HSV 遮罩處理後的影像，顯示各顏色抓取 HSV 遮罩的結果。

畫面大小 **960 x 600**\ 。右側顯示的不一定是色模 ——
見 :ref:`image-right-view` 與 :ref:`image-right-image`\ 。

各顏色在 HSV 色模顯示畫面中對應的標示顏色（OpenCV BGR 轉換）：

.. list-table::
   :header-rows: 1

   * - 偵測目標
     - Label ID
     - 畫面標示顏色
     - BGR 值
   * - Black
     - 1
     - 洋紅（Magenta）
     - ``[255, 0, 255]``
   * - Blue
     - 2
     - 紫色（Purple）
     - ``[128, 0, 128]``
   * - Green
     - 3
     - 深紅（Dark Red）
     - ``[0, 0, 128]``
   * - Orange
     - 4
     - 深藍（Dark Blue）
     - ``[128, 0, 0]``
   * - Red
     - 5
     - 青色（Cyan）
     - ``[255, 255, 0]``
   * - Yellow
     - 6
     - 暗青（Dark Teal）
     - ``[128, 128, 0]``
   * - White
     - 7
     - 黃色（Yellow）
     - ``[0, 255, 255]``
   * - Others
     - 8
     - 粉紫（Violet）
     - ``[255, 0, 128]``

.. _image-head-torque:

頭部馬達扭力
^^^^^^^^^^^^^

切換頭部三顆馬達（水平、垂直、Roll，ID 28、29、30）的扭力開關。

.. note::
   按鈕顯示的是馬達\ **當下實際的扭力狀態**\ （由 driver 讀回）。
   重開 launch 後若馬達沒斷電，扭力會維持原本的狀態，不會一律變成洩力。

.. _image-save-camera:

儲存相機參數
^^^^^^^^^^^^^

將目前 :ref:`image-camera-settings` 的所有數值（亮度、對比、飽和度、白平衡、自動曝光、縮放），寫入設定檔(CameraSet.ini)以供下次啟動時自動載入。

.. _image-head-motor:

頭部馬達控制
^^^^^^^^^^^^^

滑桿控制頭部相機的水平（Horizontal）、垂直（Vertical）與側傾（Roll）方向。最小值與最大值為走線物理限制，非馬達刻度極限。

**Head 2048** 按鈕：頭部三顆馬達全部回到 2048（中心），滑桿也會跟著歸位（速度固定 50）。

.. list-table::
   :header-rows: 1

   * - 參數
     - 說明
     - 預設值
     - 最小值
     - 最大值
   * - Horizontal Position
     - 水平刻度
     - 2048（中心）
     - 1024
     - 3096
   * - Horizontal Speed
     - 水平轉速
     - 1
     - 1
     - 200
   * - Vertical Position
     - 垂直刻度
     - 2048（中心）
     - 850
     - 2400
   * - Vertical Speed
     - 垂直轉速
     - 1
     - 1
     - 200
   * - Roll Position
     - 側傾刻度（ID 30）
     - 2048（中心）
     - 1024
     - 3072
   * - Roll Speed
     - 側傾轉速
     - 1
     - 1
     - 200

.. _image-camera-settings:

相機參數設定
^^^^^^^^^^^^

調整相機的影像參數，拉動滑桿即時生效。

相機是 ZED X Mini。

.. list-table::
   :header-rows: 1
   :widths: 30 24 22 24

   * - 參數
     - 範圍
     - 預設
     - 說明
   * - Exposure
     - ``0`` ~ ``100``
     - ``80``
     - 曝光
   * - Gain
     - ``0`` ~ ``100``
     - ``80``
     - 增益
   * - Gamma
     - ``1`` ~ ``9``
     - ``8``
     - Gamma 校正
   * - Saturation
     - ``0`` ~ ``8``
     - ``4``
     - 飽和度
   * - Denoising
     - ``0`` ~ ``100``
     - ``50``
     - 降噪強度
   * - WBTemp
     - ``28`` ~ ``65``
     - ``42``
     - 白平衡**色溫**\ （單位百 K，例如 42 = 4200K）

.. note::

   大人型**沒有** Brightness / Contrast / WhiteBalance，
   改由 Exposure / Gain / Gamma / WBTemp 控制。

.. _image-build-table:

Build Table
^^^^^^^^^^^

選擇色模重建的範圍後觸發建表：

- ``All_color_build``：重建所有顏色的偵測模型，上方 :ref:`image-model-view` 所有顏色遮罩結果。
- ``Single_color_build``：僅重建目前 :ref:`image-color-labels` 所選的顏色，上方 :ref:`image-model-view` 目前顏色遮罩與原始畫面疊加結果。

.. _image-color-labels:

Color Select
^^^^^^^^^^^^

下拉選單，選擇目前要編輯的顏色標籤（Orange、Yellow、Blue、Red、green、White、Other）。

.. _image-reset-close:

Reset / Close
^^^^^^^^^^^^^

- **Reset**：將 HSV 滑桿重設為全範圍（H: 0–180、S/V: 0–255），並即時發布至 HSV topic，
  適合重新開始調色時使用。
- **Close**：將所有 HSV 值設為 0，相當於關閉該顏色的偵測（偵測不到任何像素）。

.. _image-hsv:

色模參數設定（HSV）
^^^^^^^^^^^^^^^^^^^^

六組滑桿定義顏色偵測的 HSV 範圍，調整後即時發布至 ROS topic 並更新 :ref:`image-model-view` 顯示：

.. list-table::
   :header-rows: 1

   * - 參數
     - 範圍
     - 說明
   * - ``hmin`` / ``hmax``
     - 0 – 180
     - 色相下/上限
   * - ``smin`` / ``smax``
     - 0 – 255
     - 飽和度下/上限
   * - ``vmin`` / ``vmax``
     - 0 – 255
     - 明度下/上限

.. tip::

   先調整 H 範圍鎖定目標顏色，再縮小 S/V 範圍排除背景雜訊。

.. _image-save-hsv:

SaveHsv
^^^^^^^

將目前 :ref:`image-hsv` 的參數寫入檔案(hsv.ini)。

若未執行 SaveHsv 而直接 BuildHsv，使用的仍是上次儲存的舊參數。

.. _image-build-hsv:

BuildHsv
^^^^^^^^

讀出hsv.ini內的參數，並更新 :ref:`image-model-view` 與 :ref:`image-hsv`。

.. note::

   建議流程：調整 HSV → :ref:`image-save-hsv` 儲存 → :ref:`image-build-hsv` 重建 → 確認 :ref:`image-model-view` 結果。

----

.. _image-left-view:

左側檢視切換
^^^^^^^^^^^^

左眼畫面上方的下拉選單，切換左側顯示的影像來源。

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - 選項
     - 影像來源
     - 說明
   * - 左眼畫面
     - ``/zoom_in``
     - ZED 左眼的 RGB 畫面，受 ZoomIn 倍率影響
   * - 深度畫面
     - ``/depth_view``
     - 深度圖的視覺化（顏色代表距離）

切換時**只影響左側畫面**，右側與下方面板不動。

.. _image-right-image:

右側影像
^^^^^^^^

右側顯示處理後的影像，內容由 :ref:`image-right-view` 決定
（疊合 ``/overlap_image`` / 色模 ``/processed_image`` / 深度 ``/depth_processed_image``\ ）。


.. _image-temperature:

相機溫度
^^^^^^^^

疊在左眼畫面右上角的Zed相機即時溫度顯示

.. _image-hz-cmd:

Topic Hz 指令面板
^^^^^^^^^^^^^^^^^

產生查看影像串流更新率的指令，方便直接複製到終端機執行。
左右兩側各一個，內容會**跟著各自的檢視切換自動更新**\ ：

.. code-block:: bash

   ros2 topic hz /zoom_in           # 左側選「左眼畫面」時
   ros2 topic hz /depth_view        # 左側選「深度畫面」時
   ros2 topic hz /overlap_image     # 右側選「疊合」時
   ros2 topic hz /processed_image   # 右側選「色模」時
   ros2 topic hz /depth_processed_image   # 右側選「深度」時

點輸入框會全選，按 **Copy** 直接複製。

.. _image-draw-clear:

清除繪圖
^^^^^^^^

清除影像上由策略畫上去的所有線條與框。

影像節點是依 ``cnt`` 累積繪圖的，策略停掉後圖形會一直留在畫面上，
切換策略也**不會**\ 自動清除。策略裡可呼叫 :meth:`API.clearDrawImage` 做同樣的事。

.. _image-distance-select:

Distance Select
^^^^^^^^^^^^^^^

選擇目前要編輯的距離類別 **D1 ~ D8**\ ，以及 **Reset** / **Close**\ 。
架構與色模的 :ref:`image-color-labels` 相同，只是維度從顏色換成距離。

.. _image-depth-params:

深度參數設定
^^^^^^^^^^^^

設定目前選取的距離類別的範圍，單位**公分**\ ：

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - 欄位
     - 預設
     - 說明
   * - Build Status
     - ``All_distance_build``
     - ``All_distance_build`` 一次建立全部 D1~D8；
       ``Single_distance_build`` 只建立目前選取的那一個
   * - Distance Range (cm)
     - ``10`` ~ ``1000``
     - 這個類別涵蓋的距離區間

API 端的用法見 :doc:`ZedCamera` 的「深度偵測 (Depth)」。

.. _image-save-distance:

SaveDistance
^^^^^^^^^^^^

把目前的深度區間設定寫回策略資料夾的 ``depth.ini``\ 。
與色模的 :ref:`image-save-hsv` 相同，**不存檔重開節點就會回到舊值**\ 。

.. _image-build-distance:

BuildDistance
^^^^^^^^^^^^^

依目前的設定重新建立深度模型。建立期間按鈕會變灰，完成後才恢復。

.. _image-depth-build-table:

Build table（深度）(大人型)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

深度模式的建立狀態選擇（``#depth-build-select``\ ）：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 選項
     - 說明
   * - ``All_distance``
     - 一次建立全部 D1~D8（預設）
   * - ``Single_distance``
     - 只建立目前 :ref:`image-distance-select` 選取的那一個

.. _image-overlap-build-table:

Build table（疊合）(大人型)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

疊合模式的建立狀態選擇：``All_overlap_build`` 一次建立 Set1~Set8，
``Single_overlap_build`` 只建立目前選取的那一組。

.. _image-overlap-select:

Overlap Select
^^^^^^^^^^^^^^

選擇目前要編輯的 **Set1 ~ Set8**\ ，並設定該組要綁定的顏色與距離：

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 欄位
     - 說明
   * - Overlap Select
     - 要編輯哪一組（1~8），以及 **Reset** / **Close**
   * - Color
     - 這一組綁定的顏色類別（orange / yellow / blue / green / black …）
   * - Distance
     - 這一組綁定的距離類別（D1~D8）
   * - Enable
     - 這一組要不要啟用。**取消勾選後該組就不參與偵測**\ ，
       但綁定的顏色與距離會保留，之後再勾回來不用重設。
       按 **Reset** 會把 Enable 復原成勾選

取兩者的**交集區域**，用於「**這個顏色、而且在這個距離**」的複合條件判斷。
各組的顯示色是固定的，不可更改。

API 端的用法見 :doc:`ZedCamera` 的「疊合偵測 (Overlap)」。

.. _image-save-overlap:

SaveOverlap
^^^^^^^^^^^

把目前的 Set1~Set8 綁定寫回策略資料夾的 ``overlap.ini``\ 。

.. _image-build-overlap:

BuildOverlap
^^^^^^^^^^^^

依目前的設定重新建立疊合模型。建立期間按鈕會變灰，完成後才恢復。

.. _image-right-view:

檢視切換
^^^^^^^^

右側影像上方的下拉選單，切換 **疊合 / 色模 / 深度** 三種檢視。
切換時右側的影像串流與下方的參數面板會**一起換掉**，左半邊與頂部不受影響。

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - 選項
     - 影像來源
     - 下方面板
   * - 疊合
     - ``/overlap_image``
     - :ref:`image-overlap-select`
   * - 色模
     - ``/processed_image``
     - :ref:`image-hsv`
   * - 深度
     - ``/depth_processed_image``
     - :ref:`image-depth-params`

.. _interface-motion:

MotionControlInterface
--------------------------------------

.. raw:: html

   <style>
   .iface-map-wrap{position:relative;display:inline-block;width:100%;margin:12px 0 20px 0;}
   .iface-map-wrap img{width:100%;display:block;border:1px solid #444;border-radius:4px;}
   .area-overlay{
     position:absolute;background:rgba(3,233,244,0.12);border:1.5px dashed #03e9f4;
     cursor:pointer;border-radius:3px;display:flex;align-items:center;
     justify-content:center;font-size:11px;font-weight:bold;color:#03e9f4;
     text-decoration:none;transition:background 0.2s;
   }
   .area-overlay:hover{background:rgba(3,233,244,0.28);}
   </style>

.. raw:: html

   <div class="iface-map-wrap">
    <img src="_static/screenshots/MotionControl.png" alt="MotionControl 介面截圖">

    <!-- 現在策略顯示(各網頁共用) -->
    <a class="area-overlay" href="#strategy"
      style="top:7.5%;left:0.5%;width:9.5%;height:9%;color:#ffcc00"></a>

    <!-- 歷史紀錄與UndoRedo -->
    <a class="area-overlay" href="#motion-history"
      style="top:18%;left:0.5%;width:9.5%;height:10%;color:#ffcc00"></a>
    <a class="area-overlay" href="#motion-history"
      style="top:21.25%;left:10%;width:16.5%;height:3.5%;color:#ffcc00"></a>

    <!-- 檔案SaveRead -->
    <a class="area-overlay" href="#motion-file-ops"
      style="top:15%;left:10%;width:20.25%;height:3.5%;color:#ffcc00"></a>

    <!-- SaveRead Stand與Lock -->
    <a class="area-overlay" href="#motion-stand-file-ops"
      style="top:15%;left:30.25%;width:9.5%;height:3.5%;color:#ffcc00"></a>
    <a class="area-overlay" href="#motion-stand-file-ops"
      style="top:18%;left:25.5%;width:12.75%;height:3.5%;color:#ffcc00"></a>

    <!-- Reset -->
    <a class="area-overlay" href="#motion-reset"
      style="top:15%;left:39.75%;width:5%;height:3.5%;color:#ffcc00"></a>

    <!-- Send Sector -->
    <a class="area-overlay" href="#motion-exec-ops"
      style="top:18%;left:10%;width:15.7%;height:3.5%;color:#ffcc00"></a>

    <!-- ExecuteStand -->
    <a class="area-overlay" href="#motion-execute"
      style="top:18%;left:38.25%;width:9.7%;height:3.5%;color:#ffcc00"></a>

    <!-- Multiple -->
    <a class="area-overlay" href="#motion-multiple"
      style="top:24.5%;left:10%;width:18.5%;height:3.5%;color:#ffcc00"></a>

    <!-- Merge -->
    <a class="area-overlay" href="#motion-merge"
      style="top:24.5%;left:29.5%;width:19%;height:3.5%;color:#ffcc00"></a>

    <!-- Address(各網頁共用) -->
    <a class="area-overlay" href="#shared-address"
      style="top:28%;left:10%;width:13.5%;height:3.75%;color:#ffcc00"></a>

    <!-- label/stand_label -->
    <a class="area-overlay" href="#motion-label"
      style="top:28%;left:23.5%;width:25.5%;height:6%;color:#ffcc00"></a>

    <!-- add/delete/reverse/copy -->
    <a class="area-overlay" href="#motion-table-ops"
      style="top:37%;left:1.5%;width:8%;height:8%;color:#ffcc00"></a>

    <!-- CheckSum -->
    <a class="area-overlay" href="#motion-checksum"
      style="top:46%;left:1.5%;width:7.5%;height:27%;color:#ffcc00"></a>

    <!-- 動作資料/模式切換 -->
    <a class="area-overlay" href="#motion-data-tables"
      style="top:34%;left:10%;width:39%;height:34%;color:#ffcc00"></a>

    <!-- ID上下調整 -->
    <a class="area-overlay" href="#motion-id-adjust"
      style="top:68%;left:10%;width:14%;height:4.25%;color:#ffcc00"></a>

    <!-- 總扭力開關 -->
    <a class="area-overlay" href="#motion-torque-all"
      style="top:17%;left:51%;width:17.75%;height:6.5%;color:#ffcc00"></a>

    <!-- 馬達編號與單顆控制 -->
    <a class="area-overlay" href="#motion-robot-visual"
      style="top:23%;left:51%;width:17.5%;height:42%;color:#ffcc00"></a>

    <!-- X/Pro Series -->
    <a class="area-overlay" href="#motion-xpro-conversion"
      style="top:65%;left:51%;width:17.5%;height:7.5%;color:#ffcc00"></a>

    <!-- 各部位扭力開關 -->
    <a class="area-overlay" href="#motion-part-torque"
      style="top:15.5%;left:71%;width:24.25%;height:2.75%;color:#ffcc00"></a>

    <!-- 單顆扭力控制 -->
    <a class="area-overlay" href="#motion-single-torque"
      style="top:18%;left:71%;width:26.5%;height:4.25%;color:#ffcc00"></a>

    <!-- 即時馬達刻度顯示 -->
    <a class="area-overlay" href="#motion-motor-detail"
      style="top:22%;left:71%;width:26.5%;height:44%;color:#ffcc00"></a>

    <!-- 創建新ID 複製全部馬達刻度 -->
    <a class="area-overlay" href="#motion-create-id"
      style="top:67.5%;left:75.75%;width:8.5%;height:4%;color:#ffcc00"></a>

    <!-- 複製指定馬達至指定ID -->
    <a class="area-overlay" href="#motion-copy-motor"
      style="top:67.5%;left:84.4%;width:8.5%;height:4%;color:#ffcc00"></a>
    <a class="area-overlay" href="#motion-copy-motor"
      style="top:73%;left:71.25%;width:26.5%;height:26%;color:#ffcc00"></a>
   </div>

.. _motion-history:

History 面板與 Undo/Redo
^^^^^^^^^^^^^^^^^^^^^^^^^

左側 History 面板記錄所有對表格的操作，支援多步(20步)撤銷與重做：

- ``↩ Undo``：撤銷最後一次操作，恢復前一個狀態。
- ``↪ Redo``：重新執行被撤銷的操作。
- ``Clear History``：清除全部操作記錄，不影響目前表格內容。

.. note::

   切換策略或存檔會清除所有紀錄

.. _motion-file-ops:

檔案操作（Save / Read）
^^^^^^^^^^^^^^^^^^^^^^^^

在檔名輸入框填入名稱後操作：

- **Save**：彈出確認對話框，確認後將以指定檔名儲存到目前策略Parameter資料夾內。
- **Read**：讀取目前策略Parameter資料夾內指定檔名檔案。

.. note::

   Save 前會清除 :ref:`motion-history` 記錄。

.. _motion-stand-file-ops:

Save Stand / Read Stand / Locked
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. danger::
  專題生請勿擅自使用此功能

站立姿勢（stand）的獨立儲存/讀取，檔名固定為 ``stand``，不受檔名輸入框影響：

- **SaveStand**：將29.ini內的資料複製至stand.ini請在使用前先send Sector 29。需先取消勾選 ``Locked Stand`` 才能執行，避免誤覆蓋。
- **ReadStand**：載入 stand.ini 的姿勢資料。
- ``Locked Stand`` 勾選框：勾選時禁止 SaveStand/ReadStand，預設勾選作為保護。
- ``Locked 29`` 勾選框：勾選時禁止 Send 使用 Sector 29，避免誤改站姿。

.. note::

  * ReadStand會清除目前網頁上所有資料並讀取Stand.ini使用前請確保已存檔或另開新頁。
  * 操作順序：取消勾選 ``Locked Stand`` → ``ReadStand`` →調整Absolute ID29內的數值→取消勾選 ``Locked 29`` →send Sector 29→execute確認調整結果→ ``SaveStand`` →測試stand是否與Sector 29動作一致。

.. _motion-reset:

Reset
^^^^^

重新啟用所有操作按鈕。

執行任何動作卡住或無回應時可 ``Reset`` 恢復。

.. _motion-exec-ops:

Send / Sector
^^^^^^^^^^^^^

指定 ID 與 Sector 後送出動作：

- **ID**：要送出的動作序號（網頁中的號碼）。
- **Sector**：動作 Sector 編號（程式/檔案中的號碼， Sector 29 預設被 :ref:`motion-stand-file-ops` 的 Locked 29 保護）。
- **Send**：將現在ID(網頁)的內容send到Sector(檔案)。

.. note::
  需要釐清ID與Sector的差異，ID是網頁上的值，Sector是現在系統檔案內的值，兩者不一定相等。

.. _motion-execute:

execute / stand
^^^^^^^^^^^^^^^

- **execute**：先驗證輸入的Sector號碼檔案是否存在後執行動作。
- **stand**：執行stand.ini內的動作，是共同預設站姿。

.. note::
  execute只會讀取現在Sector輸入的值，ID可不輸入

.. _motion-multiple:

Multiple
^^^^^^^^

將指定 ID 列的所有馬達數值乘以倍數：

- **ID**：要縮放的動作 ID。
- **multipy × times**：乘以幾倍（支援小數）。

.. warning::

   僅在 RelativePosition / RelativeSpeed 有效，MotionList 與 Absolute 不支援。

.. _motion-merge:

Merge
^^^^^

將 ID1 的馬達數值加到 ID2 上，並刪除 ID1 列：

- **ID1 merge to ID2**：兩組相對位移合併為一個 ID2 動作。
- RelativeSpeed 的對應列也會同步處理（非零值保留，零值覆蓋為 20）。

.. note::
  執行後會只剩ID2，ID1會刪除並無法復原，請謹慎使用。

.. warning::

  僅在 RelativePosition / RelativeSpeed 檢視下有效，MotionList 與 Absolute 不支援。

.. _motion-table-ops:

表格列操作（Add / Delete / Reverse / Copy）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

對目前表格檢視的列進行操作，所有操作都會被記錄到 :ref:`motion-history`：

.. list-table::
   :header-rows: 1

   * - 按鈕
     - 說明
   * - ``Add``
     - 在目前表格新增一列空白/預設資料列。
   * - ``Delete : ID``
     - 刪除指定 ID 的列（Position/Speed 同步刪除）。
   * - ``Reverse : ID``
     - 將指定 ID 列的所有馬達數值正負號反轉（僅限 RelativePosition）。
   * - ``Copy : ID``
     - 複製指定 ID 的列，新增一個內容相同的列。

.. _motion-checksum:

CheckSum
^^^^^^^^

輸入 ID 後顯示該列所有馬達各自的數值總和，主要用於檢查MotionList。
結果顯示在下方 CheckSum 欄位。

顯示範圍：M1–M27（27 顆馬達）

.. _motion-label:

label / stand_label
^^^^^^^^^^^^^^^^^^^^

介面頂部的狀態訊息列，顯示最近一次操作的結果：

- ``label``：一般操作回饋，如 ``"Add is successful !!"``、``"Sector 29 is Locked"``。
- ``stand_label``：Stand 相關操作的訊息。

.. _motion-data-tables:

動作資料表格（分頁）
^^^^^^^^^^^^^^^^^^^^^

以 Radio button 切換五種資料檢視，各檢視共用同一組 ID：

.. list-table::
   :header-rows: 1

   * - 分頁
     - 說明
   * - MotionList
     - 動作串（ID、Name、A1/D1 … A8/D8 動作/延遲參數）
   * - RelativePosition
     - 各馬達相對目前刻度的位移量（正/負刻度差）
   * - RelativeSpeed
     - 各馬達執行相對位移的速度
   * - AbsolutePosition
     - 各馬達的絕對刻度
   * - AbsoluteSpeed
     - 各馬達執行絕對位置的速度

.. note::
  絕對刻度內輸入-1會跳過該馬達並維持當前刻度

.. _motion-id-adjust:

ID 上下調整
^^^^^^^^^^^

``Move Up`` / ``Move Down`` 搭配 ID 輸入框，將指定 ID 的列在目前表格中向上或向下移動一格，調整ID的顯示順序。

.. _motion-torque-all:

總扭力開關
^^^^^^^^^^

``扭力關閉`` / ``扭力已開啟`` 切換按鈕：

- 向所有馬達發送扭力開/關封包。
- 同步更新 :ref:`motion-robot-visual` 圖示的顏色狀態。

.. warning::

   關閉全體扭力後機器人身體會洩力，需有人在旁扶持。

.. _motion-robot-visual:

馬達圖示控制
^^^^^^^^^^^^^

機器人正面圖示，各馬達編號按鈕疊加在對應關節位置，點擊可切換單顆馬達扭力。
按鈕綠色代表扭力 ON，紅色代表扭力 OFF。

.. note::
  重開網頁時不會同步更新，請重新觸發總扭力開關來確保狀態正確

馬達配置（共 29 顆）：

.. list-table::
   :header-rows: 1

   * - 部位
     - ID
   * - 左手
     - 1–7
   * - 右手
     - 8–14
   * - 腰
     - 15
   * - 左腿
     - 16–21
   * - 右腿
     - 22–27
   * - 頭部
     - 28–30

.. _motion-xpro-conversion:

X_Series / Pro_Series 換算面板
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

   此功能僅大人型（ADULT）介面提供。

頭部馬達同時存在 X 系列與 Pro 系列，兩種系列刻度不相容。介面提供獨立的 Position 與 Speed
欄位，輸入後可分別送出換算指令，避免直接混用刻度導致問題。

.. _motion-part-torque:

各部位扭力開關
^^^^^^^^^^^^^^

依部位批次切換扭力的群組按鈕：``left_hand``、``right_hand``、``waist``、``left_leg``、``right_leg``。

- 點擊 → 該部位所有馬達 **洩力（OFF）**，方便手動調整關節角度。
- 再次點擊 → 恢復 **鎖死（ON）**。
- 同步更新 :ref:`motion-robot-visual` 圖示狀態。

.. _motion-single-torque:

單顆扭力控制
^^^^^^^^^^^^^

輸入馬達 ID，點擊 ``開啟 (ON)`` 或 ``關閉 (OFF)`` 控制單顆馬達扭力，
同步更新 :ref:`motion-robot-visual` 圖示狀態。

ID 範圍：1–29

.. _motion-motor-detail:

即時馬達刻度顯示
^^^^^^^^^^^^^^^^^

訂閱 ``/joint_states`` topic，即時顯示所有馬達目前的絕對刻度。
可用於確認機器人目前姿勢，配合 :ref:`motion-create-id` 擷取當前姿勢。

顯示 ID 1–27（27 顆馬達）

.. _motion-create-id:

創建新 ID（複製全部馬達刻度）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``Copy To Absolute`` 按鈕：

1. 自動切換至 AbsolutePosition 檢視。
2. 新增一列空白資料列。
3. 將 :ref:`motion-motor-detail` 的即時刻度值填入該列，速度預設 50。

用於快速將機器人目前姿勢記錄為一個 Absolute 動作。

.. _motion-copy-motor:

複製指定馬達至指定 ID
^^^^^^^^^^^^^^^^^^^^^^

``Copy Selected →`` 按鈕展開選擇面板：

1. 勾選要複製的馬達（可按部位群組全選/全不選）。
2. 輸入目標 Row ID（AbsolutePosition 表格中已存在的 ID）。
3. 點擊 ``Execute``：將勾選馬達的即時刻度值覆寫到目標列。

.. note::

   來源為 :ref:`motion-motor-detail` 的即時數值；目標列必須已存在於 AbsolutePosition 表格中。

----

.. _interface-walking:

WalkingInterface
---------------------------------

.. raw:: html

   <div class="iface-map-wrap">
     <img src="_static/screenshots/Walking.png" alt="Walking 介面截圖">

    <!-- 現在策略顯示(各網頁共用) -->
    <a class="area-overlay" href="#strategy"
      style="top:9%;left:0.5%;width:7.5%;height:13%;color:#ffcc00"></a>
      
    <!-- Address(各網頁共用) -->
    <a class="area-overlay" href="#shared-address"
      style="top:27%;left:41.25%;width:17.5%;height:3.25%;color:#ffcc00"></a>

    <!-- IMU -->
    <a class="area-overlay" href="#walking-imu"
      style="top:33%;left:30%;width:10%;height:66%;color:#ffcc00"></a>

    <!-- Walking Mode 調整 -->
    <a class="area-overlay" href="#walking-mode"
      style="top:33%;left:40.25%;width:19%;height:10%;color:#ffcc00"></a>

    <!-- 步長調整 -->
    <a class="area-overlay" href="#walking-step-size"
      style="top:43%;left:40.25%;width:19%;height:12.5%;color:#ffcc00"></a>

    <!-- Load -->
    <a class="area-overlay" href="#walking-load"
      style="top:55%;left:40.25%;width:9.5%;height:4.25%;color:#ffcc00"></a>

    <!-- Generate -->
    <a class="area-overlay" href="#walking-generate"
      style="top:55%;left:49.75%;width:9.5%;height:4.25%;color:#ffcc00"></a>

    <!-- 方向控制 -->
    <a class="area-overlay" href="#walking-direction"
      style="top:59.25%;left:40.25%;width:19%;height:14.25%;color:#ffcc00"></a>

    <!-- 步態參數 -->
    <a class="area-overlay" href="#walking-params"
      style="top:33%;left:59.5%;width:16.5%;height:26%;color:#ffcc00"></a>

    <!-- Save -->
    <a class="area-overlay" href="#walking-save"
      style="top:59%;left:59.5%;width:8.3%;height:6%;color:#ffcc00"></a>

    <!-- Send -->
    <a class="area-overlay" href="#walking-send"
      style="top:59%;left:67.6%;width:8.4%;height:6%;color:#ffcc00"></a>

   </div>

.. _walking-imu:

IMU
^^^

顯示機身姿態，由步態控制用來判斷跌倒與動態平衡。

**兩組 IMU 並列顯示**\ ，各自獨立、互不影響：

.. list-table::
   :header-rows: 1
   :widths: 18 34 48

   * - 來源
     - 欄位
     - 說明
   * - **Xsens**
     - Roll / Pitch / Yaw
     - 機身 IMU（MTi-620）。**數值已歸零**\ ，
       以開機時的姿態為基準
   * -
     - Gyro X/Y/Z
     - 角速度
   * -
     - Accel X/Y/Z
     - 加速度
   * -
     - State
     - driver 的連線狀態，掉線時會看得出來
   * - **ZED**
     - Roll / Pitch / Yaw
     - ZED X Mini 內建的 IMU
   * -
     - Gyro X/Y/Z
     - 角速度
   * -
     - Accel X/Y/Z
     - 加速度
   * - **odom**
     - X / Y / Z / Yaw
     - :ref:`walking-odom`\  ZED 的視覺里程計。

.. note::

   步態控制用的是 **Xsens** 那一組（發 ``/package/sensorpackage``\ ）。
   ZED 那一組是獨立的 topic，主要拿來交叉比對 ——
   兩組差很多時通常代表其中一顆沒鎖緊或線鬆了。

   Xsens 與舊的 Arduino IMU 由 ``imu_source`` 二擇一，不會同時啟動，
   見 :doc:`Command` 的啟動參數。

.. _walking-odom:

Odom（ZED 視覺里程計）(大人型)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

顯示 ZED 相機的視覺里程計，來自 ``/zed/zed_node/odom``\ （``nav_msgs/Odometry``\ ）。

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - 欄位
     - 說明
   * - X / Y / Z
     - 相對於起點的位移，**單位公分**\ （原始訊息是公尺，顯示時乘 100）
   * - Yaw
     - 相對於起點的朝向角（度）

.. warning::

   **這是「相機」的位移，不是機器人底盤的位移。**
   相機裝在頭部雲台上，所以**只轉頭、身體沒動的時候數值也會變**\ 。
   目前尚未做頭部補償，**僅供觀察驗證用**\ ，不要直接拿來當定位依據。

歸零的方式有兩個，兩者等價（都是呼叫 ``/zed/zed_node/reset_odometry``\ ）：

* 網頁上的歸零按鈕
* 策略裡呼叫 :meth:`API.sendOdomReset`\ （服務還沒就緒時只記錄警告，不會卡住主迴圈）

.. _walking-mode:

Walking Mode 調整
^^^^^^^^^^^^^^^^^

選擇步態模式的單選按鈕。切換模式後會自動呼叫 `Load`_ 重新載入對應參數。

.. important::
   模式對應的是斯巴達障礙（SR）賽項。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - 模式
     - statetype
     - 說明
   * - ``Continuous``
     - 0
     - 平地連續行走（預設）
   * - ``SR_up``
     - 1
     - 上障礙物步態
   * - ``SR_down``
     - 2
     - 下障礙物步態
   * - ``SR_Continuous``
     - 3
     - 障礙物上的連續行走

``SR_up`` / ``SR_down`` / ``SR_Continuous`` **只有目前策略是 sr 時才會顯示**\ ，其他策略只看得到 ``Continuous``\ 。

.. _walking-step-size:

步長調整
^^^^^^^^

輸入步態方向向量，數值單位為整數（內部以 1/100 cm 換算）。

.. list-table::
   :header-rows: 1

   * - 欄位
     - 說明
   * - X
     - 前進（正）／後退（負）
   * - Y
     - 左移（正）／右移（負）
   * - Theta
     - 左轉（正）／右轉（負），單位：步

.. note::
   可通過 :ref:`walking-direction` 即時控制數值

.. _walking-load:

Load
^^^^

從機器人後端讀取目前存檔的步態參數，填回畫面上的參數欄位。

.. note::
  在啟動步態前建議先按下 ``Load`` 來確保數值正確

.. _walking-generate:

Generate
^^^^^^^^

啟動或切換步行狀態，並發布當前方向指令。

- **連續模式**：作為開關，第一次點擊發送 ``1``\ （開始），再次點擊發送 ``0``\ （停止）。
- **單步模式（SR_up/SR_down）**：每次點擊均發送 ``1``，執行一次步行動作。

.. _walking-direction:

方向控制
^^^^^^^^

六個方向按鈕，每次點擊使對應值增減一個步長，並於連續模式下即時更新。

.. list-table::
   :header-rows: 1

   * - 按鈕
     - 鍵盤捷徑
     - 動作
   * - Forward
     - ``W``
     - X += 100
   * - Backward
     - ``S``
     - X -= 100
   * - Left Move
     - ``A``
     - Y += 100
   * - Right Move
     - ``D``
     - Y -= 100
   * - Left Turn
     - ``Q``
     - Theta += 1
   * - Right Turn
     - ``E``
     - Theta -= 1
   * - （Reset）
     - ``R``
     - X=Y=Theta=0

.. _walking-params:

步態參數
^^^^^^^^

參數面板依選取的 `Walking Mode 調整`_ 顯示不同欄位組。

.. important::
   ``width_size`` / ``STAND_HEIGHT`` 在網頁上是「相對 stand 的調整量」（欄位名稱旁的 ``(±)``\ ）：

   * stand = Motion 網頁調好的基礎站姿。
   * ``width_size``\ ：+ 往外開，- 往內縮（cm）；\ ``STAND_HEIGHT``\ ：+ 站高，- 蹲低（cm）。
   * **兩個都填 0 = 維持 stand**\ 。
   * 這兩個欄位放在 :ref:`walking-posture` 區，用 **Send Posture** 送出，不跟步態參數一起送。

.. warning::
   **大人型 walking 底層目前還是把這兩個值當絕對值**\ （``STAND_HEIGHT`` = 50 cm、``width_size`` 是半步寬），
   之後才會改成相對 stand 的調整量。在底層改好之前：

   * **不要按 Send Posture**\ ：欄位的 0 會被當成站高 0。
   * 按 Send Gait 會自動存檔（見 `Save`_），站姿欄位目前的值（預設 0）也會一起寫進 ini，
     下次 Load 讀回來的就是 0。按之前先確認站姿欄位的值。

Continuous Step（平地連續步態）
"""""""""""""""""""""""""""""""

.. list-table::
   :header-rows: 1
   :widths: 26 46 28

   * - 參數
     - 說明
     - 預設值
   * - ``com_y_swing``
     - 質心起步偏移（cm），正值向左
     - 0
   * - ``period_t``
     - 步態週期（以 20 為一單位），越小踏步越快
     - 420
   * - ``T_DSP``
     - 雙支撐時間比例（0~1）
     - 0
   * - ``lift_height``
     - 抬腳高度（cm）
     - 5
   * - ``width_size``
     - 腳寬調整量（cm，相對 stand），在 :ref:`walking-posture` 區
     - 0
   * - ``STAND_HEIGHT``
     - 站姿高度調整量（cm，相對 stand），在 :ref:`walking-posture` 區
     - 0

* ``COM_HEIGHT`` 欄位已拿掉，Send Gait 固定送 40 cm。
* ``hip_roll`` / ``ankle_roll`` 欄位已隱藏：Load 讀到的值存檔時原樣寫回，Send Gait 不送（walking 維持參數檔裡的值）。
* ``period_t`` 必須是 20 的倍數（控制週期 20 ms）。不是的話按 Send Gait 會跳出提示，告訴你實際會以哪個值執行。

SR Step（障礙步態）
"""""""""""""""""""

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 參數
     - 說明
   * - ``com_y_swing`` / ``period_t``
     - 同平地
   * - ``T_DSP``\ （欄位 id 為 ``osc_lockrange``\ ）
     - 雙支撐時間比例
   * - ``Clearance``
     - 越障餘裕（cm）
   * - ``Board_High``
     - 障礙物高度（cm）
   * - ``COM_HEIGHT``
     - 質心高度（cm）
   * - ``width_size`` / ``STAND_HEIGHT``
     - 同平地（± 調整量）。\ ``SR_up`` / ``SR_down`` 放在 Send Gait 下方的站姿區，用 Send Posture 送；
       ``SR_Continuous`` 還是排在欄位中間（準備刪掉這個模式，沒有調整）

``SR_Continuous`` 另外有 ``imu_kp`` / ``imu_kd`` / ``target_pitch`` / ``target_roll`` / ``yaw_kp`` / ``max_correction``\ 。

.. important::

   ``hip_roll`` / ``ankle_roll`` **只在平地那一組**\ ，障礙這一組沒有。
   改參數前先確認自己在哪一個模式。

.. _walking-save:

Save
^^^^

**Save 按鈕已隱藏**\ 。按 `Send Gait`_ 或 `Send Posture <walking-posture_>`_ 時，送出參數後會自動存檔一次，
不用另外按 Save。

存檔會把\ **目前這一區的所有欄位**\ （步態參數加上站姿調整量 ``width_size`` / ``STAND_HEIGHT``\ ）
寫進目前策略Parameter資料夾中的參數檔案：

- 平地模式：儲存至WalkingParameter.ini。
- SR_up / SR_down 模式：儲存至UpStair.ini/DownStair.ini。

.. note::
   因為是整區一起存，只按 Send Gait 也會把站姿欄位\ **目前填的值**\ 寫進檔案，即使這些值還沒用 Send Posture 送出。
   反過來也一樣：只按 Send Posture，步態欄位目前的值也會被存起來。

.. _walking-send:

Send Gait
^^^^^^^^^

只送\ **步態參數**\ （\ ``com_y_swing``\ 、\ ``period_t``\ 、\ ``T_DSP``\ 、\ ``lift_height``\ 、
``COM_HEIGHT``\ ，障礙步態另加 ``Board_High``\ 、\ ``Clearance`` 等），
**不會動到站姿**\ 。走路中也可以送，下一步開始生效。

策略裡的對應函式是 :meth:`API.sendGaitParameter`\ 。

.. note::
   Send Gait / Send Posture 會先更新執行中的 walking 節點，再自動存檔（見 `Save`_）。

.. _walking-posture:

站姿調整與 Send Posture
^^^^^^^^^^^^^^^^^^^^^^^

只送 ``width_size`` / ``STAND_HEIGHT``\ （相對 stand 的調整量，見上方 `步態參數`_\ ）。

* **機器人停著的時候也會立刻移到新站姿**\ ，送之前確認機器人站穩、周圍淨空。
* 平地、SR_up、SR_down 三區**各有一組**站姿欄位，存檔時分別存進各自的 ini；
  但 walking 的站姿**只有一組**\ ，在任何一區按 Send Posture 都會改到機器人目前的站姿，
  切換模式也不會自動換成那一區的值。

.. warning::
   大人型 walking 底層還沒改成相對 stand 的調整量之前，**不要按 Send Posture**\ （見上方 `步態參數`_\ ）。

策略裡的對應函式是 :meth:`API.sendPostureParameter`\ 。

.. _walking-latency:

LATENCY 延遲面板
^^^^^^^^^^^^^^^^

固定在畫面右下角，**預設收合**\ ，點標題列展開／收合，每秒更新一次。
顯示網頁 ↔ driver、walking → driver、driver ↔ 馬達各段的平均與最大延遲，以及 rosbridge 每秒收發的資料量（TX / RX），
用來判斷動作延遲卡在哪一段。

* 「時鐘不一致」：網頁和機器人的時鐘對不上，單程延遲不可信，改看來回（RTT）。
* 「等待 /motor_timing」：driver_node 沒有啟動，或是沒有發延遲資訊。\ **大人型的 driver_node 目前還沒有這幾個 topic**\ ，
  所以會一直顯示這行；傳輸量（TX / RX）不受影響。

----

.. _interface-minidrc:

miniDRC
-------------------

.. raw:: html

   <div class="iface-map-wrap">
     <img src="_static/screenshots/miniDRC.png" alt="miniDRC 介面截圖">

    <!-- 現在策略顯示(各網頁共用) -->
    <a class="area-overlay" href="#strategy"
      style="top:8%;left:0.5%;width:7.75%;height:10%;color:#ffcc00"></a>

    <!-- Address(各網頁共用) -->
    <a class="area-overlay" href="#shared-address"
      style="top:14.5%;left:43.3%;width:13%;height:4.25%;color:#ffcc00"></a>  

    <!-- 相機畫面 -->
    <a class="area-overlay" href="#image-camera"
      style="top:22%;left:7.25%;width:62.5%;height:73.5%;color:#ffcc00"></a>

    <!-- 步態調整面板 -->
    <a class="area-overlay" href="#minidrc-walking-panel"
      style="top:20.5%;left:72.5%;width:6.75%;height:3.25%;color:#ffcc00"></a>

    <!-- 相機調整面板 -->
    <a class="area-overlay" href="#minidrc-camera-panel"
      style="top:20.5%;left:86.9%;width:6.75%;height:3.25%;color:#ffcc00"></a>

    <!-- 頭部馬達控制 -->
    <a class="area-overlay" href="#image-head-motor"
      style="top:23.5%;left:72.5%;width:19%;height:13%;color:#ffcc00"></a>

    <!-- 切換面板 -->
    <a class="area-overlay" href="#minidrc-panel"
      style="top:36.25%;left:72.5%;width:19%;height:17%;color:#ffcc00"></a>

    <!-- Walking Mode 調整 -->
    <a class="area-overlay" href="#walking-mode"
      style="top:58%;left:70.5%;width:17%;height:4%;color:#ffcc00"></a>

    <!-- 步長調整 -->
    <a class="area-overlay" href="#walking-step-size"
      style="top:61.75%;left:70.5%;width:17%;height:8.5%;color:#ffcc00"></a>

    <!-- Generate -->
    <a class="area-overlay" href="#walking-generate"
      style="top:70%;left:77.5%;width:6.5%;height:4.5%;color:#ffcc00"></a>

    <!-- IMU -->
    <a class="area-overlay" href="#walking-imu"
      style="top:74.25%;left:76%;width:8%;height:11.25%;color:#ffcc00"></a>

    <!-- 執行指定motion -->
    <a class="area-overlay" href="#minidrc-sector"
      style="top:85.5%;left:70.5%;width:23%;height:14%;color:#ffcc00"></a>                                      
   </div>

將 WalkingInterface、ImageProcessInterface 與MotionControlInterface整合成單一精簡頁面。

.. _minidrc-walking-panel:

步態調整面板按鈕（Walking Setup）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

點擊後切換右側面板至步態參數調整畫面，功能與 WalkingInterface 的步態參數區塊相同。

.. seealso::
   :ref:`walking-params`、:ref:`walking-load`、:ref:`walking-send`

.. _minidrc-camera-panel:

相機調整面板按鈕（Camera Setup）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

點擊後切換右側面板至相機設定畫面，功能與 ImageProcessInterface 的相機設定區塊相同。

.. seealso::
   :ref:`image-camera-settings`

.. _minidrc-panel:

切換面板（三種狀態）
^^^^^^^^^^^^^^^^^^^^^

右側面板依點擊按鈕切換三種顯示模式：

.. tabs::

   .. tab:: ① 預設（頭部位置按鈕）

      點擊按鈕將兩顆頭部馬達轉至指定預設刻度

      .. image:: _static/screenshots/MiniDRCNormal.png
         :width: 100%

   .. tab:: ② Camera Setup

      相機參數調整，功能與 :ref:`image-camera-settings` 相同

      .. image:: _static/screenshots/miniDRCCamera.png
         :width: 100%

   .. tab:: ③ Walking Setup

      步態參數調整，功能與 WalkingInterface 的步態參數區塊相同。
      :ref:`walking-params`、:ref:`walking-load`、:ref:`walking-send` 。

      .. image:: _static/screenshots/miniDRCWalk.png
         :width: 100%

.. _minidrc-sector:

執行指定 Motion
^^^^^^^^^^^^^^^^

頁面底部提供 11 個快捷動作按鈕（motion1–motion11），各自對應一個可編輯的 Sector 編號欄位。

點擊按鈕後，讀取對應輸入欄的 Sector 編號，呼叫 ``CheckSectorDRC(sector)`` 向機器人下達執行指令。

預設 Sector 對應表：

.. list-table::
   :header-rows: 1

   * - 按鈕
     - 預設 Sector
   * - motion1
     - 209
   * - motion2
     - 208
   * - motion3
     - 111
   * - motion4
     - 333
   * - motion5
     - 1111
   * - motion6
     - 2222
   * - motion7
     - 3333
   * - motion8
     - 103
   * - motion9
     - 871
   * - motion10
     - 102
   * - motion11
     - 872

另有 ``stand`` 與 ``notice`` 按鈕。

.. note::
  * Sector 編號可直接在欄位中修改，無需重新整理頁面，方便比賽現場臨時調整動作。
  * 預設編號可根據當年度負責人更改。

----

其他界面
--------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - 頁面
     - 說明
   * - ``NodeMonitor.html``
     - 節點狀態監控：即時顯示所有 ROS2 節點的 ``/rosout`` log，支援節點篩選與多視窗並排
..  * - ``index.html``
..    - 主頁：策略選擇與啟動、Start/Stop、連線 IP 切換
..  * - ``BalanceControl.html``
..    - 平衡控制參數調整（Tilt 補償）
..  * - ``PIDcontroll.html``
..    - PID 參數即時調整介面

