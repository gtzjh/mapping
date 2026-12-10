# 复现 AEF 瓦片树属年均面积四联图

在 `D:\workspace\mapping` 中，复现 2017–2024 年 Alnus、Populus、Betula、Fagus 的 AEF 瓦片年均预测分布面积四联图。请完成数据汇总、QGIS 制图、PNG 导出和独立验收，并交付可编辑的工程与复现脚本。

## 工作目录和工具

- 先读 `~/myhomerepo/AGENTS.md` 和项目适用的 `AGENTS.md`。从项目根目录运行，使用 `mapping` Conda 环境。Python 脚本按项目要求运行 pre-commit 检查。
- 用 GeoPandas、pandas、NumPy、Shapely 和 `mapclassify.FisherJenks` 汇总并分级，使用本机 PyQGIS 和 Qt 生成可编辑的 QGIS 打印布局，由 `QgsLayoutExporter` 从这个布局导出 PNG。验收时用 Pyogrio 独立读取年度和汇总 GeoPackage，用 Pillow 检查 PNG。
- 原版用 Windows QGIS 4.2.3、Qt 6 和 Python 3.12，QGIS 安装在 `C:/Program Files/QGIS 4.2.3`。先确认实际安装路径与 Python 版本。把 QGIS 加载和制图放在由 `sys.executable` 启动的独立进程里，使用 `QT_QPA_PLATFORM=offscreen` 和任务目录下的临时 QGIS profile。这样可以分别加载 Conda 的数据处理库与 QGIS 自带的 GDAL、PROJ 和 Qt 库。
- 在 Windows 上，从 QGIS 安装目录注册 `bin`、`apps/qgis/bin`、`apps/qt6/bin` 的 DLL 路径，设置 `QGIS_PREFIX_PATH`、`QT_PLUGIN_PATH`、`GDAL_DATA`、`GDAL_DRIVER_PATH` 和 `PROJ_DATA`，并将 `apps/qgis/python` 与 `apps/Python312/Lib/site-packages` 加入模块搜索路径。初始化 `QgsApplication` 后，从 Windows Fonts 加载 Times New Roman 的常规、粗体和斜体字体。

本机如有 `.tmp/20261209-185901-GenusMeanArea/`，可将其中的 `build_map.py`、`qgis_layout.py`、`verify_map.py` 复制到新任务目录，核对参数后运行，并与历史成图对照。更早的 `.tmp/20261209-181933-AefTileUncertaintyMap/build_map.py` 可用于核对空间匹配方法。在其他机器上可按下面的规格从源数据重建。

## 输入与年均面积

1. 逐年读取 `LargeImages/analysis/tile_label_counts_YYYY_aef.gpkg` 的 `tiles_YYYY` 图层，年份为 2017 至 2024。使用 `UTM`、`TILE`、`YEAR`、`ALNUS`、`POPULUS`、`BETULA`、`FAGUS` 和源面几何。四个面积字段单位为 km²。检查文件、字段、年份、几何和 EPSG:4326，确认面积值有限且非负。
2. 用 `UTM` 和标准化后的 AEF 瓦片面匹配各年记录。可用 `shapely.to_wkb(shapely.normalize(geometries), byte_order=1)` 生成几何键。年内每个键须唯一。跨年的 `TILE` 文件名可能变化，仅用作来源追溯。
3. 保留八年的瓦片并集。每个瓦片、每个属按实际存在的年度记录求算术平均。记录中的 **0 km² 计入平均**，缺失年度从分母排除。面积取年度文件中的已有预测面积，展示面取该瓦片最近一个有记录年份的原始 AEF 面。这个口径使用原始预测瓦片面积和裁边后的 AEF 瓦片边界。
4. 写出 `genus_mean_area.gpkg` 的 `genus_mean_area` 图层，保留 EPSG:4326，每个空间瓦片一条记录。字段包括 `TILE_ID`、`UTM`、`ALNUS_MEAN_KM2`、`POPULUS_MEAN_KM2`、`BETULA_MEAN_KM2`、`FAGUS_MEAN_KM2`、`N_YEARS`、`YEARS_USED`、`TILE_REF`、`REF_YEAR` 和几何。按年升序拼接 `YEARS_USED`。可用 UTM 加标准化 WKB 的 SHA-256 前 16 个十六进制字符生成稳定的 `TILE_ID`。

## QGIS 分级和版式

- 将四个均值字段的所有**正值**合并，运行 `mapclassify.FisherJenks(values, k=5)`。四幅图共用结果中的前四个上限作为分级断点，最后一级开放到正无穷。使用精确断点渲染，所有有限区间下开上闭。首级从 `> 0` 开始，0 值直接透出底图。图例将断点显示到两位小数。
- 五级填色由低到高为 `#fff0c8`、`#faca90`、`#f29b62`、`#de634b`、`#98334a`。瓦片和图例色块统一设为 **25% 透明度（`setOpacity(0.75)`）**及无描边。可用 `QgsRuleBasedRenderer` 搭配 `QgsFillSymbol` 保存精确的分级表达式。
- 底图使用 ArcGIS World Ocean Base，通过 `QgsRasterLayer` 的 `wms` 提供者以 `type=xyz&url=...` 载入，底图不透明度为 0.84。服务地址为 `https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}`。四幅图各自锁定对应的属图层及同一底图。确认导出 PNG 中实际渲染出了底图纹理。
- 版面为 **190 × 190 mm，600 dpi**。从左到右、从上到下依次为 **(a) Alnus、(b) Populus、(c) Betula、(d) Fagus**。面板宽高为 78.75 × 70 mm，两列的 `x` 坐标为 10.75 和 100.5 mm，两行的 `y` 坐标为 13 和 98 mm。面板上方 9.6 mm 处使用黑色 Times New Roman 10 pt 放置加粗编号和斜体属名，属名比编号向右移 6.5 mm。
- 工程与面板均使用 EPSG:3035。在该坐标系中用全部输出面构建边界框，四周扩展 120 km，再按面板宽高比调整显示范围。四幅图使用相同范围。黑色外框线宽 0.16 mm。每幅图使用 EPSG:4326 的 10° 经纬网，网线为 0.07 mm 白色实线。四侧为黑色外刻度，刻度长 0.8 mm、线宽 0.12 mm。左右纬度标注逆时针旋转 90°，上下经度标注水平，文字用黑色 Times New Roman 7 pt。
- 全图共用底部横排图例 `Mean area (km²)`。图面仅保留面板编号、属名、经纬网与外刻度、共同图例和一行说明。图例标题左上角为 `(10.75, 175.8)` mm，字号为 9 pt 加粗。五个色块宽高为 4.6 × 2.9 mm，沿 `y = 176.4` mm 从 `x = 40` mm 开始，每隔 29.5 mm 放一个。色块标签比色块起点向右移 6 mm，字号为 8.5 pt。说明自 `(10.75, 182)` mm 开始，文字框宽 168.5 mm，字号为 8.5 pt。说明使用以下原文，完整显示为一行。

  > For a better visualization, the raw data at 10 m resolution were aggregated by AEF tile.

## 交付

在新建的 `.tmp/YYYYMMDD-HHMMSS-GenusMeanArea/` 下交付以下文件。工程内的 GeoPackage 数据源保存为相对路径，移动时可将工程和 GeoPackage 放在同一目录。

| 文件 | 内容 |
| --- | --- |
| `genus_mean_area.gpkg` | 瓦片年均面积和年度覆盖信息 |
| `genus_mean_area.qgz` | 可编辑的 QGIS 工程，布局名为「2017–2024 树属年均面积四联图」 |
| `genus_mean_area.png` | 同一打印布局导出的四联图 |
| `build_map.py`、`qgis_layout.py` | 数据汇总与 PyQGIS 制图脚本 |
| `verify_map.py` | 可独立执行的数据、工程与 PNG 验收脚本 |

生成脚本后，从项目根目录运行以下命令。将 `$out` 改为本次实际输出目录。

```powershell
$out = '.tmp/YYYYMMDD-HHMMSS-GenusMeanArea'
conda run --no-capture-output -n mapping python -X utf8 (Join-Path $out 'build_map.py')
conda run --no-capture-output -n mapping python -X utf8 (Join-Path $out 'verify_map.py')
```

## 验收

- **记录与覆盖。** 八年输入共 13,162 条，输出 1,648 张唯一空间瓦片。1,642 张有八年记录，另外六张分别有 1、2、3、6、7、7 年记录。
- **独立复算。** 用 UTM、边界盒和几何拓扑等值重新对应输入面与输出面，用 `math.fsum` 复算 6,592 个均值，绝对差须在 `1e-9 km²` 以内。核对每个输出面与其参考年度的原始 AEF 面一致。抽查覆盖含年度零值的瓦片和全部六张缺年瓦片。
- **分级与工程。** 原数据应产生 6,063 个正值，四个断点约为 330.39、1,089.94、2,117.16、3,353.66 km²。重开 QGIS 工程，核对四幅图的范围、分级表达式、色阶、透明度、经纬网和图例。检查零值区域可见底图，并确认工程能读取同目录的 GeoPackage。
- **PNG。** 完整解码并查看 4,488 × 4,488 像素、600 dpi 的 PNG。核对面板顺序、底图、刻度方向、图例与说明，确认图例文字和说明可读。最终回复给出产物路径与实际核验结果。
