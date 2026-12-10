# 复现 AEF 瓦片多年平均不确定性地图

在 `mapping` 项目中，复现 2017–2024 年 AEF 瓦片多年平均不确定性地图。读取年度 GeoPackage，按空间瓦片汇总 `UNCERT`，用 QGIS MCP 制图并导出 PNG 和 PDF。交付可编辑的 QGIS 工程和汇总脚本。

## 工作目录和工具

- 先读 `~/myhomerepo/AGENTS.md` 和项目适用的 `AGENTS.md`。在项目根目录运行，使用 `conda run -n mapping` 调用 Python。新增或修改 Python 脚本后按项目要求运行 pre-commit。
- 用 GeoPandas、pandas 和 Shapely 汇总数据并写出 GeoPackage。使用 QGIS MCP 的 `get_project_info` 确认当前工程，使用 `add_vector_layer`、`add_web_layer` 加载图层，使用 `execute_code` 调用 PyQGIS 设置样式和打印布局，以 `QgsLayoutExporter` 导出图件。
- 使用空白 QGIS 工程或本任务已有的工程。根据 MCP 返回的图层 ID 或实际数据源定位图层。若复用同名布局，更新已有地图和图例项。

## 输入与汇总

1. 读取 `LargeImages/analysis/tile_label_counts_YYYY_aef.gpkg` 中的 `tiles_YYYY` 图层，年份为 2017 至 2024。以其中的 `UTM`、`TILE`、`YEAR`、`UNCERT` 和面几何为输入。检查字段完整性、年度一致性、EPSG:4326 和面几何有效性。非空 `UNCERT` 应为 `[0, 1]` 范围内的有限值。
2. 以 `UTM` 和标准化后的完整 AEF 面几何为跨年匹配键。可用 `shapely.to_wkb(shapely.normalize(geometries), byte_order=1)` 生成几何键。检查每个空间键在同一年内唯一。`TILE` 文件名随年份变化，保留它作来源追溯。
3. 保留八年的空间瓦片并集。每张瓦片对有效年度的 `UNCERT` 取等权算术平均，缺测从分母排除，零值计入。`UNCERT` 是源文件已有的年度瓦片内平均不确定性，包含背景像元。展示面取同一空间键最近一个有记录年份的 AEF 面。
4. 写出 `tile_uncertainty_aef.gpkg` 的 `tile_uncertainty_aef` 图层，每个空间瓦片一条记录，保留 EPSG:4326。字段包括 `TILE_ID`、`UTM`、`UNCERT_MEAN`、`N_YEARS`、`YEARS_USED`、`TILE_REF`、`REF_YEAR` 和几何。`N_YEARS` 统计有效年度，`YEARS_USED` 按年升序以 `, ` 拼接。`TILE_REF` 和 `REF_YEAR` 指向所用几何的来源。可用 UTM 加标准化 WKB 的 SHA-256 前 16 个十六进制字符生成稳定的 `TILE_ID`。

## QGIS 图层和分级

1. 加载汇总图层，工程 CRS 设为 EPSG:3035。用 QGIS MCP 的 `add_web_layer` 以 `service="xyz"` 添加 `ArcGIS Ocean Base`，URL 如下。将瓦片绘制在底图上方。

   ```text
   https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}
   ```

2. 用 `QgsRuleBasedRenderer` 和 `QgsFillSymbol` 分两级。先检查本批次所有 `UNCERT_MEAN` 均有效，再将低值规则设为 `ELSE`。

   | 规则 | 填色 | 填充透明度 | 瓦片边线 |
   | --- | --- | --- | --- |
   | `"UNCERT_MEAN" > 0.55` | `#B77476` | 20% | 无边线，`Qt.PenStyle.NoPen` |
   | `≤ 0.55` | `#FFFFFF` | 75% | 不透明白色实线，0.10 mm |

   使用 `QgsSimpleFillSymbolLayer.setFillColor()` 设置填充色的 alpha。红色用 `QColor.setAlphaF(0.80)`，白色用 `QColor.setAlphaF(0.25)`。用 `setStrokeColor()`、`setStrokeStyle()` 和 `setStrokeWidth()` 单独设置边线。

## QGIS 打印布局

- 建立名为 `AEF uncertainty map` 的 `QgsPrintLayout`，页面为 **180 × 168 mm**。用 `QgsLayoutItemMap` 放置地图，左上角 `(11.6, 10.0)` mm，宽 157.0 mm，高 139.0 mm。图框为 `#1D1D1D` 实线，线宽 0.20 mm。地图 CRS 为 EPSG:3035，`setLayers([tiles, ocean])` 后启用 `setKeepLayerSet(True)`。
- 在设定地图框尺寸后，用 `zoomToExtent(QgsRectangle(2453706.9, 1183736.9, 7206347.5, 5501996.9))` 设定范围。QGIS 按图框比例扩展后的显示范围约为 `(2391297.6, 1183736.9, 7268756.8, 5501996.9)`，单位为米。
- 用 `QgsLayoutItemMapGrid` 绘制 EPSG:4326 的 10° 经纬网。网线为白色实线，RGBA 为 `(255, 255, 255, 200)`，线宽 0.13 mm。四侧用 `ExteriorTicks`，向外伸出 1.5 mm，色值 `#1D1D1D`，线宽 0.17 mm。
- 上下只显示经度刻度及水平标注，左右只显示纬度刻度及竖排标注。左侧用 `Vertical`，右侧用 `VerticalDescending`。各侧用 `OutsideMapFrame`，标注距刻度 1.15 mm。字体用 Times New Roman 11 pt，色值 `#181818`。设置 `CustomFormat` 并使用下列表达式输出度数和方位。

  ```sql
  CASE
    WHEN abs(@grid_number) < 0.000001 THEN '0°'
    WHEN @grid_axis = 'x'
      THEN to_string(round(abs(@grid_number))) || '°' || if(@grid_number < 0, 'W', 'E')
    ELSE to_string(round(abs(@grid_number))) || '°' || if(@grid_number < 0, 'S', 'N')
  END
  ```

- 在图框和经度标注下方放一行横排图例。可用 `QgsLayoutItemLabel` 和矩形 `QgsLayoutItemShape` 实现。标题 `Mean uncertainty` 采用 Times New Roman 11 pt 加粗，两个阈值标签为同字号常规字重。图例色块取各规则的填色和 alpha。白色色块使用 `#A9A9A9` 的 0.15 mm 实线边框，便于在白纸上看清。

  | 图例项 | 左上角 `(x, y)`，mm | 宽 × 高，mm |
  | --- | --- | --- |
  | `Mean uncertainty` | `(46.0, 157.6)` | 34.0 × 5.5 |
  | 白色色块 | `(82.0, 158.5)` | 6.1 × 3.7 |
  | `≤ 0.55` | `(90.0, 157.6)` | 20.0 × 5.5 |
  | 红色色块 | `(112.0, 158.5)` | 6.1 × 3.7 |
  | `> 0.55` | `(120.0, 157.6)` | 20.0 × 5.5 |

  文字垂直居中，内边距设为 0。沿用历史版面时，移除右下角的 `Basemap credit` 文字项。

## 交付与验收

在 `.tmp/YYYYMMDD-HHMMSS-AefTileUncertaintyMap/` 下交付以下文件。保存 QGIS 工程时使用相对 GeoPackage 路径。

| 文件 | 内容 |
| --- | --- |
| `tile_uncertainty_aef.gpkg` | 多年平均不确定性和有效年度信息 |
| `tile_uncertainty_aef.qgz` | 含可编辑打印布局的 QGIS 工程 |
| `tile_uncertainty_layout.png` | 从正式布局导出的 400 dpi PNG |
| `tile_uncertainty_layout.pdf` | 同一布局导出的单页 PDF，400 dpi，`forceVectorOutput=True` |
| `build_map.py` | 从原始年度 AEF GeoPackage 重建汇总图层的脚本 |

- **记录与覆盖。** 八年共 13,162 条输入，输出 1,648 张瓦片。1,642 张有完整八年记录，其余六张分别有 1、2、3、6、7、7 年记录。红色规则命中 52 张，白色规则命中 1,596 张。
- **独立复算。** 用 UTM、边界盒和几何拓扑等值对应输入和输出面，以 `math.fsum` 逐张复算均值，绝对误差应小于或等于 `1e-15`。核对 `N_YEARS`、`YEARS_USED` 和来源几何。将输出面投影到 EPSG:3035，检查两两交叠，面积超过 1 m² 的重叠应为零。
- **工程与图件。** 检查保存后的工程数据源、分级和布局。解码并目视检查 PNG 和 PDF。PNG 预期为 2834 × 2645 像素，核对 Ocean 底图实际渲染、地图框覆盖全部瓦片、四边经纬度标注完整、底部图例可读。最终回复给出产物路径与实际验收结果。
