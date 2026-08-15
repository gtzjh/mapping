"""使用已训练的 AutoGluon 二分类模型对大幅 GeoTIFF 进行分块推理。

当前状态：本模块仅记录已经确认的完整实施计划，尚未实现可执行逻辑。

目标与边界
----------
1. 每次运行只加载一个明确的 taxon/seed 二分类模型，并处理配置年份下的全部输入
   tile；不支持多分类、模型自动发现、多个 taxon 合并、seed 集成或命令行参数。
2. tile、Window 和预测批次均顺序处理，不构造全图 DataFrame，不维护全局
   row/col 映射，也不并发加载或调用模型。
3. tree 模型只预测 ``LULC=2`` 的像元；shrub/herb 共用 ``shrub_herb`` 模型组，
   只预测 ``LULC=11`` 的像元。不同模型组不得跨训练域预测。

默认配置
--------
实现时将以下用户可调值集中定义为模块级大写常量：

* ``MODE = "cpu"``
* ``TARGET_LEVEL = "genus"``
* ``MODEL_GROUP = "tree"``
* ``TARGET_TAXON = "Fagus"``
* ``SEED = 42``
* ``YEARS = (2024,)``
* ``INPUT_ROOT = Path("LargeImages/masked")``
* ``PREDICTION_BATCH_SIZE = 100_000``
* ``OVERWRITE_EXISTING = False``

``MODEL_GROUP`` 只允许 ``tree`` 或 ``shrub_herb``，并分别解析为目标 LULC 类别
2 或 11。模型目录按现有训练输出规则构造为：

``results/binary/<mode>/<model_group>/<taxon>/seed_<seed>/autogluon``

输出目录按模型身份和源栅格相对路径组织为：

``LargeImages/predictions/binary/<mode>/<target_level>/<model_group>/<taxon>/``
``seed_<seed>/<year>/<zone>/<source_stem>.tif``

启动和模型校验
--------------
1. 先校验所有配置，再在当前模型输出根目录配置追加式 ``predict.log``；日志同时
   输出到终端。
2. 对可信的本项目模型调用 ``TabularPredictor.load``，保留 AutoGluon 默认的
   Python 和 AutoGluon 严格版本匹配；不得加载来源不可信的 pickle 模型。
3. 计算 ``MODEL_DIR/predictor.pkl`` 的 SHA-256，作为模型身份的一部分写入输出。
4. 模型必须满足以下契约，否则在创建预测栅格前立即失败：

   * ``problem_type`` 为 ``binary``；
   * 原始特征严格按顺序等于 ``A00`` 至 ``A63``；
   * 类别严格由 ``background`` 和 ``TARGET_TAXON`` 组成；
   * ``positive_class == TARGET_TAXON``；
   * 模型内部存在显式保存的 ``_decision_threshold``，不允许隐式回退到 0.5；
   * decision threshold 是 ``[0, 1]`` 内的有限数值。

输入发现和栅格校验
------------------
1. 对每个配置年份排序递归查找 ``LargeImages/masked/<year>/**/*.tif``，忽略
   ``*.tmp.tif``；相同输入和配置必须得到稳定的处理顺序。
2. 每个输入必须包含 65 个 ``int8`` 波段，统一 nodata 为 ``-128``。前 64 个
   band description 必须严格为 ``A00`` 至 ``A63``，第 65 个必须为 ``LULC``。
3. CRS、transform、width、height 和栅格边界必须存在且有效。所有波段必须共用
   可按 band 1 的原生 block window 遍历的栅格结构。
4. 第 65 波段在读取过程中只允许出现 ``-128``、``2`` 和 ``11``；发现其他值时
   将当前 tile 记为失败，不得静默预测。

单个 tile 的处理流程
--------------------
1. 根据源栅格相对于 ``INPUT_ROOT`` 的路径确定唯一输出路径和同目录临时路径。
2. 使用 Rasterio 的原生 block window 顺序读取同一 Window 的全部 65 个波段；
   当前数据通常为 ``1024 x 1024`` block，边缘 Window 使用实际宽高。
3. 有效像元必须同时满足：

   * 64 个 AEF 特征均不等于 ``-128``；
   * LULC 等于当前 ``MODEL_GROUP`` 对应的目标类别；
   * 反量化后 64 维向量的 L2 norm 有限且大于 0。

4. 只提取当前 Window 的有效像元索引，并按最多 100,000 行分批处理。每个批次
   必须完整复现 Step12 的训练特征预处理：

   ``dequantized = sign(raw) * (raw / 127.5) ** 2``

   ``features = dequantized / l2_norm(dequantized)``

5. 为当前批次构造列名和顺序严格为 ``A00`` 至 ``A63`` 的 DataFrame。零范数或
   非有限行不传给模型，并在两个输出波段中保持 nodata。
6. 调用 ``predictor.predict_proba(data, as_multiclass=True)``。返回值必须是索引
   对齐、概率列与模型类别一致的 DataFrame；正类概率必须为 ``[0, 1]`` 内有限值。
7. Band 2 保存未经阈值变换的正类概率；Band 1 使用训练阶段相同的严格规则
   ``positive_probability > decision_threshold`` 生成 0/1 二值结果。等于阈值时
   必须判为 0。
8. 将每个批次结果按 Window 内原有效像元索引恢复到二维输出缓冲区，并使用同一
   Window 写出。非目标 LULC、源 nodata、零范数和无效概率均保持 nodata。

输出 GeoTIFF 契约
-----------------
1. 每个输入 tile 对应一个双波段 ``float32`` GeoTIFF：

   * Band 1：``binary_prediction``，有效值为 ``0.0`` 或 ``1.0``；
   * Band 2：``positive_probability``，保存原始正类概率；
   * 两个波段的 nodata 均为 ``-128.0``。

2. 继承源栅格的 CRS、transform、width、height 和覆盖范围；输出使用
   ``1024 x 1024`` tiled、ZSTD、浮点 predictor 3 和 ``BIGTIFF=IF_SAFER``。
3. 即使整个 tile 没有目标域有效像元，也要发布一个全 nodata 文件，以区分
   “已处理但无结果”和“尚未处理”。
4. dataset tags 至少记录 target taxon、target level、model group、seed、配置模型
   路径、positive class、decision threshold、模型 SHA-256、输出 schema 版本和源
   TIFF 相对路径。
5. 仅向同目录临时 TIFF 写入。关闭文件后重新校验输出结构和 tags，全部通过才用
   ``os.replace`` 原子发布；失败时清理临时文件，不破坏已有正式输出。

续跑、覆盖和失败策略
--------------------
1. ``OVERWRITE_EXISTING=False`` 时，仅当已有输出的空间元数据、波段契约、来源、
   模型 tags、模型 SHA-256 和输出 schema 版本全部匹配时才跳过。
2. 已有输出损坏或身份不匹配时，将当前 tile 记为失败，不得仅因路径存在而跳过。
   ``OVERWRITE_EXISTING=True`` 时重新生成并原子替换正式输出。
3. 配置、模型加载或模型契约错误属于全局失败，立即停止。单个 tile 的打开、校验、
   读取、预测或写入失败时，记录完整路径和原因、清理临时文件并继续后续 tile；
   全部 tile 处理后汇总失败并以失败状态结束。
4. ``pipeline()`` 只负责预测流程。直接运行模块时，``main()`` 无论预测成功或失败
   都在记录最终状态后执行 ``bash ./run.sh 80``；该脚本人工停止后再返回原预测状态。

实现步骤
--------
1. 在本模块中实现配置解析、日志、模型加载与校验、模型指纹、栅格发现与校验、
   输出路径与 profile、批次预处理、Window 推理、原子发布、tile 编排和入口函数。
2. 不修改 Step12，也不新增共享预处理模块；在本模块使用私有纯函数复现公式，并用
   自动测试证明其与 Step12 的数值结果一致。
3. 新增 ``tests/test_model0_predict.py``，不修改空间切分代码或运行空间切分测试。

本地验证计划
------------
1. 使用 fake predictor 和临时合成的 65 波段 GeoTIFF 覆盖：

   * Step12 反量化和逐行 L2 归一化的数值等价性；
   * AEF nodata、目标 LULC、零范数和非有限值掩膜；
   * 概率等于阈值时输出 0，以及概率和二维位置的恢复；
   * 100,000 行批次边界、原生和边缘 Window；
   * 双波段 dtype、nodata、description、CRS、transform、tags 和全 nodata tile；
   * 已有输出匹配跳过、身份不匹配、允许覆盖和临时文件清理；
   * 单 tile 失败汇总，以及 mock 后的 ``main()`` 始终调用 ``run.sh 80``。

2. 从项目根目录运行以下针对性检查，不做 mypy、py_compile 或本地空间切分测试：

   ``conda run -n mapping ruff format model0/predict.py tests/test_model0_predict.py``

   ``conda run -n mapping ruff check model0/predict.py tests/test_model0_predict.py``

   ``conda run -n mapping pytest -q tests/test_model0_predict.py``

云端真实模型验收
----------------
1. 用户手动同步模型后，先加载真实 Fagus/seed 42 模型并只处理一个真实 tile。
2. 对抽样有效像元独立执行 Step12 标准化并直接调用 predictor；输出概率应在
   ``float32`` 精度内一致，二值结果应与保存阈值的严格比较完全一致。
3. 单 tile 的数值、空间元数据、nodata、tags 和临时文件均通过检查后，才从项目
   根目录直接运行 ``python model0/predict.py`` 处理 2024 年全部 tile。
"""
