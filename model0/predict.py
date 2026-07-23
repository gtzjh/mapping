"""使用已训练的 AutoGluon 模型对大幅 GeoTIFF 进行分块推理。

规划流程：
1. 使用 Rasterio Window 分块读取 64 个特征波段，并执行与训练一致的预处理。
2. 将当前窗口从 ``(64, height, width)`` 展平，只为有效像元构造列名固定为
   ``A00`` 至 ``A63`` 的 DataFrame，作为 AutoGluon 的输入。
3. 将预测结果按窗口内的有效像元索引恢复为 ``(height, width)`` 数组。
4. 使用同一个 Window 写入输出栅格，并继承源影像的 CRS、transform 和 nodata。

DataFrame 仅存在于单个窗口的模型适配层中；不构造全图 DataFrame，也不维护全局
row/col 映射。特征顺序、掩膜规则、类别编码和概率阈值必须与训练阶段保持一致。
"""
