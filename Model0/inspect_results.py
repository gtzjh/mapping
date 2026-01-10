"""检查运行结果"""


import yaml
import pandas as pd
from pathlib import Path


def load_results_as_dataframe(yml_path: str | Path, year: str) -> pd.DataFrame:
    """
    读取yml结果文件并转换为pandas DataFrame，列名包含年份标注。
    
    Args:
        yml_path: yml文件的路径（字符串或Path对象）
        year: 年份标注，必须输入，可以是整数或字符串（如2017或"2017"）
    
    Returns:
        二列DataFrame，index为各个指标名称，列为"{year}_test"和"{year}_train"
    
    Raises:
        AssertionError: 如果未提供year参数
        FileNotFoundError: 如果文件不存在
        yaml.YAMLError: 如果yml文件格式错误
        KeyError: 如果结果中缺少'test'或'train'键
        ValueError: 如果test和train的键不一致
    
    Example:
        >>> df = load_results_as_dataframe('Model0/results/20260109/2017/evaluation/accuracy.yml', year=2017)
        >>> print(df)
                                        2017_test  2017_train
        F1 (Class Alnus glutinosa)     0.440231   0.536158
        F1 (Class Ambrosia artemisiifolia)  0.615883   0.777409
    """

    yml_path = Path(yml_path)
    
    if not yml_path.exists():
        raise FileNotFoundError(f"yml文件不存在: {yml_path}")
    
    # 读取yml文件
    with open(yml_path, 'r', encoding='utf-8') as f:
        results = yaml.safe_load(f)["model"]
    
    # 提取test和train数据
    test_data = results.get('test')
    train_data = results.get('train')
    
    if test_data is None or train_data is None:
        raise KeyError("结果字典必须包含'test'和'train'键")
    
    # 检查键是否一致
    test_keys = set(test_data.keys())
    train_keys = set(train_data.keys())
    
    if test_keys != train_keys:
        raise ValueError("test和train的指标键不一致")
    
    # 创建DataFrame，列名包含年份
    df = pd.DataFrame({
        f"{year}_test": test_data,
        # f"{year}_train": train_data
    })
    
    return df


results_df = None
for year in range(2017, 2025):  # 2017-2024
    year_df = load_results_as_dataframe(
        f"Model0/results/20260109/{year}/evaluation/accuracy.yml", 
        year=year
    )
    if results_df is None:
        results_df = year_df
    else:
        results_df = results_df.merge(year_df, left_index=True, right_index=True)

print(results_df)

