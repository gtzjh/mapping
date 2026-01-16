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


def load_results_as_dataframe2(
    base_dir: str | Path = "Results_mymodels/20260115/"
) -> pd.DataFrame:
    """
    读取指定目录下所有年份和模型的yml结果文件，合并为一个DataFrame。
    
    目录结构应为：
    base_dir/
        ├── {year}_{model}/
        │   └── evaluation/
        │       └── accuracy.yml
    
    Args:
        base_dir: 结果目录的路径（字符串或Path对象），默认为"Results_mymodels/20260115/"
    
    Returns:
        DataFrame，index为各个指标名称，列为"{year}_{model}_test"格式
        列按照年份和模型名排序
    
    Raises:
        FileNotFoundError: 如果基础目录不存在
        ValueError: 如果目录名格式不符合"{year}_{model}"格式
    
    Example:
        >>> df = load_results_as_dataframe2()
        >>> print(df.columns)
        Index(['2017_catc_test', '2017_rfc_test', '2017_xgbc_test', ...], dtype='object')
        >>> print(df.index)
        Index(['F1 (Class Alnus glutinosa)', 'F1 (Class Ambrosia artemisiifolia)', ...])
    """
    base_dir = Path(base_dir)
    
    if not base_dir.exists():
        raise FileNotFoundError(f"目录不存在: {base_dir}")
    
    # 存储所有结果的字典，key为列名，value为数据
    all_results = {}
    
    # 遍历base_dir下的所有子目录
    subdirs = [d for d in base_dir.iterdir() if d.is_dir()]
    
    # 按照年份和模型名排序
    subdirs.sort()
    
    for subdir in subdirs:
        dir_name = subdir.name
        
        # 解析目录名，格式应为 "{year}_{model}"
        parts = dir_name.split('_', 1)
        if len(parts) != 2:
            print(f"警告: 跳过格式不符的目录 {dir_name}")
            continue
        
        year, model_name = parts
        
        # 检查年份是否为数字
        if not year.isdigit():
            print(f"警告: 跳过年份格式不正确的目录 {dir_name}")
            continue
        
        # 构建yml文件路径
        yml_path = subdir / "evaluation" / "accuracy.yml"
        
        if not yml_path.exists():
            print(f"警告: 文件不存在，跳过 {yml_path}")
            continue
        
        try:
            # 读取yml文件
            with open(yml_path, 'r', encoding='utf-8') as f:
                results = yaml.safe_load(f)["model"]
            
            # 提取test数据
            test_data = results.get('test')
            
            if test_data is None:
                print(f"警告: {yml_path} 缺少'test'键，跳过")
                continue
            
            # 添加到结果字典
            col_name = f"{year}_{model_name}_test"
            all_results[col_name] = test_data
            
        except Exception as e:
            print(f"警告: 读取 {yml_path} 时发生错误: {e}")
            continue
    
    if not all_results:
        raise ValueError(f"在 {base_dir} 中没有找到有效的结果文件")
    
    # 创建DataFrame
    df = pd.DataFrame(all_results)
    
    return df


# 使用新函数加载所有年份和模型的结果
results_df = load_results_as_dataframe2("Results_mymodels/20260115/")

# 计算每一行的均值
results_df['mean'] = results_df.mean(axis=1)

print(results_df[['mean']].sort_values(by='mean', ascending=False))
# print(f"\n数据形状: {results_df.shape}")
# print(f"列数: {len(results_df.columns)}")
# print(f"指标数: {len(results_df.index)}")
