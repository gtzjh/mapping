"""Machine Learning Pipeline using AutoGluon for automated model training and evaluation."""
import yaml
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularPredictor
from sklearn.metrics import f1_score, classification_report

from data_loader import (
    filter_by_coordinate_uncertainty,
    filter_by_year,
    remove_empty_records,
    filter_species_by_threshold,
    filter_species_by_list,
    describe_data
)


if __name__ == "__main__":
    # 加载数据
    DATA = pd.read_csv("data/GSE/data.csv", encoding="utf-8")
    # 数据清洗和筛选
    DATA = filter_by_coordinate_uncertainty(DATA, max_uncertainty=15.0)
    DATA = filter_by_year(DATA, year_range=(2017, 2024))
    DATA = remove_empty_records(DATA)
    DATA = filter_species_by_threshold(DATA, min_records_per_year=200)
    DATA = filter_species_by_list(DATA)

    stats = describe_data(DATA, show_crosstab=False)
    print(stats)
    print(DATA)

    # 筛选年份或组合年份
    for YEAR in [
        # 单年份
        # 2017, 2018, 
        2019, 2020, 2021, 2022, 2023, 2024,
        # 组合年份
        (2022, 2023, 2024),                                # 把结果归到2023年
        (2020, 2021, 2022, 2023, 2024),                    # 当成所有年份
        # (2019, 2020, 2021, 2022, 2023, 2024),              # 当成所有年份
        # (2018, 2019, 2020, 2021, 2022, 2023, 2024),        # 当成所有年份
        # (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024),  # 当成所有年份
    ]:
        # 根据年份筛选数据
        if isinstance(YEAR, int):
            input_data = DATA[DATA['year'] == YEAR]
            # 单年份用数字表示
            YEAR_NAME = str(YEAR)
        elif isinstance(YEAR, tuple):
            input_data = DATA[DATA['year'].isin(YEAR)]
            # 组合年份用下划线连接 (首年_末年)
            YEAR_NAME = f"{str(YEAR[0])}-{str(YEAR[-1])}"
        
        # 去除重复地理记录的数据
        input_data = input_data.drop_duplicates(subset=["species", "latitude", "longitude"])
        
        # 使用Autogluon训练模型
        # 准备结果目录
        RESULTS_DIR = Path(f"Results_autogluon/{YEAR_NAME}/")

        # 划分数据集
        y_name = "species"
        X_list = ["latitude", "longitude"] + [f"A{i:02d}" for i in range(64)]
        X_train, X_test, y_train, y_test = train_test_split(
            input_data[X_list],
            input_data[y_name],
            test_size=0.3,
            random_state=42,
            shuffle=True,
            stratify=input_data[y_name],
        )
        # 训练集和测试集分开合并
        data_train = X_train.join(y_train, how="left")
        data_test = X_test.join(y_test, how="left")

        # 使用autogluon训练
        label = y_train.name
        predictor = TabularPredictor(
            label=label,
            problem_type="multiclass",
            eval_metric="f1_macro", 
            path=RESULTS_DIR,
            verbosity=1
        ).fit(
            data_train,
            presets='best_quality',
            time_limit=3600*6,
            keep_only_best=True,   # 每一次训练只保留最好的模型
            save_bag_folds=False,  # 不保留每次交叉验证的模型
            dynamic_stacking=False,
            num_bag_folds=5,
            refit_full='best',
            ag_args_ensemble={'fold_fitting_strategy': 'sequential_local'},
            excluded_model_types=[
                # 'TABPFNV2', 
                'FASTAI', 'AG_AUTOMM'
            ],
            hyperparameter_tune_kwargs="auto"
        )

        # 评估模型精度
        evaluate_dict = predictor.evaluate(data_test)
        evaluate_dict = {k: float(v) for k, v in evaluate_dict.items()}
        
        # 获取每个类别的F1分数
        y_pred = predictor.predict(data_test)
        y_true = data_test[label]
        
        # 计算每个类别的F1分数
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        classes = sorted(y_true.unique())
        
        # 添加每个类别的F1分数到评估字典
        for cls, f1_val in zip(classes, per_class_f1):
            evaluate_dict[f"F1_class_{cls}"] = float(f1_val)
        
        # 打印分类报告（可选，便于查看详细信息）
        print("\n=== Classification Report ===")
        print(classification_report(y_true, y_pred, zero_division=0))
        print("\n=== Evaluation Metrics ===")
        print(evaluate_dict)

        # 保存结果
        with open(RESULTS_DIR.joinpath("accuracy.yml"), 'w', encoding="utf-8") as file:
            yaml.dump(evaluate_dict, file, allow_unicode=True)

        # 删除不必要的模型和数据
        predictor.delete_models(models_to_keep='best', dry_run=False)
        predictor.save_space()
        # predictor.unpersist_models()
