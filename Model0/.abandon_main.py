"""Machine Learning Pipeline for model training, evaluation and optimization."""
import json
import yaml
import pandas as pd
from sklearn.pipeline import Pipeline
from pathlib import Path
from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularPredictor

from mymodels._data_loader import MyDataLoader
from mymodels._estimator import MyEstimator
from mymodels._optimizer import MyOptimizer
from mymodels._evaluator import MyEvaluator
from mymodels._output import Output

from data_loader import (
    filter_by_coordinate_uncertainty,
    filter_by_year,
    remove_empty_records,
    filter_species_by_threshold,
    describe_data
)


class MyModel:
    """ML Pipeline for model training, optimization and evaluation with SHAP analysis."""

    def __init__(self, random_state: int = 0):
        self.random_state = random_state
        self.dataset = None
        self.estimator = None
        self.data_engineer_pipeline = None
        self.stratify = None
        self.output = None
        self.optimized_estimator = None
        self.optimized_dataset = None
        self.optimized_data_engineer_pipeline = None
        self.evaluated_accuracy_dict = None

    def load(
        self,
        model_name: str,
        input_data: pd.DataFrame,
        y: str | int,
        x_list: list[str | int] | tuple[str | int],
        test_ratio: float = 0.3,
        stratify: bool = False,
        data_engineer_pipeline: Pipeline | None = None,
        cat_features: list[str] | tuple[str] | None = None,
        model_configs_path: str = 'configs.yml',
        results_dir: str = "results/",
        save_optimal_model: bool = False,
    ) -> "MyModel":
        """Load estimator, dataset, data engineer pipeline and output settings."""
        self.stratify = stratify
        self.estimator = MyEstimator(
            cat_features=cat_features,
            model_configs_path=model_configs_path
        ).load(model_name=model_name)

        self.dataset = MyDataLoader(
            input_data=input_data,
            y=y,
            x_list=x_list,
            test_ratio=test_ratio,
            random_state=self.random_state,
            stratify=self.stratify
        ).load()

        self.data_engineer_pipeline = data_engineer_pipeline
        self.output = Output(results_dir=results_dir, save_optimal_model=save_optimal_model)
        return self

    def run(
        self,
        strategy: str = "tpe",
        cv: int = 5,
        trials: int = 100,
        n_jobs: int = 5,
        direction: str = "maximize",
        eval_function=None,
        show_train: bool = True,
        eval_metric: dict | None = None,
    ) -> dict:
        """Run optimization and evaluation in one step."""
        optimizer = MyOptimizer(
            dataset=self.dataset,
            estimator=self.estimator,
            data_engineer_pipeline=self.data_engineer_pipeline,
            output=self.output
        )
        (
            self.optimized_dataset,
            self.optimized_estimator,
            self.optimized_data_engineer_pipeline
        ) = optimizer.fit(
            stratify=self.stratify,
            strategy=strategy,
            cv=cv,
            trials=trials,
            n_jobs=n_jobs,
            direction=direction,
            eval_function=eval_function,
            random_state=self.random_state,
        )

        evaluator = MyEvaluator(
            optimized_estimator=self.optimized_estimator,
            optimized_dataset=self.optimized_dataset,
            optimized_data_engineer_pipeline=self.optimized_data_engineer_pipeline,
            output=self.output
        )
        self.evaluated_accuracy_dict = evaluator.evaluate(
            show_train=show_train,
            eval_metric=eval_metric,
        )
        print(json.dumps(self.evaluated_accuracy_dict, indent=4))
        return self.evaluated_accuracy_dict


if __name__ == "__main__":
    # 加载数据
    DATA = pd.read_csv("data/GSE/data.csv", encoding="utf-8")
    # 数据清洗和筛选
    DATA = filter_by_coordinate_uncertainty(DATA, max_uncertainty=15.0)
    DATA = filter_by_year(DATA, year_range=(2017, 2024))
    DATA = remove_empty_records(DATA)
    DATA = filter_species_by_threshold(DATA, min_records_per_year=200)

    stats = describe_data(DATA, show_crosstab=False)
    print(stats)
    print(DATA)

    # 筛选年份或组合年份
    for YEAR in [
        # 单年份
        2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024,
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
        
        '''
        # 筛选模型
        for MODEL_NAME in [
            "rfc", 
            "xgbc", 
            "lgbc", 
            "catc"
        ]:
            # 结果目录
            RESULTS_DIR = f"Results_mymodels/{YEAR_NAME}_{MODEL_NAME}/"
            print(RESULTS_DIR)

            mymodel = MyModel(random_state=42)
            mymodel.load(
                model_name=MODEL_NAME,
                input_data=input_data,
                y="species",
                x_list=["latitude", "longitude"] + [f"A{i:02d}" for i in range(64)],  # 波段 + 经纬度
                test_ratio=0.3,
                stratify=True,
                model_configs_path="Model0/configs.yml",
                results_dir=RESULTS_DIR,
            ).run(
                strategy="tpe",
                cv=5,
                trials=200,
                n_jobs=5,
                direction="maximize",
            )
        '''

        """使用Autogluon训练模型"""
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
        data_train = X_train.join(y_train, how="left").sample(1000)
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
            # presets='best_quality',
            time_limit=120,
            excluded_model_types=['TABPFNV2', 'FASTAI', 'AG_AUTOMM'],
            # hyperparameter_tune_kwargs="auto"
        )

        # 评估模型精度
        evaluate_dict = predictor.evaluate(data_test)
        evaluate_dict = {k: float(v) for k, v in evaluate_dict.items()}
        
        # 获取每个类别的F1分数
        from sklearn.metrics import f1_score, classification_report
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
        with open(RESULTS_DIR.joinpath("accuracy.yml"), 'w', encoding = "utf-8") as file:
            yaml.dump(evaluate_dict, file, allow_unicode=True)

