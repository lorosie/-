# MedicalAttack 成员推理实验

本目录由 `python experiments/run_full_membership_experiment.py` 自动生成，覆盖原始数据识别、baseline/optimized 两套预处理、50/50 统一划分、目标模型训练、三类成员推理攻击、结果统计、图表和 Markdown 报告。

## 数据集

| name     | path                                  | source_type   |   rows |   cols | label_column   |
|:---------|:--------------------------------------|:--------------|-------:|-------:|:---------------|
| cardio   | D:\论文及代码\数据集\cardio_train.csv | raw           |  70000 |     13 | cardio         |
| diabetes | D:\论文及代码\数据集\diabetes.csv     | raw           |    768 |      9 | Outcome        |

## 运行方式

```bash
python experiments/run_full_membership_experiment.py
```

本机执行时如果 `python` 不在 PATH，可使用：

```bash
D:\Anaconda\python.exe experiments\run_full_membership_experiment.py
```

## 主要文件

- `实验总结果.csv` / `实验总结果.xlsx`: 单次实验完整记录。
- `结果均值方差统计.csv`: 按 pipeline、model_type、attack_method 聚合的 mean/std。
- `基线数据/results/baseline_results.csv`: baseline 单独结果。
- `我的优化数据、模型、及截图/results/optimized_results.csv`: optimized 单独结果。
- `实验对比分析.md`: 可直接用于论文和答辩的结果解释。
