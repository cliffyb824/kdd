
# KDD 项目

## 项目说明
KDD 竞赛相关代码实现

## 注意：数据与模型文件说明
本 GitHub 仓库**仅上传代码**，未包含以下大文件：
1. 数据集：`src/sample_data.parquet`
2. 模型权重：`src/taac2026_best_model.pth`

这些文件体积较大，无法上传至 GitHub，请自行准备并放入对应目录。

## 运行环境
Python 3.x

## 环境配置
1. 创建虚拟环境
```python
python -m venv .venv
```

2. 安装依赖
```python
pip install -r requirements.txt
```

## 运行方式
1. 将数据文件和模型文件放入 `src/` 目录下
2. 执行代码
```python
python main.py
```
