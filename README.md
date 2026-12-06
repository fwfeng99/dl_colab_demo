# Antigravity + GitHub + Colab + Google Drive 深度学习演示项目

这是一个轻量级的 PyTorch 手写数字识别（MNIST）项目，专门用于演示**“本地编写与调参 + GitHub 版本控制 + Colab 免费 GPU 训练 + Google Drive 成果持久化”**的标准开发流。

## 项目结构

- `model.py`: 轻量级卷积神经网络 `SimpleCNN`
- `train.py`: 训练脚本（自动检测 GPU，只覆盖保存最优权重 `best_model.pth`，同时输出 `loss_curve.png` 和 `metrics.json`）
- `infer.py`: 推理脚本（加载保存的 `best_model.pth` 进行验证预测）
- `colab_runner.ipynb`: 上传到 Google Colab 一键运行的 Notebook
- `.gitignore`: 过滤数据集、本地缓存与大权重文件，保持 GitHub 仓库轻量

## 推荐运行流程

1. **本地修改与管理（Antigravity + GitHub）**
   - 在 Antigravity 中将本项目设为工作区，随时调整 `model.py` 网络结构或 `train.py` 超参数。
   - 修改完成后推送到你的 GitHub 仓库：
     ```bash
     git init
     git add .
     git commit -m "init: add mnist cnn demo"
     git push origin main
     ```
2. **云端 GPU 训练（Colab）**
   - 打开 Google Colab，上传并打开 `colab_runner.ipynb`。
   - 运行界面中的单元：挂载 Google Drive ➡️ `git clone`/`git pull` 拉取代码 ➡️ 运行 `train.py`。
   - 数据集会自动下载到 Colab 的临时目录 `/content/data`（不占用你的网盘空间），而训练产物会保存到 `/content/drive/MyDrive/dl_colab_demo_output`。
3. **成果回传与迭代**
   - 训练完成后，`best_model.pth`、`loss_curve.png` 和 `metrics.json` 会自动同步到你的 Google Drive。
   - 你可以在本地或手机端把 `loss_curve.png` / 训练日志发给 Antigravity，让我帮你分析欠拟合/过拟合情况并继续优化代码。
