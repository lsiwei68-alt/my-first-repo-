# 精选学习成果

这里保存换电脑后仍值得保留的训练结果。它是 `outputs/` 的精简副本，不包含
阶段性 checkpoint、TensorBoard 日志、固定相机旧录像、诊断目录和传输压缩包。

## 目录

```text
learning_artifacts/
├── lessons_01_28/                 # 第1—28课的图片、动画、小模型和视频
└── lesson_29_31/
    ├── videos/                    # 19条正式机器人录像
    ├── comparisons/               # 6条横向或训练阶段对比视频
    ├── training_curves/           # CSV、曲线图和视频清单
    ├── policies/                  # 6组最终checkpoint与ONNX策略
    └── reference_source/          # 本轮阅读所需的Isaac Lab源码快照
```

大二进制由 Git LFS 管理。新电脑首次克隆前安装 Git LFS：

```bash
sudo apt-get install git-lfs
git lfs install
git clone https://github.com/lsiwei68-alt/my-first-repo-.git
cd my-first-repo-
git lfs pull
sha256sum -c learning_artifacts/SHA256SUMS
```

如果只想阅读代码、暂时不下载模型和视频：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/lsiwei68-alt/my-first-repo-.git
```

## 策略文件

每个策略目录只保留最终训练状态：

- `model_*.pt`：RSL-RL checkpoint，可用于继续训练或原框架推理。
- `policy.onnx`：导出的推理模型，适合学习部署链路。

原始完整输出仍保存在创建它们的电脑上，但不进入 GitHub。
