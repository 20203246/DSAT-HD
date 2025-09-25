# xPatch: A Unified Framework for Time Series Forecasting

xPatch 是一个基于深度学习的统一时间序列预测框架，支持多种预测任务和数据集。该项目结合了多种先进的预测技术，提供了一个灵活且高效的解决方案。

## 特性

- **统一架构**：适用于短期和长期预测任务。
- **多模型支持**：包括 Autoformer、FEDformer、DLinear、NLinear、PatchTST 等。
- **多数据集支持**：支持 ETT、ETTh1、ETTh2、ETTm1、ETTm2、Electricity、Exchange、Solar、Traffic、Weather 等数据集。
- **灵活配置**：通过脚本轻松配置模型参数和训练选项。
- **高效训练**：支持 GPU 加速和分布式训练。

## 安装

1. 克隆仓库：
   ```bash
   git clone https://gitee.com/wangzixu2025/mod_xp_tsp.git
   cd mod_xp_tsp
   ```

2. 安装依赖：
   ```bash
   pip install -r requirement.txt
   ```

## 使用方法

### 训练模型

使用提供的脚本训练模型。例如，使用 `scripts/xPatch_unified.sh` 脚本训练一个模型：

```bash
bash scripts/xPatch_unified.sh
```

### 预测

训练完成后，可以使用相同的脚本进行预测，只需修改相应的参数以指示预测模式。

### 配置参数

所有脚本都包含可配置的参数，如 `seq_len`（序列长度）、`model_name`（模型名称）等。根据您的需求调整这些参数。

## 模型架构

xPatch 的核心是一个基于 Transformer 的架构，结合了多种先进的预测技术，包括：

- **Autoformer**：通过自相关机制捕捉时间序列的长期依赖。
- **FEDformer**：利用频域变换提高预测精度。
- **DLinear** 和 **NLinear**：简单的线性模型，适用于基线比较。
- **PatchTST**：通过分块机制处理时间序列数据。

## 数据集

项目支持多种时间序列数据集，包括：

- **ETT**：电力变压器温度数据。
- **ETTh1/ETTh2**：小时级电力数据。
- **ETTm1/ETTm2**：分钟级电力数据。
- **Electricity**：电力消耗数据。
- **Exchange**：汇率数据。
- **Solar**：太阳能发电数据。
- **Traffic**：交通流量数据。
- **Weather**：天气数据。

## 脚本说明

- `scripts/xPatch_unified.sh`：统一训练脚本，适用于多种模型和数据集。
- `scripts/xPatch_search.sh`：用于超参数搜索。
- `scripts/xPatch_fair.sh`：用于公平比较不同模型。

## 贡献

欢迎贡献代码和建议！请提交 Pull Request 或创建 Issue 来报告问题。

## 许可证

该项目使用 MIT 许可证。详情请参阅 `LICENSE` 文件。

## 致谢

感谢所有为该项目贡献代码和数据的研究人员和开发者。