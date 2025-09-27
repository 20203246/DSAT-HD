# xPatch: A Unified Framework for Time Series Forecasting

xPatch is a deep learning-based unified framework for time series forecasting, supporting various forecasting tasks and datasets. This project integrates multiple advanced forecasting techniques, providing a flexible and efficient solution.

## Features

- **Unified Architecture**: Suitable for both short-term and long-term forecasting tasks.
- **Multi-Model Support**: Includes Autoformer, FEDformer, DLinear, NLinear, PatchTST, and more.
- **Multi-Dataset Support**: Supports datasets such as ETT, ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Exchange, Solar, Traffic, Weather, and more.
- **Flexible Configuration**: Easily configure model parameters and training options through scripts.
- **Efficient Training**: Supports GPU acceleration and distributed training.

## Installation

1. Clone the repository:
   ```bash
   git clone https://gitee.com/wangzixu2025/mod_xp_tsp.git
   cd mod_xp_tsp
   ```

2. Install dependencies:
   ```bash
   pip install -r requirement.txt
   ```

## Usage

### Training Models

Use the provided scripts to train models. For example, use the `scripts/xPatch_unified.sh` script to train a model:

```bash
bash scripts/xPatch_unified.sh
```

### Forecasting

After training, you can use the same script for forecasting by simply modifying the corresponding parameters to indicate the forecasting mode.

### Configuring Parameters

All scripts contain configurable parameters such as `seq_len` (sequence length), `model_name` (model name), etc. Adjust these parameters according to your needs.

## Model Architecture

At the core of xPatch is a Transformer-based architecture that integrates multiple advanced forecasting techniques, including:

- **Autoformer**: Captures long-term dependencies in time series through a self-correlation mechanism.
- **FEDformer**: Improves forecasting accuracy using frequency domain transformations.
- **DLinear** and **NLinear**: Simple linear models suitable for baseline comparisons.
- **PatchTST**: Processes time series data through a patching mechanism.

## Datasets

The project supports multiple time series datasets, including:

- **ETT**: Power transformer temperature data.
- **ETTh1/ETTh2**: Hourly power data.
- **ETTm1/ETTm2**: Minute-level power data.
- **Electricity**: Electricity consumption data.
- **Exchange**: Exchange rate data.
- **Solar**: Solar power generation data.
- **Traffic**: Traffic flow data.
- **Weather**: Weather data.

## Script Descriptions

- `scripts/xPatch_unified.sh`: A unified training script applicable to multiple models and datasets.
- `scripts/xPatch_search.sh`: Used for hyperparameter search.
- `scripts/xPatch_fair.sh`: Used for fair comparison of different models.

## Contributions

Contributions of code and suggestions are welcome! Please submit Pull Requests or create Issues to report problems.

## License

This project uses the MIT License. For details, please refer to the `LICENSE` file.

## Acknowledgments

We thank all researchers and developers who contributed code and data to this project.