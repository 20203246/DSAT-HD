# DSAT-HD: Dual-Stream Adaptive Transformer with Hybrid Decomposition for Multivariate Time Series Forecasting
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-blue)](https://pytorch.org/)

## Introduce
**DSAT-HD**, which introduces a novel and comprehensive framework for multivariate time series forecasting. It is specifically designed to overcome the limitations of existing Transformer-based models by effectively capturing complex multi-scale temporal patterns and dynamic interactions between seasonal and trend components within non-stationary sequences. 

If you find this project helpful, please don't forget to give it a ⭐ Star to show your support. Thank you!

![Multi-expert Temporal Network](https://foruda.gitee.com/images/1758958836224841284/46086798_9637299.png "屏幕截图")

## Structural Overview
The architecture of the DSAT-HD model, which explores the latent features of sequences simultaneously in both the frequency and time domains. Specifically, we first apply Instance Normalization to align the distributions of the training and test data. Subsequently, the EMA module decomposes the data into seasonal (S) and trend (T) components, which are processed separately by a dual-stream network. To prevent excessively high data dimensionality, another branch of the data undergoes dimensionality reduction via a fully connected layer. This is followed by a Fourier transform to convert the time-domain data into the frequency domain. Seasonal series are obtained via Top-K selection, and the trend series is derived through multi-kernel average pooling. A specially designed distribution routing mechanism then directs time series with similar latent distributions to expert networks based on multiple scales. This mechanism effectively addresses the challenge of single structures being insufficient for fully extracting sequential features.
![Overview of the DSAT-HD Model](https://foruda.gitee.com/images/1758958810956177162/4f13bb37_9637299.png "屏幕截图")


## Quickstart

1. Requirement

Given a python environment, install the dependencies with the following command:
```shell
pip install -r requirment.txt 
```

2. Data preparation

You can obtained the well pre-processed datasets from the folder `./dataset`.

3. Train and evalute model
* We provide all experiment scripts for DSAT-HD in the folder `./scripts/DSAT-HD`. Due to the slow training process when running on nine datasets with four different sequence lengths, we recommend creating four copies of `untitled.sh` for each dataset. For example, you can train the model using the following command:

```shell
sh scripts/DSAT-HD.sh
```

4. Result
You can find the raw results in the `./log` folder. The `results.txt` file records the final metrics for each experimental run, while visualization outputs are stored in the `./test_result` directory.

Below are the forecasting results of the DSAT-HD model on the Electricity dataset.

![Forecasting Results of the DSAT-HD Model on the Electricity Dataset with Input Length H = 96](https://foruda.gitee.com/images/1758961116402761972/d8c99b50_9637299.png "屏幕截图")
