# Image Inference Based on Homomorphic Encryption

本方案的目的是基于同态加密实现隐私保护的机器学习推理，使用户可以在不解密图像的情况下获得模型预测结果，同时在兼顾准确性的同时提高同态推理效率。

## 功能特点

- **同态加密推理**：在加密图像上直接进行模型推理，无需解密。
- **合并隐藏层**：在兼顾准确性的同时提高同态推理效率。

## 目录 Table of Contents

- [ckks.cpp](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/ckks.cpp)
方案测试文件，包含数据加密、密文推理、密文解密、输出推理结果功能，输入.bin二进制模型文件和密文数据集，输出推理结果的汇总.xlsx文件
- [明文训练.ipynb](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/明文训练.ipynb)
模型训练文件，输入训练集，输出.pth模型文件
- [模型预处理.ipynb](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/模型预处理.ipynb)
对训练好的模型进行预处理，合并部分相邻线性隐藏层，并转为二进制保存，输入.pth模型文件，输出.bin二进制模型文件
- [明文训练.ipynb](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/明文推理.ipynb)
方案对比文件，用于与密文推理的结果进行对比，输入测试集和.pth模型文件，输出推理结果的汇总.xlsx文件
- [epoch_161+0.9829+CSUMX2.pth](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/epoch_161%2B0.9829%2BCSUMX2.pth)
明文训练.ipynb的输出模型文件
- [epoch_161+0.9829+CSUMX2_unit](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/epoch_161%2B0.9829%2BCSUMX2_unit.bin)
模型预处理.ipynb的输出二进制模型文件
- [model_outputs.xlsx](https://github.com/starstone10/Image-Inference-Based-on-Homomorphic-Encryption/blob/main/model_outputs.xlsx)
明文推理.ipynb的输出推理结果文件，用于对比ckks.cpp的推理结果
