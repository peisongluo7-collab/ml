# 家庭电力消耗多变量时间序列预测

课程：2026 年专硕机器学习课程项目

## 摘要

随着智能家居和物联网技术的发展，家庭用电负荷预测在节能管理、电费优化和智能电网调度中具有重要意义。本文基于 UCI Individual household electric power consumption 数据集，对法国某家庭 2006 年 12 月至 2010 年 11 月的分钟级用电记录进行日级汇总，并融合月度气象数据，构建多变量时间序列预测任务。实验使用过去 90 天的历史数据，分别预测未来 90 天和未来 365 天的每日总有功电量。本文实现并比较了 LSTM、Transformer 和自提出的 CNN-Transformer 改进模型。每组实验使用 5 个随机种子重复训练，并报告 MSE 与 MAE 的均值和标准差。结果显示，在未来 90 天短期预测任务中，LSTM 获得最佳结果；在未来 365 天长期预测任务中，CNN-Transformer 获得最佳结果，说明卷积局部特征提取与自注意力长期依赖建模的结合对长期用电预测具有一定优势。

## 1. 问题介绍

家庭电力消耗受居民生活习惯、季节变化、天气条件和家用设备使用模式等多种因素影响，具有明显的周期性和随机波动。准确预测未来用电量不仅能够帮助居民理解自身用电行为、降低峰值负荷和节省电费，也能够为电力公司进行负荷调度和供需平衡提供数据支持。因此，家庭电力消耗预测是一个兼具现实意义和建模挑战的多变量时间序列问题。

本文使用课程提供的家庭电力消耗数据和月度气象数据。原始电力数据记录粒度为 1 分钟，字段包括全局有功功率、全局无功功率、电压、电流强度以及三个分表能耗。按照课程要求，本文将分钟级数据聚合到天级，并以每日总有功电量 `power_kwh` 作为预测目标。模型输入为过去 90 天的多变量序列，输出分别为未来 90 天和未来 365 天的每日总有功电量曲线。两种预测长度分别独立训练模型，长期预测模型参数不用于短期预测。

### 1.1 数据预处理

电力数据预处理遵循课程说明。`Global_active_power`、`Global_reactive_power`、`Sub_metering_1`、`Sub_metering_2` 和 `Sub_metering_3` 按天求和，`Voltage` 和 `Global_intensity` 按天求平均。由于 `Global_active_power` 的单位为 kW，分钟级功率换算为 Wh 后可以计算未被三个分表覆盖的剩余能耗：

```text
sub_metering_remainder =
  global_active_power * 1000 / 60
  - sub_metering_1
  - sub_metering_2
  - sub_metering_3
```

本文将每日总有功功率换算为每日电量 `power_kwh`，即每日 `Global_active_power` 分钟值求和后除以 60。天气数据使用月度字段 `RR、NBJRR1、NBJRR5、NBJRR10、NBJBROU`，并将月度数据扩展合并到对应月份的每日样本中。由于天气文件包含多个气象站，程序根据目标时间范围内字段完整性自动选择覆盖最完整的气象站，实际选择的站点为 `AMBERIEU`，站点编号为 `1089001`。此外，为了表示周期性信息，本文加入星期、年内日期和月份的正弦余弦编码。

预处理后数据范围为 2006-12-16 至 2010-11-26，共 1442 条日级样本。最终使用的特征包括每日总有功电量、无功电量、电压、电流、三个分表能耗、剩余能耗、有效分钟数、天气变量以及周期编码等共 20 个特征。缺失值通过按时间插值和中位数补齐处理，保证模型输入中不存在空值。

### 1.2 样本构造与评价指标

本文采用滑动窗口方式构造监督学习样本。设输入长度为 90，输出长度为 `H`，则一个样本包含连续 90 天的历史多变量特征和后续 `H` 天的目标电量，其中 `H=90` 对应短期预测，`H=365` 对应长期预测。数据按照时间顺序划分训练集和测试集，测试集比例为 20%，标准化参数仅在训练集上拟合，以避免时间序列预测中的数据泄漏。

评价指标采用课程要求的均方误差 MSE 和平均绝对误差 MAE：

```text
MSE = mean((y_pred - y_true)^2)
MAE = mean(abs(y_pred - y_true))
```

每个模型在每个预测长度上使用 5 个随机种子重复实验，随机种子为 2026、2027、2028、2029、2030。最终报告 5 轮实验的平均值和标准差。

## 2. 模型

本文比较三类模型：LSTM、Transformer 和自提出的 CNN-Transformer 改进模型。三类模型均采用直接多步预测方式，即模型一次性输出未来 90 天或 365 天的完整预测曲线。

### 2.1 LSTM 模型

LSTM 适用于序列数据建模，能够通过门控机制缓解普通循环神经网络在长序列中的梯度消失问题。本文的 LSTM 模型将过去 90 天的多变量特征输入到两层 LSTM 编码器中，取最后一层隐藏状态作为历史用电模式的表示，再经过 LayerNorm、全连接层、GELU 激活和 Dropout，输出未来 `H` 天的预测值。

其基本流程可以表示为：

```text
X = historical sequence with shape (90, feature_dim)
h = LSTM(X)
y_hat = MLP(last_hidden_state)
```

LSTM 的优点是结构相对简单、训练稳定，适合捕捉短期连续变化和近期趋势。但当输出长度较长时，仅依赖最终隐藏状态可能不足以充分表示复杂的长期季节变化。

### 2.2 Transformer 模型

Transformer 使用自注意力机制建模序列中不同时间点之间的依赖关系，相比循环网络具有更强的全局关系表达能力。本文首先将每一天的输入特征映射到隐藏维度，并加入正弦位置编码；随后输入 Transformer Encoder；最后对编码后的时间维做平均池化，得到全局序列表示，并通过多层感知机输出未来 `H` 天预测值。

其基本流程为：

```text
Z = Linear(X) + PositionalEncoding
E = TransformerEncoder(Z)
s = MeanPooling(E)
y_hat = MLP(s)
```

Transformer 的优势在于可以直接学习过去 90 天内任意日期之间的关系，适合表达周周期、月周期和季节变化。但在样本数量有限时，Transformer 可能对训练配置和正则化更敏感。

### 2.3 CNN-Transformer 改进模型

课程开放题要求提出改进模型。本文设计 CNN-Transformer 模型，将一维卷积和 Transformer 结合，用卷积提取局部短期波动，再用自注意力建模长期依赖。

家庭用电序列同时具有局部模式和长期模式。局部模式包括连续几天内的上升、下降、峰谷变化；长期模式包括星期周期、季节变化和天气变化。单纯 Transformer 虽然能建模全局依赖，但对局部形态没有显式归纳偏置。本文在 Transformer 前加入两层一维卷积，卷积核大小分别为 3 和 5，用于捕捉邻近日期的短期模式。卷积结果与线性投影后的原始特征相加，再输入 Transformer Encoder。最后将编码序列的平均池化表示与最近一天编码状态通过门控机制融合，使模型同时关注整体趋势和最近状态。

模型流程如下：

```text
P = Linear(X)
C = Conv1D(P)
E = TransformerEncoder(P + C + PositionalEncoding)
s_global = MeanPooling(E)
s_recent = LastState(E)
s = s_global + Gate(s_recent) * s_recent
y_hat = MLP(s)
```

该结构的创新点在于：卷积层负责提取局部用电波动，自注意力层负责建模长距离依赖，门控残差连接增强最近状态对预测结果的影响。因此，CNN-Transformer 理论上更适合长期预测任务。

## 3. 结果与分析

完整实验命令如下：

```bash
conda activate ml-power-forecast
bash scripts/run_all.sh 80 2026,2027,2028,2029,2030
```

训练设置如下：输入窗口长度为 90 天，预测长度分别为 90 天和 365 天；测试集比例为 20%；训练轮数为 80；优化器为 AdamW；学习率为 0.001；权重衰减为 0.0001；隐藏维度为 96；模型层数为 2；Dropout 为 0.1；每个设置重复 5 轮实验。

### 3.1 定量结果

表 1 给出了三种模型在两种预测任务上的 MSE 和 MAE。表中数值为 5 轮实验的均值和标准差，误差越小表示模型效果越好。

表 1 三种模型在短期和长期预测任务上的实验结果

| 任务 | 模型 | MSE 均值 | MSE 标准差 | MAE 均值 | MAE 标准差 |
|---|---|---:|---:|---:|---:|
| 未来 90 天 | LSTM | 44.1813 | 0.5247 | 4.9168 | 0.0548 |
| 未来 90 天 | Transformer | 46.1841 | 1.1046 | 5.0795 | 0.0991 |
| 未来 90 天 | CNN-Transformer | 46.1991 | 1.6692 | 5.1349 | 0.1524 |
| 未来 365 天 | LSTM | 45.8482 | 0.3939 | 5.0869 | 0.0250 |
| 未来 365 天 | Transformer | 45.1209 | 0.2877 | 5.0554 | 0.0259 |
| 未来 365 天 | CNN-Transformer | 44.8346 | 0.3614 | 5.0436 | 0.0259 |

从短期预测结果看，LSTM 的 MSE 和 MAE 均最低，分别为 44.1813 和 4.9168，说明在未来 90 天预测中，近期历史趋势对预测结果具有较强作用，LSTM 的门控记忆机制能够较好捕捉这种连续变化。Transformer 和 CNN-Transformer 的短期误差略高，可能原因是样本数量有限，而注意力模型参数表达能力较强，在短期任务上未能充分体现优势。

从长期预测结果看，CNN-Transformer 的 MSE 和 MAE 最低，分别为 44.8346 和 5.0436，优于 Transformer 和 LSTM。该结果说明在未来 365 天预测中，局部模式和长期依赖的联合建模更有价值。相比 LSTM，Transformer 类模型可以更直接地表达不同历史日期之间的关系；相比普通 Transformer，CNN-Transformer 又加入了局部卷积特征提取，因此对长期趋势和局部波动的组合刻画更充分。

标准差方面，所有 `runs=5` 实验的标准差都较小，说明模型训练结果较稳定。短期任务中 LSTM 的标准差最低，表现更稳定；长期任务中 Transformer 的 MSE 标准差最低，而 CNN-Transformer 在平均误差上更优，二者差距不大。

### 3.2 预测曲线可视化

下面给出代表性预测曲线。横轴为预测未来第几天，纵轴为每日总有功电量 kWh，蓝色曲线为真实值，橙色曲线为预测值。

图 1 LSTM 在未来 90 天预测任务上的代表性结果

![LSTM 90 天预测](figures/short_lstm_best.png)

图 2 Transformer 在未来 90 天预测任务上的代表性结果

![Transformer 90 天预测](figures/short_transformer_best.png)

图 3 CNN-Transformer 在未来 90 天预测任务上的代表性结果

![CNN-Transformer 90 天预测](figures/short_cnn_transformer_best.png)

图 4 LSTM 在未来 365 天预测任务上的代表性结果

![LSTM 365 天预测](figures/long_lstm_best.png)

图 5 Transformer 在未来 365 天预测任务上的代表性结果

![Transformer 365 天预测](figures/long_transformer_best.png)

图 6 CNN-Transformer 在未来 365 天预测任务上的代表性结果

![CNN-Transformer 365 天预测](figures/long_cnn_transformer_best.png)

从曲线形态看，模型能够较好学习整体用电水平和长期趋势，但对尖峰值的预测仍然存在一定平滑现象。这是多步预测任务中常见的问题，尤其是一次性输出 365 天预测时，模型倾向于预测较平滑的平均趋势，而较难精确预测由临时行为导致的极端用电波动。

## 4. 讨论

本实验表明，不同预测长度适合的模型结构并不完全相同。对于未来 90 天短期预测，LSTM 表现最好，说明短期任务更依赖最近用电水平和连续变化趋势。LSTM 通过门控结构维护历史状态，能够以较低复杂度获得稳定结果。

对于未来 365 天长期预测，CNN-Transformer 表现最好。这说明长期预测不仅需要利用最近趋势，还需要建模跨月份、跨季节的长期依赖。CNN-Transformer 中的一维卷积为模型提供了局部模式提取能力，Transformer Encoder 则进一步建模时间点之间的全局关系。因此，该模型在长期任务中优于单纯 LSTM 和普通 Transformer。

不过，本文模型仍有一些不足。首先，天气数据为月度粒度，而用电数据为日级粒度，月度天气扩展到每日后无法反映真实每日天气变化，因此外部变量的信息量有限。其次，数据来自单个家庭，可用日级样本只有 1442 条，样本规模较小，深度模型可能受到数据量限制。再次，本文采用直接多步输出方式，虽然训练和推理简单，但在长期预测中容易产生平滑预测，对突发峰值刻画不足。

未来可以从三方面改进。第一，引入更细粒度的每日天气数据，例如每日温度、湿度、降水和节假日信息。第二，尝试 Seq2Seq、Informer、Autoformer 或 PatchTST 等更适合长序列预测的结构。第三，可以在损失函数中加入峰值误差约束，提升模型对高负荷时段的预测能力。

## 5. 结论

本文完成了家庭电力消耗多变量时间序列预测任务，基于过去 90 天历史数据分别预测未来 90 天和 365 天每日总有功电量。实验实现了 LSTM、Transformer 和 CNN-Transformer 三种模型，并按课程要求进行了 5 轮重复实验，报告 MSE 与 MAE 的均值和标准差。结果显示，LSTM 在未来 90 天短期预测中表现最好，CNN-Transformer 在未来 365 天长期预测中表现最好。总体来看，LSTM 适合短期趋势预测，而融合卷积局部特征和 Transformer 长期依赖建模的 CNN-Transformer 更适合长期预测任务。

## 参考文献

[1] UCI Machine Learning Repository. Individual household electric power consumption dataset.

[2] Vaswani A., Shazeer N., Parmar N., et al. Attention Is All You Need. Advances in Neural Information Processing Systems, 2017.

[3] Hochreiter S., Schmidhuber J. Long Short-Term Memory. Neural Computation, 1997.

[4] 2026 年专硕机器学习课程项目说明文档.

[5] PyTorch Documentation. https://pytorch.org/docs/stable/index.html
