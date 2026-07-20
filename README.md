# 📝 方法笔记：世界模型 (World Models) 的数学表述与 I/O 规范

> **记录日期**：2026-07-20  
> **关联知识点**：POMDP, Variational Inference, ELBO, KL Divergence, Sequential Modeling, DreamerV2/V3

---

## 1. 核心定义与建模目标

我理解，世界模型的本质是在部分可观测马尔可夫决策过程 (POMDP) 框架下，学习环境的**潜在动力学转移分布 (Latent Transition Dynamics)**。其核心目标并非直接拟合高维观测空间，而是构建一个紧凑的隐状态空间 $\mathcal{Z}$，并在该空间内自回归地预测环境的演化轨迹。

数学上，世界模型旨在学习联合概率分布的近似：

$$
p_\theta(o_{1:T}, r_{1:T}, z_{1:T} \mid a_{1:T}) \approx \prod_{t=1}^T p_\theta(o_t \mid z_t) p_\theta(r_t \mid z_t, a_t) p_\theta(z_t \mid z_{t-1}, a_{t-1})
$$

---

## 2. 输入与输出规范 (I/O Specification)

在序列建模的每一步 $t$，模型的张量交互定义如下：

### 📥 输入 (Inputs)
- $o_t \in \mathbb{R}^{C \times H \times W}$ (或音频谱图/波形): 当前时间步的高维观测 (Observation)。
- $a_{t-1} \in \mathbb{R}^{d_a}$: 上一时间步执行的动作 (Action)。
- $z_{t-1} \in \mathbb{R}^{d_z}$: 上一时间步的隐状态表征 (Latent State)，承载历史时序上下文。

### 📤 输出 (Outputs / Predictions)
- $\hat{z}_t \in \mathbb{R}^{d_z}$: **先验隐状态 (Prior State)**。由动力学模型基于 $(z_{t-1}, a_{t-1})$ 预测出的当前步隐状态分布参数（如高斯分布的 $\mu, \sigma$）。
- $\tilde{z}_t \in \mathbb{R}^{d_z}$: **后验隐状态 (Posterior State)**。由推断网络 (Inference Network) 基于 $(z_{t-1}, a_{t-1}, o_t)$ 提取的当前步真实隐状态分布参数。
- $\hat{o}_t$: **重建观测 (Reconstructed Observation)**。由观测模型 (Decoder) 基于 $\tilde{z}_t$ 生成的重构数据。
- $\hat{r}_t \in \mathbb{R}$: **预测奖励 (Predicted Reward)**。由奖励模型基于隐状态（及动作）预测的标量反馈。

---

## 3. 世界模型在预测什么？ (Prediction Targets)

世界模型的预测任务被解耦为三个并行的子任务，以优化不同的损失分量：

1. **动力学预测 (Dynamics Prediction)**: 预测隐状态的时序转移 $p_\theta(z_t \mid z_{t-1}, a_{t-1})$。这是世界模型的核心，决定了模型在隐空间中进行多步“想象 (Imagination)”的准确性。
2. **观测重建 (Observation Reconstruction)**: 预测 $p_\theta(o_t \mid \tilde{z}_t)$。确保隐状态 $\tilde{z}_t$ 保留了足够的信息以无损（或最小失真）地解码回原始观测空间。
3. **奖励预测 (Reward Prediction)**: 预测 $p_\theta(r_t \mid \tilde{z}_t, a_{t-1})$。为后续的策略优化 (Policy Optimization) 提供密集的内部奖励信号。

---

## 4. 架构实现与优化目标 (结合 VAE 范式)

参考 Dreamer 等主流架构，我注意到其训练过程本质上是**序列化的变分推断 (Sequential Variational Inference)**。

### 核心网络组件
- **推断网络 (Posterior Encoder)**: $q_\phi(z_t \mid z_{t-1}, a_{t-1}, o_t)$，融合历史先验与当前观测，输出后验分布参数。
- **动力学模型 (Prior Transition Model)**: $p_\theta(z_t \mid z_{t-1}, a_{t-1})$，通常由 RNN (如 GRU) 或状态空间模型 (SSM, 如 Mamba) 实现，输出先验分布参数。

### 优化目标 (Loss Function)
通过最大化变分证据下界 (ELBO) 进行端到端训练。单步损失函数 $\mathcal{L}_t$ 包含：

$$
\mathcal{L}_t = \underbrace{-\log p_\theta(o_t \mid \tilde{z}_t)}_{\text{Reconstruction Loss}} + \underbrace{-\log p_\theta(r_t \mid \tilde{z}_t, a_{t-1})}_{\text{Reward Prediction Loss}} + \underbrace{\beta \cdot D_{KL}\left( q_\phi(z_t \mid \cdot) \parallel p_\theta(z_t \mid \cdot) \right)}_{\text{KL Divergence Regularization}}
$$

> **Note**: KL 散度项强制后验分布逼近先验分布，确保隐空间在脱离观测 $o_t$ 时（即纯想象阶段），先验模型仍能生成合理且平滑的轨迹。

---

## 5. 工程价值总结

掌握此范式后，我认识到世界模型在具身智能与复杂序列生成中的核心价值在于**解耦表征学习与策略规划**。通过在紧凑的隐空间 $\mathcal{Z}$ 中利用动力学模型进行前向 rollout (想象)，Agent 能够实现高样本效率 (Sample Efficiency) 的反事实推理 (Counterfactual Reasoning)，从而避免在真实高维环境中的昂贵试错。
