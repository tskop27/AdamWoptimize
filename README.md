# AdamWoptimize
A Python project for implementing the AdamW optimizer.
## Mathematical Formulation & Nuances

Reference: Loshchilov & Hutter (2017/2019), *Decoupled Weight Decay Regularization*.

### 1. Why L2 Regularization $\neq$ Weight Decay in Adam

In **plain SGD**, adding an $L_2$ penalty $\frac{\lambda}{2}\|\theta\|_2^2$ to the loss adds $\lambda \theta$ to the gradient:

$$
\theta_t = \theta_{t-1} - \eta_t \left(\nabla_\theta L(\theta_{t-1}) + \lambda \theta_{t-1}\right)
= (1 - \eta_t \lambda)\theta_{t-1} - \eta_t \nabla_\theta L(\theta_{t-1}).
$$

In SGD, **$L_2$ regularization and weight decay are mathematically equivalent**.

In **Adam + $L_2$**, adding $\lambda \theta_{t-1}$ inside $g_t = \nabla_\theta L(\theta_{t-1}) + \lambda \theta_{t-1}$ feeds the penalty into **both** the first moment $m_t$ and the second moment $v_t$:

$$
\theta_t = \theta_{t-1} - \eta_t \frac{\widehat{\nabla L + \lambda \theta}}{\sqrt{\widehat{(\nabla L + \lambda \theta)^2}} + \epsilon}.
$$

This introduces three distortions:
1. **Non-uniform shrinkage:** The decay term $\lambda \theta_{t-1}$ is divided by $\sqrt{\hat{v}_t} + \epsilon$. Parameters with large historical gradients get *weaker* decay; parameters with small historical gradients get *stronger* decay.
2. **No scalar fix:** Because $\sqrt{\hat{v}_t}$ varies per coordinate and per step, no rescaling of the scalar $\lambda$ recovers uniform weight decay.
3. **Momentum lag:** The penalty is smoothed through $m_t$ instead of shrinking $\theta_{t-1}$ directly.

### 2. Full AdamW Update Equations

With $m_0 = 0$, $v_0 = 0$, exponential decay rates $\beta_1, \beta_2 \in [0, 1)$, stability term $\epsilon$, learning rate $\eta_t$, and weight decay $\lambda$:

$$
\begin{aligned}
g_t &= \nabla_\theta L(\theta_{t-1}) \\
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t \odot g_t \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
\theta_t &= (1 - \eta_t \lambda)\,\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
\end{aligned}
$$

### 3. Why Bias Correction Is Needed

Unrolling the recursion from $m_0 = 0$:

$$
m_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} g_i.
$$

Assuming local stationarity ($\mathbb{E}[g_i] = \mathbb{E}[g_t]$):

$$
\mathbb{E}[m_t] = \mathbb{E}[g_t] (1 - \beta_1) \sum_{k=0}^{t-1} \beta_1^k
= \mathbb{E}[g_t] (1 - \beta_1^t).
$$

Dividing by $(1 - \beta_1^t)$ removes the zero-initialization bias. The exact same derivation gives $\hat{v}_t = v_t / (1 - \beta_2^t)$—especially critical at $t = 1$ when $\beta_2 = 0.999$, where $1 - \beta_2^1 = 0.001$ would otherwise underestimate variance by $1000\times$.

### 4. Paper vs. PyTorch Parameterization

- **Original paper:** separates schedule multiplier $\eta_t \in [0, 1]$ from base learning rate $\alpha$:
  $$
  \theta_t = \theta_{t-1} - \eta_t \left(\alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right).
  $$
  Changing $\alpha$ leaves per-step decay $\eta_t \lambda$ unchanged.
- **PyTorch `AdamW`:** applies the current learning rate $\gamma_t = \eta_t \alpha$ to both terms:
  $$
  \theta_t = (1 - \gamma_t \lambda)\theta_{t-1} - \gamma_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
  $$
  Halving the base LR also halves the effective decay rate unless you double $\lambda$.

### 5. Practical & Mathematical Nuances

- **Approximate scale invariance:** When $\epsilon \ll \sqrt{\hat{v}_t}$ and gradients are roughly steady ($g_i \approx g$), $\hat{m}_t / \sqrt{\hat{v}_t} \approx \operatorname{sign}(g)$, so gradient step magnitudes stay close to $\pm \gamma_t$ regardless of raw gradient scale.
- **Decay half-life:** Ignoring gradient updates, $\theta_t = (1 - \gamma\lambda)^t \theta_0 \approx e^{-\gamma\lambda t}\theta_0$, giving every decayed weight the same half-life of $\frac{\ln 2}{\gamma\lambda}$ steps.
- **Effective EMA window:** An exponential moving average retains mass over roughly $\frac{1}{1-\beta}$ steps ($\beta_1 = 0.9 \Rightarrow \sim 10$ steps; $\beta_2 = 0.999 \Rightarrow \sim 1000$ steps). Many large-batch runs lower $\beta_2$ to $0.95\text{–}0.98$ to adapt faster to curvature shifts.
- **Placement of $\epsilon$:** Putting $\epsilon$ outside the square root ($\sqrt{\hat{v}_t} + \epsilon$, default $10^{-8}$) prevents division by zero cleanly. When gradients are near zero or underflow in mixed precision, $\epsilon$ dominates and shifts the update toward momentum-SGD.
- **Early-step warmup:** At small $t$, $\hat{v}_t$ is estimated from only a few samples and has high variance; linear LR warmup prevents noisy early denominators from causing oversized updates.
- **Selective decay:** Set $\lambda = 0$ on biases and normalization affine parameters ($\gamma, \beta$ in LayerNorm/RMSNorm/BatchNorm). Decaying norm gains hurts scale capacity, whereas decaying weight matrices feeding a normalization layer acts to regulate the *effective learning rate* (scaling $W \mapsto cW$ leaves normalized outputs invariant while scaling gradients by $1/c$).
- **Batch/epoch scaling rule:** Loshchilov & Hutter suggest $\lambda = \lambda_{\text{norm}} \sqrt{\frac{b}{BT}}$ (batch size $b$, dataset size $B$, epochs $T$) to keep total regularization comparable across runs.

### 6. Comparison Summary

| Property | SGD + $L_2$ | Adam + $L_2$ | AdamW |
| :--- | :--- | :--- | :--- |
| Decay inside $g_t$? | Yes (equivalent) | Yes (distorted) | **No (decoupled)** |
| Penalty divided by $\sqrt{\hat{v}_t}$? | No | **Yes (non-uniform)** | **No (uniform)** |
| Penalty passes through $m_t$? | Optional | Yes | No |
| LR vs. $\lambda$ coupling | Coupled | Tightly coupled | Cleaner (fully decoupled in paper form) |
