# AdamWoptimize

A from-scratch NumPy implementation of **AdamW**: the Adam optimiser with *decoupled* weight decay
([Loshchilov & Hutter, *Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101)).

> **In one sentence:** Adam gives every weight its own step size. AdamW also shrinks the weights
> directly, instead of mixing that shrinking into the gradient.

## Quick start

```bash
pip install numpy pytest
```

```python
import numpy as np
from adam import Adam

target = np.array([3.0, -2.0])
w = np.array([5.0, 5.0])
opt = Adam([w], lr=0.05, weight_decay=0.01)

for _ in range(2000):
    opt.step([2 * (w - target)])   # gradient of ||w - target||^2

print(w)   # close to [3, -2], nudged slightly toward 0 by the decay
```

Parameters are updated in place. With a zero gradient, only the decay acts:

```python
w = np.array([1.0, -2.0])
Adam([w], lr=0.1, weight_decay=0.5).step([np.zeros(2)])
print(w)   # [ 0.95 -1.9 ]  each weight shrinks by a factor 1 - lr * weight_decay
```

## Notation

| Symbol | Meaning |
| :--- | :--- |
| $\theta$ | the weights |
| $g_t$ | gradient of the loss at step $t$ (no penalty added) |
| $m_t$ | running average of $g$: the smoothed direction |
| $v_t$ | running average of $g^2$: the typical gradient size |
| $\beta_1, \beta_2$ | how long $m$ and $v$ remember (defaults 0.9 and 0.999) |
| $\epsilon$ | tiny constant that avoids division by zero (default $10^{-8}$) |
| $\alpha$ | base learning rate |
| $\eta_t$ | schedule multiplier (1 if you use no schedule) |
| $\gamma_t = \alpha\eta_t$ | learning rate actually used at step $t$ |
| $\lambda$ | weight-decay strength |

## The AdamW update

$$
\begin{aligned}
g_t &= \nabla_\theta L(\theta_{t-1}) \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\,g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\,g_t \odot g_t \\
\hat m_t &= \frac{m_t}{1-\beta_1^{\,t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{\,t}} \\
\theta_t &= \theta_{t-1} - \eta_t\left(\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)
\end{aligned}
$$

The first four lines are plain Adam. The only new idea is the last term, $\lambda\theta_{t-1}$.
It sits **outside** the fraction, so it is never divided by $\sqrt{\hat v_t}$.

## Why not just add an L2 penalty?

In **plain SGD**, adding $\frac{\lambda}{2}\lVert\theta\rVert^2$ to the loss adds $\lambda\theta$ to the gradient:

$$
\theta_t = \theta_{t-1} - \eta\left(\nabla L + \lambda\theta_{t-1}\right) = (1-\eta\lambda)\,\theta_{t-1} - \eta\,\nabla L
$$

That is exactly weight decay, so the two are equivalent.

In **Adam**, the penalty becomes part of $g_t$, so it flows into both $m_t$ and $v_t$ and gets divided by $\sqrt{\hat v_t}$ like everything else. This causes three problems:

1. **Uneven shrinkage.** Weights with large gradients are decayed less, and weights with small gradients are decayed more.
2. **No scalar fix.** $\sqrt{\hat v_t}$ differs per weight and per step, so no single choice of $\lambda$ restores uniform decay.
3. **Momentum lag.** The penalty is smoothed through $m_t$ instead of shrinking $\theta$ directly.

*Example:* two weights both equal 10, each with a penalty gradient of 0.1. Weight A's gradients are typically about 100 and weight B's about 1.
With Adam + L2, A is pulled toward zero about 100 times more weakly than B. AdamW shrinks both by the same fraction.

## Why bias correction?

Unrolling the recursion from $m_0 = 0$ gives

$$
m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\,g_i .
$$

If the gradient is roughly stationary, $\mathbb{E}[m_t] = \mathbb{E}[g]\,(1-\beta_1^{\,t})$, so $m_t$ is too small by exactly that factor.
Dividing by $1-\beta_1^{\,t}$ removes the bias. The same argument works for $v_t$ with $\mathbb{E}[g^2]$.
It matters most at $t=1$: with $\beta_2=0.999$, $v_1 = 0.001\,g_1^2$ underestimates the mean of $g^2$ by a factor of 1000, which would make the first steps far too large.

## Paper vs PyTorch

The two conventions differ in whether the decay is multiplied by the learning rate.

| | Original paper | PyTorch `AdamW` and this repo |
| :--- | :--- | :--- |
| Update | $\theta_t = \theta_{t-1} - \eta_t\left(\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)$ | $\theta_t = (1-\gamma_t\lambda)\,\theta_{t-1} - \gamma_t\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$ |
| Decay per step | $\eta_t\lambda$ | $\gamma_t\lambda$ |
| If you halve $\alpha$ | decay unchanged | decay also halves |
| Conversion | $\lambda_{\text{paper}} = \alpha\,\lambda_{\text{PyTorch}}$ | |

## Practical notes

- **Step size is about $\gamma_t$.** When gradients are steady and $\epsilon \ll \sqrt{\hat v_t}$, $\hat m_t/\sqrt{\hat v_t} \approx \operatorname{sign}(g)$, so each step is close to $\gamma_t$ whatever the gradient's scale.
- **Decay half-life.** Ignoring gradient updates, $\theta_t \approx e^{-\gamma\lambda t}\,\theta_0$, so every decayed weight halves every $\frac{\ln 2}{\gamma\lambda}$ steps. For $\gamma=10^{-3}$ and $\lambda=10^{-2}$ that is about 69,000 steps.
- **Memory windows.** An average with factor $\beta$ remembers about $\frac{1}{1-\beta}$ steps: roughly 10 for $\beta_1=0.9$ and 1000 for $\beta_2=0.999$. Many large-batch runs lower $\beta_2$ to 0.95 to 0.98 so the optimiser adapts faster.
- **Where $\epsilon$ goes.** It sits outside the square root. If gradients are near zero or underflow in mixed precision, $\epsilon$ dominates and the update behaves like momentum SGD.
- **Warm-up.** Early on, $\hat v_t$ is estimated from only a few gradients and is noisy. A short linear learning-rate warm-up avoids oversized first steps.
- **Selective decay.** Set $\lambda = 0$ for biases and for normalisation scale and shift parameters. Decay on weight matrices that feed a normalisation layer is still useful, because scaling $W \mapsto cW$ leaves the normalised output unchanged but scales its gradient by $1/c$, so decay helps keep the effective learning rate in check.
- **Scaling rule.** Loshchilov and Hutter suggest $\lambda = \lambda_{\text{norm}}\sqrt{\frac{b}{BT}}$ (batch size $b$, training points per epoch $B$, number of epochs $T$) to keep total regularisation comparable across runs.

## At a glance

| Property | SGD + L2 | Adam + L2 | AdamW |
| :--- | :--- | :--- | :--- |
| Penalty inside $g_t$? | Yes (same as weight decay) | Yes (distorted) | **No** |
| Penalty divided by $\sqrt{\hat v_t}$? | No | **Yes** | No |
| Penalty passes through $m_t$? | Only with momentum | Yes | No |
| $\lambda$ and learning rate | Coupled | Tightly coupled | Decoupled in the paper's form |

## Tests

```bash
pytest
```

## References

- Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Kingma and Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
