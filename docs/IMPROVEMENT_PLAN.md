## ML-From-Scratch Improvement Plan (Non‑algorithmic)

This document lists targeted improvements to keep the project mathematically correct, numerically stable, and pedagogically best-in-class without adding new algorithms. For each item: what we have now, what we will change, and the fundamentals driving the change.

### Principles

- Preserve the educational, from-scratch nature of the code
- Prefer mathematical correctness and numerical stability over micro-optimizations
- Keep APIs simple; make enhancements opt‑in when possible
- Add tests and documentation for every change

---

## 1) Loss Functions

### 1.1 Categorical vs Binary Cross-Entropy

- What we have now
  - A single `CrossEntropy` implements the binary CE formula and is used with softmax + one‑hot labels in examples.
  - Gradient uses `-(y/p) + (1-y)/(1-p)` which is for binary/sigmoid.
- What we will change
  - Introduce two losses:
    - `BinaryCrossEntropy` for sigmoid/binary tasks
    - `CategoricalCrossEntropy` for softmax/one‑hot with loss `-∑ y · log p`
  - With softmax + CCE, use the canonical gradient `p - y` (stable and simple).
  - Update examples to use `CategoricalCrossEntropy` with softmax outputs.
- Fundamentals
  - Multiclass CE differs from binary CE; pairing softmax with CCE yields a well‑conditioned gradient `p − y` (see Goodfellow et al., Deep Learning, Ch. 6).

#### Core basics

- For multiclass classification with one-hot labels y, the probability of the correct class is p[c]. The negative log-likelihood (cross-entropy) is −log p[c] = −∑_k y_k log p_k.
- Softmax maps logits z to probabilities p = exp(z - max z)/∑ exp(·) and ensures ∑ p_k = 1.
- With softmax + CE, the derivative wrt logits simplifies to p − y (from the softmax Jacobian times CE gradient), which is numerically stable and widely used.
- Binary CE models a single Bernoulli outcome: L = − y log p − (1−y) log(1−p), where p = σ(z). Its gradient differs from the multiclass case.

##### Mini derivation: softmax + categorical cross-entropy gradient

Let logits be z, softmax p*k = exp(z_k)/∑_j exp(z_j), loss L = −∑_k y_k log p_k.
∂L/∂z_i = ∑_k (−y_k) (1/p_k) ∂p_k/∂z_i. Using ∂p_k/∂z_i = p_k (δ*{ki} − p*i),
∂L/∂z_i = ∑_k (−y_k)(δ*{ki} − p_i) = −y_i + p_i ∑_k y_k = p_i − y_i (since ∑ y_k = 1).

---

## 2) Optimizers

### 2.1 Adam Bias‑Correction

- What we have now
  - Adam updates `m` and `v` but uses bias correction with `(1 − β)` instead of `(1 − β^t)`; time step `t` is missing.
- What we will change
  - Add an internal step counter `t` per optimizer instance and correct bias terms to `m̂ = m/(1−β1^t)`, `v̂ = v/(1−β2^t)`.
- Fundamentals
  - Without `β^t` correction, early steps are biased and can degrade convergence (Kingma & Ba, 2015).

#### Core basics

- Adam keeps exponential moving averages of the gradient (m*t) and squared gradient (v_t): m_t = β1 m*{t−1} + (1−β1) g*t, v_t = β2 v*{t−1} + (1−β2) g_t^2.
- Because m_0 = v_0 = 0, early estimates are biased toward zero; bias correction uses m̂_t = m_t/(1−β1^t), v̂_t = v_t/(1−β2^t).
- The update is θ*t = θ*{t−1} − α m̂_t /(√(v̂_t)+ε). Missing the ^t skews early step sizes and can slow/derail convergence.

##### Mini derivation: Adam bias correction

Given m*t = β1 m*{t−1} + (1−β1) g*t with m_0=0 ⇒ E[m_t] = (1−β1) ∑*{i=1}^t β1^{t−i} E[g_i].
If g*i has stationary expectation g, then E[m_t] = g (1−β1^t). Thus an unbiased estimator is m̂_t = m_t/(1−β1^t).
Analogously for v_t with β2. Use these in θ update: θ_t = θ*{t−1} − α m̂_t /(√(v̂_t)+ε).

### 2.2 Nesterov Accelerated Gradient (NAG) Clipping

- What we have now
  - NAG applies hard value clipping to the gradient by default.
- What we will change
  - Remove default clipping; make clipping optional via `clip_value`/`clip_norm` parameters across optimizers.
- Fundamentals
  - Clipping should be an explicit training choice; default masking can hide issues and deviates from standard NAG (Sutskever et al., 2013).

#### Core basics

- Momentum SGD accumulates a velocity v*t = μ v*{t−1} + g_t.
- Nesterov evaluates the gradient at the look‑ahead point (θ − μ v), giving a more accurate direction and often faster convergence.
- Gradient clipping is a separate training control (to prevent exploding gradients), not inherent to NAG, and should be opt‑in.

### 2.3 Optional Weight Decay and LR Scheduling (Ergonomic, Opt‑in)

- What we have now
  - Fixed learning rates; no weight decay knobs in optimizers.
- What we will change
  - Optional weight decay parameter (AdamW‐style decoupled decay) without new classes.
  - Optional learning rate schedule via callable or small scheduler helper (e.g., step decay, cosine decay, warmup).
- Fundamentals
  - Decoupled weight decay improves generalization stability (Loshchilov & Hutter, 2019). Schedules are standard practice and educationally valuable.

#### Core basics

- Weight decay (L2) discourages large weights; decoupled decay updates θ ← θ − αλ θ in addition to gradient step (AdamW), avoiding interaction with adaptive moments.
- Learning rate schedules (step, cosine, warmup) modulate α over time; a high initial LR can speed learning, while decay stabilizes convergence.

---

## 3) Dropout Scaling

- What we have now
  - “Test‑time scaling”: multiply by `(1 − p)` at inference; at training use a binary mask without scaling.
- What we will change
  - Switch to “inverted dropout”: during training, scale mask by `1/(1−p)`; at inference pass‑through.
  - Note in docs why both are equivalent in expectation but inverted dropout is numerically preferable.
- Fundamentals
  - Inverted dropout yields consistent activation magnitudes between train and inference and is ubiquitous in modern libraries.

#### Core basics

- Dropout samples a binary mask to zero out units during training.
- With “inverted dropout”, activations are scaled by 1/(1−p) at train time so that E[activation] matches inference (no scaling at inference), stabilizing layer statistics.

##### Mini derivation: inverted dropout expectation

Let a be pre‑dropout activation, mask m ~ Bernoulli(1−p). In inverted dropout we output a′ = (m a)/(1−p) at train time.
E[a′] = E[m] a /(1−p) = (1−p) a /(1−p) = a, matching inference (no scaling), which stabilizes downstream statistics.

---

## 4) Batch Normalization

- What we have now
  - `eps=0.01`; stats computed over axis=0; same logic used for 2D and 4D inputs.
- What we will change
  - Use `eps=1e-5` by default.
  - For 4D inputs `(N,C,H,W)`, compute mean/var across `(N,H,W)` per channel and broadcast accordingly; keep running stats with momentum.
  - Clarify shapes of `gamma/beta` in docs; ensure inference uses running stats.
- Fundamentals
  - Smaller `eps` improves precision; correct axes produce proper per‑feature/channel normalization (Ioffe & Szegedy, 2015).

#### Core basics

- BatchNorm normalizes pre‑activations using batch statistics: x̂ = (x−μ)/√(σ^2+ε), then applies learnable γ and β to restore representational power.
- For convolutional tensors (N,C,H,W), μ,σ are computed per channel across (N,H,W) and broadcast back; ε avoids division by zero.
- Running averages (momentum) provide stable statistics at inference.

##### Mini derivation: BatchNorm per‑channel statistics

For X ∈ R^{N×C×H×W}, per‑channel mean μ*c = (1/(N·H·W)) ∑*{n,h,w} X*{n,c,h,w}; variance σ_c^2 analogously.
Normalize: X̂*{n,c,h,w} = (X*{n,c,h,w} − μ_c)/√(σ_c^2+ε). Then scale/shift: Y*{n,c,h,w} = γ*c X̂*{n,c,h,w} + β_c.

---

## 5) Numerical Stability

- What we have now
  - Direct `exp`, `log`, and `softplus` without stable branches; various ad‑hoc `clip`s.
- What we will change
  - Sigmoid: stable evaluation for large |x| (avoid overflow/underflow).
  - Softplus: compute via `log1p(exp(…))` with branch for `x < 0`.
  - Losses: use `log` of clipped softmax probabilities only where needed; prefer stable softmax already implemented.
  - Consistent small `eps` usage where divisions or roots occur.
- Fundamentals
  - Stable primitives reduce NaNs/Inf and make gradients reliable across input ranges.

#### Core basics

- Numerical issues arise from overflow/underflow in exp/log and division by small numbers.
- Stable sigmoid uses piecewise definitions to avoid exp(large) overflow. Softplus uses log1p/exp with branching for negative inputs. Small ε terms stabilize divisions and square roots.
- Stable primitives reduce NaNs/Inf and make training reproducible.

---

## 6) Parameter Initialization

- What we have now
  - Dense/Conv2D use a uniform range based on input size; not activation‑aware.
- What we will change
  - Provide initializers and sensible defaults:
    - ReLU/LeakyReLU/ELU: He/Kaiming (normal or uniform)
    - Tanh/Sigmoid/Linear: Xavier/Glorot
    - SELU: recommend LeCun normal (documented usage) and AlphaDropout if added later
  - Keep current behavior available; default based on downstream activation when inferable, or layer parameter.
- Fundamentals
  - Proper variance scaling preserves signal through depth (Glorot & Bengio, 2010; He et al., 2015).

#### Core basics

- Initialization sets the variance of signals entering each layer. If too small/large, gradients vanish/explode.
- Xavier/Glorot preserves variance for tanh/sigmoid; He/Kaiming preserves variance for ReLU‑like activations.
- Matching initializer to activation keeps signal and gradients in healthy ranges at the start of training.

##### Mini derivation: initializer variance

Let fan_in be number of input units, fan_out output units. Xavier aims Var[w] ≈ 2/(fan_in+fan_out) for tanh.
He initialization for ReLU aims Var[w] ≈ 2/fan_in to keep activations’ variance roughly constant across layers.

---

## 7) Utility Bug Fixes (Small, High Impact)

- `Plot.plot_regression` color key
  - Now: uses `s["color"]` inside lines loop (bug)
  - Change: use `l["color"]` for line color
- `k_fold_cross_validation_sets` leftovers
  - Now: `np.append` return values are not assigned back
  - Change: assign results back to the last train split
- `standardize`
  - Now: mutates input array in place unintentionally
  - Change: explicitly copy before modification

#### Core basics

- Plot color bug: using the wrong variable indexes the wrong color field.
- `np.append` returns a new array; not assigning it means changes are lost.
- Avoiding in‑place mutation in `standardize` prevents surprising side effects on callers’ arrays.

---

## 8) Testing Plan

- Gradient checks
  - Compare analytical backprop for Dense, Conv2D, BatchNorm, activations against finite differences on tiny inputs
- Optimizer tests
  - Adam bias correction numerics for steps 1–3; convergence on quadratic bowl
- Loss correctness
  - `CategoricalCrossEntropy` vs closed‑form; `BinaryCrossEntropy` for binary tasks
- Determinism
  - Seed control yields repeatable training curves within tolerance

#### Core basics

- Gradient checking compares analytical gradients to numerical estimates via finite differences: (f(θ+ε)−f(θ−ε))/(2ε).
- Choose small ε (e.g., 1e−5) and compare relative error; this validates backprop implementations.
- Simple convex test problems (quadratic bowls) help verify optimizer behavior.

---

## 9) Documentation & Ergonomics

- Docstrings for deep_learning modules with shapes, equations, and references
- Example updates
  - CNN uses `CategoricalCrossEntropy`
  - Set random seeds for reproducibility
- Optional callbacks (future, non‑breaking)
  - EarlyStopping, ModelCheckpoint, LearningRateScheduler

#### Core basics

- Clear docstrings with shapes/equations reduce cognitive load and errors.
- Seeded examples enable reproducibility for learners comparing runs.
- Lightweight callbacks (early stopping, LR scheduling) teach standard training hygiene without obscuring fundamentals.

---

## 10) Roadmap (Small PRs)

- PR 1: Losses + Adam
  - Add `CategoricalCrossEntropy` and `BinaryCrossEntropy`
  - Fix Adam timestep bias correction
  - Update examples; add unit tests
- PR 2: Stability + Small Bugs
  - Stable sigmoid/softplus; BatchNorm eps/axes; inverted Dropout
  - Fix plotting, k‑fold leftovers, standardize copy; tests
- PR 3: Initializers + Docs
  - He/Glorot initializers; defaults by activation
  - Docstrings and a short “math notes” section per layer/loss/optimizer

---

## References (Foundational)

- Goodfellow, Bengio, Courville. Deep Learning (2016)
- Kingma & Ba. Adam: A Method for Stochastic Optimization (2015)
- Ioffe & Szegedy. Batch Normalization (2015)
- Glorot & Bengio. Understanding the difficulty of training deep feedforward neural networks (2010)
- He et al. Delving Deep into Rectifiers (2015)
- Loshchilov & Hutter. Decoupled Weight Decay Regularization (AdamW) (2019)
- Sutskever et al. On the importance of initialization and momentum in deep learning (2013)
