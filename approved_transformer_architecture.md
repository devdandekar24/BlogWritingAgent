# APPROVED: Transformer Architecture

## What a Transformer Is – High‑Level Overview

Transformers are built from an **encoder‑decoder stack** of identical layers.  
Unlike recurrent networks, which process tokens sequentially and maintain a hidden state that evolves over time, each Transformer layer sees the entire sequence at once. The encoder reads the source tokens, producing contextualized representations; the decoder attends both to its own previous outputs (masked self‑attention) and to the encoder’s final states, enabling parallel computation and easier scaling.

The architecture rests on three pillars:

- **Multi‑head self‑attention** – splits the representation space into several heads, each learning different pairwise token relationships in a single pass.  
- **Position‑wise feed‑forward layers** – apply the same two‑layer MLP to every position, adding non‑linearity after attention.  
- **Residual connections & layer‑norm** – shortcut the input of each sub‑module to the output, stabilizing gradients and allowing deeper stacks.

**Token embeddings** convert discrete symbols into dense vectors. These embeddings are injected at the bottom of the stack and are **shared** across all layers, so every layer works with the same base representation while the attention and feed‑forward modules progressively refine it.

Typical pipeline:  
1. **Tokenization** – split raw text into sub‑word tokens.  
2. **Embedding lookup** – map tokens to vectors (adding positional encodings).  
3. **Pass through encoder‑decoder stack** – repeated attention, feed‑forward, and residual blocks.  
4. **Linear projection + softmax** – produce logits over the target vocabulary for each output position.


```mermaid
graph TD
  A[Input Tokens] --> B[Embedding Layer]
  B --> C[Positional Encoding]
  C --> D[Encoder Layer 1]
  D --> E[Encoder Layer 2]
  E --> F[Encoder Layer N]
  F --> G[Output Layer]
  subgraph Encoder
    D --> H[Self‑Attention]
    H --> I[Feed‑Forward]
  end
```
*Figure 1: High‑Level Transformer Architecture*

## Self‑Attention Mechanics and a Minimal Code Sketch

The core of a Transformer block is **scaled dot‑product attention**. Given a single input tensor **X** ∈ ℝ^{L×D} (L = sequence length, D = model dimension), we first project it into the three required spaces:

* **Query** Q = X W_Q  
* **Key** K   = X W_K  
* **Value** V = X W_V  

where W_Q, W_K, W_V ∈ ℝ^{D×d_k} are learnable weight matrices and d_k is the dimensionality of each head (often d_k = D / h for h heads). All three projections are obtained from the same input tensor, satisfying the first bullet.

Next we compute raw attention scores by taking the dot product of queries with keys:

\[
S = \frac{Q K^{\top}}{\sqrt{d_k}}
\]

The denominator **1/√d_k** is the scaling factor that prevents the softmax from saturating when d_k grows large. Applying the softmax row‑wise yields the attention weight matrix **A**:

\[
A = \text{softmax}(S)
\]

Each row of **A** now contains a probability distribution over the L positions, fulfilling the second bullet.

Finally, we obtain the context vectors by weighting the values with these attention scores:

\[
\text{Context} = A V
\]

The result has shape L×d_k and can be concatenated across heads or passed to subsequent layers, completing the third bullet.

Below is a compact implementation in **PyTorch** (the NumPy version is analogous). The function returns the context matrix and the raw attention weights, making it straightforward to unit‑test each component.

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(x, w_q, w_k, w_v):
    """
    x : Tensor of shape (L, D)
    w_q, w_k, w_v : weight matrices of shape (D, d_k)
    Returns:
        context : (L, d_k)
        attn_weights : (L, L)
    """

```mermaid
graph TD
  subgraph Inputs
    Q[Query] --> K[Key]
    K --> V[Value]
  end
  Q --> D[Dot Product]
  K --> D
  V --> D
  D --> S[Softmax]
  S --> W[Weighted Sum]
  W --> O[Attention Output]
```
*Figure 2: Self‑Attention Mechanics*

    # 1. Linear projections
    Q = x @ w_q          # (L, d_k)
    K = x @ w_k          # (L, d_k)
    V = x @ w_v          # (L, d_k)

    # 2. Scaled dot‑product
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # (L, L)

    # 3. Softmax to obtain attention weights
    attn_weights = F.softmax(scores, dim=-1)           # (L, L)

    # 4. Weighted sum of values
    context = attn_weights @ V                         # (L, d_k)

    return context, attn_weights
```

A simple unit test can feed a deterministic `x` and identity weight matrices, then verify that `attn_weights` is a proper stochastic matrix (rows sum to 1) and that `context` matches the expected linear combination of `V`. This self‑contained snippet captures the full attention pipeline described above.

## Positional Encoding – Giving Order to Tokens

Transformers process tokens in parallel, so they need an explicit signal to distinguish positions. The classic **absolute sinusoidal encoding** (Vaswani et al., 2017) is a fixed, deterministic function of the token index, while **learned positional embeddings** treat each position as a trainable vector, similar to word embeddings. Fixed sinusoids guarantee a consistent representation across all sequence lengths, whereas learned embeddings can capture dataset‑specific ordering patterns but are limited to the maximum length seen during training.

The sinusoidal scheme defines each dimension \(i\) of the positional vector \(p_{pos,i}\) as  

\[
p_{pos,2k} = \sin\!\left(\frac{pos}{10000^{2k/d}}\right),\qquad
p_{pos,2k+1} = \cos\!\left(\frac{pos}{10000^{2k/d}}\right),
\]

where \(pos\) is the token index, \(k\) the dimension index, and \(d\) the model dimension. Because the frequencies form a geometric progression, any linear combination of sinusoids can be extrapolated to positions beyond the training horizon, allowing the model to handle longer inputs without re‑training.

Modern large‑scale models often replace pure absolute encodings with **rotary positional embeddings (RoPE)** or **relative‑bias schemes**. RoPE rotates query and key vectors by an angle proportional to their relative distance, preserving inner‑product structure and enabling seamless length generalization. Relative‑bias methods (e.g., T5’s bias matrix) inject a learned offset that depends only on the distance between tokens, improving attention bias for long‑range dependencies.

A quick way to combine embeddings is:

```python
# token_embeddings: (seq_len, d)
# pos_encodings:   (seq_len, d)  # either sinusoidal or learned
inputs = token_embeddings + pos_encodings
```

The element‑wise sum injects positional information while keeping the token representation unchanged.

## Multi‑Head Attention and Scaling Strategies

The multi‑head attention block begins by projecting the input tensor **X** (shape *L × d_model*) into three separate linear spaces: queries **Q**, keys **K**, and values **V**. Each projection is followed by a reshape that splits the *d_model* dimension into *h* heads, yielding tensors of shape *L × h × d_k* where *d_k = d_model / h*. This “split‑into‑heads” step is essentially a view operation; the underlying data remains contiguous, but each head now operates on its own *d_k*-dimensional subspace. After the attention scores are computed independently for each head, the resulting context vectors (still *L × h × d_k*) are concatenated along the head dimension, producing a tensor of shape *L × d_model* that is finally passed through a linear output projection.

Because each head works on a distinct subspace, it can learn to focus on different linguistic or positional patterns—one head may capture short‑range syntactic dependencies, another may attend to long‑range semantic relations, and a third might specialize in positional cues. This diversity enriches the overall representation without increasing the total parameter count beyond that of a single large head.

The choice of *h* versus *d_k* is a trade‑off. More heads (larger *h*) increase the model’s ability to attend to varied patterns but reduce the per‑head dimension, potentially limiting the expressiveness of each head. Conversely, fewer heads with larger *d_k* provide richer per‑head embeddings but may miss finer‑grained interactions. Empirically, values such as *h = 8* with *d_k = 64* (for *d_model = 512*) strike a good balance for many tasks.

Scaling to very large models demands efficient kernels. Fused implementations combine the linear projections, reshaping, and attention matrix multiplication into a single GPU kernel, reducing memory traffic. FlashAttention further accelerates the softmax‑weighted sum by streaming the attention matrix in tiles, achieving O(1) memory overhead and higher throughput. These optimizations make multi‑head attention viable even when *h* reaches dozens of heads in trillion‑parameter transformers.


```mermaid
graph TD
  A[Input] --> B[Linear Projection]
  B --> C[Split Heads]
  C --> D[Head 1]
  C --> E[Head 2]
  C --> F[Head 3]
  D --> G[Concat]
  E --> G
  F --> G
  G --> H[Linear Projection]
  H --> I[Output]
```
*Figure 3: Multi‑Head Attention Flow*

## Training Transformers: Performance and Cost Considerations

**Quadratic memory growth**  
Full‑attention computes a pairwise similarity for every token pair, giving a memory footprint of *O(N²)* where *N* is the sequence length. For a modest 512‑token input, the attention matrix occupies roughly 512 × 512 ≈ 262 K entries per head; double the length to 1 024 tokens and the matrix size quadruples to ~1 M entries, consuming four times the GPU memory. This scaling makes long‑range contexts expensive and often forces practitioners to truncate or shard sequences.

**Optimizer choice**  
| Optimizer | Typical batch‑size limit | Convergence speed* |
|-----------|------------------------|--------------------|
| AdamW     | 32 – 64 k tokens per GPU | Baseline; stable across most sizes |
| LAMB      | 128 k +  tokens per GPU | Faster when scaling to very large batches, but adds extra per‑step compute and memory for layer‑wise norm scaling |

LAMB’s ability to maintain training stability at batch sizes > 64 k can cut the number of epochs needed, but the extra per‑step overhead may offset wall‑clock gains on smaller clusters.

**Gradient checkpointing**  
Instead of storing every activation, checkpointing saves only a subset (e.g., every k layers) and recomputes the missing activations during the backward pass. This trades a ~2× increase in compute for up to a 50 % reduction in peak memory, enabling training of deeper models on the same GPU memory budget.

**Mixed‑precision & tensor‑parallelism**  
- **FP16/BF16** halves the storage per weight and activation, cutting memory bandwidth and allowing twice as many tokens per batch. Modern GPUs also provide tensor cores that execute FP16/BF16 matmuls up to 8× faster than FP32.  
- **Tensor‑parallelism** splits each transformer layer across multiple GPUs, so the per‑GPU matrix‑multiply size shrinks proportionally. Combined with mixed‑precision, this can reduce wall‑clock time by 3‑5× for large models (e.g., 70 B parameters) while keeping total GPU memory constant.

**Rule‑of‑thumb for GPU‑hour estimation**  
\[
\text{GPU‑hours} \approx \frac{\text{Model Params (B)}}{0.5} \times \frac{\text{Dataset Tokens (T)}}{10^{12}} \times \frac{1}{\text{Effective Batch Size (B)}} \times 0.8
\]

- *Model Params (B)*: billions of parameters.  
- *Dataset Tokens (T)*: total token count.  
- *Effective Batch Size*: batch size after gradient accumulation.  
- The factor 0.8 accounts for mixed‑precision speed‑up on modern GPUs.

Using this estimate, a 6 B‑parameter model trained on 500 B tokens with an effective batch size of 2 k would require roughly (6/0.5) × (500/1000) × (1/2) × 0.8 ≈ 2.4 k GPU‑hours, guiding budgeting and hardware selection.

## Edge Cases and Failure Modes in Transformer Deployments

When transformers move from research notebooks to production services, subtle bugs and numerical quirks can surface. Below are the most common pitfalls and practical mitigations.

- **Attention‑mask leakage**  
  Padding tokens are usually masked with a binary matrix (`0` for pad, `1` for real tokens). A common implementation error is to apply the mask *after* the softmax, allowing the padded positions to contribute to the denominator. This lets information from padded tokens bleed into the attention scores, corrupting downstream predictions. Fixes:  
  1. Add the mask (e.g., `-1e9` for pads) **before** the softmax.  
  2. Verify that the mask shape matches the attention matrix and that the masked values are excluded from the probability mass.

- **Positional capacity overflow**  
  Models are trained with a fixed maximum sequence length (e.g., 512 tokens). Supplying longer inputs forces the positional embeddings to wrap or be truncated, leading to degraded performance. Mitigation strategies:  
  * Truncate to the maximum length, preserving the most informative segment (often the tail for language generation).  
  * Use a sliding window with overlap and aggregate results.  
  * Switch to a model with learned rotary or relative positional encodings that generalize beyond the original limit.

- **Softmax numerical instability**  
  Very long sequences can produce large logits, causing overflow or underflow in the softmax. The standard remedy is the **log‑sum‑exp** trick: subtract the maximum logit from each entry before exponentiation (`exp(x_i - max(x))`). This stabilizes the computation without altering the resulting distribution.

- **Token‑embedding drift**  
  Fine‑tuning on a domain containing many out‑of‑vocabulary (OOV) terms can push the embedding space away from its pre‑trained geometry, especially if new tokens are randomly initialized. Countermeasures include:  
  * Freeze the original embedding matrix and only learn a small adapter for OOV tokens.  
  * Initialize OOV embeddings with the average of nearby token vectors.  
  * Periodically re‑anchor embeddings by mixing a small proportion of the original weights.

- **Degenerate attention distributions**  
  Occasionally the attention scores collapse to all‑zero (or uniform) weights, indicating a broken mask or vanishing gradients. Detect this by checking the entropy of the attention matrix; near‑zero entropy flags a problem. Handling steps:  
  * Insert a sanity‑check after the softmax that raises an alert if the max weight < ε.  
  * Fall back to a uniform distribution or reuse the previous valid attention map until the issue is resolved.

## Debugging and Observability Tips for Transformer Models

Transformer training can be opaque, but a disciplined observability workflow makes failures easier to locate and fix. Below are concrete practices you can integrate into any PyTorch or TensorFlow pipeline.

- **Visualize attention patterns.** Tools such as **bertviz** render the attention matrix for each head and layer, letting you spot heads that consistently attend to padding tokens or irrelevant positions. Unexpected uniformity or sharp spikes often indicate a mis‑wired mask or an issue in the positional encoding.

- **Profile GPU memory.** Use **Nsight Systems** (or the built‑in profiler in your framework) to capture allocation timelines. Hidden spikes usually stem from large intermediate tensors—e.g., storing full attention scores for long sequences—or from inadvertent duplication of model copies during checkpointing. Identifying the exact kernel responsible helps you trim sequence length, enable flash‑attention, or adjust `torch.cuda.empty_cache()` calls.

- **Log per‑layer activation statistics.** Record the mean and variance of activations after each forward pass (or every few steps). A sudden rise in variance signals exploding signals; a collapse toward zero points to vanishing activations. Plotting these metrics over time gives an early warning before loss diverges.

- **Apply gradient‑norm clipping and monitor its effect.** Clip gradients (e.g., `torch.nn.utils.clip_grad_norm_`) to a sensible threshold (often 1.0–5.0). Track the unclipped versus clipped norm to verify that clipping is actually engaged and not masking a deeper instability.

- **Unit‑test custom attention kernels.** When you replace the reference implementation with a fused or CUDA‑accelerated kernel, write tests that feed identical inputs to both versions and compare outputs element‑wise within a tight tolerance. This catches indexing bugs, precision loss, or incorrect handling of causal masks before they corrupt large‑scale training runs.

By weaving these checks into your development loop, you gain a clear, quantitative view of model health and can intervene before small glitches become costly training failures.
