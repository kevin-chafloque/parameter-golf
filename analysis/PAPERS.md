# Research Papers & References for Parameter Golf

Papers and resources organized by technique family. Focus is on methods relevant to training the best language model under extreme constraints: 16MB artifact, 10 min on 8×H100, scored by bits-per-byte.

---

## 1. Quantization

These are the most directly impactful papers — quantization is the primary lever for fitting more model into 16MB.

### Core Methods (Used on Leaderboard)

**GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers**
Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh (2022, ICLR 2023)
arXiv: https://arxiv.org/abs/2210.17323
_The core quantization method on the leaderboard. Column-by-column Hessian-based rounding to 3-4 bits. The current SOTA uses "full Hessian GPTQ" with AR self-generated calibration data._

**Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning**
Elias Frantar, Dan Alistarh (2022, NeurIPS 2022)
arXiv: https://arxiv.org/abs/2208.11580
_Theoretical foundation behind GPTQ. Extends Optimal Brain Surgeon to weight quantization._

**EfficientQAT: Efficient Quantization-Aware Training for Large Language Models**
Mengzhao Chen, Wenqi Shao, Peng Xu, Ping Luo et al. (2024)
arXiv: https://arxiv.org/abs/2407.11062
_Two-phase QAT approach. Multiple leaderboard entries use QAT at various points during training._

### Activation-Aware & Mixed-Precision

**AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration**
Ji Lin, Jiaming Tang, Song Han et al. (2023, MLSys 2024 Best Paper)
arXiv: https://arxiv.org/abs/2306.00978
_Protecting 1% of salient channels dramatically reduces quantization error. Complementary to per-row scaling._

**HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision**
Zhen Dong, Zhewei Yao, Amir Gholami, Kurt Keutzer (2019, ICCV 2019)
arXiv: https://arxiv.org/abs/1905.03696
_Uses Hessian eigenvalues to auto-assign bit-widths per layer. Theoretical basis for INT8/6/5 mixed-precision on the leaderboard._

**SqueezeLLM: Dense-and-Sparse Quantization**
Sehoon Kim, Coleman Hooper, Amir Gholami, Kurt Keutzer (2023, ICML 2024)
arXiv: https://arxiv.org/abs/2306.07629
_Non-uniform quantization to 3-bit. Isolates outliers into sparse format._

**SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression**
Tim Dettmers, Ruslan Svirschevski, Dan Alistarh et al. (2023, ICLR 2024)
arXiv: https://arxiv.org/abs/2306.03078
_Isolates outlier weights in higher precision, compresses rest to 3-4 bits._

### Extreme Sub-4-bit

**QuIP: 2-Bit Quantization of Large Language Models With Guarantees**
Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, Christopher De Sa (2023)
arXiv: https://arxiv.org/abs/2307.13304
_First viable 2-bit method. Uses random orthogonal rotations to make weights "incoherent" before rounding._

**QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks**
Albert Tseng, Jerry Chee, Volodymyr Kuleshov, Christopher De Sa (2024, ICML 2024)
arXiv: https://arxiv.org/abs/2402.04396
_Fast Hadamard transforms + E8 lattice codebooks. SOTA at 2-4 bits per weight._

**AQLM: Extreme Compression of Large Language Models via Additive Quantization**
Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Dan Alistarh et al. (2024, ICML 2024)
arXiv: https://arxiv.org/abs/2401.06118
_Multi-codebook additive quantization. Pareto-optimal in the sub-3-bit regime._

### Binary & Ternary

**BitNet: Scaling 1-bit Transformers for Large Language Models**
Hongyu Wang, Shuming Ma, Furu Wei (Microsoft, 2023)
arXiv: https://arxiv.org/abs/2310.11453
_1-bit weight training from scratch using BitLinear. Directly relevant to the binary quantization leaderboard entry._

**The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (BitNet b1.58)**
Shuming Ma, Hongyu Wang, Furu Wei (Microsoft, 2024)
arXiv: https://arxiv.org/abs/2402.17764
_Ternary {-1, 0, 1} matches FP16 quality. 1.58 bits/param → a 750K-param model fits in ~150KB of weights._

**Ternary Weight Networks**
Fengfu Li, Bin Liu, Bo Zhang (2016)
arXiv: https://arxiv.org/abs/1605.04711
_Original ternary weight scheme with per-layer scaling factors._

**Trained Ternary Quantization**
Chenzhuo Zhu, Song Han, William Dally (2016, ICLR 2017)
arXiv: https://arxiv.org/abs/1612.01064
_Learns ternary scaling factors during training. Showed ternary can outperform full-precision on some tasks._

---

## 2. Optimizers & Training

### Muon & Spectral Methods

**Muon: An Optimizer for Hidden Layers (blog post)**
Keller Jordan (2024)
Blog: https://kellerjordan.github.io/posts/muon/
GitHub: https://github.com/KellerJordan/modded-nanogpt
_The optimizer used by every leaderboard entry. Orthogonalizes gradients via Newton-Schulz iteration before applying them as updates to matrix-shaped parameters._

**Shampoo: Preconditioned Stochastic Tensor Optimization**
Vineet Gupta, Tomer Koren, Yoram Singer (2018, ICML 2018)
arXiv: https://arxiv.org/abs/1802.09568
_Kronecker-factored preconditioner for tensor parameters. Muon can be viewed as a simplified, faster variant._

**Scalable Second Order Optimization for Deep Learning (Distributed Shampoo)**
Rohan Anil, Vineet Gupta, Tomer Koren, Yoram Singer (2020)
arXiv: https://arxiv.org/abs/2002.09018
_Distributed version of Shampoo, practical at scale._

**SOAP: Improving and Stabilizing Shampoo using Adam**
Nikhil Vyas, Depen Morwani, Rosie Zhao, Sham Kakade et al. (2024)
arXiv: https://arxiv.org/abs/2409.11321
_Bridges Shampoo and Adam. Alternative to Muon for spectral preconditioning._

### Other Optimizers

**Lion: Adversarial-Discovered Optimization**
Xiangning Chen, Chen Liang, Da Huang, Quoc Le et al. (2023, ICML 2024)
arXiv: https://arxiv.org/abs/2302.06675
_Sign-based optimizer discovered via program search. Lower memory than Adam._

**Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training**
Hong Liu, Zhiyuan Li, David Hall, Percy Liang, Tengyu Ma (2023)
arXiv: https://arxiv.org/abs/2305.14342
_Lightweight second-order optimizer using diagonal Hessian estimates. 2x faster convergence than Adam._

**Schedule-Free Learning**
Aaron Defazio, Xingyu Yang, Harsh Mehta, Konstantin Mishchenko et al. (2024)
arXiv: https://arxiv.org/abs/2405.15682
_Eliminates LR schedule entirely. Competitive with cosine schedules without tuning warmdown._

### Weight Averaging

**Averaging Weights Leads to Wider Optima and Better Generalization (SWA)**
Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Andrew Gordon Wilson (2018, UAI 2018)
arXiv: https://arxiv.org/abs/1803.05407
_Stochastic Weight Averaging. Multiple leaderboard entries use SWA in the final training steps._

**Model soups: averaging weights of multiple fine-tuned models improves accuracy**
Mitchell Wortsman, Gabriel Ilharco, Ludwig Schmidt et al. (2022, ICML 2022)
arXiv: https://arxiv.org/abs/2204.03044
_Averaging checkpoints from different runs. Could combine with multi-seed runs._

---

## 3. Architecture

### Attention Variants

**GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints**
Joshua Ainslie, James Lee-Thorp, Michal de Jong, Yinfei Yang (Google, 2023)
arXiv: https://arxiv.org/abs/2305.13245
_Grouped Query Attention. The baseline uses 8 query / 4 KV heads (2:1 compression)._

**RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)**
Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha (2021)
arXiv: https://arxiv.org/abs/2104.09864
_Rotary position embeddings. Used universally on the leaderboard. SOTA uses partial RoPE (16/64 dims)._

**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**
Tri Dao, Daniel Y. Fu, Stefano Ermon, Christopher Re (2022, NeurIPS 2022)
arXiv: https://arxiv.org/abs/2205.14135

**FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning**
Tri Dao (2023)
arXiv: https://arxiv.org/abs/2307.08691

**FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision**
Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Tri Dao (2024)
arXiv: https://arxiv.org/abs/2407.08691
_FA3 with Hopper-specific kernels. Used by top leaderboard entries for speed on H100s._

### Normalization & Activations

**Root Mean Square Layer Normalization (RMSNorm)**
Biao Zhang, Rico Sennrich (2019, NeurIPS 2019)
arXiv: https://arxiv.org/abs/1910.07467
_Simpler and faster than LayerNorm. Used in the baseline and all submissions._

**Primer: Searching for Efficient Transformers for Language Modeling**
David So, Wojciech Manke, Hanxiao Liu, Zihang Dai, Noam Shazeer, Quoc Le (2021)
arXiv: https://arxiv.org/abs/2109.08668
_Introduced squared ReLU (ReLU²) activation. The baseline MLP uses this. SOTA uses LeakyReLU(0.5)²._

### Depth & Recurrence

**Universal Transformers**
Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Lukasz Kaiser (2018, ICLR 2019)
arXiv: https://arxiv.org/abs/1807.03819
_Weight-sharing across layers for depth recurrence. Still on the competition's "wanted" list._

**U-Net: Convolutional Networks for Biomedical Image Segmentation**
Olaf Ronneberger, Philipp Fischer, Thomas Brox (2015)
arXiv: https://arxiv.org/abs/1505.04597
_The skip-connection pattern used in the GPT model: encoder layers store skips, decoder layers reuse them in reverse._

### Alternative Architectures

**Mamba: Linear-Time Sequence Modeling with Selective State Spaces**
Albert Gu, Tri Dao (2023)
arXiv: https://arxiv.org/abs/2312.00752
_State space model with linear-time inference. On the competition's "wanted" list as an unexplored direction._

**Hungry Hungry Hippos (H3): Towards Language Modeling with State Space Models**
Daniel Y. Fu, Tri Dao, Khaled K. Saab, Christopher Re et al. (2022)
arXiv: https://arxiv.org/abs/2212.14052
_Hybrid SSM + attention architecture. Could work under parameter constraints._

**Hyena Hierarchy: Towards Larger Convolutional Language Models**
Michael Poli, Stefano Massaroli, Eric Nguyen, Tri Dao et al. (2023)
arXiv: https://arxiv.org/abs/2302.10866
_Sub-quadratic attention alternative via long convolutions._

**RWKV: Reinventing RNNs for the Transformer Era**
Bo Peng et al. (2023)
arXiv: https://arxiv.org/abs/2305.13048
_Linear attention RNN. Constant memory inference could enable much longer eval contexts._

### Test-Time Training

**Test-Time Training with Self-Supervision for Generalization under Distribution Shifts**
Yu Sun, Xiaolong Wang, Zhuang Liu, John Miller, Alexei Efros, Moritz Hardt (2020, ICML 2020)
arXiv: https://arxiv.org/abs/1909.13231
_The foundational TTT paper. Leaderboard uses LoRA-based TTT on already-evaluated tokens._

**Learning to (Learn at Test Time): RNNs with Expressive Hidden States (TTT layers)**
Yu Sun, Xinhao Li, Karan Dalal, Chloe Hsu, Sanmi Koyejo et al. (2024)
arXiv: https://arxiv.org/abs/2407.04620
_TTT as a layer within the model. On the competition's "wanted" list._

### Byte-Level & Tokenization

**Byte Latent Transformer: Patches Scale Better Than Tokens**
Artidoro Pagnoni, Ram Pasunuru, Pedro Rodriguez, Luke Zettlemoyer et al. (Meta, 2024)
arXiv: https://arxiv.org/abs/2412.09871
_Byte-level model with dynamic patching. Could eliminate tokenizer overhead entirely._

**MegaByte: Predicting Million-Byte Sequences with Multiscale Transformers**
Lili Yu, Daniel Simig, Colin Flaherty, Mike Lewis et al. (Meta, 2023)
arXiv: https://arxiv.org/abs/2305.07185
_Hierarchical byte-level model. Relevant for tokenizer-agnostic BPB optimization._

---

## 4. Scaling Laws & Compression Theory

**Scaling Laws for Neural Language Models**
Jared Kaplan, Sam McCandlish, Tom Henighan, Tom Brown et al. (OpenAI, 2020)
arXiv: https://arxiv.org/abs/2001.08361
_The L(N) curve that Parameter Golf optimizes. Understanding where you are on this curve informs architecture choices._

**Training Compute-Optimal Large Language Models (Chinchilla)**
Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch et al. (DeepMind, 2022)
arXiv: https://arxiv.org/abs/2203.15556
_Optimal data/param tradeoff. Under the competition's constraints (unlimited data, fixed params), you want to massively overtrain._

**Textbooks Are All You Need (Phi-1)**
Surya Gunasekar, Yi Zhang, Jyoti Aneja et al. (Microsoft, 2023)
arXiv: https://arxiv.org/abs/2306.11644
_High-quality data selection dramatically improves small model quality. Relevant since competition uses FineWeb._

### Pruning & Sparsity

**The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks**
Jonathan Frankle, Michael Carlin (2018, ICLR 2019)
arXiv: https://arxiv.org/abs/1803.03635
_Sparse subnetworks can match dense performance. Could combine with quantization for extreme compression._

**Wanda: A Simple and Effective Pruning Approach for Large Language Models**
Mingjie Sun, Zhuang Liu, Anna Bair, J. Zico Kolter (2023)
arXiv: https://arxiv.org/abs/2306.11695
_Pruning by weight magnitude × input activation norm. Simple, no retraining needed._

**SparseGPT: Massive Language Models Can be Accurately Pruned in One-Shot**
Elias Frantar, Dan Alistarh (2023, ICML 2023)
arXiv: https://arxiv.org/abs/2301.00774
_From the same group as GPTQ. One-shot pruning to 50-60% sparsity with minimal loss._

### Low-Rank Methods

**LoRA: Low-Rank Adaptation of Large Language Models**
Edward J. Hu, Yelong Shen, Phillip Wallis et al. (2021)
arXiv: https://arxiv.org/abs/2106.09685
_Low-rank weight updates. Used in the leaderboard's TTT submission (LoRA adapters at test time)._

**GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection**
Jiawei Zhao, Zhenyu Zhang, Beidi Chen et al. (2024)
arXiv: https://arxiv.org/abs/2403.03507
_Projects gradients to low-rank subspace. Could reduce optimizer memory to fit more params._

---

## 5. Competition-Specific Resources

**modded-nanogpt (GitHub)**
Keller Jordan et al.
GitHub: https://github.com/KellerJordan/modded-nanogpt
_The direct ancestor of this competition's baseline. Speed-running NanoGPT to 3.28 val loss._

**Parameter Golf competition repo**
OpenAI
GitHub: https://github.com/openai/parameter-golf
_The competition itself. Records folder contains detailed write-ups of every leaderboard entry._

**NanoGPT Slowrun**
GitHub: https://github.com/qlabs-eng/slowrun
_Sister challenge optimizing L(D) — lowest loss given constrained dataset. Shares architectural ideas._

**OpenAI Discord — #parameter-golf-discussions**
_Active community discussion of techniques. Requires Discord access._

---

## 6. Unexplored Directions (from competition's "wanted" list)

These are explicitly called out in the README as ideas the organizers want to see:

| Idea | Relevant Papers |
|------|----------------|
| JEPA | I-JEPA (Assran et al., arXiv:2301.08243) |
| Text diffusion | MDLM (Sahoo et al., arXiv:2406.07524), SEDD (Lou et al., arXiv:2310.16834) |
| Universal transformer | See Dehghani et al. above |
| Megakernels | ThunderKittens (Spector & Re, arXiv:2404.05197) |
| State-space models | See Mamba, H3, Hyena above |
| Learning adapters on random linear maps | Reservoir computing / echo state network literature |

---

## Reading Priority

If short on time, read these first — they have the highest direct impact on leaderboard performance:

1. **GPTQ** (arXiv:2210.17323) — current quantization method of choice
2. **QuIP#** (arXiv:2402.04396) — could push beyond INT6 to 2-4 bit
3. **BitNet b1.58** (arXiv:2402.17764) — the ternary approach, already on leaderboard
4. **Muon blog** (kellerjordan.github.io) — understand the optimizer everyone uses
5. **Scaling Laws** (arXiv:2001.08361) — understand where you are on L(N)
6. **FlashAttention-3** (arXiv:2407.08691) — speed on H100 matters for fitting more steps in 10 min
7. **Schedule-Free** (arXiv:2405.15682) — could replace warmdown tuning entirely
8. **Byte Latent Transformer** (arXiv:2412.09871) — potential breakthrough for BPB metric
