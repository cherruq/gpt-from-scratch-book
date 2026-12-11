# 完整训练项目与资源预算

## 学习目标

从命令行控制训练、保存、恢复与生成，读取实验预算，比较快速配置与较大配置。

## 前置知识

**书内。** [[28#parameter-count|第 28 章的参数计数]]、[[29|第 29 章的数据划分和分词]]、[[30|第 30 章的训练 CLI 与检查点]]、[[32#evaluation|第 32 章的 NLL 与困惑度]]、[[33|第 33 章的 PyTorch 运行环境]]。

**书外。** 跟做日志实验时，能用 shell 的 <code>&gt;</code> 将标准输出写到独立文件，再查看首行。搜索关键词 <code>shell 标准输出重定向</code>、<code>head -n 1</code>。

## 本章在 GPT 中的位置

训练项目将纯模型与 IO、环境、设备和指标隔开。相同数据格式支持两份实现，便于迁移权重及复查差异。

## 配置到日志

训练配置包含词表拟合方式、最大上下文、隐藏宽度、头数、扩维、层数、batch、总步数、学习率和种子。默认 CPU 可运行。每条 JSON 日志包含步号和验证目标计数，可将训练批值与固定验证曲线关联。PyTorch 支持指定设备、dtype、是否启用 SDPA；若需 CUDA 按设备安装兼容的 PyTorch 发行包并设 `--device cuda`，此项目的实测表使用 CPU。

快速配置 \(C=16,H=4,L=2,T=16,F=48\)，由训练集拟合的实际词表 \(V=124\)。用 [[28#parameter-count]] 手算 Token 表 1984、位置表 256。每块两组 Norm 64、MHA 1088、FFN \(2\cdot16\cdot48+48+16=1600\)；最终 Norm 32。总数为 \(1984+256+2\cdot2752+32=7776\)。

较大配置 \(C=128,H=4,L=4,T=128,F=512,V=124\)，共 825600 参数。仅 float32 权重是 \(825600\cdot4=3302400\) 字节，约 3.15 MiB。若再存同规模梯度和 AdamW 的两阶状态，至少约 12.60 MiB，未包括激活、框架分配和临时缓冲。训练每步有 \(B T=512\) 个目标，150 步一共 76800 个训练目标，重复采样会产生重复监督。

## Python 实验

M7，先按 README 装 PyTorch。150 步的原始 CLI 运行在 i7-10700 单 Torch 线程上用 9.23 秒（含进程启动和验证）。本节另以同一较大配置连续与分段运行至第 180 步，每次验证包含 1024 个目标。[[32|第 32 章]] 的快速配置使用不同上下文和目标，解读两组 PPL 时要保留各自分母。

### 1. 固定配置并保存初训日志

在相同语料和分词表上设定 CPU、float32、单线程、种子 42、SDPA。下面用两个不同文件记录检查点。<code>--steps</code> 指总更新步数，两条路径的预算均为 \(180\times512=92160\) 个训练目标。<code>fit</code> 每隔 50 步和最后一步保存状态。

~~~bash
mkdir -p runs
python -m src.torch_gpt.train fit --config configs/larger.json \
    --checkpoint runs/continuous.pt --steps 180 --sdpa > runs/continuous.jsonl
python -m src.torch_gpt.train fit --config configs/larger.json \
    --checkpoint runs/split.pt --steps 150 --sdpa > runs/split-first.jsonl
~~~

### 2. 区分同一步的两行日志

| 更新步 | 训练批 NLL（更新前） | 裁剪前梯度范数 | 验证 NLL（更新后） | 验证 PPL |
| --- | ---: | ---: | ---: | ---: |
| 0 | — | — | 4.823093 | 124.349101 |
| 50 | 0.519505 | 0.768363 | 0.528268 | 1.695991 |
| 100 | 0.130513 | 0.214615 | 0.169315 | 1.184494 |
| 150 | 0.120043 | 0.222969 | 0.130344 | 1.139220 |
| 180 | 0.094291 | 0.180534 | 0.121741 | 1.129462 |

更新步 150 的 <code>train_batch_nll</code> 来自第 150 次更新前、这一步采到的 512 个训练目标。<code>gradient_norm</code> 也是这一步的值，表示裁剪前的全局范数；0.222969 小于阈值 1。下一行 <code>validation_nll</code> 则来自更新后的参数，在固定的 1024 个验证目标上聚合。用未四舍五入的 NLL 计算 \(e^{0.130344145}\approx1.139220\)。同一步的两种 NLL 既使用不同数据，测量时刻也不同。判断验证趋势应连接验证列。

### 3. 恢复后先读第一行

~~~bash
python -m src.torch_gpt.train fit --config configs/larger.json \
    --checkpoint runs/split.pt --steps 180 --sdpa --resume > runs/split-resume.jsonl
head -n 1 runs/split-resume.jsonl
~~~

~~~json
{"step": 150, "validation_nll": 0.13034414499998093, "validation_ppl": 1.1392203728653307, "parameters": 825600, "validation_tokens": 1024}
~~~

首行重新评估已保存的第 150 步，五个字段都与初训的最后一行一致。下一次更新是第 151 步，恢复保存的 PCG64 状态后，下一批窗口索引为 \([759,959,910,165]\)。配置每 50 步才写训练日志，第 151 步已经执行，下一条训练日志出现在指定终点 180。合并两份日志时，保留一份第 150 步验证，再按原顺序接续训记录。

### 4. 逐项核对两条路径的状态

~~~bash
python -m examples.torch_resume_lab
python -m examples.torch_resume_lab --config configs/quick.json --split-step 2 --final-step 3 --skip-generation
~~~

脚本分别跑连续训练和分段训练，从各自的文件加载最终状态并逐项比较。两条路径的日志折叠掉重复边界后也逐行相同。下表给出默认 CPU 对照在第 180 步的结果。

| 检查点字段 | 本次核对结果 | 恢复时的作用 |
| --- | --- | --- |
| <code>parameters</code> | 全部同名张量逐元素一致 | 恢复模型参数 |
| <code>optimizer</code> | 参数组、两个 AdamW 矩张量逐项一致，每参数步号均为 180 | 继续动量与偏差修正 |
| <code>rng</code> | 窗口采样 PCG64 状态完全一致 | 继续抽取同一序列的训练批 |
| <code>tokenizer</code> | 类型和 ID 映射一致 | 保留输入及输出 ID 的含义 |
| <code>settings</code> | 形状、语料指纹、batch、学习率、dtype、SDPA 与格式版本一致 | 恢复前拒绝不匹配的配置 |
| <code>step</code> | 都是 180 | 定位下次更新和验证记录 |

比较的是加载后的状态值。相同的最终 NLL 仍可能掩盖参数、矩或随机流的差异。脚本若找到不同字段，会报告嵌套路径。实测使用同机、单 Torch 线程与 92160 个训练目标，连续 <code>fit</code> 约 10.79 秒，分段两次 <code>fit</code> 合计约 9.88 秒。计时都含验证和检查点写入，分段还含一次恢复评估，均在同一进程内测量，生成另计。单次秒数会受初始化和系统负载影响。

::source examples/torch_resume_lab.py state_compare

### 5. 用恢复后的检查点生成

~~~bash
python -m src.torch_gpt.train generate --checkpoint runs/split.pt --prompt 今早我 --top-k 8 --seed 42
~~~

生成命令加载 PyTorch 权重和保存的分词表，把权重转给 NumPy 以复用采样与 KV Cache。第 180 步实测生成「今早我走到街角，看见了冬雪。我在纸上写下地点和天气，给」。脚本默认也会执行该命令并记录生成文本，临时检查点随实验清理。源码可从 [M7-v4](downloads/M7-v4.zip) 独立复跑。

::source src/torch_gpt/train.py torch_fit

## 常见错误

- 认为配置的词表上限就是实际词表大小。
- 使用不同序列长度和有效目标数时直接比较验证 PPL。
- 恢复检查点时加载模型却丢弃优化器状态。

## 练习

1. **基础。** 较大配置每个训练 batch 有多少监督项？
2. **推导。** 计算该配置仅权重与两个 AdamW 矩的字节数。
3. **工程。** 将训练拆成两段，确保步号和日志可追溯。
4. **开放探索。** 如何比较 CPU 和 GPU 的每步耗时？

<details markdown="1">
<summary>参考答案</summary>

1. 512。
2. \(3\cdot825600\cdot4=9907200\) 字节。
3. 保留第一次的日志，再用追加重定向保存恢复日志，核对首条验证步号和最终步。
4. 固定软件、形状和数值模式，预热并在计时边界同步 GPU，区分数据拷贝和算子时间。
</details>

## 本章必须会 {#self-check}

- 能从训练配置算参数数目、权重原始字节和每步处理的目标数。
- 能从同一步的日志指出更新前的训练 NLL、裁剪前梯度范数和更新后的验证 NLL，并由验证 NLL 换算困惑度。
- 能运行首段训练与续训，核对恢复首条验证日志及下一次更新步号。
- 能逐项比较连续和分段检查点的参数、优化器、采样状态、分词、配置与步号，并从恢复的模型生成。

## 小结与下一章

从数据与模型到可恢复训练和生成的主线已经闭合。[[35|第 35 章]] 转向推理阶段的状态复用。
