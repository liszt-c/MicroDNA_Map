# MicroDNA Map

[English](README.md) | [中文](README-zh.md)

MicroDNA Map 是一个用于直接从非富集全基因组测序（WGS）数据中识别并排序候选 microDNA 位点的计算筛选框架，同时兼容环状 DNA 富集文库及组装序列。该流程包含三个模块：（1）**MicroScan**（`micro_coverage`），基于 20 kb 局部滑动基线提取 150–5,000 bp 局部覆盖度升高区间的微尺度读段深度预扫描器；（2）**ResNet-ConvSA**（`ResNetSelfAttention`），结合卷积自注意力的一维残差神经网络序列分类器；（3）**级联滑动窗口判别器**，通过移动平均平滑逐窗概率并定位离散候选区间。


---

## 目录结构

```text
MicroDNA_Map/
├── config.py                       # 全局路径、超参数、5 折染色体划分及 MicroScan 默认配置
├── requirements.txt                # 核心 Python 依赖清单
├── data/
│   ├── raw/                        # 原始坐标表格 (.xlsx) 与双端 FASTQ 文件
│   └── processed/                  # 标准化 FASTA 数据集 (eccDNA.fa, otherDNA.fa)
├── refs/                           # 参考基因组 FASTA 及其索引 (.fai, BWA, 可选 .cnn)
├── models/                         # 预训练权重与 5 折交叉验证权重 (models/cv/)
├── results/                        # 预测结果、评估指标与中间筛选文件
├── src/
│   ├── model.py                    # ResNet-ConvSA (ResNetSelfAttention) 网络结构
│   ├── dataloader.py               # 字节偏移惰性加载 FASTA Dataset 与染色体分组 5 折划分器
│   ├── dataprocess.py              # 序列清洗、FASTA 标头解析与 One-hot 编码
│   ├── hnm.py                      # 在线困难负例挖掘 (HNM) 重采样模块
│   ├── utils.py                    # 序列/BAM 工具、CPU 线程配置与阶段耗时统计
│   └── pipeline/
│       ├── micro_coverage_pipeline.py  # MicroScan 微尺度读段深度预扫描器（默认）
│       └── cnvkit_pipeline.py          # 宏观 CNVkit 对比基线封装
├── scripts/
│   ├── process_data.py             # 从坐标表格提取标准化 DNA 序列
│   ├── sample_negatives.py         # 参考基因组无缺口背景负例采样
│   ├── train.py                    # 平衡染色体分组 5 折交叉验证训练与在线 HNM
│   ├── verify.py                   # 独立测试折评估与 5 折集成评估
│   ├── compare_hnm.py              # HNM 前后预测概率密度分布 (KDE) 对比
│   ├── predict.py                  # 定长序列分类与级联滑动窗口推理
│   ├── batch_process.py            # 双端 FASTQ 端到端全流程筛选
│   └── ablation_layer_size.py      # 基础通道宽度 (LAYER_SIZE) 消融实验脚本
└── benchmark/
    ├── config_real.yaml            # 真实 microDNA 序列加标仿真配置
    ├── config_random.yaml          # GC 匹配随机片段阴性对照加标配置
    ├── run_benchmark.py            # 10 阶段加标仿真与评估自动化流程
    ├── microdna_junction_rescuer.py# 多模态环状接头读段回捞与 Top-K 分层富集检验
    ├── perturbation_test.py        # 保 GC 序列打乱与单碱基饱和突变测试
    ├── models_comparison/          # 对比基线架构 (ResNet50, 去注意力 ResNet, Transformer)
    ├── simulate/                   # Circle-seq 与 WGS 加标模拟读段生成器
    ├── detect/                     # 检测工具封装 (MicroDNA Map, Circle-Map, 直接基因组扫描)
    ├── evaluate/                   # 双向重叠度指标与检出限 (LOD) 计算
    └── visualize/                  # 基准测试汇总绘图工具
```

---

## 环境安装

克隆仓库并创建 Conda 环境：

```bash
git clone https://github.com/liszt-c/MicroDNA_Map.git
cd MicroDNA_Map
conda create -n microdna python=3.9 -y
conda activate microdna

# 安装与当前 CUDA 运行时匹配的 PyTorch（以 CUDA 12.1 为例）
conda install pytorch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 pytorch-cuda=12.1 -c pytorch -c nvidia

# 安装 Python 依赖
pip install -r requirements.txt
pip install openpyxl
```

需确保以下外部命令行工具已加入系统 `PATH`：

- `bwa` 与 `samtools`（WGS 比对、BAM 索引及参考序列提取必需）
- `cnvkit.py`（可选；仅在运行对比基线 `--pipeline cnvkit` 时需要）
- `Circle-Map`（可选；仅在运行加标对比基准测试时需要）

---

## 快速使用

所有入口脚本均支持通过 `--help` 查看完整参数说明。

### 1. 端到端 WGS 筛选流程 (`scripts/batch_process.py`)

从原始双端 FASTQ 数据依次执行读段比对（`bwa mem`）、候选区预扫描（默认 `micro_coverage`，可选 `cnvkit`）、序列提取及级联滑窗推理。`--input-dir` 中的配对 FASTQ 文件需为未压缩格式（`*_1.fastq`/`*_2.fastq`、`*_R1.fastq`/`*_R2.fastq` 或 `.fq` 变体）。

主要参数：

- `--input-dir`：配对 FASTQ 所在目录（默认：`data/raw`）。
- `--pipeline`：预扫描后端，可选 `micro_coverage`（MicroScan，默认）或 `cnvkit`。
- `--model`：单模型权重（`.pth`）或 5 折交叉验证权重目录（`models/cv`）。
- `--threads`：比对与预扫描 CPU 线程数。
- `--limit`：判别器分类概率阈值（默认：`0.75`）。
- `--window-size`、`--fold-change`、`--cluster-max-len`：MicroScan 窗口宽度、局部富集倍数阈值及最大聚类跨度（默认：`200`、`1.15`、`5000`）。
- `--cleanup` / `--keep-bam`：完成后清理中间文件，开启 `--keep-bam` 时保留排序后的 BAM 与 `.bai` 索引。
- `--output-dir`：结果输出目录，生成 `{sample}_microDNA.bed`、`{sample}_microDNA.fasta` 及单样本/队列阶段耗时表（`*_timing_summary.tsv`）。

```bash
# 默认 MicroScan (micro_coverage) 流程 + 5 折集成推理
python scripts/batch_process.py \
    --input-dir data/raw \
    --model models/cv \
    --threads 16 \
    --cleanup --keep-bam \
    --output-dir results/predictions

# 宏观 CNVkit 对比流程
python scripts/batch_process.py \
    --input-dir data/raw \
    --pipeline cnvkit \
    --model models/cv \
    --threads 16
```

### 2. 序列推理 (`scripts/predict.py`)

使用单模型权重或 5 折软投票集成模型，对已提取的 400 bp 序列执行批量打分（`short` 模式），或对长 DNA 片段执行级联滑窗定位（`long` 模式）。

主要参数：

- `--input`：输入 FASTA 文件或包含 `.fa`/`.fasta` 文件的目录。
- `--mode`：`short`（400 bp 单次分类，输出 TSV）或 `long`（级联滑窗定位，输出 BED 与 FASTA；默认：`long`）。
- `--model`：权重文件（`.pth`）或 5 折目录（若 `models/cv` 存在权重则默认加载，否则回退至 `models/best_model.pth`）。
- `--limit`：分类概率阈值（默认：`0.75`）。
- `--min-region-len`：`long` 模式下保留的最小候选区间长度（bp，默认：`150`）。
- `--batch-size`：推理批大小（自适应默认：GPU 为 `1024`，CPU 为 `256`）。
- `--threads`：CPU 推理线程数（CPU 模式下自动限制在物理核心数以内）。
- `--output-dir`：预测结果与耗时汇总输出目录。

```bash
# 定长（400 bp）批量打分
python scripts/predict.py \
    --input data/test_short.fa \
    --mode short \
    --model models/cv \
    --batch-size 512

# 长序列级联滑窗扫描（5 折集成）
python scripts/predict.py \
    --input data/test_long.fa \
    --mode long \
    --model models/cv \
    --limit 0.75 \
    --output-dir results/predictions
```

### 3. 参考基因组直接扫描 (`benchmark/detect/run_microdna_map_direct.py`) [不推荐使用]

不经读段比对与覆盖度预扫描，直接对参考基因组切块进行滑窗分类。由于缺少覆盖度过滤会显著增加计算开销与背景假阳性，该脚本仅用于消融实验或无覆盖度基线对比，不用于常规 WGS 样本筛选。

```bash
python benchmark/detect/run_microdna_map_direct.py \
    --reference refs/hg19.fa \
    --model_path models/best_model.pth \
    --output_dir results/direct_scan \
    --region chr21 --region chr22 \
    --limit 0.99
```

---

## 模型训练与评估

### 1. 数据集构建 (`scripts/process_data.py`, `scripts/sample_negatives.py`)

从 Excel 坐标表提取标准化 400 bp 正负样本（`--mode expand` 对短区间向两侧延伸参考侧翼序列；`--mode middle` 对超过 `--min-span` 的长区间截取中心片段），并从参考基因组采样无 `N` 缺口的背景负例。

```bash
python scripts/process_data.py \
    --input data/raw/eccDNA_annotations.xlsx \
    --label ecc --mode expand --target-len 400 --ref refs/hg19.fa

python scripts/process_data.py \
    --input data/raw/otherDNA_annotations.xlsx \
    --label other --mode middle --min-span 600 --target-len 400 --ref refs/hg19.fa

python scripts/sample_negatives.py --ratio 1.2 --ref refs/hg19.fa
```

### 2. 模型训练 (`scripts/train.py`)

按照 `config.py` 中定义的平衡染色体分组 5 折交叉验证方案（3 折训练、1 折验证、1 折独立测试）训练 ResNet-ConvSA，集成 Flooding 正则化以及严格限定在当前训练染色体内的在线困难负例挖掘（HNM）。

主要参数：

- `--cv` / `--fold`：运行完整 5 折交叉验证（`--cv`）或指定单折训练（`1`–`5`）。
- `--base-epochs`、`--hnm-rounds`、`--hnm-epochs`：基础训练轮数（`30`）、HNM 重采样轮次（`1`）及每轮 HNM 训练轮数（`20`）。
- `--layer-size`、`--batch-size`、`--lr`：基础通道宽度（`8`）、批大小（`256`）与初始学习率（`0.001`）。
- `--balanced`：启用类别加权平衡采样。
- `--output-dir`：权重与交叉验证汇总表（`cv_summary_metrics.csv`/`.tsv`）输出目录。

```bash
# 完整平衡染色体分组 5 折交叉验证
python scripts/train.py \
    --cv --base-epochs 30 --hnm-rounds 1 --hnm-epochs 20 \
    --layer-size 8 --balanced --output-dir models/cv

# 单折训练（以 Fold 1 为例）
python scripts/train.py \
    --fold 1 --base-epochs 30 --hnm-rounds 1 --hnm-epochs 20 \
    --layer-size 8 --balanced --output-dir models/fold_1
```

### 3. 模型评估与 HNM 分布对比 (`scripts/verify.py`, `scripts/compare_hnm.py`)

在独立测试染色体或全量数据集上计算 Accuracy、AUC-ROC、Precision、Recall、Specificity、F1 与 MCC（输出报告及 ROC/PR/混淆矩阵图），并绘制 HNM 前后预测概率核密度分布（KDE）。

```bash
# 在 Fold 1 独立测试染色体上评估单折权重
python scripts/verify.py \
    --model models/cv/fold1_best_model.pth \
    --fold 1 --threshold 0.5 --output-dir results/metrics/fold1

# 使用 5 折集成模型评估全量数据集
python scripts/verify.py \
    --model models/cv --threshold 0.5 --output-dir results/metrics/ensemble

# 对比 HNM 前后概率密度分布
python scripts/compare_hnm.py \
    --task all --model-base models/base.pth --model-hnm models/best_model.pth
```

---

## 基准测试

### 1. 通道容量消融与对比基线

```bash
# ResNet-ConvSA 基础通道宽度消融
python scripts/ablation_layer_size.py --sizes 2 4 8 16 32 64 --epochs 40 --balanced

# 对比基线架构训练与评估 (resnet50, resnet_no_att, transformer)
python benchmark/models_comparison/train_eval.py --model resnet50 --epochs 30
python benchmark/models_comparison/train_eval.py --model resnet_no_att --epochs 30
python benchmark/models_comparison/train_eval.py --model transformer --epochs 30
```

### 2. 序列扰动与单碱基饱和突变测试 (`benchmark/perturbation_test.py`)

通过保持 GC 含量不变的序列打乱（默认 `20000` 条序列）及单碱基饱和突变（默认 `500` 条序列）验证模型对局部序列基序的依赖性。

```bash
python benchmark/perturbation_test.py \
    --task all \
    --model models/best_model.pth \
    --input data/processed/eccDNA.fa \
    --output-dir benchmark/results/perturbation
```

### 3. 加标仿真基准流程 (`benchmark/run_benchmark.py`)

执行 10 阶段加标仿真与评估流水线，在模拟 WGS（30x 线性背景 + 1x/5x/10x/50x 环状深度增量）及 Circle-seq（3x/15x/30x/150x 环状深度 + 5% 线性背景）数据上对比 MicroDNA Map 与 Circle-Map：

- `Phase 0`：依赖工具与参考基因组索引校验（`.fai`、BWA）。
- `Phase 1`：生成微环真值模板（`generate_microdna.py`）。
- `Phase 2`–`Phase 3`：模拟 Circle-seq 与 WGS 双端测序读段（`simulate_circseq.py`、`simulate_wgs.py`）。
- `Phase 4`–`Phase 7`：在两种测序模态下分别运行 Circle-Map 与 MicroDNA Map 检测。
- `Phase 8`–`Phase 9`：双向重叠度性能计算（Recall、Precision、F1、边界偏差）、汇总绘图及 Markdown 报告生成。

```bash
# 运行真实序列加标完整基准（将配置文件换为 config_random.yaml 可运行 GC 匹配随机阴性对照）
python benchmark/run_benchmark.py --config benchmark/config_real.yaml

# 快速模式运行指定阶段（仅限 chr21 与 chr22）
python benchmark/run_benchmark.py --config benchmark/config_real.yaml --quick --phase 0,1,2,5,7,8
```

### 4. 接头读段回捞与 Top-K 分层富集检验 (`benchmark/microdna_junction_rescuer.py`)

在候选区间及 1:1 长度匹配侧翼对照区间内检索首尾嵌合分裂读段、软剪切闭环读段及外翻配对读段，执行单侧 Fisher 精确检验、Mann-Whitney U 检验与 Top-K 置信度分层分析。

主要参数：

- `-b, --bam`：已排序并建立索引的 BAM 文件（多样本队列模式请使用 `--bam-dir`）。
- `-t, --target-bed`：候选 microDNA 区间 BED 文件。
- `-r, --reference`：参考基因组 FASTA（需具备 `.fai` 索引）。
- `-o, --output-dir`：输出目录（默认：`results/rescue`），生成 `{sample}_region_summary.tsv`、`{sample}_rescued_junctions.tsv`、`{sample}_matched_controls.bed` 与 `{sample}_stratification_summary.{tsv,csv}`（队列模式下额外输出汇总表）。
- `--min-mapq`、`--min-circle-len`、`--max-circle-len`：最低比对质量及允许回捞的推断成环长度范围（默认：`10`、`150`、`3000`）。
- `--tiers`：逗号分隔的 Top-K 分位层级（默认：`0.01,0.05,0.10,0.20,0.50,1.00`）。

```bash
python benchmark/microdna_junction_rescuer.py \
    --bam results/detect/microdna_map/cn10/aligned.sorted.bam \
    --target-bed results/detect/microdna_map/cn10/detected_microdna.bed \
    --reference refs/hg19.fa \
    --output-dir benchmark/results/rescue_cn10
```
