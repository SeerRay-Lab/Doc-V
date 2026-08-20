<h1 align="center">Doc-V<sup>*</sup>: Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA</h1>
<div align="center">
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="license"></a>
  <a href="https://arxiv.org/abs/2604.13731"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2604.13731-b31b1b.svg" /></a>
  <a href="https://github.com/"><img alt="GitHub Repo" src="https://img.shields.io/badge/github-Repo-green?logo=github" /></a>
  <!-- <a href="https://huggingface.co/"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Open%20Source-FFD21F?logo=huggingface" /></a> -->
</div>

## Overview

Multi-page Document VQA requires models to reason over long documents with complex layouts, tables, and visual elements. Existing OCR-free approaches either process all pages simultaneously, suffering from scalability issues, or rely on static retrieval pipelines that are vulnerable to retrieval errors.

We introduce **Doc-V***, an OCR-free agentic framework that formulates multi-page Document VQA as **sequential evidence aggregation**. Instead of passively consuming fixed document inputs, Doc-V* actively navigates documents through:

- **Global Thumbnail Overview**: obtains a coarse structural understanding of the entire document.
- **Page Retrieval and Fetching**: selectively acquires relevant pages through coarse-to-fine exploration.
- **Working Memory**: organizes previously collected evidence for consistent multi-step reasoning.

Doc-V* is trained with a two-stage strategy, including supervised fine-tuning on expert interaction trajectories and reinforcement learning with GRPO to optimize both answer accuracy and evidence-seeking efficiency.

<div align="center">
<img src="docs/workflow.png" alt="Overview">
</div>

## Case Studies

These examples demonstrate the agent's ability to perform multi-turn reasoning and tool usage.

|             Case 1             |             Case 2             |
| :----------------------------: | :----------------------------: |
| ![Case 1](docs/case1.png) | ![Case 2](docs/case2.png) |


## Getting Started

### Environment Setup

Install the required dependencies.

```bash
pip install "torch==2.8.0" "torchvision==0.23.0"

pip install git+https://github.com/illuin-tech/colpali
pip install git+https://github.com/huggingface/transformers accelerate
pip install qwen-vl-utils==0.0.8

# FlashAttention
pip install --no-cache-dir flash-attn==2.8.3 --no-build-isolation

# Other dependencies
pip install -r requirements.txt
```

### Preprocess

The preprocessing pipeline is driven by a YAML configuration file. Please refer to [config/README.md](config/README.md) for the exact configuration format and field explanations. In brief, a typical YAML file defines the dataset paths, image directories, thumbnail settings, embedding output directories, and generation targets.

```bash
# 1) Configure the YAML file
## Update the paths and model settings in the YAML file according to your local data layout.
cp config/example.yaml config/my_config.yaml

# 2) Normalize the raw dataset
## Standardize the original data into the unified schema
python -m preprocess.normalized --yaml_file /path/to/your/yaml

# 3) Extract page images from PDFs
python -m preprocess.extract_images --yaml_file /path/to/your/yaml

# 4) Build document thumbnails
python -m preprocess.thumbnail --yaml_file /path/to/your/yaml

# 5) Encode all images into embeddings
python -m preprocess.embed --yaml_file /path/to/your/yaml

# 6) Retrieve relevant pages 
python -m preprocess.retrieve --yaml_file /path/to/your/yaml
```

### Evaluation

We provide two evaluation modes.

#### 1) Baseline evaluation

The baseline mode runs retrieval-augmented generation with `rag.py`. You can evaluate a standard RAG setup with a small `top_k`, or approximate an all-pages setting by making `top_k` very large.

Example:

```bash
python -m inference.rag --yaml_file /path/to/your/yaml --top_k 1
```

If you want to use all pages, set `top_k` to a sufficiently large value, for example:

```bash
python -m inference.rag --yaml_file /path/to/your/yaml --top_k 1000
```

#### 2) Agent evaluation

The agent mode evaluates **Doc-V*** with iterative reasoning and tool use. It uses the agent inference pipeline and can dynamically retrieve or fetch pages during reasoning.

Example:

```bash
python -m inference.agent --yaml_file /path/to/your/yaml
```

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zheng2026doc,
  title={Doc-V*: Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA},
  author={Zheng, Yuanlei and Fu, Pei and Li, Hang and Wang, Ziyang and Zhang, Yuyi and Ruan, Wenyu and Zhang, Xiaojin and Wei, Zhongyu and Luo, Zhenbo and Luan, Jian and others},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={45901--45923},
  year={2026}
}
```