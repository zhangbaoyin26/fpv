# Third-Party Notices

## FPV Implementation

This release contains the Joint FPV model architectures (`models/`), dataset preparation and trace collection (`datasets/`), and Joint FPV training scripts (`train/`).

## Upstream Router-Tuning

`third_party/Router-Tuning-Mixture-of-Depths` is linked as a **git submodule** pointing to the upstream repository (not vendored into FPV's source files). The dynamic-depth patching and router-checkpoint loading contract in `models/backbone.py` adapts the same **Router-Tuning** interface:

- Paper: *Router-Tuning: A Simple and Effective Approach for Enabling Dynamic-Depth in Transformers*, Shwai He, Tao Ge, Guoheng Sun, Bowei Tian, Xiaoyang Wang, Dong Yu (EMNLP 2025 / arXiv:2410.13184)
- Upstream repository: https://github.com/CASE-Lab-UMD/Router-Tuning-Mixture-of-Depths

Users who wish to invoke an upstream checkout directly can pass `--router-tuning-repo third_party/Router-Tuning-Mixture-of-Depths` or set `ROUTERTUNING_REPO`. Please check upstream repository terms before redistributing derived weights or adapted code.

## Pretrained Backbones & Datasets

No pretrained LLM weights, router checkpoints, or third-party dataset texts are bundled in this folder. Each backbone and instruction dataset remains governed by its original license:

- **Qwen3** (`Qwen/Qwen3-0.6B-Base`, `Qwen/Qwen3-1.7B-Base`, `Qwen/Qwen3-4B-Base`): subject to Qwen model terms on Hugging Face.
- **Llama 3.2** (`meta-llama/Llama-3.2-3B`): **Built with Llama** — subject to the Llama 3.2 Community License (Meta Platforms, Inc.).
- **Granite 3.3** (`ibm-granite/granite-3.3-2b-base`): subject to IBM Granite model terms on Hugging Face.
- **SmolLM3** (`HuggingFaceTB/SmolLM3-3B`): subject to SmolLM3 model terms on Hugging Face.
- **Instruction datasets** (ShareGPT, WizardLM Evol-Instruct, SlimOrca, MetaMathQA, Evol-CodeAlpaca): retain their original source terms.
