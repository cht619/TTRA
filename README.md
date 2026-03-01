# Test-Time Thinking: Reinforcement Adaptation for Multimodal LLM Reasoning

This repository provides the implementation for **Test-Time Thinking (TTRA)**.

 <!-- a reinforcement-style test-time adaptation framework designed to improve reasoning performance of Multimodal Large Language Models (MLLMs). -->

The codebase is built on top of the [Verl](https://github.com/verl-project/verl) framework.


---

<!-- ## 📦 Installation -->

### Step 1: Install Dependencies

Please follow the official VerL installation instructions:

```bash
git clone https://github.com/verl-project/verl.git
cd verl
pip install -e .
```

### Step 2: Dataset Preparation

We evaluate on visual reasoning benchmarks such as MathVision and related VQA datasets. 


Dataset loading is handled using [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).


### Step 2: Running TTRA

```bash
bash ./scripts/ttra/internvl3_5_4b.sh
```
The experiment outputs are automatically saved to:

```bash
save_file = os.path.join(config.trainer.default_local_dir, "train_infos.pt")
```


