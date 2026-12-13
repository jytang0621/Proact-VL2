<div align="center">
  <h1>Proact-VL2: Reinforcement Learning for Open-Ended Proactive Real-Time Streaming Interaction</h1>
</div>

Proact-VL2 is a streaming video MLLM for open-ended proactive interaction: it decides, once per second, whether, when, and what to say while following a live video and conversation. It covers solo commentary, collaborative commentary, proactive guidance, and collaborative presentation.

- Example Videos:

https://github.com/user-attachments/assets/1d972fc0-4369-40da-8225-dc5609a11289

https://github.com/user-attachments/assets/48999781-ca8c-4989-aae8-a032db586303

https://github.com/user-attachments/assets/49db0f8e-9471-445b-9e84-352e27916b9b

## Installation

```bash
conda create -n proactvl2 python=3.10 -y
conda activate proactvl2
bash scripts/install_env.sh
```

## Usage

The pipeline runs in four stages; see each README for the commands: [data preparation](data_pipeline/README.md), [SFT](sft/README.md), [RL](rl/README.md), and [evaluation](eval/README.md).

## Citation

```bibtex
@misc{tang2026proactvl2reinforcementlearningopenended,
      title={Proact-VL2: Reinforcement Learning for Open-Ended Proactive Real-Time Streaming Interaction},
      author={Jingyu Tang and Jinpei Ye and Keyang Xuan and Mingqi Wu and Jiaxin Pei and Jianxun Lian},
      year={2026},
      eprint={2612.01017},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.01017},
}
```
