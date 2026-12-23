# Few-Step Image Generation: Diffusion vs Flow Matching

[![tests](https://github.com/ahmed-shaaban0/few-step-flow-matching/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/few-step-flow-matching/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmed-shaaban0/few-step-flow-matching/blob/main/notebooks/reproduce_on_colab.ipynb)

*Self-study project, December 2026. The code was written with an AI coding assistant.*

Generative models are slow because they call a large network many times for each image. If the same network is trained in three ways, which one still draws good images when it may only be called a few times?

Diffusion with DDIM, flow matching and optimal-transport (OT) flow matching are written from scratch in PyTorch and compared on Fashion-MNIST with the same U-Net, data, training steps and optimiser.

![Samples from the three methods with 1 to 64 steps, all from the same noise](assets/samples.png)

## Results

Fréchet distance to the test images, mean of 3 training seeds. Lower is better, and real training images score 0.38.

| Network evaluations | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Diffusion (DDIM) | 476 | 400 | 204 | 60.5 | 19.2 | 9.3 | 6.4 |
| Flow matching (Euler) | 661 | 456 | 171 | 41.2 | 15.3 | 8.2 | 6.4 |
| **OT flow matching (Euler)** | **312** | **130** | **47** | **18.5** | **9.7** | **6.8** | **5.9** |

- **OT flow matching wins when steps are few.** At 4 evaluations its distance is about a quarter of the other two. It needs roughly half as many evaluations as diffusion for the same quality.
- **With 64 evaluations the choice hardly matters.** The three methods end close together, and flow matching and OT flow matching overlap across seeds.
- **The reason is straighter paths.** Pairing noise and images by optimal transport inside each batch cuts the measured path curvature by 46 % (0.073 to 0.039), so large steps lose less.
- **One step is not enough for any of them.** Plain flow matching returns nearly the same blurry average for every noise, as theory predicts. OT gives different but still blurry shapes.

![Fréchet distance against the number of network evaluations](assets/quality_vs_cost.png)

**A better solver did not help.** Heun's method is more accurate per step but calls the network twice. At equal cost it was worse than plain Euler at every budget from 2 to 32 evaluations. On a test problem with a known answer Heun does beat Euler at 16 evaluations, which points to the learned network rather than the solver code.

![Precision and recall against the number of network evaluations](assets/precision_recall.png)

**Few steps cost variety more than realism.** At 4 evaluations precision is already above 0.9 for all three, while recall is only 0.49 (diffusion), 0.66 (flow) and 0.72 (OT). The left plot also shows why precision alone misleads: the blurry average of one-step flow matching scores 0.80, with a recall of zero.

## How it was tested

- **Training.** 12,000 steps, batch 128, AdamW, a U-Net with 1.6 million weights and averaged weights (EMA), 3 seeds per method. The settings were the same for all methods and not tuned for any of them.
- **Sampling.** 5,000 images per setting. Every model starts from the same noise.
- **Cost.** Counted in network evaluations, so a Heun step counts twice.
- **Score.** Fréchet distance, precision and recall in the feature space of a small Fashion-MNIST classifier (92.9 % test accuracy), against the 10,000 test images.

## Limits

- **These distances are not FID** and cannot be compared with published FID values. They only rank the methods in this repository.
- One small grey-scale dataset. Batch-wise OT may help less with larger images, because a batch covers less of the space.
- DDIM uses a cosine schedule with evenly spaced steps. Other schedules or higher-order diffusion solvers may do better with few steps.

| File | Content |
|---|---|
| [`fsfm/methods.py`](fsfm/methods.py) | The three training losses, the samplers and the curvature measure |
| [`fsfm/unet.py`](fsfm/unet.py) | Time-conditioned U-Net |
| [`fsfm/metrics.py`](fsfm/metrics.py) | Classifier features, Fréchet distance, precision and recall |
| [`results/evaluation.json`](results/evaluation.json) | Every score of every run |

## Run it

The [Colab notebook](https://colab.research.google.com/github/ahmed-shaaban0/few-step-flow-matching/blob/main/notebooks/reproduce_on_colab.ipynb) repeats everything in about two hours on a T4 GPU. These results come from it. On your own machine:

```bash
pip install -r requirements.txt
pytest
python scripts/train.py --method ot_flow --seed 0    # also: flow, diffusion, and seeds 1 and 2
python scripts/evaluate.py
python scripts/plot.py
```

The trained weights are not in the repository. The tests check the samplers on distributions with a known answer, that OT pairing shortens the paths, and that the cost count is right.

## References

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2023
- Tong et al., [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482), 2024
- Pooladian et al., [Multisample Flow Matching](https://arxiv.org/abs/2304.14772), 2023
- Song et al., [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2021
- Kynkäänniemi et al., [Improved Precision and Recall Metric for Assessing Generative Models](https://arxiv.org/abs/1904.06991), 2019

MIT licence.
