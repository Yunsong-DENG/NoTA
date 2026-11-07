# NoTA: Normalized Tensor Adaptation for Parameter-Efficient Continual Learning

## Quickstart

### 1. Environment

Create a new environment (Python 3.10 recommended), then install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### 2. Model

Download the pretrained backbones:

- **[ViT-B/16](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k):**
  pretrained on ImageNet-21K and fine-tuned on ImageNet-1K.
- **[ViT-B/16 (DINO)](https://huggingface.co/timm/vit_base_patch16_224.dino):**
  self-supervised pretraining on ImageNet-1K.

Weights are downloaded automatically from Hugging Face on first use and cached
locally. Set `"use_dino_pretrain": true` in the config JSON to select ViT-B/16 (DINO).

### 3. Datasets

- **[ImageNet-A](https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar) /
  [ImageNet-R](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar):**
  shuffle the samples within each class using a fixed split seed of `0`,
  then split them into 80% training and 20% test data.
- **[DomainNet](https://ai.bu.edu/M3SDA/):** use the official train/test lists and pool all six domains by class. Prefix filenames with the domain name to avoid collisions.

Arrange images in the following ImageFolder layout. Training does not download
or split datasets.

```text
data/imagenet-a/{train,test}/<class>/<image>
data/imagenet-r/{train,test}/<class>/<image>
data/domainnet/all/{train,test}/<class>/<domain>__<image>
```

Use `--data-root PATH` to select a data directory.

### 4. Run

From the repository root:

```bash
python main.py --config configs/HNoTA_InA.json
python main.py --config configs/HNoTA_InR.json
python main.py --config configs/HNoTA_dom.json
```

Each config runs **H-NoTA** for its listed seeds and evaluates after each task.
Add `--seed` for a single run, `--device 0` to select the GPU.

Runs resume automatically from the last completed task, and finished runs are
skipped. Use a new `--output-dir PATH` when changing settings.

## Acknowledgements

This repo is built on [SD-LoRA](https://github.com/WuYichen-97/SD-Lora-CL). We thank its authors for releasing their code.

## BibTeX

```text
@inproceedings{deng2026nota,
    title={NoTA: Normalized Tensor Adaptation for Parameter-Efficient Continual Learning},
    author={Deng, Yunsong and Qiu, Yuning and Zhao, Qibin and Zhou, Guoxu},
    booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
    year={2026}
}
```
