<div align="center">

<h1><a href="https://ieeexplore.ieee.org/document/10271701">A Decoupling Paradigm with Prompt Learning for Remote Sensing Image Change Captioning</a></h1>

**[Chenyang Liu](https://chen-yang-liu.github.io/), [Rui Zhao](https://ruizhaocv.github.io), [Jianqi Chen](https://windvchen.github.io/), [Zipeng Qi](https://scholar.google.com/citations?user=KhMtmBsAAAAJ), [Zhengxia Zou](https://scholar.google.com.hk/citations?hl=en&user=DzwoyZsAAAAJ), and [Zhenwei Shi*✉](https://scholar.google.com.hk/citations?hl=en&user=kNhFWQIAAAAJ)**

<div align="center">
  <a href="https://ieeexplore.ieee.org/abstract/document/10271701">
    <span style="font-size: 20px; ">🏆️ESI Highly Cited Paper </span>
  </a>
</div>
</div>

## Welcome to our repository! 

This repository contains the PyTorch implementation of our PromptCC model in the paper: "A Decoupling Paradigm with Prompt Learning for Remote Sensing Image Change Captioning". 

For more information, please see our published paper in [[IEEE](https://ieeexplore.ieee.org/document/10271701)]  ***(Accepted by TGRS 2023)***

## 🥳 New

🔥 Our survey "**Remote Sensing Temporal Vision-Language Models: A Comprehensive Survey": [Arxiv](https://arxiv.org/abs/2412.02573) || [Github](https://github.com/Chen-Yang-Liu/Awesome-RS-Temporal-VLM)** 🔥 

## Overview
- Considering the specificity of the RSICC task, PromptCC employs a novel decoupling paradigm and deeply integrates prompt learning and pre-trained large language models.
- This repository will encompass all aspects of our code, including **training, inference, computation of evaluation metrics, as well as the tokenization and word mapping** used in our work.

<div align="center">
<img src="./Example/Prompt_CC.png" width="600"></img>
</div>

[//]: # (## Contributions)

[//]: # (- **Decoupling Paradigm**: The previous methods predominantly adhere to the encoder-decoder framework directly borrowed from the image captioning field, overlooking the specificity of the RSICC task. Unlike that, we propose a decoupling paradigm to decouple the RSICC task into two issues: whether and what changes have occurred. Specifically, we propose a pure Transformer-based model in which an image-level classifier and a feature-level encoder are employed to address the above two issues. The experiments validate the effectiveness of our approach. Furthermore, in Section IV-G, we discuss the advantages of our decoupling paradigm to demonstrate that the new paradigm has a broad prospect and is more proper than the previous coupled paradigm for the RSICC task.)

[//]: # (- **Integration of prompt learning and pre-trained large language models**: To our knowledge, we are the **first** to introduce prompt learning and the LLM into the RSICC task. To fully exploit their potential in the RSICC task, we propose a multi-prompt learning strategy which can effectively exploit the powerful abilities of the pre-trained LLM, and prompt the LLM to know whether changes exist and generate captions. Unlike the previous methods, our method can generate plausible captions without retraining a language decoder from scratch as the caption generator. Lastly, with the recent emergence of various LLMs, we believe that LLMs will attract broader attention in the remote sensing community in the forthcoming years. We aspire for our paper to inspire future advancements in remote sensing research.)

[//]: # (- **Experiments**: Experiments show that our decoupling paradigm and the multi-prompt learning strategy are effective and our model achieves SOTA performance with a significant improvement. Besides, an additional experiment demonstrates our decoupling paradigm is more proper than the previous coupled paradigm for the RSICC task.)





### Installation and Dependencies
This fork updates the original code for current Python, PyTorch and transformers, and adds a Colab training notebook.

Changes to the original code:
- The installed CLIP package no longer has to be edited. `clip_features.py` computes the patch tokens that the original instructions patched into `VisionTransformer.forward` ([issue #3](https://github.com/Chen-Yang-Liu/PromptCC/issues/3)).
- Checkpoints store the trained weights and the model settings, without the CLIP and GPT-2 weights that are loaded from their public versions (about 2.2 GB with the optimizer state, 1.3 GB without it, instead of 3.3 GB). Only the latest and the best checkpoint are kept. The authors' released checkpoint is a pickled model; `convert_legacy_checkpoint.py` converts it once, in an environment with the original library versions.
- The model no longer loads a second CLIP and a second GPT-2 that the original code created but never used; the authors' released model does not contain them either.
- `train.py` adds a seed, resuming, and options for the number of epochs, the early-stopping patience (`--stop_criteria`, 0 disables early stopping) and gradient accumulation (`--accum_steps`). The defaults are those of the original code.
- Validation after each epoch runs only with the classifier's predicted change flag. The original also ran a pass with the real flag whose scores were not used; early stopping is unchanged.
- `eval2.py` evaluates one checkpoint (`--checkpoint`), selects the flag modes (`--flag_modes real predicted`) and writes scores and captions (`--results_dir`).
- `create_input_files.py` takes the dataset paths, the caption sampling seed and the splits as options.
- METEOR: the Java process output is flushed and JVM diagnostics are kept off the protocol, which the original wrapper needs on Windows. If Java stops, its own error is reported. `meteor-1.5.jar` is now in the repository; the original `.gitignore` excluded it.

Training, evaluation and captioning have been checked in the following environments:

| Environment | Python | PyTorch | transformers | PyTorch CUDA build | GPU | Checked |
| --- | --- | --- | --- | --- | --- | --- |
| Google Colab (December 2026) | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 13.0 | NVIDIA L4 | one training epoch with validation, Drive checkpoint upload, test-set evaluation and captioning |
| Local Windows virtual environment (December 2026) | 3.13.13 | 2.11.0+cu128 | 5.27.1 | 12.8 | NVIDIA RTX 3060 Laptop | unit tests; test-set evaluation of the released model; training, resume and captioning on a small subset |
| Original requirements, local Windows | 3.9.25 | 1.12.1+cu113 | 4.10.3 | 11.3 | NVIDIA RTX 3060 Laptop | test-set evaluation of the released model; checkpoint conversion |

On a Colab L4 with the default settings (batch size 16), one epoch takes about 23 minutes: 16 minutes of training, 4 minutes of validation and the checkpoint upload. Evaluating the test set with both flag modes takes about 12 minutes. After one epoch the test scores with the predicted flag were BLEU-4 58.29 and CIDEr-D 122.12, and the classifier accuracy matched the released model (91.60%), as expected for a frozen classifier.

The CUDA version refers to the PyTorch build, not the installed NVIDIA driver. `requirements.txt` gives lower bounds; each Colab run's `packages.txt` records the exact versions used.

```bash
git clone https://github.com/yakupgulcan/PromptCC.git
cd PromptCC
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation "clip @ git+https://github.com/openai/CLIP.git@d50d76daa670286dd6cacf3bcd80b5e4823fc8e1"
```

CLIP is installed after the other requirements and without build isolation: its setup script needs `pkg_resources`, which setuptools 81 and later no longer include (`requirements.txt` keeps setuptools below 81).

METEOR evaluation requires Java; check that `java -version` works before training or evaluation.

### Training in Google Colab
Open [PromptCC_Colab_Training.ipynb](PromptCC_Colab_Training.ipynb) in Colab, select a GPU runtime, edit the configuration cell and run all cells. The notebook only holds settings; the logic lives in this repository at the revision named by `REPO_REF`.

Each run creates `PromptCC_Outputs/runs/<experiment>_seed<seed>_<time>/` in Google Drive:

| File | Content |
| --- | --- |
| `run.json` | Code commit, all notebook settings, dataset source and SHA-256, seeds, environment, best validation scores, test scores and the evaluated checkpoint's checksum |
| `packages.txt` | Installed Python packages |
| `data.log`, `train.log`, `eval.log` | Complete output of each step |
| `training_metrics.jsonl` | Validation scores, training loss and learning rate per epoch |
| `checkpoints/` | Latest and best checkpoint |
| `eval_results/<time>/` | `scores.json` and the generated captions for each flag mode |

Notes:
- The notebook downloads the authors' classifier weights (`cls_model.pth.tar`) and checks their SHA-256. The classifier stays frozen during training.
- Captions come from the repository's `data/LEVIR_CC/LevirCCcaptions_v1.json` (with change flags); only the images are taken from the dataset ZIP.
- `SEED` controls training. `DATA_SEED` controls caption sampling when the data files are built; keep it fixed so that runs with different seeds use identical data.
- To resume, set `RESUME_CHECKPOINT` to the Drive path of an earlier `checkpoint_*.pth.tar` and `TOTAL_EPOCHS` to the total target. Random-number states are not restored, so a resumed run is not identical to an uninterrupted one.
- To only evaluate a checkpoint, set `RUN_TRAINING = False` and `EVAL_CHECKPOINT`.
- New `train.py` options can be passed through `EXTRA_TRAIN_ARGS` without editing the notebook.
- `HARMONIC_ALPHA` (`--harmonic_alpha`) smooths the two images' CLIP patch features on one shared 8-neighbour graph (`harmonic.py`): `(I + alpha*L) S = F`. Only the caption branch is smoothed; the frozen classifier still sees the original features, so its change flags do not change. `0` is the unchanged baseline. The graph has 7x7 nodes. The value is stored in the checkpoint, so evaluation needs no extra option, and checkpoints written before the option load as `0`.

### Development workflow
- `main` always holds a working baseline. Results that are reported come from a tag or commit on GitHub, never from uncommitted code (`run.json` records `uncommitted_changes`).
- Pipeline changes go on their own branches, architecture changes on `arch/<idea>` branches. To train a branch in Colab, push it and set `REPO_REF` to its name or commit.
- Run the unit tests before pushing: `python -m unittest discover -s tests`.

### Data preparation
Download the image pairs of the LEVIR-CC dataset from the [[Repository](https://github.com/Chen-Yang-Liu/RSICC)] and build the data files:
```bash
python create_input_files.py --images path/to/Levir_CC_dataset/images --output_folder ./data/LEVIR_CC
```
The captions default to `./data/LEVIR_CC/LevirCCcaptions_v1.json` (one new JSON file with change flags, different from the one in the dataset download). The authors also provide the resulting `.pkl` files on [[Hugging Face](https://huggingface.co/lcybuaa/PromptCC/tree/main)].

### Pretrained models
Download from [[Hugging Face](https://huggingface.co/lcybuaa/PromptCC/tree/main)]:
- `cls_model.pth.tar` (needed for training) to `./checkpoints/classification_model/`;
- `BEST_checkpoint_ViT-B_32.pth.tar` (the released caption model) to `./checkpoints/cap_model/`, then convert it in an environment with the original requirements (Python 3.9, torch 1.12.1, transformers 4.10.3):
```bash
python convert_legacy_checkpoint.py checkpoints/cap_model/BEST_checkpoint_ViT-B_32.pth.tar checkpoints/cap_model/published_ViT-B_32.pth.tar
```

Test-set scores of the released model (LEVIR-CC, beam size 3; the classifier's predicted change flag selects the prompt, as in Table I of the paper):

| | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | Classifier accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper (Table I, Table VII) | 83.66 | 75.73 | 69.10 | 63.54 | 38.82 | 73.72 | 136.44 | 91.55 |
| Original requirements, original checkpoint | 84.05 | 76.23 | 69.42 | 63.53 | 38.63 | 73.76 | 135.60 | 91.60 |
| This fork, converted checkpoint | 84.05 | 76.23 | 69.42 | 63.54 | 38.61 | 73.75 | 135.59 | 91.60 |

The data files built by `create_input_files.py` match the authors' test file on Hugging Face (same images, change flags and captions). Between the two environments the classifier's decisions are identical and 4 of 1929 captions differ, from floating-point differences in the newer libraries.

### Inference Demo
```bash
python caption_beams.py --checkpoint checkpoints/cap_model/published_ViT-B_32.pth.tar --image_path ./Example/A
```

### Train
```bash
python train.py --data_folder ./data/LEVIR_CC --seed 123
```

### Evaluate
```bash
python eval2.py --checkpoint path/to/BEST_checkpoint_PromptCC_ViT_B_32.pth.tar --results_dir ./eval_results
```

We recommend training 5 times to get an average score.

 **<font color="#000000">Note: </font>**
- It's important to note that, before model training and evaluation, a sentence needs to undergo tokenization and mapping of words to indices. For instance, in the case of the word “difference”, GPT would tokenize it as ['diff', 'erence'] using its subword-based tokenization mechanism and map them to [26069, 1945] using its word mapping.  Different tokenization and word mapping will influence the scores of the evaluation metrics. Therefore, to ensure a fair performance comparison, it is essential to utilize the same tokenization and word mapping when calculating evaluation metrics for all comparison methods.
- For all comparison methods, we have retrained and evaluated model performance using the publicly available  **<font color="#000000">tokenizer and word mapping of GPT</font>**, which are more comprehensive and widely acknowledged. We also recommend that future researchers follow this.
- Comparison with SOTA: 
<div align="center">
<img src="./Example/Comparison.png" width="600"></img>
</div>

## Citation & Acknowledgments
If you find this paper useful in your research, please consider citing:
```
@ARTICLE{10271701,
  author={Liu, Chenyang and Zhao, Rui and Chen, Jianqi and Qi, Zipeng and Zou, Zhengxia and Shi, Zhenwei},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={A Decoupling Paradigm With Prompt Learning for Remote Sensing Image Change Captioning}, 
  year={2023},
  volume={61},
  number={},
  pages={1-18},
  doi={10.1109/TGRS.2023.3321752}}
```
