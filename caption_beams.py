"""Caption image pairs with a trained PromptCC checkpoint (demo).

For every image in --image_path (an A folder, or one A image), the matching B
image is read from the sibling B folder. The classifier's predicted change flag
selects the prompt, as in the reported evaluation.
"""
import argparse
from pathlib import Path

import clip
import skimage.io as io
import torch
from PIL import Image
from transformers import GPT2Tokenizer

from checkpoints import load_model
from eval2 import beam_search

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def caption_pair(model, tokenizer, preprocess, path_a, path_b, beam_size):
    images = [preprocess(Image.fromarray(io.imread(path))).unsqueeze(0) for path in (path_a, path_b)]
    ori_img = torch.cat(images, dim=0).unsqueeze(0).to(device, dtype=torch.float32)
    with torch.no_grad():
        changeflag = torch.zeros(1, dtype=torch.long, device=device)  # replaced by the prediction below
        _, pre_flag, _ = model.Image_Encoder(changeflag, ori_img)
        pred_changeflag = torch.argmax(pre_flag, 1)
        _, _, inputs_embeds = model.Image_Encoder(pred_changeflag, ori_img)
        seq = beam_search(model, tokenizer, inputs_embeds, pred_changeflag, beam_size)
    end_token = tokenizer.encode('.')[0]
    return int(pred_changeflag[0]), tokenizer.decode([w for w in seq if w != end_token]).strip()


def main(args):
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    model, checkpoint = load_model(args.checkpoint, device)
    _, preprocess = clip.load(checkpoint['model_settings']['clip_model_type'], device='cpu', jit=False)

    source = Path(args.image_path)
    paths_a = sorted(p for p in source.iterdir() if p.is_file()) if source.is_dir() else [source]
    for path_a in paths_a:
        path_b = path_a.parent.parent / 'B' / path_a.name
        flag, caption = caption_pair(model, tokenizer, preprocess, path_a, path_b, args.beam_size)
        print(f'{path_a.name}  changed={flag}  {caption}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='weights-only PromptCC checkpoint.')
    parser.add_argument('--image_path', default='./Example/A', help='folder of A images, or one A image.')
    parser.add_argument('--beam_size', type=int, default=3)
    main(parser.parse_args())
