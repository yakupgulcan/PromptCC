"""Convert the authors' released checkpoint into a weights-only checkpoint.

The released BEST_checkpoint_ViT-B_32.pth.tar stores a pickled model object, which
only unpickles with the library versions it was saved with (Python 3.9, torch
1.12.1, transformers 4.10.3; see the original requirements). Run this script once
in such an environment; the output loads in current environments with
checkpoints.load_model.

Checks made before writing:
- the pickled model's weights fit a freshly built model with the given settings;
- the pretrained parts that the new format leaves out (CLIP, GPT-2) are identical
  to their public weights, so rebuilding them at load time changes nothing.

Usage:
    python convert_legacy_checkpoint.py SOURCE.pth.tar OUTPUT.pth.tar
"""
import argparse

import torch

from checkpoints import (FORMAT_VERSION, LATER_SETTINGS, MODEL_SETTINGS, build_model, excluded_prefixes,
                         saved_weights, load_saved_weights)


def main(args):
    # The released model predates the later settings, so it has their baseline values.
    settings = {name: getattr(args, name, LATER_SETTINGS.get(name)) for name in MODEL_SETTINGS}
    legacy = torch.load(args.source, map_location='cpu')
    old_model = legacy['model_GPT']
    old_state = {name: value.cpu() for name, value in old_model.state_dict().items()}

    fresh = build_model(settings, cls_model_path=None).cpu()
    fresh_state = fresh.state_dict()
    if set(old_state) != set(fresh_state):
        raise RuntimeError('The released model and the built model have different parameters: '
                           f'{sorted(set(old_state) ^ set(fresh_state))[:10]}')

    skip = excluded_prefixes(settings)
    for name, value in fresh_state.items():
        if name.startswith(skip):
            if value.shape != old_state[name].shape or not torch.equal(value.float(), old_state[name].float()):
                raise RuntimeError(f'Pretrained weight differs from its public version: {name}')

    weights = {name: value for name, value in old_state.items() if not name.startswith(skip)}
    load_saved_weights(fresh, weights, settings)  # raises on any mismatch
    assert set(weights) == set(saved_weights(fresh, settings))

    checkpoint = {'format_version': FORMAT_VERSION, 'model_settings': settings, 'model': weights,
                  'epoch': legacy.get('epoch'), 'converted_from': args.source}
    torch.save(checkpoint, args.output)
    total = sum(v.numel() for v in weights.values())
    print(f'Saved {len(weights)} tensors ({total / 1e6:.2f}M values) to {args.output}')
    print('Settings:', settings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source')
    parser.add_argument('output')
    # Settings of the released checkpoint (train.py defaults).
    parser.add_argument('--clip_model_type', default='ViT-B/32')
    parser.add_argument('--decoder_mode', default='gpt2')
    parser.add_argument('--prompt_len', type=int, default=5)
    parser.add_argument('--uni_prompt_1_len', type=int, default=5)
    parser.add_argument('--len_change_emmbed', type=int, default=1)
    parser.add_argument('--num_layers', type=int, default=23)
    parser.add_argument('--finetune_gpt2', action='store_true')
    main(parser.parse_args())
