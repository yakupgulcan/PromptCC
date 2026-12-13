"""Model construction and checkpoints stored as weights plus the settings that built them.

A checkpoint holds the weights that training produces or that come from the
authors' classifier file. The large pretrained parts that never change (CLIP,
and GPT-2 unless it is fine-tuned) are left out and loaded from their public
weights when the model is built, which keeps a checkpoint at about a third of the
size of the whole model. Loading checks that exactly those parts are missing.

The authors' released checkpoint stores a pickled model object instead (the
"legacy" format). It only unpickles with the library versions it was saved
with; convert_legacy_checkpoint.py turns it into this format.
"""
import torch

FORMAT_VERSION = 1
MODEL_SETTINGS = ('clip_model_type', 'decoder_mode', 'prompt_len', 'uni_prompt_1_len',
                  'len_change_emmbed', 'num_layers', 'finetune_gpt2', 'harmonic_alpha')
# Settings added after the first checkpoints were written, with the value those checkpoints had.
LATER_SETTINGS = {'harmonic_alpha': 0.0}

# Pretrained modules that are rebuilt from public weights instead of being saved.
FROZEN_PRETRAINED = ('Image_Encoder.clip_model.',)
GPT_DECODER = 'gpt_decoder.'

# CLIP model -> (patch feature dimension, patch grid size)
CLIP_FEATURES = {'ViT-B/32': (768, 7), 'ViT-B/16': (768, 14)}


def model_settings(args):
    return {name: getattr(args, name) for name in MODEL_SETTINGS}


def complete_settings(settings):
    """Settings of an older checkpoint with the values it implicitly had for later settings."""
    return {**LATER_SETTINGS, **settings}


def prefix_length(settings):
    _, grid = CLIP_FEATURES[settings['clip_model_type']]
    return 2 * grid * grid + settings['prompt_len'] + settings['len_change_emmbed']


def build_model(settings, cls_model_path=None):
    """The caption model with requires_grad set for training.

    cls_model_path: the authors' classifier weights; None when a PromptCC
    checkpoint will supply them.
    """
    from models_CC import LEVIR_CC_CaptionModel

    settings = complete_settings(settings)
    feature_dim, grid = CLIP_FEATURES[settings['clip_model_type']]
    model = LEVIR_CC_CaptionModel(encoder_mode=settings['clip_model_type'],
                                  decoder_mode=settings['decoder_mode'],
                                  prompt_len=settings['prompt_len'],
                                  uni_prompt_1_len=settings['uni_prompt_1_len'],
                                  len_change_emmbed=settings['len_change_emmbed'],
                                  img_feature_dim=feature_dim, img_feature_h=grid, img_feature_w=grid,
                                  num_layers=settings['num_layers'], cls_model_path=cls_model_path,
                                  harmonic_alpha=settings['harmonic_alpha'])
    model.set_finetune(settings['finetune_gpt2'])
    return model


def excluded_prefixes(settings):
    return FROZEN_PRETRAINED + (() if settings['finetune_gpt2'] else (GPT_DECODER,))


def saved_weights(model, settings):
    """The model's state_dict without the pretrained parts rebuilt at load time."""
    skip = excluded_prefixes(settings)
    return {name: value for name, value in model.state_dict().items() if not name.startswith(skip)}


def load_saved_weights(model, weights, settings):
    """Load saved_weights() output; every key outside the rebuilt parts must match."""
    result = model.load_state_dict(weights, strict=False)
    skip = excluded_prefixes(settings)
    missing = [name for name in result.missing_keys if not name.startswith(skip)]
    if missing or result.unexpected_keys:
        raise RuntimeError(f'Checkpoint does not match the model. Missing: {missing[:10]} '
                           f'Unexpected: {result.unexpected_keys[:10]}')


def read_checkpoint(path, device='cpu'):
    """Return the checkpoint dictionary; legacy (pickled-model) files raise with advice."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as error:
        raise RuntimeError(
            f'{path} is not a weights-only PromptCC checkpoint. If it is the authors\' released '
            'checkpoint (a pickled model), convert it with convert_legacy_checkpoint.py in an '
            'environment with the original library versions.') from error


def load_model(path, device):
    """Model for inference from a checkpoint; returns (model, checkpoint)."""
    checkpoint = read_checkpoint(path, 'cpu')
    if checkpoint.get('format_version') != FORMAT_VERSION:
        raise ValueError(f'Unsupported checkpoint format: {checkpoint.get("format_version")}')
    model = build_model(checkpoint['model_settings'])
    load_saved_weights(model, checkpoint['model'], checkpoint['model_settings'])
    model = model.to(device)
    model.eval()
    return model, checkpoint
