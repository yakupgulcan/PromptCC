"""CLIP image features with the patch tokens PromptCC needs.

The original instructions edit the installed CLIP package so that
VisionTransformer.forward also returns its patch tokens (issue #3 of
Chen-Yang-Liu/PromptCC). This function computes the same two outputs from an
unmodified package, so no installed library has to be edited. It follows
VisionTransformer.forward of openai/CLIP step by step and works whether or not
the installed package carries that edit.
"""
import torch


def encode_image_with_patches(clip_model, image):
    """Return (image embedding [N, output_dim], patch tokens [N, grid*grid, width]).

    The patch tokens are the transformer outputs before ln_post and proj, exactly
    as in the edited forward of issue #3.
    """
    visual = clip_model.visual
    if not hasattr(visual, 'conv1'):
        raise TypeError('PromptCC needs a ViT CLIP model; ResNet CLIP models have no patch tokens.')
    x = image.type(clip_model.dtype)
    x = visual.conv1(x)  # [N, width, grid, grid]
    x = x.reshape(x.shape[0], x.shape[1], -1)  # [N, width, grid ** 2]
    x = x.permute(0, 2, 1)  # [N, grid ** 2, width]
    x = torch.cat([visual.class_embedding.to(x.dtype)
                   + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
    x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)

    x = x.permute(1, 0, 2)  # NLD -> LND
    x = visual.transformer(x)
    x = x.permute(1, 0, 2)  # LND -> NLD

    patches = x[:, 1:, :]
    embedding = visual.ln_post(x[:, 0, :])
    if visual.proj is not None:
        embedding = embedding @ visual.proj
    return embedding, patches
