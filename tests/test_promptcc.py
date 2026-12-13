import unittest

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    raise unittest.SkipTest('Requires the training environment with PyTorch.')


class ClipFeatureTests(unittest.TestCase):
    def test_matches_clip_and_issue_3_patch(self):
        try:
            from clip.model import VisionTransformer
        except ImportError:
            raise unittest.SkipTest('Requires the CLIP package.')
        from clip_features import encode_image_with_patches

        torch.manual_seed(0)
        visual = VisionTransformer(input_resolution=64, patch_size=16, width=32, layers=2, heads=2, output_dim=8)
        visual.eval()

        class FakeClip(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = visual

            @property
            def dtype(self):
                return self.visual.conv1.weight.dtype

        image = torch.randn(3, 3, 64, 64)
        with torch.no_grad():
            embedding, patches = encode_image_with_patches(FakeClip(), image)
            library = visual(image)
        # The installed package may or may not carry the issue #3 edit.
        library_embedding = library[0] if isinstance(library, tuple) else library
        self.assertEqual(patches.shape, (3, 16, 32))
        self.assertTrue(torch.equal(embedding, library_embedding))
        if isinstance(library, tuple):
            self.assertTrue(torch.equal(patches, library[1]))


class PairSubsetTests(unittest.TestCase):
    def test_keeps_the_items_the_original_evaluation_used(self):
        from datasets import one_item_per_pair

        class Rows:
            cpi = 5

            def __len__(self):
                return 20

            def __getitem__(self, i):
                return i

        subset = one_item_per_pair(Rows())
        self.assertEqual(list(subset), [i for i in range(20) if (i + 1) % 5 == 0])


class CheckpointWeightTests(unittest.TestCase):
    def model(self):
        model = nn.Module()
        model.Image_Encoder = nn.Module()
        model.Image_Encoder.clip_model = nn.Linear(2, 2)
        model.Image_Encoder.prompt = nn.Linear(2, 2)
        model.gpt_decoder = nn.Linear(2, 2)
        model.lm_head_change = nn.Linear(2, 2)
        return model

    def test_saved_weights_skip_rebuilt_parts_and_round_trip(self):
        from checkpoints import load_saved_weights, saved_weights

        settings = {'finetune_gpt2': False}
        source, target = self.model(), self.model()
        weights = saved_weights(source, settings)
        self.assertEqual(sorted({name.rsplit('.', 1)[0] for name in weights}),
                         ['Image_Encoder.prompt', 'lm_head_change'])
        load_saved_weights(target, weights, settings)
        self.assertTrue(torch.equal(target.lm_head_change.weight, source.lm_head_change.weight))

        finetuned = saved_weights(source, {'finetune_gpt2': True})
        self.assertIn('gpt_decoder.weight', finetuned)

    def test_missing_trained_weight_is_an_error(self):
        from checkpoints import load_saved_weights, saved_weights

        settings = {'finetune_gpt2': False}
        weights = saved_weights(self.model(), settings)
        del weights['lm_head_change.bias']
        with self.assertRaisesRegex(RuntimeError, 'does not match'):
            load_saved_weights(self.model(), weights, settings)


if __name__ == '__main__':
    unittest.main()
