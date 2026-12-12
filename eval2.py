import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import GPT2Tokenizer

from datasets import CaptionDataset, one_item_per_pair
from utils import get_eval_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# Which change flag selects the class-specific prompt while decoding:
#   'real'      - the dataset's flag (upper bound; Table VII of the paper),
#   'predicted' - the classifier's prediction (the reported setting; Table I).
FLAG_MODES = ('real', 'predicted')


def beam_search(model, tokenizer, inputs_embeds, pred_changeflag, beam_size):
    """Beam search of the original eval2.py, unchanged. Returns the best token sequence."""
    end_token = tokenizer.encode('.')[0]
    k = beam_size
    Caption_End = False
    inputs_embeds_dim = inputs_embeds.size(-1)
    num_pixels = inputs_embeds.size(1)
    # We'll treat the problem as having a batch size of k, where k is beam_size
    inputs_embeds = inputs_embeds.expand(k, num_pixels, inputs_embeds_dim)

    # Tensor to store top k sequences' scores; now they're just 0
    top_k_scores = torch.zeros(k, 1).to(device)
    # Lists to store completed sequences and scores
    complete_seqs = []
    complete_seqs_scores = []

    # Start decoding
    step = 1
    while True:
        out = model.gpt_decoder(inputs_embeds=inputs_embeds).logits
        logits, pre = model.dual_branch_func(pred_changeflag, out)

        next_token_logits = logits[:, -1, :]  # distribution of the last word
        vocab_size = logits.size(-1)  # 50257
        scores = F.log_softmax(next_token_logits, dim=-1)

        # top_k_scores: [s, 1]
        scores = top_k_scores.expand_as(scores) + scores  # [s, vocab_size]

        # For the first step, all k points will have the same scores
        if step == 1:
            top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)  # (s)
        else:
            # Unroll and find top scores, and their unrolled indices
            top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)  # (s)

        # Convert unrolled indices to actual indices of scores
        prev_word_inds = torch.div(top_k_words, vocab_size, rounding_mode='floor')  # (s)
        next_word_inds = top_k_words % vocab_size  # (s)
        # Add new words to sequences
        if step == 1:
            seqs = next_word_inds.unsqueeze(1)
        else:
            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)  # (s, step+1)
        # Which sequences are incomplete (didn't reach <end>)?
        incomplete_inds = [ind for ind, next_word in enumerate(next_word_inds) if next_word != end_token]
        complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))
        # Set aside complete sequences
        if len(complete_inds) > 0:
            Caption_End = True
            complete_seqs.extend(seqs[complete_inds].tolist())
            complete_seqs_scores.extend(top_k_scores[complete_inds])
        k -= len(complete_inds)  # reduce beam length accordingly
        # Proceed with incomplete sequences
        if k == 0:
            break

        seqs = seqs[incomplete_inds]
        inputs_embeds = inputs_embeds[prev_word_inds[incomplete_inds]]
        top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
        k_prev_words = next_word_inds[incomplete_inds].unsqueeze(1)

        k_prev_words_embeds = model.gpt_decoder.transformer.wte(k_prev_words).to(device)
        inputs_embeds = torch.cat((inputs_embeds, k_prev_words_embeds), dim=1)
        # Break if things have been going on too long
        if step > 50:
            break
        step += 1

    # choose the caption which has the best length-normalised score
    if len(complete_seqs_scores) == 0:
        Caption_End = True
        complete_seqs.extend(seqs[incomplete_inds].tolist())
        complete_seqs_scores.extend(top_k_scores[incomplete_inds])
    assert Caption_End
    # As in the original, this normalises complete_seqs_scores in place (same list).
    guiyi_complete_seqs_scores = complete_seqs_scores
    for num_ind in range(len(complete_seqs_scores)):
        guiyi_complete_seqs_scores[num_ind] = complete_seqs_scores[num_ind] / len(complete_seqs[num_ind])
    indices = complete_seqs_scores.index(max(guiyi_complete_seqs_scores))
    return complete_seqs[indices]


def strip_references(all_captions, end_value):
    """Cut each reference at its first '.', as the original did (in place)."""
    references = []
    for one_batch_refs in all_captions:
        for j in range(len(one_batch_refs)):
            one_ref = one_batch_refs[j]
            if end_value in one_ref:
                end_index = one_ref.index(end_value)
                ref_remo = one_ref[:end_index]
            one_batch_refs[j] = ref_remo
        references.append(one_batch_refs)
    return references


def evaluate(args, dataloader, tokenizer, model, flag_modes=FLAG_MODES):
    """Caption every item of dataloader once per flag mode.

    The loader should give one item per image pair (see datasets.one_item_per_pair);
    the original looped over all five caption rows of a pair and skipped four.
    Returns {mode: {'metrics', 'subsets', 'classifier', 'hypotheses', 'references',
    'changeflags', 'predicted_flags'}}.
    """
    model.eval()
    end_value = tokenizer.encode('.')[0]
    results = {}
    for mode in flag_modes:
        if mode not in FLAG_MODES:
            raise ValueError(f'Unknown flag mode: {mode}')
        print(f'using {mode} changeflag', flush=True)
        hypotheses, references, changeflags, predicted_flags = [], [], [], []
        with torch.no_grad():
            for ori_img, changeflag, caps, mask, caplens, all_captions in tqdm(
                    dataloader, desc=' EVALUATING AT BEAM SIZE ' + str(args.beam_size)):
                if changeflag.shape[0] != 1:
                    raise ValueError('Evaluation needs batch size 1.')
                ori_img = ori_img.to(device, dtype=torch.float32)
                all_captions = all_captions.tolist()
                changeflag = changeflag.to(device)

                # Encode. The classifier always sees the same features; only the
                # class-specific prompt depends on the mode.
                Sim_cls_AB, pre_flag, inputs_embeds = model.Image_Encoder(changeflag, ori_img)
                pred_changeflag = torch.argmax(pre_flag, 1)
                if mode == 'predicted':
                    _, _, inputs_embeds = model.Image_Encoder(pred_changeflag, ori_img)

                seq = beam_search(model, tokenizer, inputs_embeds, pred_changeflag, args.beam_size)
                hypotheses.append([w for w in seq if w not in {end_value}])
                references.extend(strip_references(all_captions, end_value))
                assert len(references) == len(hypotheses)
                changeflags.append(int(changeflag[0]))
                predicted_flags.append(int(pred_changeflag[0]))

        nochange = [i for i, flag in enumerate(changeflags) if flag == 0]
        change = [i for i, flag in enumerate(changeflags) if flag == 1]
        print('len(nochange_references):', len(nochange))
        print('len(change_references):', len(change))
        subsets = {}
        for name, indices in (('nochange', nochange), ('change', change)):
            if indices:
                subsets[name] = get_eval_score([references[i] for i in indices],
                                               [hypotheses[i] for i in indices])
        metrics = get_eval_score(references, hypotheses)

        correct = [p == t for p, t in zip(predicted_flags, changeflags)]
        classifier = {
            'accuracy': 100 * sum(correct) / len(correct),
            'nochange_accuracy': 100 * sum(correct[i] for i in nochange) / len(nochange) if nochange else None,
            'change_accuracy': 100 * sum(correct[i] for i in change) / len(change) if change else None,
        }
        print('classifier accuracy: {accuracy:.4f}  unchanged pairs: {nochange_accuracy:.4f}  '
              'changed pairs: {change_accuracy:.4f}'.format(**classifier), flush=True)
        results[mode] = {'metrics': metrics, 'subsets': subsets, 'classifier': classifier,
                         'hypotheses': hypotheses, 'references': references,
                         'changeflags': changeflags, 'predicted_flags': predicted_flags}
    return results


def write_results(results, dataset, tokenizer, output_dir, extra):
    """scores.json (all modes) and captions_<mode>.json (one entry per image pair)."""
    os.makedirs(output_dir, exist_ok=True)
    scores = {mode: {'metrics': r['metrics'], 'subsets': r['subsets'], 'classifier': r['classifier']}
              for mode, r in results.items()}
    with open(os.path.join(output_dir, 'scores.json'), 'w') as f:
        json.dump({**extra, 'scores': scores}, f, indent=2)
    for mode, r in results.items():
        captions = []
        for i, hypothesis in enumerate(r['hypotheses']):
            captions.append({'pair': i, 'filename': dataset.pair_name(i),
                             'changeflag': r['changeflags'][i], 'predicted_flag': r['predicted_flags'][i],
                             'caption': tokenizer.decode(hypothesis).strip(),
                             'references': [tokenizer.decode(ref).strip() for ref in r['references'][i]]})
        with open(os.path.join(output_dir, f'captions_{mode}.json'), 'w') as f:
            json.dump(captions, f, indent=1)


def main(args):
    from checkpoints import load_model, prefix_length

    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    print(time.strftime("%m-%d  %H : %M : %S", time.localtime(time.time())))
    print("checkpoint:", args.checkpoint, flush=True)
    model, checkpoint = load_model(args.checkpoint, device)
    settings = checkpoint['model_settings']

    dataset = CaptionDataset(settings['clip_model_type'], args.dataset_name, args.data_folder, args.data_name,
                             args.Split, prefix_length=prefix_length(settings))
    dataloader = torch.utils.data.DataLoader(one_item_per_pair(dataset), batch_size=1, shuffle=False,
                                             num_workers=args.workers, pin_memory=True)
    results = evaluate(args, dataloader, tokenizer, model, args.flag_modes)

    for mode, r in results.items():
        m = r['metrics']
        print("[{}] BLEU-1 {} BLEU-2 {} BLEU-3 {} BLEU-4 {} METEOR {} ROUGE_L {} CIDEr {}".format(
            mode, m["Bleu_1"], m["Bleu_2"], m["Bleu_3"], m["Bleu_4"], m["METEOR"], m["ROUGE_L"], m["CIDEr"]))
    if args.results_dir:
        write_results(results, dataset, tokenizer, args.results_dir,
                      {'checkpoint': args.checkpoint, 'split': args.Split, 'beam_size': args.beam_size,
                       'checkpoint_epoch': checkpoint.get('epoch')})
        print('results written to', args.results_dir)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    dataset_name = "LEVIR_CC"
    parser.add_argument('--dataset_name', default=dataset_name)
    parser.add_argument('--data_folder', default="./data/" + dataset_name,
                        help='folder with data files saved by create_input_files.py.')
    parser.add_argument('--data_name', default=dataset_name + "_5_cap_per_img", help='base name shared by data files.')
    parser.add_argument('--Split', default='TEST', choices=('VAL', 'TEST'))
    parser.add_argument('--checkpoint', required=True,
                        help='weights-only checkpoint (train.py output or convert_legacy_checkpoint.py output).')
    parser.add_argument('--flag_modes', nargs='+', default=list(FLAG_MODES), choices=FLAG_MODES)
    parser.add_argument('--beam_size', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4, help='for data-loading')
    parser.add_argument('--results_dir', default=None, help='write scores.json and captions_<mode>.json here.')
    main(parser.parse_args())
