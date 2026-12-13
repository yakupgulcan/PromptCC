import argparse
import json
import os
import re
import time

import torch.optim
import torch.utils.data
from torch.nn import functional as F
from torch.optim.lr_scheduler import StepLR
from transformers import GPT2Tokenizer

from checkpoints import FORMAT_VERSION, build_model, complete_settings, load_saved_weights, model_settings, prefix_length, \
    read_checkpoint, saved_weights
from datasets import CaptionDataset, one_item_per_pair
from eval2 import evaluate
from reproducibility import add_seed_arguments, configure_randomness, seed_worker
from utils import AverageMeter, accuracy, adjust_learning_rate, clip_gradient, save_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(args, train_loader, Caption_model, Caption_model_optimizer, Caption_model_lr_scheduler, epoch):
    """
    Performs one epoch's training (the original loop; accum_steps is now an option).
    """
    Caption_model.train()
    Caption_model_optimizer.zero_grad(set_to_none=True)

    batch_time = AverageMeter()  # forward prop. + back prop. time
    data_time = AverageMeter()  # data loading time
    losses = AverageMeter()  # loss (per word decoded)
    losses_cap = AverageMeter()
    pre_flag_losses = AverageMeter()
    cap_top5accs = AverageMeter()  # top accuracy

    start = time.time()
    correct = 0
    total = 0
    accum_steps = args.accum_steps
    for idx, (ori_img, changeflag, caps, mask, caplens) in enumerate(train_loader):
        data_time.update(time.time() - start)

        # Move to GPU, if available
        ori_img = ori_img.to(device, dtype=torch.float32)
        changeflag = changeflag.to(device)
        caps = caps.to(device)
        mask = mask.to(device)
        caplens = caplens.to(device)

        # Forward prop. The real change flag selects the class-specific prompt during training.
        Sim_cls_AB, pre_flag, outputs = Caption_model(caps, changeflag, ori_img, mask)

        logits = outputs[:, args.prefix_length - 1: -1]
        scores = logits.reshape(-1, logits.shape[-1])
        targets = caps.flatten()
        loss_cap = F.cross_entropy(scores, targets, ignore_index=0)

        # classifier loss: reported only; the classifier is frozen
        changeflag_buff = changeflag.clone()
        pre_flag_loss = F.cross_entropy(pre_flag, changeflag_buff)

        # total loss
        loss = loss_cap
        loss = loss / accum_steps

        # Back prop.
        loss.backward()

        # Clip gradients
        if args.grad_clip is not None:
            clip_gradient(Caption_model_optimizer, args.grad_clip)

        # Update weights
        if (idx + 1) % accum_steps == 0 or (idx + 1) == len(train_loader):
            Caption_model_optimizer.step()
            Caption_model_lr_scheduler.step()
            Caption_model_optimizer.zero_grad(set_to_none=True)

        # Keep track of metrics
        cap_top5 = accuracy(scores, targets, 3)
        prediction = torch.argmax(pre_flag, 1)
        correct += (prediction == changeflag_buff).sum().float()
        total += len(changeflag_buff)
        acc_str = (correct / total) * 100

        losses.update(loss.item(), args.batch_size)
        losses_cap.update(loss_cap.item(), args.batch_size)
        pre_flag_losses.update(pre_flag_loss.item(), args.batch_size)
        cap_top5accs.update(cap_top5)
        batch_time.update(time.time() - start)

        start = time.time()
        if idx % args.print_freq == 0:
            print("Epoch:{}/{} step:{}/{} Loss:{:.4f} AVG_Loss:{:.4f} CAP_Loss:{:.4f} CAP_AVG_Loss:{:.4f} "
                  "Flag_Loss:{:.4f} CAP_Acc:{:.2f} Flag_Acc:{:.2f} Batch_time:{:.2f}s"
                  .format(epoch + 1, args.epochs, idx + 0, len(train_loader), losses.val, losses.avg,
                          losses_cap.val, losses_cap.avg, pre_flag_losses.val,
                          cap_top5accs.val, acc_str, batch_time.val), flush=True)
    return {'loss': losses.avg, 'caption_loss': losses_cap.avg}


def main(args):
    if args.stop_criteria < 0:
        raise ValueError('--stop_criteria must be non-negative (0 disables early stopping).')
    print(time.strftime("%m-%d  %H : %M : %S", time.localtime(time.time())))
    configure_randomness(args.seed, args.deterministic)

    drive_store = None
    if args.drive_checkpoint_folder_id:
        if os.path.realpath(args.savepath).startswith('/content/drive/'):
            raise ValueError('Drive API uploads require a local --savepath outside /content/drive.')
        from drive_checkpoints import DriveCheckpoints
        drive_store = DriveCheckpoints(args.drive_checkpoint_folder_id)

    start_epoch = 0
    best_bleu4 = 0.  # validation BLEU-4 so far
    epochs_since_improvement = 0

    settings = model_settings(args)
    args.prefix_length = prefix_length(settings)
    print("Train both prefix and GPT") if args.finetune_gpt2 else print("Train only prefix")

    print('Initializing model and optimizer...', flush=True)
    Caption_model = build_model(settings, cls_model_path=args.cls_model_path)
    Caption_model_optimizer = torch.optim.Adam(params=filter(lambda p: p.requires_grad, Caption_model.parameters()),
                                               lr=args.model_lr)
    # gamma=1: the original scheduler never changes the learning rate; kept for fidelity.
    Caption_model_lr_scheduler = StepLR(Caption_model_optimizer, step_size=900, gamma=1)
    Caption_model = Caption_model.to(device)
    trainable = sum(p.numel() for p in Caption_model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {trainable / 1e6:.2f}M', flush=True)

    if args.checkpoint:
        checkpoint = read_checkpoint(args.checkpoint, device)
        if 'optimizer' not in checkpoint:
            raise ValueError('This checkpoint holds no training state (e.g. a converted release checkpoint); '
                             'it can be evaluated, but training cannot resume from it.')
        if complete_settings(checkpoint['model_settings']) != settings:
            raise ValueError(f"Model settings differ from the checkpoint: {checkpoint['model_settings']}")
        load_saved_weights(Caption_model, checkpoint['model'], settings)
        Caption_model_optimizer.load_state_dict(checkpoint['optimizer'])
        Caption_model_lr_scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        epochs_since_improvement = checkpoint['epochs_since_improvement']
        best_bleu4 = checkpoint['best_bleu4']
        if args.epochs <= start_epoch:
            raise ValueError(f'--epochs must exceed {start_epoch}; it is the total epoch target.')
        print(f'Resuming at epoch {start_epoch + 1}; total epoch target: {args.epochs}.')

    print("Checkpoint_savepath:{}".format(args.savepath))

    loader_seed = {'worker_init_fn': seed_worker} if args.seed is not None else {}
    train_loader = torch.utils.data.DataLoader(
        CaptionDataset(args.clip_model_type, args.dataset_name, args.data_folder, args.data_name, 'TRAIN',
                       prefix_length=args.prefix_length),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0, **loader_seed)
    # Validation captions one item per image pair, as the original evaluation did.
    val_loader = torch.utils.data.DataLoader(
        one_item_per_pair(CaptionDataset(args.clip_model_type, args.dataset_name, args.data_folder,
                                         args.data_name, 'VAL', prefix_length=args.prefix_length)),
        batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0)
    print(f'Training data: {len(train_loader)} batches per epoch; validation: {len(val_loader)} image pairs.',
          flush=True)
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    checkpoint_name = 'PromptCC_' + re.sub(r'[^A-Za-z0-9]', '_', args.clip_model_type)

    for epoch in range(start_epoch, args.epochs):
        # Stop after stop_criteria epochs without improvement; decay the learning rate every 3.
        if args.stop_criteria and epochs_since_improvement >= args.stop_criteria:
            print("the model has not improved in the last {} epochs".format(args.stop_criteria))
            break
        if epochs_since_improvement > 0 and epochs_since_improvement % 3 == 0:
            adjust_learning_rate(Caption_model_optimizer, 0.7)

        print(time.strftime("%m-%d  %H : %M : %S", time.localtime(time.time())))
        train_stats = train(args, train_loader=train_loader, Caption_model=Caption_model,
                            Caption_model_optimizer=Caption_model_optimizer,
                            Caption_model_lr_scheduler=Caption_model_lr_scheduler, epoch=epoch)

        # Validation decides with the classifier's predicted flag, as the original did. The
        # original also ran a pass with the real flag first, whose scores it did not use.
        print(f'Epoch {epoch + 1}/{args.epochs}: validating...', flush=True)
        results = evaluate(args, val_loader, tokenizer, Caption_model, flag_modes=('predicted',))
        metrics = results['predicted']['metrics']

        recent_bleu4 = metrics["Bleu_4"]
        is_best = recent_bleu4 > best_bleu4
        best_bleu4 = max(recent_bleu4, best_bleu4)
        if not is_best:
            epochs_since_improvement += 1
            print("\nEpochs since last improvement: %d\n" % (epochs_since_improvement))
        else:
            epochs_since_improvement = 0

        record = {'epoch': epoch + 1, 'metrics': {k: float(v) for k, v in metrics.items()},
                  'classifier_accuracy': results['predicted']['classifier']['accuracy'],
                  'train': train_stats, 'learning_rate': Caption_model_optimizer.param_groups[0]['lr'],
                  'best_bleu4': float(best_bleu4), 'epochs_since_improvement': epochs_since_improvement}
        print(f'Epoch {epoch + 1}/{args.epochs}: '
              + ' | '.join(f'{name}: {float(value):.4f}' for name, value in metrics.items()), flush=True)
        os.makedirs(args.savepath, exist_ok=True)
        with open(os.path.join(args.savepath, 'training_metrics.jsonl'), 'a') as stream:
            stream.write(json.dumps(record) + '\n')

        state = {'format_version': FORMAT_VERSION, 'model_settings': settings,
                 'model': saved_weights(Caption_model, settings),
                 'optimizer': Caption_model_optimizer.state_dict(),
                 'scheduler': Caption_model_lr_scheduler.state_dict(),
                 'epoch': epoch, 'epochs_since_improvement': epochs_since_improvement,
                 'best_bleu4': float(best_bleu4), 'metrics': record['metrics'],
                 'seed': args.seed, 'deterministic': args.deterministic}
        save_checkpoint(args, checkpoint_name, state, is_best, drive_store=drive_store)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Image_Change_Captioning')
    # Data parameters
    dataset_name = "LEVIR_CC"
    parser.add_argument('--dataset_name', default=dataset_name)
    parser.add_argument('--data_folder', default="./data/" + dataset_name,
                        help='folder with data files saved by create_input_files.py.')
    parser.add_argument('--data_name', default=dataset_name + "_5_cap_per_img", help='base name shared by data files.')
    parser.add_argument('--cls_model_path', default='./checkpoints/classification_model/cls_model.pth.tar',
                        help="the authors' pretrained classifier (cls_model.pth.tar).")

    # Model parameters
    parser.add_argument('--clip_model_type', default="ViT-B/32", choices=('ViT-B/32',))
    parser.add_argument('--decoder_mode', default="gpt2", help='gpt2 name')
    parser.add_argument('--finetune_gpt2', action='store_true', default=False)
    parser.add_argument('--prompt_len', type=int, default=5)
    parser.add_argument('--uni_prompt_1_len', type=int, default=5)
    parser.add_argument('--len_change_emmbed', type=int, default=1)
    parser.add_argument('--num_layers', type=int, default=23, help="tens digit: layers of the first transformer "
                                                                   "encoder; ones digit: layers of the second")
    parser.add_argument('--harmonic_alpha', type=float, default=0.0,
                        help='harmonic smoothing of the CLIP patch features of the caption branch on a shared '
                             'graph (the classifier sees unsmoothed features); 0 disables it.')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=40,
                        help='total epoch target, including completed epochs when resuming (subject to early stopping).')
    parser.add_argument('--stop_criteria', type=int, default=12,
                        help='stop after this many epochs without validation BLEU-4 improvement; '
                             '0 disables early stopping (paper: 10).')
    parser.add_argument('--batch_size', type=int, default=16, help='batch_size')
    parser.add_argument('--accum_steps', type=int, default=3,
                        help='batches per optimizer step (gradient accumulation; original: 3).')
    parser.add_argument('--print_freq', type=int, default=100, help='print training stats every __ batches.')
    parser.add_argument('--workers', type=int, default=4, help='for data-loading')
    parser.add_argument('--model_lr', type=float, default=1e-4, help='learning rate.')
    parser.add_argument('--grad_clip', type=float, default=5., help='clip gradients at an absolute value of.')
    parser.add_argument('--checkpoint', default=None, help='checkpoint to resume; epochs is the total target.')

    # Validation
    parser.add_argument('--beam_size', type=int, default=3, help='beam_size.')
    parser.add_argument('--savepath', default="./checkpoints/train/")
    parser.add_argument('--drive_checkpoint_folder_id', default=None,
                        help='Drive folder ID for verified uploads and replacement of previous checkpoints; '
                             'requires a local savepath.')
    add_seed_arguments(parser)

    main(parser.parse_args())
