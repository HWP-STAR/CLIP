import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from models import CLIP
from data import CLIPDataset, build_tokenizer, collate_fn
from utils import AverageMeter, warmup_cosine_schedule, save_checkpoint, load_checkpoint, get_param_groups


def parse_args():
    parser = argparse.ArgumentParser(description='Train CLIP from scratch on Flickr8k')
    # Data
    parser.add_argument('--vocab-size', type=int, default=1000)
    parser.add_argument('--text-max-len', type=int, default=77)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--patch-size', type=int, default=16)
    # Model
    parser.add_argument('--embed-dim', type=int, default=256)
    parser.add_argument('--n-head', type=int, default=4)
    parser.add_argument('--num-layers', type=int, default=4)
    parser.add_argument('--d-ff', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    # Training
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--wd', type=float, default=0.05)
    parser.add_argument('--warmup-steps', type=int, default=500)
    parser.add_argument('--min-lr-ratio', type=float, default=0.01)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--accum-steps', type=int, default=1)
    parser.add_argument('--use-amp', action='store_true', default=True)
    parser.add_argument('--log-interval', type=int, default=20)
    parser.add_argument('--save-interval', type=int, default=5)
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--output-dir', type=str, default='./output')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, val_loader, device):
    model.eval()
    meter = AverageMeter()
    for images, texts in val_loader:
        images = images.to(device, non_blocking=True)
        texts = texts.to(device, non_blocking=True)
        _, _, loss = model(images, texts)
        meter.update(loss.item(), images.size(0))
    return meter.avg


def train_one_epoch(model, loader, optimizer, scheduler, scaler, epoch, args, device):
    model.train()
    meter = AverageMeter()

    for batch_idx, (images, texts) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        texts = texts.to(device, non_blocking=True)

        with autocast('cuda', enabled=args.use_amp):
            _, _, loss = model(images, texts)
            loss = loss / args.accum_steps

        if args.use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        meter.update(loss.item() * args.accum_steps, images.size(0))

        if (batch_idx + 1) % args.accum_steps == 0:
            if args.grad_clip > 0:
                if args.use_amp:
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if args.use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        if batch_idx % args.log_interval == 0:
            lr = scheduler.get_last_lr()[0]
            scale = model.logit_scale.exp().item()
            print(f'Epoch {epoch:2d} [{batch_idx:4d}/{len(loader)}]  '
                  f'loss: {meter.avg:.4f}  lr: {lr:.2e}  scale: {scale:.2f}')

    return meter.avg


def main():
    args = parse_args()
    set_seed(args.seed)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}\nArgs: {args}\n')
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = build_tokenizer(vocab_size=args.vocab_size)
    vocab_size = len(tokenizer)
    print(f'Vocabulary size: {vocab_size}')

    train_dataset = CLIPDataset('train', args.img_size, args.text_max_len, tokenizer)
    val_dataset = CLIPDataset('validation', args.img_size, args.text_max_len, tokenizer)

    train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, args.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=4, pin_memory=True)

    model = CLIP(
        vocab_size=vocab_size,
        text_max_len=args.text_max_len,
        img_size=args.img_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        n_head=args.n_head,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        device=device
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {n_params:,}')

    param_groups = get_param_groups(model, weight_decay=args.wd)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-6)

    total_steps = args.epochs * len(train_loader) // args.accum_steps
    scheduler = warmup_cosine_schedule(optimizer, args.warmup_steps, total_steps, args.min_lr_ratio)
    scaler = GradScaler('cuda', enabled=args.use_amp)

    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(model, optimizer, scheduler, args.resume)
        print(f'Resumed from epoch {start_epoch}')

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                      scaler, epoch, args, device)
        val_loss = validate(model, val_loader, device)
        print(f'>>> Epoch {epoch} done — train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}\n')

        if (epoch + 1) % args.save_interval == 0:
            path = os.path.join(args.output_dir, f'checkpoint_epoch{epoch+1}.pth')
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, path)

    print('Training complete!')


if __name__ == '__main__':
    main()
