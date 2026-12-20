import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from args import parse_train_args


def create_optimizers(model, lr=0.0002):
    features = model.se_hfr
    feature_modules = (
        features.bfe, features.me_vis, features.me_ir, features.auxiliary_decoder,
        features.me_shared, features.primary_decoder, features.enhance_vis, features.enhance_ir,
    )
    return {
        'features': torch.optim.Adam([{'params': module.parameters()} for module in feature_modules], lr=0.0002),
        'dre_vis': torch.optim.Adam(features.dre_vis.parameters(), lr=0.0008),
        'dre_ir': torch.optim.Adam(features.dre_ir.parameters(), lr=0.0008),
        'hcmab_vis': torch.optim.Adam(model.sg_cfa.sgcmp.hcmab_vis.parameters(), lr=lr),
        'hcmab_ir': torch.optim.Adam(model.sg_cfa.sgcmp.hcmab_ir.parameters(), lr=lr),
        'fusion': torch.optim.Adam(model.sa_aff.parameters(), lr=0.0002),
    }


def set_attention_learning_rate(optimizers, epoch, epochs, warmup_epochs, lr, lr_target):
    if epoch < warmup_epochs:
        scheduled = lr + (lr_target - lr) * (epoch / warmup_epochs)
    else:
        scheduled = lr + 0.5 * (lr_target - lr) * (
            1 + math.cos((epoch - warmup_epochs) / (epochs - warmup_epochs) * math.pi)
        )
    for name in ('hcmab_vis', 'hcmab_ir'):
        for group in optimizers[name].param_groups:
            group['lr'] = scheduled * 4
    return scheduled * 4


def train_one_epoch(model, loader, objective, deformation, mask_provider, optimizers, device,
                    epoch):
    model.train()
    totals = {}
    progress = tqdm(loader, desc=f'Epoch {epoch + 1}', leave=False)
    for step, (vis, ir, _) in enumerate(progress):
        vis = vis.to(device)
        ir = ir.to(device)
        with torch.no_grad():
            vis_deformed, ir_deformed, _, index_r, _ = deformation(vis, ir)
            mask_target = mask_provider(vis)
        outputs = model.forward_training(vis, ir, vis_deformed, ir_deformed)
        total, terms = objective(outputs, vis, ir, vis_deformed, ir_deformed, index_r, mask_target)
        if not torch.isfinite(total):
            raise FloatingPointError(f'Non-finite training loss at epoch {epoch}, step {step}')
        for optimizer in optimizers.values():
            optimizer.zero_grad()
        total.backward()
        for optimizer in optimizers.values():
            optimizer.step()
        for name, value in {'total': total, **terms}.items():
            totals[name] = totals.get(name, 0.0) + value.item()
        progress.set_postfix(loss=f'{total.item():.4f}')
    return {name: value / len(loader) for name, value in totals.items()}


def main(argv=None):
    args = parse_train_args(argv)
    from loss.loss import FusionObjective
    from model.sgf_net import SGFNet
    from utils.checkpoint import save_checkpoint
    from utils.data import PairedImageDataset
    from utils.sam import SAMMaskProvider

    device = torch.device(args.device)
    model = SGFNet(img_size=args.img_size).to(device)
    dataset = PairedImageDataset(args.vis_dir, args.ir_dir, args.img_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers)
    if len(loader) == 0:
        raise ValueError('No complete training batch; reduce --batch-size or provide more image pairs')
    optimizers = create_optimizers(model, args.lr)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(small_window=16, large_window=26)
    if not args.sam_checkpoint.is_file():
        raise FileNotFoundError(args.sam_checkpoint)
    try:
        from model.ssd_fp import SSDFP
    except ModuleNotFoundError as error:
        if error.name == 'kornia':
            raise RuntimeError('Training SSD-FP requires Kornia 0.5.11; ordinary inference does not') from error
        raise
    deformation = SSDFP().to(device)
    mask_provider = SAMMaskProvider(args.sam_checkpoint, args.sam_type, device)
    objective = FusionObjective(args.img_size).to(device)
    model_dir = args.output_dir / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        attention_lr = set_attention_learning_rate(optimizers, epoch, args.epochs, args.warmup_epochs,
                                                   args.lr, args.lr_target)
        losses = train_one_epoch(model, loader, objective, deformation, mask_provider,
                                 optimizers, device, epoch)
        print(f'Epoch {epoch + 1}/{args.epochs}, HCMAB lr={attention_lr:.7g}: ' +
              ', '.join(f'{name}={value:.6f}' for name, value in losses.items()))
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            output = model_dir / f'epoch_{epoch + 1:04d}.pth'
            if output.exists():
                raise FileExistsError(f'Refusing to overwrite an existing checkpoint: {output}')
            save_checkpoint(output, model, epoch + 1, config)


if __name__ == '__main__':
    main()
