from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from args import parse_inference_args


def main(argv=None):
    args = parse_inference_args(argv)
    from model.sgf_net import SGFNet
    from model.ssd_fp import SSDFP
    from utils.checkpoint import load_model_weights, read_checkpoint
    from utils.data import PairedImageDataset
    from utils.utils import save_image

    device = torch.device(args.device)
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint.get('config', {}) if checkpoint.get('format_version') == 1 else {}
    img_size = args.img_size if args.img_size is not None else config.get('img_size', 256)
    model = SGFNet(img_size=img_size, small_window=config.get('small_window', 16),
                   large_window=config.get('large_window', 26)).to(device)
    source = load_model_weights(model, checkpoint)
    model.eval()
    deformation = SSDFP().to(device)
    dataset = PairedImageDataset(args.vis_dir, args.ir_dir, img_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers)
    outputs_seen = set()
    output_paths = []
    for name in dataset.relative_names:
        output = args.output_dir / Path(name).with_suffix('.jpg')
        resolved = output.resolve()
        if resolved in outputs_seen:
            raise ValueError(f'Multiple source names would produce the same JPEG: {output}')
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'Refusing to overwrite an existing image: {output}')
        outputs_seen.add(resolved)
        output_paths.append(output)
    with torch.inference_mode():
        for (vis, ir, _), output in tqdm(zip(loader, output_paths), total=len(dataset), desc='SGF-Net fusion'):
            vis = vis.to(device)
            ir = ir.to(device)
            _, ir_deformed, _, _, _ = deformation(vis, ir)
            prediction = model(vis, ir_deformed)['fused']
            save_image(prediction[0], output)
    print(f'Saved {len(dataset)} fused JPEG images to {args.output_dir} ({source} weights)')


if __name__ == '__main__':
    main()
