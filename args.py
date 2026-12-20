import argparse
from pathlib import Path


def _common_arguments(parser, image_size):
    parser.add_argument('--vis-dir', type=Path, required=True)
    parser.add_argument('--ir-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--img-size', type=int, default=image_size)
    parser.add_argument('--device', default='cuda:0', help='CUDA device (default: cuda:0); use cpu for CPU execution')
    parser.add_argument('--workers', type=int, default=4)


def parse_train_args(argv=None):
    parser = argparse.ArgumentParser(description='Train SGF-Net')
    _common_arguments(parser, 256)
    parser.add_argument('--sam-checkpoint', type=Path, required=True)
    parser.add_argument('--sam-type', type=str, required=True, help='SAM model type matching the checkpoint, e.g. vit_h')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--warmup-epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.0002, help='HCMAB base learning rate')
    parser.add_argument('--lr-target', type=float, default=0.001, help='HCMAB warmup target before the existing factor of four')
    parser.add_argument('--save-every', type=int, default=1, help='Checkpoint interval in epochs')
    return parser.parse_args(argv)


def parse_inference_args(argv=None):
    parser = argparse.ArgumentParser(description='Fuse image pairs with SGF-Net; no quality evaluation')
    _common_arguments(parser, None)
    parser.add_argument('--checkpoint', type=Path, required=True)
    return parser.parse_args(argv)
