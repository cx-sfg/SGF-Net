# SGF-Net

### Semantics-Guided End-to-End Fusion Network for Infrared and Visible Images

Xiao Lin, Xu Chen, Yan Li, and Ping Li.

## Requirements

```bash
python -m pip install -r requirements.txt
```

### Install Segment Anything (SAM)

Install the original Segment Anything (SAM) package using the following command:

```bash
python -m pip install git+https://github.com/facebookresearch/segment-anything.git
```

Download the corresponding SAM checkpoint separately. Set `--sam-checkpoint` and `--sam-type` to match the downloaded weights.

## To Train

Use paired visible and infrared images with matching relative filenames. Set `--sam-checkpoint` and `--sam-type` to match your SAM weights.

```bash
python train.py \
  --vis-dir \
  --ir-dir \
  --sam-checkpoint \
  --sam-type \
  --output-dir \
  --device \
  --batch-size \
  --img-size \
  --epochs \
  --warmup-epochs
```

## To Test

Testing fuses the original visible image with the randomly deformed infrared image and saves one fused grayscale JPEG per pair.

```bash
python inference.py \
  --vis-dir \
  --ir-dir \
  --checkpoint \
  --output-dir \
  --img-size \
  --device \
  --workers
```
