# SGF-Net

### Semantics-Guided End-to-End Fusion Network for Infrared and Visible Images

Xiao Lin, Xu Chen, Yan Li, and Ping Li.

## Requirements

```bash
python -m pip install -r requirements.txt
```

## To Train

Use paired visible and infrared images with matching relative filenames. Set `--sam-checkpoint` and `--sam-type` to match your SAM weights.

```bash
python train.py \
  --vis-dir data/train/vis \
  --ir-dir data/train/ir \
  --sam-checkpoint weights/sam_vit_h_4b8939.pth \
  --sam-type vit_h \
  --output-dir checkpoints/run01 \
  --device cuda:0 \
  --batch-size 4 \
  --img-size 256 \
  --epochs 100 \
  --warmup-epochs 10
```

## To Test

Testing fuses the original visible image with the randomly deformed infrared image and saves one fused grayscale JPEG per pair.

```bash
python inference.py \
  --vis-dir data/test/vis \
  --ir-dir data/test/ir \
  --checkpoint checkpoints/run01/models/epoch_0100.pth \
  --output-dir outputs/run01 \
  --img-size 256 \
  --device cuda:0 \
  --workers 0
```
