# undertoneCNN Pipeline

## What is included
- `pipeline.py`: shared utilities for face detection (SSD DNN with Haar fallback), cheek ROI extraction, LAB-based undertone auto-labeling, and optional preprocessing.
- `train_undertone_cnn.py`: dataset build + MobileNetV3 training + checkpoint save.
- `predict_undertone_cnn.py`: single-image inference with optional preprocessing.
- `preprocessing.py`: compatibility wrapper that re-exports preprocessing utilities.

## Train
```bash
python train_undertone_cnn.py
```

## Predict
```bash
python predict_undertone_cnn.py --image udai.jpeg --prep none
```

Available `--prep` values:
- `none`
- `clahe_lab`
- `gray_world`
- `gamma`

## Face model files
The pipeline searches for `res10_300x300_ssd_iter_140000.caffemodel` in this order:
1. `undertoneCNN/`
2. `../skinToneCNN/`
3. `../skinToneRFT/`
4. `../skinToneSvm/`

If not found, it automatically falls back to Haar cascade face detection.
