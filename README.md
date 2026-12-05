# Working Pipeline:

## 1. Overview:

This project implements and evaluates different image Super-Resolution (SR) methods. It provides a unified evaluation pipeline that allows different algorithms to be executed under consistent configurations.

The pipeline separates algorithm implementations from execution management:

- **`run.sh`**: Main launcher for configuring and running experiments.
- **`compilation.py`**: Central controller responsible for model selection, device detection, and execution.
- **`models/`**: Contains individual SR algorithm implementations.
- **`datasets/`**: Stores the input image datasets.
- **`results/`**: Stores reconstructed images and evaluation outputs.

## 2. Structure:

```text
ESR_Project/
│
├── run.sh
├── compilation.py
│
├── models/
│   ├── bicubic.py
│   ├── lanczos.py
│   └── SPAN.py
│ 
├── model_zoo/
│   ├── SPAN.pth
│   └── SPAN_Quantization.pth
│
├── datasets/ (1000 images in total)
│   └── DIV2K_LSDIR_valid_HR/ (first 100 for test, the other for validation)
│       ├── image001.png
│       ├── image002.png
│       └── ...
│   └── DIV2K_train_HR/ (800 images for training)
│
└── results/
    ├── bicubic/
    ├── lanczos/
    └── SPAN/
```

## 3. Working Pipeline:
- Configure `run.sh` to select model and device
- Record output
- Compare data


## 4. Notes and Limitations:
- The current dataset configuration uses the first 100 images in `DIV2K_LSDIR_valid_HR`.
- GPU acceleration depends on the individual model implementation.
- For fair comparisons, all models should use the same input images, scaling factor, degradation protocol, and evaluation metrics.
- Model-specific preprocessing and checkpoint configurations should be documented separately.
