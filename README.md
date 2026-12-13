# Efficient Image Super-Resolution (ESR) with SPAN

**Course:** CS302 – Computer Vision  
**Project:** Efficient Super-Resolution through Model Quantization and Pruning
**Framework:** PyTorch, ONNX, ONNX Runtime

## 1. Project Overview

This project investigates efficient single-image super-resolution (SISR), focusing on the trade-off between image reconstruction quality and computational efficiency.

The project uses **SPAN (Swift Parameter-free Attention Network)** as its primary deep learning model for 4× image super-resolution. Several approaches are implemented and evaluated:

- Bicubic interpolation
- Lanczos interpolation
- Original SPAN (FP32)
- SPAN with INT8 Post-Training Quantization (PTQ)
- SPAN with INT8 Quantization-Aware Training (QAT)
- SPAN with Post-Training Structure Pruning

The main objectives are:

1. Establish interpolation-based baselines for image super-resolution.
2. Evaluate the reconstruction performance of the original SPAN model.
3. Apply INT8 quantization to reduce model size and inference cost.
4. Compare PTQ and QAT in terms of reconstruction quality and efficiency.
5. Investigate the trade-off between model compression and image quality.

## 2. Methodology

### 2.1 Interpolation Baselines

Two conventional interpolation methods are implemented as baselines.

**Bicubic Interpolation**

Bicubic interpolation estimates new pixel values using a cubic function over neighboring pixels. It provides a relatively smooth reconstruction and serves as a conventional baseline.

**Lanczos Interpolation**

Lanczos interpolation uses a windowed sinc function to reconstruct image details. It can preserve sharper edges compared with simpler interpolation methods, although ringing artifacts may occur.

Both methods are evaluated using the same image dataset and upscaling factor as SPAN.

### 2.2 SPAN – Original FP32 Model

SPAN is a lightweight deep learning architecture designed for efficient image super-resolution.

Unlike conventional interpolation, SPAN learns image reconstruction from training data. It takes a low-resolution image as input and predicts a corresponding high-resolution image.

The original model uses floating-point 32-bit (FP32) computation.

This model serves as the reference for evaluating the effects of quantization.

### 2.3 INT8 Post-Training Quantization (PTQ)

Post-Training Quantization converts an already-trained FP32 model into a lower-precision representation without requiring additional model training.

The PTQ workflow consists of:

1. Load the pretrained SPAN checkpoint.
2. Export the model into ONNX format.
3. Prepare representative calibration images.
4. Generate low-resolution inputs using bicubic downsampling.
5. Run static quantization using ONNX Runtime.
6. Evaluate the resulting quantized model.

**Quantization configuration:**

- Format: ONNX QDQ
- Precision: INT8
- Calibration method: MinMax
- Activation type: UINT8
- Weight type: INT8
- Weight quantization: Per-channel

The calibration dataset provides representative input distributions that allow the quantization process to determine appropriate scaling factors.

The resulting model is exported as an INT8-quantized ONNX model.

### 2.4 Quantization-Aware Training (QAT)

Quantization-Aware Training introduces quantization effects during model training or fine-tuning.

Unlike PTQ, which quantizes a pretrained model directly, QAT allows the model to adapt to quantization errors during optimization.

The implementation introduces fake quantization operations into the SPAN architecture.

The general workflow is:

1. Load the pretrained FP32 SPAN checkpoint.
2. Prepare the model for QAT.
3. Insert fake quantization operations.
4. Fine-tune the model using the training dataset.
5. Save the QAT checkpoints.
6. Evaluate the resulting model against the original FP32 and PTQ models.

The training process uses a reconstruction loss to minimize the difference between predicted super-resolution images and their corresponding ground-truth HR images.

**Important implementation distinction:**

The custom QAT implementation simulates INT8 quantization during training using floating-point operations. Fake quantization does not automatically mean that the model executes using native INT8 hardware instructions.

Therefore, QAT reconstruction results and actual INT8 deployment performance should be evaluated separately.

### 2.5 Post-Training Structured Pruning

In addition to quantization, this project explores structured channel pruning to reduce the computational complexity of the SPAN architecture.

Unlike PTQ and QAT, which reduce the numerical precision of model weights and activations, structured pruning removes selected feature channels from the network entirely.

#### Pruning Strategy

The implementation uses a global L1-norm-based channel importance criterion.

First, the pretrained SPAN checkpoint is loaded. The importance of each feature channel is calculated by aggregating the absolute weight values of its corresponding output filters across selected convolutional layers:
- Initial convolution (conv_1)
- All convolutional layers in the six SPAB blocks
- Final feature convolution (conv_2)

The importance score for channel (c) is: [I_c = \sum_{l \in L}\sum_{i,j,k}|W_{l,c,i,j,k}|]

Channels with larger importance scores are considered more significant.

The algorithm then selects the top-K channels and removes the remaining channels from the network.

## 3. Project Structure

The following structure describes the main components of the project. Exact script names and additional files may vary between experiment branches.

```text
ESR_Project/
│
├── models/
│   ├── SPAN.py
│   ├── bicubic.py
│   └── lanczos.py
│
├── utils/
│   ├── utils_evaluate.py
│   └── utils_image_processor.py
│
├── quantization_aware_training/
│   ├── quantize_SPAN_QAT.py
│   ├── train_SPAN_QAT.py
│   └── evaluate_QAT.py
│
├── post_training_quantization/
│   ├── export_span.py
│   ├── evaluate_PTQ.py
│   └── quantize_SPAN.py
│
├── post_training_structured pruning/
│   ├── evaluate_pruned.py
│   └── prune_SPAN.py
│
├── pruning_analysis/
│
├── model_zoo/
│   ├── SPAN.pth
│   ├── SPAN.onnx
│   ├── SPAN_int8.onnx
│   ├── SPAN_pruned_24.pth
│   ├── SPAN_pruned.pth
│   ├── span_qat_train/
│   └── SPAN_QAT.pth
│
├── datasets/
│   ├── DIV2K_train_HR/
│   ├── DIV2K_LSDIR_valid_HR/
│   └── DIV2K_LSDIR_valid_LR/
│
├── results/
│
├── compilation.py
├── run.sh
└── README.md
```

## 4. Dataset

The project uses high-resolution images from the DIV2K/LSDIR datasets.

| Dataset | Purpose |
|---|---|
| DIV2K Training HR | QAT training |
| DIV2K/LSDIR Validation HR | Model evaluation |

The main experiment uses a 4× upscaling factor.

For HR-only evaluation, low-resolution images are generated through bicubic downsampling.

For training, corresponding LR and HR image pairs are prepared from the original HR images.

**Input preprocessing:**

- Convert images to RGB.
- Convert pixel values to floating-point values.
- Normalize pixel values to [0, 1].
- Convert image layout from HWC to CHW.
- Add a batch dimension to obtain NCHW tensors.

The same preprocessing convention should be maintained across the FP32, PTQ, and QAT evaluation pipelines.

## 5. Installation

### Requirements

The project uses the following main dependencies:

- Python
- PyTorch
- NumPy
- Pillow
- scikit-image
- tqdm
- ONNX
- ONNX Runtime

Install the required packages:

```bash
pip install -r requirements.txt
```

The appropriate PyTorch and ONNX Runtime versions depend on the execution environment.

## 6. Running the Experiments

Run commands from the project root unless otherwise specified.

### 6.1 Run the Main Evaluation

The main controller is `compilation.py`, with `run.sh` serving as the execution script.

```bash
chmod +x run.sh
./run.sh
```

The model selection used by the controller is:

| Model ID | Model |
|---|---|
| 0 | Bicubic  |
| 1 | Lanczos  |
| 2 | SPAN     |
| 3 | SPAN PTQ |
| 4 | SPAN QAT |

### 6.2 Evaluate the Original SPAN Model

Load the pretrained checkpoint:

```text
model_zoo/SPAN.pth
```

The model can then be evaluated using the shared evaluation utility.

### 6.3 Export SPAN to ONNX

Export the pretrained SPAN model to ONNX before applying PTQ.

The expected output is:

```text
model_zoo/SPAN.onnx
```

The ONNX model uses the following interface:

| Parameter | Configuration |
|---|---|
| Input name | `lr` |
| Output name | `sr` |
| Input datatype | FP32 |
| Input layout | NCHW |
| ONNX opset | 17 |

Example dummy input shape:

```python
dummy_input = torch.randn(1, 3, 64, 64)
```

The export should preserve the model's expected input preprocessing and output scaling.

### 6.4 Run INT8 PTQ

The PTQ pipeline uses representative calibration images and ONNX Runtime static quantization.

The main stages are:

1. Prepare calibration data.
2. Export the original SPAN model.
3. Apply static quantization.
4. Save the quantized ONNX model.
5. Evaluate the resulting model.

Expected output:

```text
model_zoo/SPAN_int8.onnx
```

### 6.5 Run QAT

The QAT workflow prepares the pretrained model with fake quantization and fine-tunes it using HR training images.
The trained checkpoints are saved for subsequent evaluation.
Expected final checkpoint:

```text
model_zoo/SPAN_QAT.pth
```

Evaluate the resulting checkpoint using the QAT evaluation script.

### 6.5 Run Prune
The script performs the following operations:
1. Load the pretrained SPAN checkpoint.
2. Calculate global channel importance.
3. Select the most important channels.
4. Construct the reduced SPAN architecture.
5. Transfer the selected pretrained weights.
6. Save the pruned checkpoint.
7. Perform a dummy inference test to verify the output dimensions.

#### Run the pruning process:
```text
python pruning/prune_SPAN.py \
    --checkpoint model_zoo/SPAN.pth \
    --keep_channels 20 \
    --output model_zoo/SPAN_pruned_20.pth
```

## 7. Evaluation Metrics

The project evaluates reconstruction quality and computational efficiency.

### 7.1 Peak Signal-to-Noise Ratio (PSNR)

PSNR measures pixel-level reconstruction error between the predicted SR image and the ground-truth HR image.

Higher PSNR indicates lower reconstruction error.

### 7.2 Structural Similarity Index (SSIM)

SSIM evaluates structural similarity between two images based on luminance, contrast, and structure.

Higher SSIM indicates greater structural similarity.

### 7.3 Inference Time

Inference time measures how long the model takes to generate a super-resolution image.

Lower inference time indicates faster execution.

For fair comparisons, hardware, runtime, warm-up, synchronization, and preprocessing should be documented.

## 8. Results and Comparison

The following table is intended to summarize the final experimental results.

Normal SPAN:
- Images evaluated: 100
- Scale factor: x4
- Average PSNR: 25.0332 dB
- Average SSIM: 0.7608
- Average inference time: 0.507113 seconds
- Total inference time: 50.7113 seconds

SPAN_PTQ_INT8
- Images evaluated: 100
- Scale factor: x4
- Average PSNR: 22.4699 dB
- Average SSIM: 0.5413
- Average inference time: 0.143968 seconds
- Total inference time: 14.3968 seconds

SPAN_QAT
- Images evaluated: 100
- Scale factor: x4
- Average PSNR: 23.3316 dB
- Average SSIM: 0.6582
- Average inference time: 0.492098 seconds
- Total inference time: 49.2098 seconds 

PS. The time improved compared to the presentation
since model was trained on LR dataset rather than resampling HR (Bicubic) like other models

Pruning: In results/pruning_results.txt

## 9. Implementation Considerations

Several implementation details are important for reproducibility.

### Image Normalization

The input images are converted into floating-point tensors and divided by 255.

```python
image = np.array(image).astype(np.float32) / 255.0
```

Avoid applying additional normalization unless required by the model implementation.

### Image Output

Predicted values should be clipped to the valid image range before conversion into an 8-bit image.

```python
sr = np.clip(sr, 0.0, 1.0)
```

### Model Checkpoint Compatibility

The SPAN architecture must match the checkpoint being loaded.

A mismatch in feature-channel dimensions can cause state dictionary loading errors. Do not bypass genuine architecture mismatches using `strict=False`.

### Timing Measurements

For CUDA inference, synchronize the device before and after timing to avoid measuring asynchronous execution incorrectly.

Also distinguish model inference time from image loading, preprocessing, and saving time.

### ONNX Quantization

An ONNX model may retain FP32 inputs and outputs while using quantized operations internally.

Consequently, inspect the ONNX graph when verifying INT8 quantization rather than relying only on the model's input/output datatype.

## 10. Limitations

- Quantization may reduce reconstruction quality.
- PTQ depends on representative calibration data.
- QAT requires additional training time and computational resources.
- Fake quantization does not guarantee native INT8 execution.
- Performance measurements depend on hardware and runtime configuration.
- Different preprocessing or image degradation pipelines can produce misleading comparisons.

## 11. Conclusion

This project explores the application of model quantization to efficient image super-resolution using SPAN.

By comparing FP32 inference, INT8 PTQ, and QAT, the project investigates the relationship between reconstruction quality and computational efficiency.

The experiments successfully demonstrated the effectiveness of INT8 quantization in reducing model size. QAT also improved image reconstruction quality compared to PTQ INT8 and achieved shorter inference times than the baseline SPAN model. However, both quantized models still produced lower image quality than the original FP32 SPAN model, reflecting the expected trade-off between computational efficiency and reconstruction fidelity.

Structured pruning successfully reduced the number of model parameters.
- The 24-channel model reduced parameters by 25.43%.
- The 20-channel model reduced parameters by 47.15%.
- Both pruned models experienced substantial degradation in PSNR and SSIM.
- The current weight-magnitude-based channel selection method did not preserve reconstruction quality.
- Inference-time improvements were not consistent enough to establish a reliable speedup.
---
