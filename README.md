# Fast ONNX Upscaler Web

A lightweight, local and GPU-accelerated image upscaler built with **Flask, ONNX Runtime and DirectML**, focused on running AI upscaling models efficiently on Windows — including AMD GPUs.

The project provides a modern web interface for testing and using ONNX super-resolution models directly on your own machine.

---

## Features

* Local web interface
* ONNX Runtime inference
* DirectML acceleration
* CPU fallback
* Support for FP16 and FP32 models
* Automatic model detection
* Tile-based image processing
* Tile overlap to reduce visible seams
* Automatic tile fallback on memory-related errors
* Batch image processing
* PNG, JPEG and WebP output
* Before / after comparison
* Interactive comparison slider
* Synchronized zoom
* Image panning
* Mouse wheel zoom
* Fullscreen preview
* Reset view controls
* Real-time processing progress
* Model metadata inspection
* Fully local frontend
* No cloud processing required

---

## Why this project?

Running image upscaling models locally can be unnecessarily complicated, especially on GPUs that do not use CUDA.

Fast ONNX Upscaler Web was created to provide a simple interface for running ONNX super-resolution models with GPU acceleration through **DirectML**.

This makes it especially useful for:

* AMD GPUs
* Intel GPUs
* Windows systems
* Low VRAM environments
* Testing multiple ONNX upscale models
* Anime and illustration upscaling
* Game screenshots
* Textures
* Photos

---

## Interface

The application provides a browser-based interface where you can:

1. Select an ONNX model
2. Add one or multiple images
3. Configure tile size
4. Configure tile overlap
5. Select the output format
6. Start the upscale process
7. Monitor processing progress
8. Compare the original and upscaled images interactively

### Comparison Viewer

The image comparison system includes:

* Original image on the left
* Upscaled image on the right
* Adjustable comparison divider
* Click-and-drag image navigation
* Synchronized movement between both images
* Mouse wheel zoom
* Fullscreen preview

Quick shortcuts:

```text
1 = Original
2 = 50/50 comparison
3 = Upscaled
0 = Reset view

+ = Zoom in
- = Zoom out
```

---

## Tile Processing

Instead of sending the entire image to the neural network at once, the application can divide the image into smaller tiles.

Example:

```text
Original Image

┌──────────┬──────────┬──────────┐
│          │          │          │
│  Tile 1  │  Tile 2  │  Tile 3  │
│          │          │          │
├──────────┼──────────┼──────────┤
│          │          │          │
│  Tile 4  │  Tile 5  │  Tile 6  │
│          │          │          │
└──────────┴──────────┴──────────┘
```

Each tile is processed individually and then reconstructed into the final image.

This greatly reduces VRAM usage.

---

## Tile Padding

Tiles near the image borders may have different dimensions.

Some DirectML models can fail when the input shape changes during inference.

To avoid this, Fast ONNX Upscaler Web pads border tiles so that every inference receives the same tensor dimensions.

Example:

```text
Tile Size: 256
Overlap: 16

GPU Input:

288 × 288
288 × 288
288 × 288
288 × 288
...
```

Even border tiles maintain the same input dimensions.

The padded areas are automatically cropped when reconstructing the final image.

---

## Recommended Tile Settings

A good starting point is:

```text
Tile Size: 256
Overlap: 16
```

For GPUs with more available memory:

```text
Tile Size: 384
Overlap: 16
```

or:

```text
Tile Size: 512
Overlap: 16
```

Smaller tile sizes reduce VRAM usage but may increase processing time.

Larger tiles usually improve performance but require more memory.

---

## DirectML

The project uses the ONNX Runtime DirectML Execution Provider.

DirectML allows ONNX models to run on hardware supported by DirectX 12.

This includes many:

* AMD GPUs
* Intel GPUs
* NVIDIA GPUs

The application automatically checks the available ONNX Runtime execution providers.

Example:

```text
Providers:
DmlExecutionProvider
CPUExecutionProvider
```

If DirectML is unavailable, ONNX Runtime can fall back to CPU execution.

---

## Requirements

### Operating System

Windows 10 or Windows 11 is recommended.

### Python

Recommended:

```text
Python 3.10+
```

### GPU

A DirectX 12 compatible GPU is recommended.

---

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Enter the project folder:

```bash
cd fast-onnx-upscaler-web
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## ONNX Runtime with DirectML

For GPU acceleration on Windows:

```bash
pip install onnxruntime-directml
```

You should normally avoid installing both `onnxruntime` and `onnxruntime-directml` in the same Python environment.

You can check the available providers with:

```python
import onnxruntime as ort

print(ort.get_available_providers())
```

Expected output:

```text
['DmlExecutionProvider', 'CPUExecutionProvider']
```

---

## Adding Models

Place your `.onnx` models inside the project's model directory.

Example:

```text
models/
├── 2x_model_fp16.onnx
├── 2x_model_fp32.onnx
├── 4x_anime.onnx
└── realesrgan.onnx
```

The application will automatically detect the models.

---

## Supported Model Inputs

The application is designed primarily for super-resolution ONNX models using image tensors such as:

```text
NCHW
```

Example:

```text
1 × 3 × Height × Width
```

FP16 models may use:

```text
tensor(float16)
```

FP32 models may use:

```text
tensor(float)
```

Compatibility may vary depending on how the model was exported.

---

## Running the Application

You can run the application using:

```bash
python app.py
```

or use:

```text
run.bat
```

The server should start at:

```text
http://localhost:5000
```

Open that address in your browser.

---

## Project Structure

```text
fast-onnx-upscaler-web/
│
├── app.py
├── index.html
├── requirements.txt
├── run.bat
├── README.md
│
├── models/
│   ├── model_1.onnx
│   ├── model_2.onnx
│   └── ...
│
└── ...
```

---

## Processing Pipeline

The basic processing pipeline is:

```text
Input Image
     │
     ▼
Image Decode
     │
     ▼
Tile Generator
     │
     ▼
Padding + Overlap
     │
     ▼
ONNX Runtime
     │
     ▼
DirectML / CPU
     │
     ▼
Tile Crop
     │
     ▼
Image Reconstruction
     │
     ▼
Output Image
```

---

## Output Formats

Supported output formats include:

### PNG

Best for maximum image quality and lossless output.

### JPEG

Useful when smaller file sizes are preferred.

### WebP

Good balance between quality and file size.

---

## Troubleshooting

### `DmlExecutionProvider` does not appear

Check your ONNX Runtime installation:

```bash
pip uninstall onnxruntime onnxruntime-directml
pip install onnxruntime-directml
```

Then verify:

```python
import onnxruntime as ort

print(ort.get_available_providers())
```

---

### DirectML error `80070057`

Some models may generate errors similar to:

```text
Non-zero status code returned while running Add node
80070057
Invalid parameter
```

This can occur because of unsupported operations, incompatible model exports or dynamic tensor shapes.

The application tries to keep tile input shapes consistent through automatic padding.

If the issue continues, try:

```text
Tile: 256
Overlap: 16
```

or test a different version of the ONNX model.

---

### Out of memory

Reduce the tile size.

For example:

```text
512 → 384 → 256 → 192 → 128
```

Smaller tiles require less VRAM.

---

### Processing is slow

Try:

* Using an FP16 model
* Increasing tile size
* Closing GPU-intensive applications
* Using DirectML instead of CPU
* Testing another model architecture

---

## FP16 vs FP32

### FP16

Advantages:

* Lower memory usage
* Potentially faster inference
* Better for lower VRAM GPUs

Possible disadvantage:

* Some models or operators may have compatibility issues

### FP32

Advantages:

* Better compatibility
* More stable on some models

Disadvantages:

* Higher memory usage
* Can be slower

---

## Planned Improvements

Future features planned for the project include:

* Automatic tile benchmark
* Automatic optimal tile selection
* GPU usage monitoring
* VRAM monitoring
* Processing ETA
* Tiles per second statistics
* Cancel processing button
* ONNX model warm-up
* Improved session cache
* Cursor-centered zoom
* True 1:1 image zoom
* Preview minimap
* Vulkan / NCNN backend support
* Model performance benchmark
* Drag-and-drop model installation
* Model profiles and presets

---

## NCNN / Vulkan

The project may support an NCNN Vulkan backend in the future.

The included Real-ESRGAN NCNN executable cannot directly run `.onnx` models.

NCNN normally uses model files such as:

```text
model.param
model.bin
```

Because of this, ONNX and NCNN are treated as separate inference backends.

---

## Privacy

All image processing is performed locally on your computer.

Images are not uploaded to an external AI service.

The Flask server runs locally at:

```text
127.0.0.1
```

---

## Technologies

This project uses:

* Python
* Flask
* ONNX Runtime
* DirectML
* NumPy
* Pillow
* HTML
* CSS
* JavaScript

---

## Contributing

Contributions, suggestions and improvements are welcome.

You can:

* Open an issue
* Report model compatibility problems
* Suggest new features
* Improve the interface
* Add support for additional inference backends
* Submit pull requests

---

## Disclaimer

Model compatibility depends on the ONNX graph, opset, operators and export configuration.

Not every ONNX super-resolution model is guaranteed to work with DirectML.

---

## Author

Developed by **Luudzy**.

GitHub:

```text
github.com/Luudzy
```

---

## License

Add the license you want to use for the project here.

For open-source projects, common options include:

* MIT License
* Apache License 2.0
* GNU GPL v3

---

If you like the project, consider giving it a star on GitHub.
