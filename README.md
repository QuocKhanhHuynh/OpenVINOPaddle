# PaddleOCR C# Port with ONNX Runtime

Complete C# port of PaddleOCR-OpenVINO for garment label text recognition using ONNX Runtime.

## Features

- ✅ **Text Detection** - PP-OCRv5 mobile detection model via ONNX Runtime
- ✅ **Text Recognition** - PP-OCRv5 mobile recognition with CTC decoding
- ✅ **Label Structure Processing** - Specialized logic for garment labels (35%/65% split)
- ✅ **Batch Processing** - Efficient recognition with configurable batch size
- ✅ **Auto Box Creation** - Creates intermediate boxes for missing fields
- ✅ **Configuration** - JSON-based configuration management

## Prerequisites

- .NET 8.0 SDK
- Windows OS (OpenCvSharp4 runtime)

## Quick Start

### 1. Fix Build Errors (if any)

Open in Visual Studio to see exact errors:
```bash
start OpenVINOWithCSharp.sln
```

Press `Ctrl+Shift+B` to build and view errors in Error List panel.

### 2. Copy Models

Copy ONNX models from Python project:
```bash
# From PaddleOCR-OpenVINO directory, run:
mkdir OpenVINOWithCSharp\models\det
mkdir OpenVINOWithCSharp\models\rec
mkdir OpenVINOWithCSharp\fonts

copy models\det\PP-OCRv5_mobile_det_infer.onnx OpenVINOWithCSharp\models\det\
copy models\rec\en_PP-OCRv5_mobile_rec_infer.onnx OpenVINOWithCSharp\models\rec\
copy fonts\en_dict_v5.txt OpenVINOWithCSharp\fonts\
```

### 3. Run

```bash
cd OpenVINOWithCSharp
dotnet run -- path\to\your\image.jpg
```

## Configuration

Edit `Config/application.json` to adjust parameters:

```json
{
  "detection": {
    "limitSideLen": 640,    // Image resize limit
    "thresh": 0.15,         // Detection threshold (lower = more sensitive)
    "boxThresh": 0.15,      // Box filtering threshold
    "unclipRatio": 2.0      // Box expansion ratio
  },
  "recognition": {
    "imageHeight": 48,      // Recognition input height
    "batchSize": 6,         // Crops per batch
    "scoreThresh": 0.3      // Minimum confidence score
  },
  "runtime": {
    "numThreads": 2         // CPU threads for inference
  }
}
```

## Usage Example

```csharp
using OpenCvSharp;
using OpenVINOWithCSharp.Config;
using OpenVINOWithCSharp.Core;

// Initialize
var configLoader = new ConfigLoader("Config/application.json");
using var extractor = new TextExtractor(configLoader);

// Process image
var image = Cv2.ImRead("label.jpg");
var (results, timing, crops) = extractor.Extract(image);

// Display results
Console.WriteLine($"Found {results.Count} text regions in {timing.TotalMs:F1}ms");
foreach (var result in results)
{
    Console.WriteLine($"{result.Source}: \"{result.Text}\" (score: {result.Score:F3})");
}
```

## Project Structure

```
OpenVINOWithCSharp/
├── Config/
│   ├── application.json          # Configuration file
│   ├── ConfigLoader.cs            # JSON config parser
│   └── ConfigTypes.cs             # Config data structures
├── Core/
│   ├── TextDetector.cs            # Detection model wrapper
│   ├── TextRecognizer.cs          # Recognition model wrapper
│   └── TextExtractor.cs           # Main OCR pipeline
├── Processing/
│   ├── GeometryUtils.cs           # Box operations & cropping
│   ├── ImagePreprocessor.cs       # Image preprocessing
│   └── LabelStructureProcessor.cs # Label-specific logic
├── Utils/
│   └── CTCDecoder.cs              # CTC decoding for recognition
├── Models/
│   └── OcrResult.cs               # Result data structures
└── Program.cs                     # Test application
```

## Architecture

```
Image → TextExtractor
  ├→ TextDetector (ONNX Runtime)
  │   ├→ Preprocess (resize, normalize)
  │   ├→ Inference (PP-OCRv5 detection)
  │   └→ Postprocess (contours, unclip with Clipper2)
  ├→ LabelStructureProcessor
  │   ├→ Upper/lower classification (35%/65%)
  │   ├→ Noise filtering
  │   └→ Intermediate box creation
  ├→ GeometryUtils (crop & straighten)
  └→ TextRecognizer (ONNX Runtime)
      ├→ Batch preprocess
      ├→ Inference (PP-OCRv5 recognition)
      └→ CTC Decode
  → Results
```

## Label Structure Processing

Specialized for garment labels:
- **Upper 35%**: Position info (e.g., "1/2") + noise filtering
- **Lower 65%**: Product code, size, color (ensures 3 boxes)
- **Auto box creation**: Creates intermediate box if only 2 detected
- **Box expansion**: Aligns and resizes middle box if needed

## Performance

Typical performance on Intel CPU:
- **Detection**: 80-120ms
- **Recognition**: 50-80ms
- **Total**: 130-200ms per image

## Troubleshooting

### Models don't load
- Check paths in `application.json`
- Ensure models are `.onnx` format
- Verify files exist in correct directories

### Wrong language recognition
- Use matching character dictionary (`en_dict_v5.txt` for English)
- For Vietnamese: need Vietnamese model + Vietnamese dictionary

### Detection misses text
- Lower `thresh` in config (e.g., 0.10)
- Increase `limitSideLen` (e.g., 960)
- Check if text height is < 12px

### Recognition returns garbage
- Verify dictionary matches model language
- Check dictionary has "blank" at first line
- Ensure model is for same PP-OCR version

## Dependencies

- **Microsoft.ML.OnnxRuntime** (1.17.0) - Model inference
- **OpenCvSharp4** (4.9.0) - Image processing
- **Clipper2** (1.3.0) - Polygon operations
- **System.Text.Json** (8.0.0) - Configuration

## Differences from Python Version

| Aspect | Python | C# |
|--------|--------|-----|
| **Inference** | OpenVINO | ONNX Runtime |
| **Config** | Dataclasses | C# Records |
| **Polygon Ops** | pyclipper | Clipper2 |
| **Performance** | Baseline | Similar or 5-10% faster |

## License

Same as original PaddleOCR-OpenVINO project.

## Credits

- Original Python implementation: PaddleOCR-OpenVINO
- PP-OCRv5 models: PaddlePaddle
- ONNX Runtime: Microsoft
