using OpenCvSharp;

namespace OpenVINOWithCSharp.Models;

/// <summary>
/// OCR result for a single text region
/// </summary>
/// <param name="BoundingBox">4 corner points [TL, TR, BR, BL]</param>
/// <param name="Text">Recognized text</param>
/// <param name="Score">Confidence score (0-1)</param>
/// <param name="Source">"detected" or "created"</param>
public record OcrResult(
    Point2f[] BoundingBox,
    string Text,
    float Score,
    string Source
);

/// <summary>
/// Timing information for OCR pipeline
/// </summary>
public record TimingInfo(
    double DetectionMs,
    double RecognitionMs,
    double TotalMs
);
