using System.Diagnostics;
using OpenCvSharp;
using OpenVINOWithCSharp.Config;
using OpenVINOWithCSharp.Models;
using OpenVINOWithCSharp.Processing;

namespace OpenVINOWithCSharp.Core;

/// <summary>
/// Main OCR pipeline orchestrator combining detection and recognition
/// </summary>
public class TextExtractor : IDisposable
{
    private readonly TextDetector _detector;
    private readonly TextRecognizer _recognizer;
    private readonly bool _debug;

    public TextExtractor(ConfigLoader configLoader)
    {
        var detConfig = configLoader.GetDetectionConfig();
        var recConfig = configLoader.GetRecognitionConfig();
        var runtimeConfig = configLoader.GetRuntimeConfig();
        var debugConfig = configLoader.GetDebugConfig();

        _detector = new TextDetector(detConfig, runtimeConfig);
        _recognizer = new TextRecognizer(recConfig, runtimeConfig);
        _debug = debugConfig.Enabled;
    }

    /// <summary>
    /// Extract text from image using full OCR pipeline
    /// </summary>
    /// <param name="image">BGR image</param>
    /// <returns>Tuple of (results, timing, crops)</returns>
    public (List<OcrResult> results, TimingInfo timing, List<Mat> crops) Extract(Mat image)
    {
        var sw = Stopwatch.StartNew();
        
        // Initialize timing
        var timing = new TimingInfo(0, 0, 0);
        var crops = new List<Mat>();

        if (image == null || image.Empty())
        {
            Console.WriteLine("[WARNING] Empty image provided");
            return (new List<OcrResult>(), timing, crops);
        }

        // Step 1: Detection
        var t0 = sw.Elapsed.TotalMilliseconds;
        var boxes = _detector.DetectTextBoxes(image);
        var t1 = sw.Elapsed.TotalMilliseconds;
        var detectionMs = t1 - t0;

        if (boxes.Length == 0)
        {
            if (_debug)
                Console.WriteLine("[INFO] No text detected");
            return (new List<OcrResult>(), new TimingInfo(detectionMs, 0, detectionMs), crops);
        }

        // Step 2: Sort boxes (top-to-bottom)
        boxes = SortBoxes(boxes);

        // Step 3: Process label structure
        var (finalBoxes, boxTypes) = LabelStructureProcessor.ProcessLabelStructure(
            boxes, image.Height, image);

        if (finalBoxes.Length == 0)
        {
            if (_debug)
                Console.WriteLine("[INFO] No valid boxes after label structure processing");
            return (new List<OcrResult>(), new TimingInfo(detectionMs, 0, detectionMs), crops);
        }

        // Step 4: Crop text regions
        var (filteredBoxes, validCrops, filteredTypes) = CropTextRegions(image, finalBoxes, boxTypes);

        if (validCrops.Count == 0)
        {
            if (_debug)
                Console.WriteLine("[INFO] No valid text crops after filtering");
            return (new List<OcrResult>(), new TimingInfo(detectionMs, 0, detectionMs), crops);
        }

        // Step 5: Recognition
        var (texts, scores) = _recognizer.RecognizeText(validCrops.ToArray());
        var t2 = sw.Elapsed.TotalMilliseconds;
        var recognitionMs = t2 - t1;
        var totalMs = t2;

        timing = new TimingInfo(detectionMs, recognitionMs, totalMs);

        // Step 6: Combine results
        var results = new List<OcrResult>();
        for (int i = 0; i < filteredBoxes.Length; i++)
        {
            var displayText = string.IsNullOrWhiteSpace(texts[i]) ? "<None>" : texts[i];
            results.Add(new OcrResult(
                BoundingBox: filteredBoxes[i],
                Text: displayText,
                Score: scores[i],
                Source: filteredTypes[i]
            ));
        }

        if (_debug)
        {
            Console.WriteLine($"[INFO] Extracted {results.Count} text regions");
            Console.WriteLine($"[TIMING] Detection: {detectionMs:F1}ms, Recognition: {recognitionMs:F1}ms, Total: {totalMs:F1}ms");
        }

        return (results, timing, validCrops);
    }

    private Point2f[][] SortBoxes(Point2f[][] boxes)
    {
        if (boxes.Length == 0)
            return boxes;

        // Sort by y-coordinate of top-left corner, then by x-coordinate
        return boxes
            .OrderBy(box => box.Min(p => p.Y))
            .ThenBy(box => box.Min(p => p.X))
            .ToArray();
    }

    private (Point2f[][] filteredBoxes, List<Mat> crops, string[] filteredTypes) CropTextRegions(
        Mat image, Point2f[][] boxes, string[] boxTypes)
    {
        var crops = new List<Mat>();
        var validIndices = new List<int>();

        for (int i = 0; i < boxes.Length; i++)
        {
            var crop = GeometryUtils.GetRotateCropImage(image, boxes[i]);
            if (crop != null && !crop.Empty())
            {
                crops.Add(crop);
                validIndices.Add(i);
            }
        }

        var filteredBoxes = validIndices.Select(i => boxes[i]).ToArray();
        var filteredTypes = validIndices.Select(i => boxTypes[i]).ToArray();

        return (filteredBoxes, crops, filteredTypes);
    }

    public void Dispose()
    {
        _detector?.Dispose();
        _recognizer?.Dispose();
    }
}
