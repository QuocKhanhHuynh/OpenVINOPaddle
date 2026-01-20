using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OpenVINOWithCSharp.Config;
using OpenVINOWithCSharp.Processing;

namespace OpenVINOWithCSharp.Core;

/// <summary>
/// Text detection using PP-OCRv5 detection model with ONNX Runtime
/// </summary>
public class TextDetector : IDisposable
{
    private readonly InferenceSession _session;
    private readonly DetectionConfig _config;
    private readonly string _inputName;
    private readonly string _outputName;

    public TextDetector(DetectionConfig config, RuntimeConfig runtimeConfig)
    {
        _config = config;

        if (!File.Exists(config.ModelPath))
            throw new FileNotFoundException($"Detection model not found: {config.ModelPath}");

        // Create ONNX Runtime session options
        var options = new SessionOptions();
        options.InterOpNumThreads = runtimeConfig.NumThreads;
        options.IntraOpNumThreads = runtimeConfig.NumThreads;
        options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        // Create session
        _session = new InferenceSession(config.ModelPath, options);

        // Get input/output names
        _inputName = _session.InputMetadata.Keys.First();
        _outputName = _session.OutputMetadata.Keys.First();
    }

    /// <summary>
    /// Detect text regions in image
    /// </summary>
    public Point2f[][] DetectTextBoxes(Mat image)
    {
        // Preprocess
        var (tensor, shapeInfo) = ImagePreprocessor.PreprocessForDetection(
            image, _config.LimitType, _config.LimitSideLen);

        // Create ONNX tensor
        var dimensions = new[] { 1, 3, shapeInfo.resizeH, shapeInfo.resizeW };
        var inputTensor = new DenseTensor<float>(tensor, dimensions);

        // Run inference
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
        };

        using var results = _session.Run(inputs);
        var output = results.First().AsEnumerable<float>().ToArray();

        // Postprocess
        var boxes = PostprocessDetection(output, shapeInfo);

        return boxes;
    }

    private Point2f[][] PostprocessDetection(
        float[] output,
        (int srcH, int srcW, int resizeH, int resizeW) shapeInfo)
    {
        int height = shapeInfo.resizeH;
        int width = shapeInfo.resizeW;

        // Output is (1, 1, H, W) - extract (H, W)
        var pred = new float[height, width];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                pred[y, x] = output[y * width + x];
            }
        }

        // Apply threshold
        var binary = new Mat(height, width, MatType.CV_8UC1);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                binary.Set(y, x, pred[y, x] > _config.Thresh ? (byte)255 : (byte)0);
            }
        }

        // Find contours
        Cv2.FindContours(binary, out var contours, out _, RetrievalModes.List, 
            ContourApproximationModes.ApproxSimple);

        var boxes = new List<Point2f[]>();

        foreach (var contour in contours)
        {
            if (contour.Length < 4)
                continue;

            // Get minimum area rectangle
            var rect = Cv2.MinAreaRect(contour);
            var boxPoints = Cv2.BoxPoints(rect);
            var box = boxPoints.Select(p => new Point2f(p.X, p.Y)).ToArray();

            // Calculate box score
            float boxScore = CalculateBoxScore(pred, contour);
            if (boxScore < _config.BoxThresh)
                continue;

            // Unclip box
            var unclipped = GeometryUtils.UnclipBox(box, _config.UnclipRatio);
            if (unclipped == null)
                continue;

            // Get new minimum area rectangle
            var unclippedRect = Cv2.MinAreaRect(unclipped.Select(p => new Point((int)p.X, (int)p.Y)).ToArray());
            if (Math.Min(unclippedRect.Size.Width, unclippedRect.Size.Height) < 3)
                continue;

            var finalBox = Cv2.BoxPoints(unclippedRect)
                .Select(p => new Point2f(p.X, p.Y))
                .ToArray();

            boxes.Add(finalBox);
        }

        // Scale boxes back to original image size
        double ratioH = (double)shapeInfo.resizeH / shapeInfo.srcH;
        double ratioW = (double)shapeInfo.resizeW / shapeInfo.srcW;

        var scaledBoxes = boxes.Select(box =>
        {
            return box.Select(p => new Point2f(
                (float)Math.Clamp(p.X / ratioW, 0, shapeInfo.srcW),
                (float)Math.Clamp(p.Y / ratioH, 0, shapeInfo.srcH)
            )).ToArray();
        }).ToArray();

        return scaledBoxes;
    }

    private float CalculateBoxScore(float[,] pred, Point[] contour)
    {
        int height = pred.GetLength(0);
        int width = pred.GetLength(1);

        // Get bounding rectangle
        var rect = Cv2.BoundingRect(contour);
        int xMin = Math.Max(0, rect.X);
        int yMin = Math.Max(0, rect.Y);
        int xMax = Math.Min(width, rect.X + rect.Width);
        int yMax = Math.Min(height, rect.Y + rect.Height);

        // Create mask
        var mask = new Mat(yMax - yMin, xMax - xMin, MatType.CV_8UC1, Scalar.All(0));
        var shiftedContour = contour.Select(p => new Point(p.X - xMin, p.Y - yMin)).ToArray();
        Cv2.FillPoly(mask, new[] { shiftedContour }, Scalar.All(255));

        // Calculate mean score
        float sum = 0;
        int count = 0;
        for (int y = yMin; y < yMax; y++)
        {
            for (int x = xMin; x < xMax; x++)
            {
                if (mask.At<byte>(y - yMin, x - xMin) > 0)
                {
                    sum += pred[y, x];
                    count++;
                }
            }
        }

        return count > 0 ? sum / count : 0f;
    }

    public void Dispose()
    {
        _session?.Dispose();
    }
}
