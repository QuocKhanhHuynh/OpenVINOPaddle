using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OpenVINOWithCSharp.Config;
using OpenVINOWithCSharp.Processing;
using OpenVINOWithCSharp.Utils;

namespace OpenVINOWithCSharp.Core;

/// <summary>
/// Text recognition using PP-OCRv5 recognition model with ONNX Runtime
/// </summary>
public class TextRecognizer : IDisposable
{
    private readonly InferenceSession _session;
    private readonly RecognitionConfig _config;
    private readonly CTCDecoder _decoder;
    private readonly string _inputName;
    private readonly string _outputName;

    public TextRecognizer(RecognitionConfig config, RuntimeConfig runtimeConfig)
    {
        _config = config;

        if (!File.Exists(config.ModelPath))
            throw new FileNotFoundException($"Recognition model not found: {config.ModelPath}");

        // Create ONNX Runtime session
        var options = new SessionOptions();
        options.InterOpNumThreads = runtimeConfig.NumThreads;
        options.IntraOpNumThreads = runtimeConfig.NumThreads;
        options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        _session = new InferenceSession(config.ModelPath, options);

        // Get input/output names
        _inputName = _session.InputMetadata.Keys.First();
        _outputName = _session.OutputMetadata.Keys.First();

        // Load CTC decoder
        _decoder = new CTCDecoder(config.CharDictPath);
    }

    /// <summary>
    /// Recognize text from cropped text regions
    /// </summary>
    public (List<string> texts, List<float> scores) RecognizeText(Mat[] crops)
    {
        if (crops.Length == 0)
            return (new List<string>(), new List<float>());

        var allTexts = new List<string>();
        var allScores = new List<float>();

        // Process in batches
        for (int i = 0; i < crops.Length; i += _config.BatchSize)
        {
            int batchSize = Math.Min(_config.BatchSize, crops.Length - i);
            var batch = crops.Skip(i).Take(batchSize).ToArray();

            // Preprocess batch
            var batchTensor = ImagePreprocessor.PreprocessForRecognition(
                batch, _config.ImageHeight, _config.MaxWidth);

            // Calculate actual width (max in batch)
            double maxWhRatio = batch.Max(c => (double)c.Width / c.Height);
            int targetWidth = Math.Min((int)(_config.ImageHeight * maxWhRatio), _config.MaxWidth);

            // Create ONNX tensor
            var dimensions = new[] { batchSize, 3, _config.ImageHeight, targetWidth };
            var inputTensor = new DenseTensor<float>(batchTensor, dimensions);

            // Run inference
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
            };

            using var results = _session.Run(inputs);
            var output = results.First().AsEnumerable<float>().ToArray();

            // Get output dimensions (batchSize, timeSteps, numClasses)
            var outputMeta = _session.OutputMetadata[_outputName];
            var outputShape = outputMeta.Dimensions;
            
            // Reshape to 3D array for decoder
            int numClasses = outputShape[2];
            int timeSteps = outputShape[1];
            var output3D = new float[batchSize, timeSteps, numClasses];
            
            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < timeSteps; t++)
                {
                    for (int c = 0; c < numClasses; c++)
                    {
                        int idx = b * timeSteps * numClasses + t * numClasses + c;
                        output3D[b, t, c] = output[idx];
                    }
                }
            }

            // Decode
            var (texts, scores) = _decoder.Decode(output3D);
            allTexts.AddRange(texts);
            allScores.AddRange(scores);
        }

        return (allTexts, allScores);
    }

    public void Dispose()
    {
        _session?.Dispose();
    }
}
