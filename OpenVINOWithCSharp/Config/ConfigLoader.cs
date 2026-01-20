using System.Text.Json;

namespace OpenVINOWithCSharp.Config;

/// <summary>
/// Loads and parses configuration from application.json
/// </summary>
public class ConfigLoader
{
    private readonly string _configPath;
    private readonly string _baseDir;
    private readonly JsonDocument _config;

    public ConfigLoader(string configPath)
    {
        _configPath = Path.GetFullPath(configPath);
        
        if (!File.Exists(_configPath))
        {
            throw new FileNotFoundException($"Configuration file not found: {_configPath}");
        }

        // Get base directory (project root)
        _baseDir = Path.GetDirectoryName(Path.GetDirectoryName(_configPath))!;

        // Load and parse JSON
        var jsonString = File.ReadAllText(_configPath);
        _config = JsonDocument.Parse(jsonString);
    }

    public string ProjectRoot => _baseDir;

    private string ResolvePath(string relativePath)
    {
        return Path.GetFullPath(Path.Combine(_baseDir, relativePath));
    }

    public RuntimeConfig GetRuntimeConfig()
    {
        var runtime = _config.RootElement.GetProperty("runtime");
        
        return new RuntimeConfig(
            Device: runtime.TryGetProperty("device", out var device) ? device.GetString() ?? "CPU" : "CPU",
            NumThreads: runtime.TryGetProperty("numThreads", out var threads) ? threads.GetInt32() : 2
        );
    }

    public DetectionConfig GetDetectionConfig()
    {
        var models = _config.RootElement.GetProperty("models");
        var detection = _config.RootElement.GetProperty("detection");

        return new DetectionConfig(
            ModelPath: ResolvePath(
                models.TryGetProperty("detectionModelPath", out var path) 
                    ? path.GetString() ?? "models/det/inference.onnx"
                    : "models/det/inference.onnx"
            ),
            LimitType: detection.TryGetProperty("limitType", out var limitType) 
                ? limitType.GetString() ?? "max" 
                : "max",
            LimitSideLen: detection.TryGetProperty("limitSideLen", out var sideLen) 
                ? sideLen.GetInt32() 
                : 640,
            Thresh: detection.TryGetProperty("thresh", out var thresh) 
                ? (float)thresh.GetDouble() 
                : 0.15f,
            BoxThresh: detection.TryGetProperty("boxThresh", out var boxThresh) 
                ? (float)boxThresh.GetDouble() 
                : 0.15f,
            UnclipRatio: detection.TryGetProperty("unclipRatio", out var unclip) 
                ? (float)unclip.GetDouble() 
                : 2.0f
        );
    }

    public RecognitionConfig GetRecognitionConfig()
    {
        var models = _config.RootElement.GetProperty("models");
        var recognition = _config.RootElement.GetProperty("recognition");

        return new RecognitionConfig(
            ModelPath: ResolvePath(
                models.TryGetProperty("recognitionModelPath", out var path) 
                    ? path.GetString() ?? "models/rec/inference.onnx"
                    : "models/rec/inference.onnx"
            ),
            CharDictPath: ResolvePath(
                models.TryGetProperty("characterDictPath", out var dictPath) 
                    ? dictPath.GetString() ?? "fonts/en_dict_v5.txt"
                    : "fonts/en_dict_v5.txt"
            ),
            ImageHeight: recognition.TryGetProperty("imageHeight", out var height) 
                ? height.GetInt32() 
                : 48,
            MaxWidth: recognition.TryGetProperty("maxWidth", out var maxWidth) 
                ? maxWidth.GetInt32() 
                : 320,
            BatchSize: recognition.TryGetProperty("batchSize", out var batchSize) 
                ? batchSize.GetInt32() 
                : 6,
            ScoreThresh: recognition.TryGetProperty("scoreThresh", out var scoreThresh) 
                ? (float)scoreThresh.GetDouble() 
                : 0.3f
        );
    }

    public OutputConfig GetOutputConfig()
    {
        var output = _config.RootElement.GetProperty("output");

        return new OutputConfig(
            SaveVisualization: output.TryGetProperty("saveVisualization", out var save) 
                && save.GetBoolean(),
            DropScoreThreshold: output.TryGetProperty("dropScoreThreshold", out var threshold) 
                ? (float)threshold.GetDouble() 
                : 0.5f
        );
    }

    public DebugConfig GetDebugConfig()
    {
        var debug = _config.RootElement.GetProperty("debug");

        return new DebugConfig(
            Enabled: debug.TryGetProperty("enabled", out var enabled) 
                && enabled.GetBoolean()
        );
    }
}
