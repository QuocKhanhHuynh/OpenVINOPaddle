namespace OpenVINOWithCSharp.Config;

/// <summary>
/// ONNX Runtime configuration parameters
/// </summary>
public record RuntimeConfig(
    string Device,
    int NumThreads
);

/// <summary>
/// Text detection model configuration parameters
/// </summary>
public record DetectionConfig(
    string ModelPath,
    string LimitType,
    int LimitSideLen,
    float Thresh,
    float BoxThresh,
    float UnclipRatio
);

/// <summary>
/// Text recognition model configuration parameters
/// </summary>
public record RecognitionConfig(
    string ModelPath,
    string CharDictPath,
    int ImageHeight,
    int MaxWidth,
    int BatchSize,
    float ScoreThresh
);

/// <summary>
/// Output configuration parameters
/// </summary>
public record OutputConfig(
    bool SaveVisualization,
    float DropScoreThreshold
);

/// <summary>
/// Debug and profiling configuration parameters
/// </summary>
public record DebugConfig(
    bool Enabled
);
