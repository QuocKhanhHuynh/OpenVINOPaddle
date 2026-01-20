using OpenCvSharp;

namespace OpenVINOWithCSharp.Processing;

/// <summary>
/// Image preprocessing utilities for detection and recognition
/// </summary>
public static class ImagePreprocessor
{
    /// <summary>
    /// Preprocess image for detection model (resize, normalize, pad to 32)
    /// </summary>
    public static (float[] tensor, (int srcH, int srcW, int resizeH, int resizeW) shapeInfo) 
        PreprocessForDetection(Mat image, string limitType, int limitSideLen)
    {
        int srcH = image.Height;
        int srcW = image.Width;

        // Calculate resize ratio
        double ratio;
        if (limitType == "max")
        {
            ratio = Math.Min((double)limitSideLen / Math.Max(srcH, srcW), 1.0);
        }
        else // "min"
        {
            ratio = Math.Max((double)limitSideLen / Math.Min(srcH, srcW), 1.0);
        }

        int newH = (int)(srcH * ratio);
        int newW = (int)(srcW * ratio);

        // Ensure dimensions divisible by 32
        newH = Math.Max(32, (newH / 32) * 32);
        newW = Math.Max(32, (newW / 32) * 32);

        // Resize
        var resized = new Mat();
        Cv2.Resize(image, resized, new Size(newW, newH));

        // Convert BGR to RGB and normalize to [0, 1]
        var rgb = new Mat();
        Cv2.CvtColor(resized, rgb, ColorConversionCodes.BGR2RGB);
        rgb.ConvertTo(rgb, MatType.CV_32FC3, 1.0 / 255.0);

        // ImageNet normalization
        float[] mean = { 0.485f, 0.456f, 0.406f };
        float[] std = { 0.229f, 0.224f, 0.225f };

        // Create tensor (1, 3, H, W) - NCHW format
        float[] tensor = new float[1 * 3 * newH * newW];
        
        // Extract and normalize channels
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < newH; y++)
            {
                for (int x = 0; x < newW; x++)
                {
                    var pixel = rgb.At<Vec3f>(y, x);
                    int tensorIdx = c * newH * newW + y * newW + x;
                    tensor[tensorIdx] = (pixel[c] - mean[c]) / std[c];
                }
            }
        }

        var shapeInfo = (srcH, srcW, newH, newW);
        return (tensor, shapeInfo);
    }

    /// <summary>
    /// Preprocess batch of cropped images for recognition
    /// </summary>
    public static float[] PreprocessForRecognition(Mat[] crops, int imageHeight, int maxWidth)
    {
        // Calculate max width ratio in batch
        double maxWhRatio = crops.Max(c => (double)c.Width / c.Height);
        int targetWidth = Math.Min((int)(imageHeight * maxWhRatio), maxWidth);

        int batchSize = crops.Length;
        float[] batchTensor = new float[batchSize * 3 * imageHeight * targetWidth];

        for (int b = 0; b < batchSize; b++)
        {
            var crop = crops[b];
            
            // Resize maintaining aspect ratio
            double ratio = (double)imageHeight / crop.Height;
            int resizedW = Math.Min((int)(crop.Width * ratio), targetWidth);

            var resized = new Mat();
            Cv2.Resize(crop, resized, new Size(resizedW, imageHeight));

            // Normalize: (pixel/255 - 0.5) / 0.5
            resized.ConvertTo(resized, MatType.CV_32FC3, 1.0 / 255.0);
            
            // Process each channel
            for (int c = 0; c < 3; c++)
            {
                for (int y = 0; y < imageHeight; y++)
                {
                    for (int x = 0; x < targetWidth; x++)
                    {
                        int tensorIdx = b * 3 * imageHeight * targetWidth +
                                      c * imageHeight * targetWidth +
                                      y * targetWidth + x;

                        if (x < resizedW)
                        {
                            var pixel = resized.At<Vec3f>(y, x);
                            batchTensor[tensorIdx] = (pixel[c] - 0.5f) / 0.5f;
                        }
                        else
                        {
                            // Padding with 0
                            batchTensor[tensorIdx] = 0f;
                        }
                    }
                }
            }
        }

        return batchTensor;
    }
}
