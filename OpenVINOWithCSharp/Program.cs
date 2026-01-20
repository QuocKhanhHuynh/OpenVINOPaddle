using OpenCvSharp;
using OpenVINOWithCSharp.Config;
using OpenVINOWithCSharp.Core;

namespace OpenVINOWithCSharp;

class Program
{
    static void Main(string[] args)
    {
        Console.WriteLine("=== PaddleOCR C# Port ===\n");

        try
        {
            // Initialize config loader
            var configPath = "Config/application.json";
            if (!File.Exists(configPath))
            {
                Console.WriteLine($"ERROR: Config file not found: {configPath}");
                return;
            }

            Console.WriteLine("Loading configuration...");
            var configLoader = new ConfigLoader(configPath);
            Console.WriteLine($"Project root: {configLoader.ProjectRoot}\n");

            // Initialize OCR engine
            Console.WriteLine("Initializing OCR engine...");
            using var extractor = new TextExtractor(configLoader);
            Console.WriteLine("OCR engine initialized successfully!\n");

            // Test with image if provided
            if (args.Length > 0 && File.Exists(args[0]))
            {
                Console.WriteLine($"Processing image: {args[0]}");
                var image = Cv2.ImRead(args[0]);
                
                if (image.Empty())
                {
                    Console.WriteLine("ERROR: Failed to load image");
                    return;
                }

                Console.WriteLine($"Image size: {image.Width}x{image.Height}\n");

                // Extract text
                var (results, timing, crops) = extractor.Extract(image);

                // Display results
                Console.WriteLine($"=== Results ({results.Count} text regions) ===");
                Console.WriteLine($"Detection: {timing.DetectionMs:F1}ms");
                Console.WriteLine($"Recognition: {timing.RecognitionMs:F1}ms");
                Console.WriteLine($"Total: {timing.TotalMs:F1}ms\n");

                for (int i = 0; i < results.Count; i++)
                {
                    var result = results[i];
                    Console.WriteLine($"[{i + 1}] {result.Source,10}: \"{result.Text}\" (score: {result.Score:F3})");
                }
            }
            else
            {
                Console.WriteLine("Usage: OpenVINOWithCSharp <image_path>");
                Console.WriteLine("\nEngine is ready. Provide an image path to test OCR.");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nERROR: {ex.Message}");
            Console.WriteLine($"Stack trace:\n{ex.StackTrace}");
        }
    }
}
