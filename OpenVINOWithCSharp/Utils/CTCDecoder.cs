namespace OpenVINOWithCSharp.Utils;

/// <summary>
/// CTC decoder for converting model output to text
/// </summary>
public class CTCDecoder
{
    private readonly List<string> _characters;

    public CTCDecoder(string dictPath)
    {
        if (!File.Exists(dictPath))
            throw new FileNotFoundException($"Character dictionary not found: {dictPath}");

        // Load characters
        var lines = File.ReadAllLines(dictPath);
        _characters = new List<string> { "blank" }; // Index 0 is blank token
        _characters.AddRange(lines.Select(line => line.Trim()));
    }

    /// <summary>
    /// Decode CTC output to text
    /// </summary>
    /// <param name="output">Model output (batchSize, timeSteps, numClasses)</param>
    /// <returns>Tuple of (texts, scores)</returns>
    public (List<string> texts, List<float> scores) Decode(float[,,] output)
    {
        int batchSize = output.GetLength(0);
        int timeSteps = output.GetLength(1);
        int numClasses = output.GetLength(2);

        var texts = new List<string>();
        var scores = new List<float>();

        for (int b = 0; b < batchSize; b++)
        {
            // Get argmax for each timestep
            var textIndices = new List<int>();
            var textScores = new List<float>();
            int prevIdx = 0;

            for (int t = 0; t < timeSteps; t++)
            {
                // Find argmax
                int maxIdx = 0;
                float maxScore = output[b, t, 0];
                
                for (int c = 1; c < numClasses; c++)
                {
                    if (output[b, t, c] > maxScore)
                    {
                        maxScore = output[b, t, c];
                        maxIdx = c;
                    }
                }

                // CTC decode: skip blank (0) and duplicates
                if (maxIdx != 0 && maxIdx != prevIdx)
                {
                    textIndices.Add(maxIdx);
                    textScores.Add(maxScore);
                }
                prevIdx = maxIdx;
            }

            // Convert indices to text
            string text = "";
            if (textIndices.Count > 0)
            {
                foreach (var idx in textIndices)
                {
                    if (idx < _characters.Count)
                    {
                        text += _characters[idx];
                    }
                }
            }

            float avgScore = textScores.Count > 0 
                ? textScores.Average() 
                : 0f;

            texts.Add(text);
            scores.Add(avgScore);
        }

        return (texts, scores);
    }
}
