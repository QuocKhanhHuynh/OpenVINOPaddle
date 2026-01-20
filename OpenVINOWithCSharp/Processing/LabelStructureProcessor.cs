using OpenCvSharp;

namespace OpenVINOWithCSharp.Processing;

/// <summary>
/// Processes label structure to extract fixed boxes for garment labels
/// Label structure: Upper (35%) for position info + noise, Lower (65%) for product/size/color
/// </summary>
public static class LabelStructureProcessor
{
    /// <summary>
    /// Process detected boxes to ensure proper label structure
    /// </summary>
    /// <returns>Tuple of (boxes, boxTypes) where boxTypes are "detected" or "created"</returns>
    public static (Point2f[][] boxes, string[] boxTypes) ProcessLabelStructure(
        Point2f[][] boxes, int imageHeight, Mat image)
    {
        if (boxes.Length == 0)
            return (Array.Empty<Point2f[]>(), Array.Empty<string>());

        // Classify boxes into upper and lower regions
        var (upperBoxes, lowerBoxes) = ClassifyBoxesByRegion(boxes, imageHeight);

        // Process upper region - filter noise, get 1 main box
        var positionBox = FilterUpperRegion(upperBoxes);

        // Process lower region - ensure 3 boxes (create intermediate if needed)
        var (lowerFinalBoxes, lowerBoxTypes) = ProcessLowerRegion(lowerBoxes, image);

        // Combine results
        var finalBoxes = new List<Point2f[]>();
        var finalTypes = new List<string>();

        if (positionBox != null)
        {
            finalBoxes.Add(positionBox);
            finalTypes.Add("detected");
        }
        finalBoxes.AddRange(lowerFinalBoxes);
        finalTypes.AddRange(lowerBoxTypes);

        return (finalBoxes.ToArray(), finalTypes.ToArray());
    }

    private static (List<Point2f[]> upper, List<Point2f[]> lower) ClassifyBoxesByRegion(
        Point2f[][] boxes, int imageHeight, float upperRatio = 0.35f, float threshold = 0.40f)
    {
        float markY = imageHeight * upperRatio;
        var upperBoxes = new List<Point2f[]>();
        var lowerBoxes = new List<Point2f[]>();

        foreach (var box in boxes)
        {
            float minY = box.Min(p => p.Y);
            float maxY = box.Max(p => p.Y);
            float boxHeight = maxY - minY;

            if (boxHeight <= 0)
                continue;

            // Calculate portion of box above the mark
            float portionAbove = Math.Max(0, markY - minY);
            float ratioAbove = portionAbove / boxHeight;

            if (ratioAbove >= threshold)
                upperBoxes.Add(box);
            else
                lowerBoxes.Add(box);
        }

        return (upperBoxes, lowerBoxes);
    }

    private static Point2f[]? FilterUpperRegion(List<Point2f[]> upperBoxes)
    {
        if (upperBoxes.Count == 0)
            return null;

        if (upperBoxes.Count == 1)
            return upperBoxes[0];

        // Find box with the largest area
        double maxArea = -1;
        Point2f[]? selectedBox = null;

        foreach (var box in upperBoxes)
        {
            double area = GeometryUtils.CalculatePolygonArea(box);
            if (area > maxArea)
            {
                maxArea = area;
                selectedBox = box;
            }
        }

        return selectedBox;
    }

    private static (List<Point2f[]> boxes, List<string> boxTypes) ProcessLowerRegion(
        List<Point2f[]> lowerBoxes, Mat image, float minGap = 2.0f)
    {
        if (lowerBoxes.Count == 0)
            return (new List<Point2f[]>(), new List<string>());

        if (lowerBoxes.Count == 1)
        {
            var ordered = GeometryUtils.OrderPoints(lowerBoxes[0]);
            return (new List<Point2f[]> { ordered }, new List<string> { "detected" });
        }

        // Sort boxes by y-coordinate (top to bottom)
        var sortedBoxes = lowerBoxes
            .OrderBy(b => b.Min(p => p.Y))
            .ToList();

        if (sortedBoxes.Count >= 3)
        {
            // Take first 3 boxes
            var boxes = sortedBoxes.Take(3).Select(GeometryUtils.OrderPoints).ToList();

            // Check if middle box needs expansion
            var expandedMiddle = ExpandMiddleBoxIfNeeded(boxes[0], boxes[1], boxes[2], image);
            if (expandedMiddle != null)
            {
                boxes[1] = expandedMiddle;
            }

            return (boxes, new List<string> { "detected", "detected", "detected" });
        }

        // Exactly 2 boxes - check if we need to create intermediate
        var boxAbove = GeometryUtils.OrderPoints(sortedBoxes[0]);
        var boxBelow = GeometryUtils.OrderPoints(sortedBoxes[1]);

        // Calculate gap between boxes
        float bottomYAbove = Math.Max(boxAbove[3].Y, boxAbove[2].Y); // BL, BR
        float topYBelow = Math.Min(boxBelow[0].Y, boxBelow[1].Y);     // TL, TR
        float gap = topYBelow - bottomYAbove;

        if (gap < minGap)
        {
            // Gap too small, don't create intermediate box
            return (
                new List<Point2f[]> { boxAbove, boxBelow },
                new List<string> { "detected", "detected" }
            );
        }

        // Create intermediate box
        var intermediateBox = CreateIntermediateBox(boxAbove, boxBelow, image);
        if (intermediateBox != null)
        {
            return (
                new List<Point2f[]> { boxAbove, intermediateBox, boxBelow },
                new List<string> { "detected", "created", "detected" }
            );
        }

        return (
            new List<Point2f[]> { boxAbove, boxBelow },
            new List<string> { "detected", "detected" }
        );
    }

    private static Point2f[]? ExpandMiddleBoxIfNeeded(
        Point2f[] boxAbove, Point2f[] boxMiddle, Point2f[] boxBelow, Mat image)
    {
        try
        {
            // Calculate heights
            float heightAbove = Distance(boxAbove[3], boxAbove[0]);
            float heightMiddle = Distance(boxMiddle[3], boxMiddle[0]);
            float heightBelow = Distance(boxBelow[3], boxBelow[0]);
            float avgHeight = (heightAbove + heightBelow) / 2;

            float widthMiddle = Distance(boxMiddle[1], boxMiddle[0]);

            // Calculate left x-coordinates
            float xLeftAbove = Math.Min(boxAbove[0].X, boxAbove[3].X);
            float xLeftMiddle = Math.Min(boxMiddle[0].X, boxMiddle[3].X);
            float xLeftBelow = Math.Min(boxBelow[0].X, boxBelow[3].X);
            float xLeftTarget = Math.Min(xLeftAbove, xLeftBelow);

            // Determine if expansion is needed
            bool needHeightExpand = heightMiddle < avgHeight;
            bool needLeftExpand = xLeftMiddle > xLeftTarget + 1;
            float newHeight = needHeightExpand ? avgHeight : heightMiddle;

            float minWidth = 1.5f * newHeight;
            bool needWidthExpand = widthMiddle < minWidth;

            if (!needHeightExpand && !needWidthExpand && !needLeftExpand)
                return null;

            // Get corners
            var tl = new Point2f(boxMiddle[0].X, boxMiddle[0].Y);
            var tr = new Point2f(boxMiddle[1].X, boxMiddle[1].Y);
            var br = new Point2f(boxMiddle[2].X, boxMiddle[2].Y);
            var bl = new Point2f(boxMiddle[3].X, boxMiddle[3].Y);

            // Expand left edge if needed
            if (needLeftExpand)
            {
                float leftExpand = xLeftMiddle - xLeftTarget;
                var widthDir = Normalize(new Point2f(tr.X - tl.X, tr.Y - tl.Y));

                tl = new Point2f(tl.X - widthDir.X * leftExpand, tl.Y - widthDir.Y * leftExpand);
                bl = new Point2f(bl.X - widthDir.X * leftExpand, bl.Y - widthDir.Y * leftExpand);

                widthMiddle = Distance(new Point2f(tr.X, tr.Y), new Point2f(tl.X, tl.Y));
            }

            // Expand height if needed
            if (needHeightExpand)
            {
                float expandHeight = avgHeight - heightMiddle;
                float expandEach = expandHeight / 2;

                var heightDir = Normalize(new Point2f(bl.X - tl.X, bl.Y - tl.Y));

                tl = new Point2f(tl.X - heightDir.X * expandEach, tl.Y - heightDir.Y * expandEach);
                tr = new Point2f(tr.X - heightDir.X * expandEach, tr.Y - heightDir.Y * expandEach);

                bl = new Point2f(bl.X + heightDir.X * expandEach, bl.Y + heightDir.Y * expandEach);
                br = new Point2f(br.X + heightDir.X * expandEach, br.Y + heightDir.Y * expandEach);
            }

            // Expand width to the right if needed
            float currentWidth = Distance(new Point2f(tr.X, tr.Y), new Point2f(tl.X, tl.Y));
            if (currentWidth < minWidth)
            {
                float expandWidth = minWidth - currentWidth;
                var widthDir = Normalize(new Point2f(tr.X - tl.X, tr.Y - tl.Y));

                tr = new Point2f(tr.X + widthDir.X * expandWidth, tr.Y + widthDir.Y * expandWidth);
                br = new Point2f(br.X + widthDir.X * expandWidth, br.Y + widthDir.Y * expandWidth);
            }

            // Create expanded box
            var expanded = new Point2f[]
            {
                new Point2f(tl.X, tl.Y),
                new Point2f(tr.X, tr.Y),
                new Point2f(br.X, br.Y),
                new Point2f(bl.X, bl.Y)
            };

            // Clip to image boundaries
            for (int i = 0; i < expanded.Length; i++)
            {
                expanded[i].X = Math.Clamp(expanded[i].X, 0, image.Width);
                expanded[i].Y = Math.Clamp(expanded[i].Y, 0, image.Height);
            }

            return expanded;
        }
        catch
        {
            return null;
        }
    }

    private static Point2f[]? CreateIntermediateBox(
        Point2f[] boxAbove, Point2f[] boxBelow, Mat image)
    {
        try
        {
            // Find the leftmost x-coordinate
            float xLeft = Math.Min(
                Math.Min(boxAbove[0].X, boxAbove[3].X),
                Math.Min(boxBelow[0].X, boxBelow[3].X)
            );

            // Get y-coordinates
            float tlY = boxAbove[3].Y;  // Bottom-left Y of above
            float blY = boxBelow[0].Y;  // Top-left Y of below

            // Calculate direction vector
            var direction = Normalize(new Point2f(
                boxAbove[2].X - boxAbove[3].X,
                boxAbove[2].Y - boxAbove[3].Y
            ));

            // Calculate heights
            float currentHeight = Math.Abs(blY - tlY);
            float heightAbove = Distance(boxAbove[3], boxAbove[0]);
            float heightBelow = Distance(boxBelow[3], boxBelow[0]);
            float avgHeight = (heightAbove + heightBelow) / 2;
            float finalHeight = Math.Max(currentHeight, avgHeight);

            // Width = 1.5 × height
            float width = 1.5f * finalHeight;

            // Create points
            var tl = new Point2f(xLeft, tlY);
            var bl = new Point2f(xLeft, blY);

            // Expand if current height < average
            if (currentHeight < avgHeight)
            {
                float expandTotal = avgHeight - currentHeight;
                float expandEach = expandTotal / 2;
                tl = new Point2f(tl.X, tl.Y - expandEach);
                bl = new Point2f(bl.X, bl.Y + expandEach);
            }

            // Create right edge points
            var tr = new Point2f(tl.X + direction.X * width, tl.Y + direction.Y * width);
            var br = new Point2f(bl.X + direction.X * width, bl.Y + direction.Y * width);

            var intermediate = new Point2f[] { tl, tr, br, bl };

            // Clip to image boundaries
            for (int i = 0; i < intermediate.Length; i++)
            {
                intermediate[i].X = Math.Clamp(intermediate[i].X, 0, image.Width);
                intermediate[i].Y = Math.Clamp(intermediate[i].Y, 0, image.Height);
            }

            return intermediate;
        }
        catch
        {
            return null;
        }
    }

    private static float Distance(Point2f p1, Point2f p2)
    {
        float dx = p2.X - p1.X;
        float dy = p2.Y - p1.Y;
        return (float)Math.Sqrt(dx * dx + dy * dy);
    }

    private static Point2f Normalize(Point2f v)
    {
        float len = (float)Math.Sqrt(v.X * v.X + v.Y * v.Y);
        if (len < 1e-6f)
            return new Point2f(1, 0);
        return new Point2f(v.X / len, v.Y / len);
    }
}
