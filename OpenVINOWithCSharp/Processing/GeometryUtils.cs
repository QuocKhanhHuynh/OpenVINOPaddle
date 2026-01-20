using OpenCvSharp;
using Clipper2Lib;

namespace OpenVINOWithCSharp.Processing;

/// <summary>
/// Geometry utility methods for bbox operations
/// </summary>
public static class GeometryUtils
{
    /// <summary>
    /// Order 4 points in consistent order: TL, TR, BR, BL
    /// </summary>
    public static Point2f[] OrderPoints(Point2f[] points)
    {
        if (points.Length != 4)
            throw new ArgumentException("Must have exactly 4 points");

        // Calculate center
        var center = new Point2f(
            points.Average(p => p.X),
            points.Average(p => p.Y)
        );

        // Sort by angle from center
        var sortedPoints = points
            .Select(p => new
            {
                Point = p,
                Angle = Math.Atan2(p.Y - center.Y, p.X - center.X)
            })
            .OrderBy(p => p.Angle)
            .Select(p => p.Point)
            .ToArray();

        // Find top-left (minimum sum of coordinates)
        var sums = sortedPoints.Select(p => p.X + p.Y).ToArray();
        var topLeftIdx = Array.IndexOf(sums, sums.Min());

        // Roll array so top-left is first
        var result = new Point2f[4];
        for (int i = 0; i < 4; i++)
        {
            result[i] = sortedPoints[(topLeftIdx + i) % 4];
        }

        return result;
    }

    /// <summary>
    /// Calculate polygon area using Shoelace formula
    /// </summary>
    public static double CalculatePolygonArea(Point2f[] points)
    {
        double area = 0.0;
        int n = points.Length;
        
        for (int i = 0; i < n; i++)
        {
            int j = (i + 1) % n;
            area += points[i].X * points[j].Y;
            area -= points[j].X * points[i].Y;
        }
        
        return Math.Abs(area) / 2.0;
    }

    /// <summary>
    /// Expand a polygon using Clipper2 offset
    /// </summary>
    public static Point2f[]? UnclipBox(Point2f[] box, double unclipRatio)
    {
        try
        {
            var area = CalculatePolygonArea(box);
            if (area < 1)
                return null;

            // Calculate perimeter
            double perimeter = 0;
            for (int i = 0; i < box.Length; i++)
            {
                int j = (i + 1) % box.Length;
                var dx = box[j].X - box[i].X;
                var dy = box[j].Y - box[i].Y;
                perimeter += Math.Sqrt(dx * dx + dy * dy);
            }

            // Calculate offset distance
            double distance = area * unclipRatio / perimeter;

            // Convert to Clipper2 path
            var path = new Path64();
            foreach (var point in box)
            {
                path.Add(new Point64((long)point.X, (long)point.Y));
            }

            // Perform offset
            var offset = new ClipperOffset();
            offset.AddPath(path, JoinType.Round, EndType.Polygon);
            var solution = new Paths64();
            offset.Execute(distance, solution);

            if (solution.Count == 0)
                return null;

            // Convert back to Point2f
            var expanded = solution[0]
                .Select(p => new Point2f((float)p.X, (float)p.Y))
                .ToArray();

            return expanded;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Get rotated and cropped image from 4-point bbox
    /// </summary>
    public static Mat? GetRotateCropImage(Mat image, Point2f[] points)
    {
        try
        {
            var ordered = OrderPoints(points);

            // Calculate width and height
            var width = (int)Math.Max(
                Distance(ordered[0], ordered[1]),  // TL to TR
                Distance(ordered[3], ordered[2])   // BL to BR
            );
            
            var height = (int)Math.Max(
                Distance(ordered[0], ordered[3]),  // TL to BL
                Distance(ordered[1], ordered[2])   // TR to BR
            );

            if (width < 3 || height < 3)
                return null;

            // Define destination points
            var dstPts = new Point2f[]
            {
                new Point2f(0, 0),              // TL
                new Point2f(width, 0),          // TR
                new Point2f(width, height),     // BR
                new Point2f(0, height)          // BL
            };

            // Get perspective transform matrix
            var M = Cv2.GetPerspectiveTransform(ordered, dstPts);

            // Warp perspective
            var cropped = new Mat();
            Cv2.WarpPerspective(image, cropped, M, new Size(width, height),
                InterpolationFlags.Linear, BorderTypes.Replicate);

            // Filter out regions too small for recognition
            if (height < 12 || width < height / 2)
                return null;

            return cropped;
        }
        catch
        {
            return null;
        }
    }

    private static double Distance(Point2f p1, Point2f p2)
    {
        var dx = p2.X - p1.X;
        var dy = p2.Y - p1.Y;
        return Math.Sqrt(dx * dx + dy * dy);
    }
}
