using System;
using System.Collections.Generic;
using System.IO;

// Independent vertical-event sweep. Input and output use the fixed ten-threshold grid.
// Each output integer encodes one attainable pair as 11 * first + second.
class ThresholdSweep
{
    const int Levels = 10;

    struct Box
    {
        public int Left, Top, Right, Bottom;
        public long Minimum, Maximum;
        public long[] Cuts;
        public int Offset;
        public int Width { get { return Right - Left; } }
        public int Height { get { return Bottom - Top; } }
        public long Area { get { return (long)Width * Height; } }
    }

    readonly int width, height, side, area, scale;
    readonly List<Box> anchors = new List<Box>();
    readonly List<Box> queries = new List<Box>();
    readonly bool[] seen = new bool[121];
    readonly int[] active = new int[1 + 2 * Levels];
    readonly List<int> events = new List<int>();
    int w, h;

    static int Ceiling(long numerator, long denominator)
    {
        return checked((int)((numerator + denominator - 1) / denominator));
    }

    public ThresholdSweep(string input)
    {
        int[] source = Array.ConvertAll(input.Split(' '), int.Parse);
        width = source[0];
        height = source[1];
        side = source[2];
        area = source[3];
        scale = source[4];
        int cursor = 8;
        for (int set = 0; set < 3; set++)
        {
            for (int i = 0; i < source[5 + set]; i++)
            {
                Box b = new Box();
                b.Left = source[cursor++];
                b.Top = source[cursor++];
                b.Right = source[cursor++];
                b.Bottom = source[cursor++];
                long total = area + b.Area;
                if (set == 0)
                {
                    int z = source[cursor++];
                    b.Minimum = b.Maximum = z;
                    if (scale > 0)
                    {
                        long lower = 2L*z - 1, upper = 2L*z + 1;
                        b.Minimum = z == 0 ? 0 : Ceiling(lower * total, 2L*scale + lower);
                        b.Maximum = Math.Min(Math.Min(b.Area, area),
                                             (upper * total - 1) / (2L*scale + upper));
                    }
                    anchors.Add(b);
                }
                else
                {
                    b.Offset = (set - 1)*Levels;
                    b.Cuts = new long[Levels];
                    for (int j = 0; j < Levels; j++)
                        b.Cuts[j] = Ceiling((10 + j) * total, 30 + j);
                    queries.Add(b);
                }
            }
        }
        if (cursor != source.Length) throw new InvalidDataException("Input length");
    }

    int Horizontal(Box box, int x)
    {
        return Math.Max(0, Math.Min(box.Right, x + w) - Math.Max(box.Left, x));
    }

    bool Vertical(Box b, int horizontal, long count, ref int lo, ref int hi)
    {
        if (horizontal == 0 || count > (long)horizontal * Math.Min(h, b.Height))
            return false;
        int depth = Ceiling(count, horizontal);
        lo = Math.Max(lo, b.Top + depth - h);
        hi = Math.Min(hi, b.Bottom - depth);
        return lo <= hi;
    }

    // Bits 0 to 5 hold the event label and whether its interval begins or ends.
    // Labels 1..10 and 11..20 mark the two lists. Label 0 forbids an interval.
    const int Stride = 64, Boundary = 62;

    void Mark(int first, int last, int label)
    {
        events.Add(first * Stride + 2 * label + 1);
        events.Add((last + 1) * Stride + 2 * label);
    }

    void Scan(int lo, int hi)
    {
        events.Add(lo * Stride + Boundary);
        events.Add((hi + 1) * Stride + Boundary);
        events.Sort();
        Array.Clear(active, 0, active.Length);
        int first = 0, second = 0, cursor = 0;
        while (cursor < events.Count)
        {
            int y = events[cursor] / Stride;
            while (cursor < events.Count && events[cursor] / Stride == y)
            {
                int data = events[cursor++] % Stride;
                if (data == Boundary) continue;
                int mark = data / 2;
                int delta = data % 2 == 1 ? 1 : -1;
                int before = active[mark];
                active[mark] += delta;
                int change = (active[mark] > 0 ? 1 : 0) - (before > 0 ? 1 : 0);
                if (mark > 0 && mark <= Levels) first += change;
                if (mark > Levels) second += change;
            }
            if (cursor < events.Count && active[0] == 0)
                seen[(1 + Levels) * first + second] = true;
        }
    }

    void Column(int x, List<Box> possibleQueries)
    {
        int lo = 0, hi = height - h;
        foreach (Box b in anchors)
            if (b.Minimum > 0 && !Vertical(b, Horizontal(b, x), b.Minimum, ref lo, ref hi))
                return;

        events.Clear();
        foreach (Box b in possibleQueries)
        {
            int shared = Horizontal(b, x);
            int start = lo, end = hi;
            for (int j = 0; j < Levels; j++)
            {
                if (!Vertical(b, shared, b.Cuts[j], ref start, ref end)) break;
                Mark(start, end, b.Offset + j + 1);
            }
        }
        if (events.Count == 0 && seen[0]) return;

        foreach (Box b in anchors)
        {
            int start = lo, end = hi;
            if (!Vertical(b, Horizontal(b, x), b.Maximum + 1, ref start, ref end)) continue;
            if (start == lo && end == hi) return;
            Mark(start, end, 0);
        }
        Scan(lo, hi);
    }

    void Shape()
    {
        int left = 0, right = width - w;
        foreach (Box b in anchors)
        {
            if (b.Minimum > b.Maximum) return;
            if (b.Minimum == 0) continue;
            int need = Ceiling(b.Minimum, Math.Min(b.Height, h));
            if (need > Math.Min(b.Width, w)) return;
            left = Math.Max(left, b.Left + need - w);
            right = Math.Min(right, b.Right - need);
            if (left > right) return;
        }
        var candidates = new List<Box>();
        foreach (Box b in queries)
            if ((long)Math.Min(b.Width, w) * Math.Min(b.Height, h) >= b.Cuts[0])
                candidates.Add(b);
        for (int x = left; x <= right; x++)
        {
            if (candidates.Count == 0 && seen[0]) break;
            Column(x, candidates);
        }
    }

    public string Run()
    {
        for (w = side; w <= Math.Min(width, area / side); w++)
        {
            if (area % w != 0) continue;
            h = area / w;
            if (h >= side && h <= height) Shape();
        }
        var pairs = new List<int>();
        for (int i = 0; i < seen.Length; i++)
            if (seen[i]) pairs.Add(i);
        return pairs.Count == 0 ? "empty" : String.Join(" ", pairs);
    }
}
