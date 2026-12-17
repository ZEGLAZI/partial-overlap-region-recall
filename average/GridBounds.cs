using System;
using System.Collections.Generic;
using System.IO;

// Exact bounds on proposal recall averaged over IoU = 10/20,...,19/20.
// Axis-aligned rectangles use half-open integer coordinates.
class GridBounds
{
    struct Box
    {
        public int X, Y, R, B;
        public long Minimum, Maximum;
        public long Size { get { return (long)(R-X)*(B-Y); } }
    }

    class Case
    {
        readonly int width, height, side, area, scale;
        readonly Box[] anchors, first, second;
        readonly bool[,] found = new bool[11,11];
        readonly int[,,] witnesses = new int[11,11,4];
        int w, h;

        public Case(string input)
        {
            int[] fields = Array.ConvertAll(input.Split(' '), int.Parse);
            width=fields[0]; height=fields[1]; side=fields[2]; area=fields[3]; scale=fields[4];
            int at=8;
            anchors=Read(fields, ref at, fields[5], true);
            first=Read(fields, ref at, fields[6], false);
            second=Read(fields, ref at, fields[7], false);
            if (at!=fields.Length) throw new InvalidDataException("Malformed input");
        }

        Box[] Read(int[] data, ref int pos, int count, bool measured)
        {
            Box[] result=new Box[count];
            for (int k=0; k<count; k++)
            {
                Box b=new Box {X=data[pos++], Y=data[pos++], R=data[pos++], B=data[pos++]};
                if (b.X<0 || b.Y<0 || b.R>width || b.B>height || b.R<=b.X || b.B<=b.Y)
                    throw new InvalidDataException("Invalid rectangle");
                if (measured)
                {
                    int z=data[pos++]; long total=b.Size+area;
                    long cap=Math.Min(b.Size,area);
                    b.Minimum=First(z,cap,total); b.Maximum=First(z+1,cap,total)-1;
                }
                result[k]=b;
            }
            return result;
        }

        long First(int z, long cap, long total)
        {
            long l=0,r=cap+1;
            while (l<r)
            {
                long m=(l+r)/2, union=total-m;
                long score=scale==0 ? m : (2*scale*m+union)/(2*union);
                if (score>=z) r=m; else l=m+1;
            }
            return l;
        }

        static int Intersect(int origin,int length,int l,int r)
        {
            return Math.Max(0,Math.Min(origin+length,r)-Math.Max(origin,l));
        }
        static void OverlapRange(int a,int b,int length,int l,int r,out int low,out int high)
        {
            low=Math.Min(Intersect(a,length,l,r),Intersect(b,length,l,r));
            high=Intersect(Math.Max(a,Math.Min(l,b)),length,l,r);
        }
        void AreaRange(Box box,int x0,int x1,int y0,int y1,out long low,out long high)
        {
            int xl,xh,yl,yh;
            OverlapRange(x0,x1,w,box.X,box.R,out xl,out xh);
            OverlapRange(y0,y1,h,box.Y,box.B,out yl,out yh);
            low=(long)xl*yl; high=(long)xh*yh;
        }
        static int Passed(long intersection,long total)
        {
            return (int)Math.Max(0,Math.Min(10,20*intersection/(total-intersection)-9));
        }
        void Scores(Box[] boxes,int x0,int x1,int y0,int y1,out int minimum,out int maximum)
        {
            minimum=maximum=0;
            foreach (Box box in boxes)
            {
                long l,r; AreaRange(box,x0,x1,y0,y1,out l,out r);
                minimum=Math.Max(minimum,Passed(l,area+box.Size));
                maximum=Math.Max(maximum,Passed(r,area+box.Size));
            }
        }
        void Consider(int a,int b,int x,int y)
        {
            if (found[a,b]) return;
            found[a,b]=true;
            witnesses[a,b,0]=x; witnesses[a,b,1]=y;
            witnesses[a,b,2]=x+w; witnesses[a,b,3]=y+h;
        }
        void Search(int x0,int x1,int y0,int y1)
        {
            bool allFeasible=true;
            foreach (Box b in anchors)
            {
                long l,r; AreaRange(b,x0,x1,y0,y1,out l,out r);
                if (r<b.Minimum || l>b.Maximum || b.Minimum>b.Maximum) return;
                if (l<b.Minimum || r>b.Maximum) allFeasible=false;
            }
            int al,ah,bl,bh;
            Scores(first,x0,x1,y0,y1,out al,out ah);
            Scores(second,x0,x1,y0,y1,out bl,out bh);
            if (allFeasible && al==ah && bl==bh) { Consider(al,bl,x0,y0); return; }
            bool missing=false;
            for (int a=al; a<=ah && !missing; a++)
                for (int b=bl; b<=bh && !missing; b++)
                    missing=!found[a,b];
            if (!missing) return;
            if (x1==x0 && y1==y0) throw new InvalidDataException("Unresolved singleton");
            if (x1-x0>=y1-y0)
            {
                int m=x0+(x1-x0)/2; Search(x0,m,y0,y1); Search(m+1,x1,y0,y1);
            }
            else
            {
                int m=y0+(y1-y0)/2; Search(x0,x1,y0,m); Search(x0,x1,m+1,y1);
            }
        }
        public string Run()
        {
            for (h=side;h<=height && h<=area/side;h++)
            {
                if (area%h!=0) continue;
                w=area/h;
                if (w>=side && w<=width) Search(0,width-w,0,height-h);
            }
            var result=new List<int>();
            for (int a=0;a<=10;a++)
            {
                for (int b=0;b<=10;b++)
                {
                    if (!found[a,b]) continue;
                    result.Add(a); result.Add(b);
                    for (int i=0;i<4;i++) result.Add(witnesses[a,b,i]);
                }
            }
            return result.Count==0 ? "empty" : String.Join(" ",result);
        }
    }
    static void Main(string[] args)
    {
        if (args.Length != 2 && !(args.Length == 3 && args[2] == "--sweep"))
            throw new ArgumentException("Expected input path, output path and optional --sweep.");
        using (var output=new StreamWriter(args[1]))
        {
            foreach (string line in File.ReadLines(args[0]))
            {
                if (args.Length == 3)
                    output.WriteLine(new ThresholdSweep(line).Run());
                else
                    output.WriteLine(new Case(line).Run());
            }
        }
    }
}
