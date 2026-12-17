// Standalone verifier for the finite image sizes in the distributed experiments.
// Unlike the production sweeps, this search bisects two-dimensional blocks of origins.
using System;
using System.IO;

class RectangleReference {
    struct Box {
        public int left, top, right, bottom;
        public long low, high;
        public long Area { get { return (long)(right-left)*(bottom-top); } }
    }
    class Trial {
        int width, height, side, area, scale, p, q;
        bool countAll;
        Box[] anchors, first, second;
        int w, h, found;
        long count;
        readonly string[] witnesses = new string[4];
        static int Overlap(int origin,int length,int left,int right) {
            return Math.Max(0,Math.Min(origin+length,right)-Math.Max(origin,left));
        }
        // A sliding interval's overlap rises, may plateau, and then falls.
        // One maximum is located at the fixed interval's left endpoint.
        static void Extremes(int lo,int hi,int length,int left,int right,out int a,out int b) {
            a=Math.Min(Overlap(lo,length,left,right),Overlap(hi,length,left,right));
            b=Overlap(Math.Max(lo,Math.Min(hi,left)),length,left,right);
        }
        void Bounds(Box box,int x0,int x1,int y0,int y1,out long low,out long high) {
            int xa,xb,ya,yb;
            Extremes(x0,x1,w,box.left,box.right,out xa,out xb);
            Extremes(y0,y1,h,box.top,box.bottom,out ya,out yb);
            low=(long)xa*ya;
            high=(long)xb*yb;
        }
        long Report(long n,long total) {
            if (scale==0) return n;
            long union=total-n, numerator=n*scale;
            return numerator/union + (2*(numerator%union)>=union ? 1 : 0);
        }
        // First intersection whose forward measurement is at least z.
        long FirstAtLeast(long z,long maximum,long total) {
            long l=0,r=maximum+1;
            while(l<r) {
                long m=l+(r-l)/2;
                if (Report(m,total)>=z) r=m; else l=m+1;
            }
            return l;
        }
        Box[] ReadBoxes(int[] fields,ref int pos,int n,bool measured) {
            Box[] boxes=new Box[n];
            for(int j=0;j<n;j++) {
                Box b=new Box();
                b.left=fields[pos++]; b.top=fields[pos++]; b.right=fields[pos++]; b.bottom=fields[pos++];
                if (measured) {
                    int z=fields[pos++];
                    long max=Math.Min(area,b.Area),total=area+b.Area;
                    b.low=FirstAtLeast(z,max,total);
                    b.high=FirstAtLeast((long)z+1,max,total)-1;
                }
                boxes[j]=b;
            }
            return boxes;
        }
        // Bits 1 and 2 allow a miss and a hit, respectively. Until a block
        // is constant, these are conservative possibilities for the entire list.
        int ListStates(Box[] boxes,int x0,int x1,int y0,int y1) {
            bool canHit=false;
            foreach(Box b in boxes) {
                long lo,hi,total=area+b.Area;
                Bounds(b,x0,x1,y0,y1,out lo,out hi);
                if (q*lo>=p*(total-lo)) return 2;
                if (q*hi>=p*(total-hi)) canHit=true;
            }
            return canHit ? 3 : 1;
        }
        void Search(int x0,int x1,int y0,int y1) {
            if (!countAll && found==15) return;
            bool anchorsFixed=true;
            foreach(Box b in anchors) {
                long lo,hi; Bounds(b,x0,x1,y0,y1,out lo,out hi);
                if (hi<b.low || lo>b.high || b.low>b.high) return;
                if (lo<b.low || hi>b.high) anchorsFixed=false;
            }
            int a=ListStates(first,x0,x1,y0,y1), bStates=ListStates(second,x0,x1,y0,y1);
            int pairs=((a&1)!=0 ? bStates : 0) | ((a&2)!=0 ? bStates<<2 : 0);
            bool alreadySeen=(pairs&~found)==0;
            if (alreadySeen && !countAll) return;
            if (anchorsFixed && (alreadySeen || (pairs&(pairs-1))==0)) {
                if (countAll) count+=(long)(x1-x0+1)*(y1-y0+1);
                if (!alreadySeen) {
                    for (int k = 0; k < 4; k++)
                        if (pairs == (1 << k))
                            witnesses[k] = String.Format(" {0} {1} {2} {3} {4}",k,x0,y0,x0+w,y0+h);
                }
                found|=pairs;
                return;
            }
            if (x1==x0 && y1==y0) throw new Exception("Unresolved singleton origin");
            if (x1-x0>=y1-y0) {
                int mid=x0+(x1-x0)/2;
                Search(x0,mid,y0,y1); Search(mid+1,x1,y0,y1);
            } else {
                int mid=y0+(y1-y0)/2;
                Search(x0,x1,y0,mid); Search(x0,x1,mid+1,y1);
            }
        }
        public string Run(string row, bool includeWitnesses) {
            int[] f=Array.ConvertAll(row.Split(' '),int.Parse);
            width=f[0];height=f[1];side=f[2];area=f[3];scale=f[4];p=f[5];q=f[6];countAll=f[7]==1;
            int pos=11;
            anchors=ReadBoxes(f,ref pos,f[8],true);
            first=ReadBoxes(f,ref pos,f[9],false);
            second=ReadBoxes(f,ref pos,f[10],false);
            if(pos!=f.Length) throw new Exception("Wrong input length");
            for (h=side;h<=height && h<=area/side;h++) {
                if (area%h!=0) continue;
                w=area/h;
                if (w<side || w>width) continue;
                Search(0,width-w,0,height-h);
                if (!countAll && found==15) break;
            }
            string result = found.ToString()+" "+count.ToString();
            if (includeWitnesses) result += String.Concat(witnesses);
            return result;
        }
    }
    static void Main(string[] args) {
        using (var output=new StreamWriter(args[1])) {
            bool includeWitnesses = args.Length == 3 && args[2] == "--witnesses";
            foreach(string row in File.ReadLines(args[0])) output.WriteLine(new Trial().Run(row,includeWitnesses));
        }
    }
}

