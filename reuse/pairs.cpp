// A portable two-comparison solver. Standard input contains no answers.
// Integer origins, half-open pixels, hundredth-rounded anchors, 10 IoU tests.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <vector>
#include <cstdint>
using namespace std;
using I=int64_t;
struct Rect {int l,t,r,b; I s,lo=0,hi=0;};
struct Node {int x0,x1,y0,y1;};
using Pair=array<int,2>;
static int hitlen(int x,int w,int l,int r){return max(0,min(r,x+w)-max(l,x));}
static Pair limits(int x,int y,int w,int l,int r){
    return {min(hitlen(x,w,l,r),hitlen(y,w,l,r)),hitlen(clamp(l,x,y),w,l,r)};
}
struct Search{
    int W,H,w,h;I s;
    vector<Rect> anchors,lists[3];
    bool seen[2][11][11]={};
    array<int,4> cert[2][11][11];
    void read(vector<Rect>&v,int n,bool ref){
        while(n--){
            Rect q;cin>>q.l>>q.t>>q.r>>q.b;
            assert(q.l>=0 && q.t>=0 && q.l<q.r && q.t<q.b && q.r<=W && q.b<=H);
            q.s=I(q.r-q.l)*(q.b-q.t);
            if(ref){
                int z;cin>>z;assert(z>=0 && z<=100);
                I a=2*z-1,b=2*z+1;
                q.lo=a<0?0:(a*(s+q.s)+199+a)/(200+a);
                q.hi=min({s,q.s,(b*(s+q.s)-1)/(200+b)});
            }
            v.push_back(q);
        }
    }
    array<I,2> range(Node n,const Rect&q) const {
        auto x=limits(n.x0,n.x1,w,q.l,q.r), y=limits(n.y0,n.y1,h,q.t,q.b);
        return {I(x[0])*y[0],I(x[1])*y[1]};
    }
    Pair scores(Node n,int k) const {
        Pair t={0,0};
        for(auto&q:lists[k]){
            if(2*min(s,q.s)<max(s,q.s))continue;
            auto p=range(n,q);
            for(int j=0;j<2;j++) t[j]=max(t[j],clamp(int(20*p[j]/(s+q.s-p[j])-9),0,10));
        }
        return t;
    }
    void visit(Node n,unsigned mask,bool free){
        if(!free){
            free=true;
            for(auto&q:anchors){
                auto p=range(n,q);
                if(p[0]>q.hi || p[1]<q.lo || q.hi<q.lo)return;
                if(p[0]<q.lo || p[1]>q.hi)free=false;
            }
        }
        Pair a=scores(n,0); unsigned next=0;
        for(int k=0;k<2;k++)if(mask&(1u<<k)){
            Pair b=scores(n,k+1);
            if(free && a[0]==a[1] && b[0]==b[1]){
                if(!seen[k][a[0]][b[0]]){
                    seen[k][a[0]][b[0]]=true;
                    cert[k][a[0]][b[0]]={n.x0,n.y0,n.x0+w,n.y0+h};
                }
                continue;
            }
            bool missing=false;
            for(int i=a[0];i<=a[1] && !missing;i++)
                for(int j=b[0];j<=b[1];j++)if(!seen[k][i][j]){missing=true;break;}
            if(missing)next|=1u<<k;
        }
        if(!next)return;
        assert(n.x0<n.x1 || n.y0<n.y1);
        Node other=n;
        if(n.x1-n.x0>=n.y1-n.y0){
            n.x1=(n.x0+n.x1)/2;other.x0=n.x1+1;
        }else{n.y1=(n.y0+n.y1)/2;other.y0=n.y1+1;}
        visit(n,next,free);visit(other,next,free);
    }
    void solve(){
#ifdef SINGLE_PACKET
        int side; cin>>side; assert(side>=1);
        constexpr unsigned mask=1;
#else
        constexpr int side=1;
        constexpr unsigned mask=3;
#endif
        int n,a,b,c;cin>>n>>a>>b>>c;
        assert(s>0 && s<=I(W)*H && W>0 && H>0 && W<=100000 && H<=100000);
        read(anchors,n,true);read(lists[0],a,false);read(lists[1],b,false);read(lists[2],c,false);
        assert(cin.good());
        for(h=side;h<=H && h<=s/side;h++) if(s%h==0 && s/h<=W){
            w=s/h;visit({0,W-w,0,H-h},mask,false);
        }
        for(int k=0;k<2;k++)if(mask&(1u<<k)){
            for(int i=0;i<=10;i++)for(int j=0;j<=10;j++)if(seen[k][i][j]){
                cout<<i<<' '<<j;
                for(int x:cert[k][i][j])cout<<' '<<x;
                cout<<' ';
            }
            cout<<'\n';
        }
    }
};
int main(){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    for(;;){ Search s; if(!(cin>>s.W>>s.H>>s.s))break; s.solve(); }
}
