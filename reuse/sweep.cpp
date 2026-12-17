// Second solver. Transverse sweep over x, at fixed y. Half-up bin limits by binary search.
// Output: lexicographically sorted count codes 121*a+11*b+c on one line per target.
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cassert>
using namespace std;
using I=long long;
struct Box{int l,t,r,b,kind; I total,lo,hi;};
struct Mark{int at,k,d;bool operator<(const Mark& m) const{return at<m.at;}};
int main(){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int W,H,s,n[4];
    while(cin>>W>>H>>s>>n[0]>>n[1]>>n[2]>>n[3]){
        vector<Box> pos,neg,pred;
        for(int k=0;k<4;k++)for(int j=0;j<n[k];j++){
            Box b;cin>>b.l>>b.t>>b.r>>b.b;b.kind=k;
            I size=I(b.r-b.l)*(b.b-b.t);b.total=size+s;
            if(k==0){
                int z;cin>>z;
                auto first=[&](int v){
                    I left=0,right=min<I>(s,size)+1;
                    while(left<right){
                        I m=(left+right)/2;
                        if((200*m+(b.total-m))/(2*(b.total-m))>=v)right=m;else left=m+1;
                    }return left;};
                b.lo=first(z);b.hi=first(z+1);
                (b.lo?pos:neg).push_back(b);
            }else if(min<I>(s,size)*2>=max<I>(s,size)){
                b.lo=(b.total+2)/3;b.hi=0;pred.push_back(b);
            }
        }
        bool found[1331]={};
        vector<Mark> events;
        for(int w=1;w<=min(s,W);w++)if(s%w==0 && s/w<=H){
            int h=s/w,miny=0,maxy=H-h;
            for(auto&b:pos){
                int d=(b.lo-1)/min(w,b.r-b.l)+1;
                if(d>min(h,b.b-b.t)||b.lo>=b.hi){maxy=-1;break;}
                miny=max(miny,b.t+d-h);maxy=min(maxy,b.b-d);
            }
            for(int y=miny;y<=maxy;y++){
                int L=0,R=W-w;
                auto dy=[&](const Box&b){return min(y+h,b.b)-max(y,b.t);};
                for(auto&b:pos){
                    int d=(b.lo-1)/dy(b)+1;
                    if(d>min(w,b.r-b.l)){R=-1;break;}
                    L=max(L,b.l+d-w);R=min(R,b.r-d);
                }
                if(L>R)continue;
                events.clear();
                auto mark=[&](const Box&b,int d,int k){
                    int low=max(L,b.l+d-w),high=min(R,b.r-d);
                    if(low<=high){
                        events.push_back({low,k,1});events.push_back({high+1,k,-1});}
                };
                for(auto list:{&pos,&neg})for(auto&b:*list){
                    int l=dy(b);if(l<=0||I(l)*min(w,b.r-b.l)<b.hi)continue;
                    mark(b,(b.hi-1)/l+1,0);
                }
                for(auto&b:pred){
                    int l=dy(b);
                    if(l<=0 || I(l)*min(w,b.r-b.l)<b.lo)continue;
                    for(int z=10;z<=19;z++){
                        int d=(z*b.total-1)/((20+z)*I(l))+1;
                        if(d>min(w,b.r-b.l))break;
                        mark(b,d,10*(b.kind-1)+z-9);
                    }
                }
                if(events.empty()){found[0]=true;continue;}
                sort(events.begin(),events.end());
                int counts[31]={};int prev=L;
                auto store=[&](){
                    if(counts[0])return;
                    int c[3]={};for(int i=1;i<=30;i++)c[(i-1)/10]+=counts[i]>0;
                    found[c[0]*121+c[1]*11+c[2]]=true;
                };
                for(auto e:events){
                    if(prev<e.at)store();
                    prev=e.at;counts[e.k]+=e.d;
                }
                if(prev<=R)store();
            }
        }
        {
            for(int i=0;i<1331;i++)if(found[i])cout<<i<<' ';
            cout<<'\n';
        }
    }
}
