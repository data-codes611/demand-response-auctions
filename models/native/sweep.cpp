// Solve every surviving placement at one quota. Prices and all interval tests are exact integers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>
using namespace std;
using I = int64_t;
using W = __int128;
constexpr W inf = W(1)<<123;
#ifndef DFS_ROWS
#define DFS_ROWS 12
#endif
constexpr int maxRows=DFS_ROWS, maxCells=64;
using Vec=array<I,maxRows>;

struct Item { int count,id; Vec use; };
struct Line { int cell; I l,u,cap; Vec step; };
struct Price {
    Vec p;
    W h=0,offset;
    vector<vector<array<W,2>>> suffix;
    W dot(const Vec& v) const {
        W ans=0;
        for(int j=0;j<maxRows;j++) ans+=W(p[j])*v[j];
        return ans;
    }
};
struct Key {
    int edge,slots;
    Vec q;
    bool operator==(const Key& b) const {return edge==b.edge && slots==b.slots && q==b.q;}
};
struct Hash {
    size_t operator()(const Key& a) const {
        size_t u=a.edge*131ull+a.slots;
        for(auto x:a.q)u=u*1000003u+size_t(x);
        return u;
    }
};
struct Label { I cost; array<uint16_t,maxCells> path; };

// Intersect [l,u] with slope*t <= rhs, without truncated division of negative numbers.
bool clip(W rhs,W slope,I& l,I& u) {
    if(slope>=0){
        if(slope*l>rhs)return false;
        if(slope*u>rhs)u=I(rhs/slope);
    }else{
        if(slope*u>rhs)return false;
        if(slope*l>rhs)l=I(1+(-rhs-1)/(-slope));
    }
    return true;
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int sweep(const I* data,I* output) {
    int n=*data++,d=*data++,f=*data++,k=*data++,need=*data++,p=*data++;
    I lo=*data++,hi=*data++;
    if(d>maxRows || n>maxCells)return -1;
    auto read=[&](){ Vec a{}; for(int j=0;j<d;j++)a[j]=*data++; return a; };
    Vec right=read();
    vector<Price> prices(p+d);
    for(int i=0;i<p+d;i++){
        auto& s=prices[i];
        if(i<p)s.p=read();else s.p[i-p]=1;
        for(int j=1;j<=f;j++)s.h+=s.p[j];
        s.offset=s.dot(right);
    }
    vector<vector<Item>> menus(n);
    vector<Line> lines{{-1,0,0,hi,{}}};
    vector<int> slots(n+1);
    for(int j=0;j<n;j++){
        int c=*data++,size=*data++;
        I cap=*data++;
        if(size>65535)return -1;
        for(int a=0;a<size;a++){
            int b=*data++,id=0;
            Vec use=read();
            if(b)slots[j]=1;
            if(b==2){
                I l=*data++,u=*data++;
                id=int(lines.size());
                lines.push_back({c,l,u,cap,read()});
            }
            menus[j].push_back({b,id,use});
        }
    }
    for(int j=n-1;j>=0;j--)slots[j]+=slots[j+1];
    // When all possible completions fit a row even at lo, use the largest such prefix.
    vector<Vec> maximum(n+1);
    for(int j=n-1;j>=0;j--)for(int z=1;z<d;z++){
        I u=0;
        for(auto& a:menus[j]){
            auto& line=lines[a.id];
            u=max(u,a.use[z]+max(line.step[z]*line.l,line.step[z]*line.u));
        }
        maximum[j][z]=maximum[j+1][z]+u;
    }

    // A pending exception earns its location-specific target credit exactly once.
    for(auto& s:prices){
        auto& v=s.suffix;
        v.assign(n+1,vector<array<W,2>>(k+1,{0,inf}));
        for(int j=n-1;j>=0;j--){
            W best[]={inf,inf,inf};
            for(auto& a:menus[j]){
                W cost=s.dot(a.use);
                if(a.id){
                    auto& q=lines[a.id]; W slope=s.dot(q.step);
                    cost+=min(slope*q.l,slope*q.u)-s.h*q.cap;
                }
                best[a.count]=min(best[a.count],cost);
            }
            for(int r=0;r<=k;r++){
                auto& y=v[j][r];
                y={inf,inf};
                for(int b=0;b<=min(r,2);b++){
                    if(best[b]==inf)continue;
                    auto& z=v[j+1][r-b];
                    for(int t=(b==2);t<=1;t++){
                        W w=z[t-(b==2)];
                        if(w!=inf)y[t]=min(y[t],best[b]+w);
                    }
                }
            }
        }
    }

    // Money is the label value, not part of the state key. The edge identity fixes its slope.
    unordered_map<Key,Label,Hash> layer,next;
    layer[{0,k,{}}]={};
    for(int j=0;j<n;j++){
        next.clear();
        for(int i=0;i<int(menus[j].size());i++){
            auto& a=menus[j][i];
            for(auto& item:layer){
                auto& x=item.first; auto& path=item.second;
                if((x.edge && a.id) || x.slots<a.count)continue;
                int id=x.edge+a.id,r=x.slots-a.count,pending=need && !id;
                if(pending && r<2)continue;
                Key y{id,min(r,slots[j+1]+pending),x.q};
                auto& line=lines[id]; I l=line.l,u=line.u;
                for(int z=1;z<d;z++){
                    I safe=right[z]+(z<=f?lo:0)-maximum[j+1][z]-max(line.step[z]*l,line.step[z]*u);
                    y.q[z]=max(y.q[z]+a.use[z],safe);
                }
                I pay=path.cost+a.use[0];
                auto it=next.find(y);
                if(it!=next.end() && it->second.cost<=pay)continue;
                bool keep=true;
                for(auto& s:prices){
                    W cost=s.suffix[j+1][r][pending];
                    W h=s.offset+(pending ? 0 : s.h*line.cap)-s.dot(y.q)-W(s.p[0])*pay;
                    if(cost==inf || !clip(h-cost,id?s.dot(line.step):0,l,u)){keep=false;break;}
                }
                if(keep){
                    auto& dest=it!=next.end()?it->second:next[y];
                    dest=path;dest.cost=pay;dest.path[j]=uint16_t(i);
                    if(next.size()>250000)return -2;
                }
            }
        }
        layer.swap(next);
        output[0]+=I(layer.size()); output[1]=max(output[1],I(layer.size()));
        if(layer.empty())break;
    }
    for(auto& item:layer){
        auto& x=item.first;
        auto& line=lines[x.edge];
        I l=line.l,u=line.u,plus=-1,minus=-1;
        for(int j=0;j<d;j++){
            I v=(j?x.q[j]:item.second.cost)-right[j];
            bool exposed=j>0 && j<=f;
            if(!clip((exposed?line.cap:0)-v,line.step[j],l,u))return -3;
            if(exposed && line.step[j]==1)plus=max(plus,v);
            if(exposed && line.step[j]==-1)minus=max(minus,v);
        }
        I t=minus<0?l:plus<0?u:clamp((minus-plus)/2,l,u);
        I value=lo;
        for(int j=1;j<=f;j++)value=max(value,x.q[j]-right[j]+line.step[j]*t);
        I* ans=output+2+(line.cell+1)*(n+2);
        if(!ans[0] || ans[0]>value+1){
            ans[0]=value+1;ans[1]=t;
            for(int j=0;j<n;j++)ans[2+j]=item.second.path[j];
        }
    }
    return 0;
}
