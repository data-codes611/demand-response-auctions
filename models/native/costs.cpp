// Independent spend curves for four policies. This pass expands transfers, in contrast to sweep.cpp.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>
using namespace std;
using I=int64_t;
constexpr int rows=12;
using State=array<int,rows+2>;  // slots, exception used, supplier and period quantities
struct Hash {
    size_t operator()(const State& a) const {
        size_t h=0;for(int v:a)h=h*1000003u+v;return h;
    }
};
struct Point { int slots; I cost; State use; };
struct Value { I cost, mask; };
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int costs_with_locations(const I* data,I* out) {
    int n=*data++,d=*data++,f=*data++,q=*data++,lo=*data++,hi=*data++;
    I budget=*data++;
    if(d>rows || n>63)return -1;
    auto read=[&](){State x{};for(int i=2;i<d+2;i++)x[i]=int(*data++);return x;};
    State rhs=read();
    vector<vector<Point>> cells(n);
    vector<I> cell(n);
    vector<State> upper(n+1),lower(n+1);
    for(int j=0;j<n;j++){
        cell[j]=I(1)<<*data++;
        int count=*data++;
        for(int t=0;t<count;t++){
            int slots=*data++;I cost=*data++;
            State use=read();
            if(cost>budget || slots>q+1)continue;
            cells[j].push_back({slots,cost,use});
        }
        if(cells[j].empty())return -3;
    }
    for(int j=n-1;j>=0;j--)for(int i=2;i<2+d;i++){
        int a=hi+1,b=0;
        for(auto& x:cells[j]){a=min(a,x.use[i]);b=max(b,x.use[i]);}
        upper[j][i]=upper[j+1][i]+b;
        lower[j][i]=lower[j+1][i]+a;
    }
    unordered_map<State,Value,Hash> layer,next;
    layer[{}]={0,0};
    for(int j=0;j<n;j++){
        next.clear();
        for(auto& entry:layer){
            auto& state=entry.first;
            for(auto& y:cells[j]){
                if(state[0]+y.slots>q+1 || (state[1] && y.slots==2))continue;
                I val=entry.second.cost+y.cost;
                if(val>budget)continue;
                State key=state;
                key[0]+=y.slots;
                key[1]+=int(y.slots==2);
                bool ok=true;
                for(int i=2;i<d+2;i++){
                    if(state[i]==-1)continue;
                    bool firm=i<f+2;
                    int z=state[i]+y.use[i];
                    if(z+lower[j+1][i]>rhs[i]+(firm?hi:0)){ok=false;break;}
                    key[i]=z+upper[j+1][i]<=rhs[i]+(firm?lo:0) ? -1 : z;
                }
                if(ok){
                    Value candidate{val,y.slots==2?cell[j]:entry.second.mask};
                    auto z=next.emplace(key,candidate);
                    if(!z.second){
                        auto& best=z.first->second;
                        if(val<best.cost)best=candidate;
                        else if(val==best.cost)best.mask|=candidate.mask;
                    }
                    if(next.size()>1000000)return -2;
                }
            }
        }
        layer.swap(next);
        out[0]+=I(layer.size());
        out[1]=max(out[1],I(layer.size()));
    }
    for(auto& entry:layer){
        auto& key=entry.first;
        int r=lo;
        for(int i=2;i<f+2;i++)if(key[i]!=-1)r=max(r,key[i]-rhs[i]);
        for(int i=0;i<4;i++){
            if(key[0]>q+(i/2) || key[1]>i%2)continue;
            int pos=2+i*(hi-lo+1)+r-lo;
            I& dest=out[pos]; I& mask=out[pos+4*(hi-lo+1)];
            I cost=entry.second.cost+1;
            if(!dest || dest>cost){dest=cost;mask=entry.second.mask;}
            else if(dest==cost)mask|=entry.second.mask;
        }
    }
    return 0;
}
