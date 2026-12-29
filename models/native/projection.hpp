// Each direction is optimized on the suffix menus before imposing the shared resource rows.
// The two tables permit no further exception (0) or at most one (1).
struct Span { State lower{},upper{}; };
using Ranges=vector<vector<array<Span,2>>>;

static Ranges projections(const vector<vector<Point>>& cells,int d,int cap) {
    int n=int(cells.size());
    Ranges table(n+1,vector<array<Span,2>>(cap+1));
    constexpr int absent=-(1<<30);
    for(int i=2;i<d+2;i++)for(int sign:{1,-1}){
        // Retain the cap largest one-slot gains. Other cells can only supply the exception.
        vector<pair<int,int>> gains;
        vector<int> outside(cap+1);
        int base=0,rest=absent;
        for(int j=n-1;j>=0;j--){
            int best[]={absent,absent,absent};
            for(const auto& y:cells[j])
                best[y.slots]=max(best[y.slots],sign*y.use[i]);
            int gain=max(0,best[1]-best[0]);
            int extra=best[2]==absent?absent:best[2]-best[0];
            base+=best[0];
            pair<int,int> entry{-gain,extra};
            gains.insert(lower_bound(gains.begin(),gains.end(),entry),entry);
            if(int(gains.size())>cap){
                rest=max(rest,gains.back().second);
                gains.pop_back();
            }
            int m=int(gains.size());
            outside[m]=rest;
            for(int t=m-1;t>=0;t--)outside[t]=max(outside[t+1],gains[t].second);
            int ordinary=base,inside=absent;
            for(int r=0;r<=cap;r++){
                auto& row=table[j][r];
                int flexible=ordinary;
                if(r>=2){
                    int t=r-2;
                    // Forcing an inside cell frees its slot for the first excluded gain.
                    int add=outside[min(t,m)];
                    if(inside!=absent)add=max(add,inside+(t<m?-gains[t].first:0));
                    const auto& b=table[j][t][0];
                    int prior=sign==1?b.upper[i]:-b.lower[i];
                    if(add!=absent)flexible=max(ordinary,prior+add);
                    if(t<m && gains[t].second!=absent)
                        inside=max(inside,gains[t].second+gains[t].first);
                }
                if(sign==1){row[0].upper[i]=ordinary;row[1].upper[i]=flexible;}
                else{row[0].lower[i]=-ordinary;row[1].lower[i]=-flexible;}
                if(r<m)ordinary-=gains[r].first;
            }
        }
    }
    return table;
}
