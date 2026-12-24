// Standalone focused local search for 3-CNF, C++17.
// g++ -O3 -march=native -std=c++17 FocusedSAT.cpp -o focused
// ./focused file.cnf [maximum_flips] [seed] [fixed|evolved]
// Exit codes: 10 verified SAT, 0 unknown, 2 invalid input. No UNSAT claims.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z=(state+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    int draw(int n) { return int(((next()>>32)*n)>>32); }
};

struct Formula {
    int n=0;
    vector<array<int,3>> signedClauses;
    void read(istream& input) {
        string line,first,format;
        int m=-1,length=0;
        array<int,3> triple{};
        while(getline(input,line)) {
            istringstream row(line);
            row>>ws;
            if(row.eof()||row.peek()=='c') continue;
            if(row.peek()=='p') {
                if(m!=-1||!(row>>first>>format>>n>>m)||first!="p"||format!="cnf"
                    ||n<1||n>10000000||m<0||m>10000000) throw runtime_error("invalid p cnf header or input too large");
                continue;
            }
            if(m<0) throw runtime_error("missing header");
            string tok;
            while(row>>tok) {
                size_t used=0;
                long long lit=stoll(tok,&used);
                if(used!=tok.size()||lit>n||lit< -n) throw runtime_error("invalid literal");
                if(lit==0) {
                    if(length!=3||int(signedClauses.size())>=m) throw runtime_error("expected three literals per clause");
                    signedClauses.push_back(triple);
                    length=0;
                } else {
                    if(length==3) throw runtime_error("clause longer than three");
                    for(int i=0;i<length;i++) if(abs(triple[i])==abs(lit)) throw runtime_error("repeated variable in clause");
                    triple[length++]=int(lit);
                }
            }
        }
        if(length||m!=int(signedClauses.size())) throw runtime_error("wrong clause count or missing terminator");
    }
};

class Search {
    struct Row {
        int unique[8]={};
        int support=0,weight=1,index=0;
    };
    const Formula& f;
    vector<Row> rows;
    vector<vector<unsigned>> edges;
    vector<int> value,ageStamp,failed,raised;
    vector<int64_t> gain;
    Random rng;
    int tick=0;
    void adjustTriple(int c,int amount) {
        Row& r=rows[c];
        gain[r.unique[1]]+=amount;
        gain[r.unique[2]]+=amount;
        gain[r.unique[4]]+=amount;
    }
    void flip(int v) {
        value[v]^=1;
        ageStamp[v]=++tick;
        for(unsigned code:edges[v]) {
            int c=int(code>>3);
            Row& r=rows[c];
            int old=r.support,now=old^(code&7);
            r.support=now;
            // Undo then install the unique-literal break penalty.
            // Index 0 is an unused sink when support is not unique.
            gain[r.unique[old]]+=r.weight;
            gain[r.unique[now]]-=r.weight;
            if(!old) {
                int k=r.index,replacement=failed.back();
                failed[k]=replacement;
                rows[replacement].index=k;
                failed.pop_back();
                adjustTriple(c,-r.weight);
            } else if(!now) {
                r.index=int(failed.size());
                failed.push_back(c);
                adjustTriple(c,r.weight);
            }
        }
    }
    void cool() {
        size_t keep=0;
        for(int c:raised) {
            Row& r=rows[c];
            if(r.support) ++gain[r.unique[r.support]];
            else adjustTriple(c,-1);
            if(--r.weight>1) raised[keep++]=c;
        }
        raised.resize(keep);
    }
public:
    Search(const Formula& formula,uint64_t seed):f(formula),rows(f.signedClauses.size()),
       edges(f.n+1),value(f.n+1),ageStamp(f.n+1,-100000),gain(f.n+1),rng{seed} {
        failed.reserve(rows.size());raised.reserve(rows.size());
        for(int x=1;x<=f.n;x++) value[x]=rng.draw(2);
        for(int c=0;c<int(rows.size());c++) {
            Row& r=rows[c];
            for(int j=0;j<3;j++) {
                int literal=f.signedClauses[c][j],x=abs(literal),bit=1<<j;
                r.unique[bit]=x;
                edges[x].push_back((unsigned(c)<<3)|unsigned(bit));
                if(value[x]==(literal>0)) r.support|=bit;
            }
            if(!r.support) {
                r.index=int(failed.size());
                failed.push_back(c);
                adjustTriple(c,1);
            } else --gain[r.unique[r.support]];
        }
    }
    template<bool evolved> bool solve(int cap) {
        // Compiled 5-6-2 policy. The final controller uses single deposits in every context.
        static constexpr int periods[32]={9,4,10,5,20,9,18,8,14,7,12,6,20,11,23,12,21,11,24,11,41,22,39,18,23,14,23,13,31,20,40,25};
        while(!failed.empty()&&tick<cap) {
            int e=int(failed.size()),c=failed[rng.draw(e)];
            Row& r=rows[c];
            int64_t best=INT64_MIN,highest=INT64_MIN;
            int choice=0,last=-100000;
            for(int bit:{1,2,4}) {
                int x=r.unique[bit];
                int age=tick-ageStamp[x];
                last=max(last,ageStamp[x]);
                best=max(best,gain[x]);
                int64_t rank=129*(gain[x]-2*(age==0))+min(128,age);
                if(rank>highest) {highest=rank;choice=x;}
            }
            if(best<=0) {
                int period=12;
                if constexpr(evolved) {
                    int ctx=(e<=2)+2*(e>=6)+4*(best<0)+8*(r.weight>=2)+16*(tick-last<=2&&tick>=3);
                    period=periods[ctx];
                }
                if(rng.draw(period)==0) cool();
                else {
                    if(r.weight++==1) raised.push_back(c);
                    adjustTriple(c,1);
                }
            }
            // The chosen move uses the scores from before the write.
            flip(choice);
        }
        cerr<<"c flips "<<tick<<" residual "<<failed.size()<<'\n';
        if(!failed.empty())return false;
        for(auto& clause:f.signedClauses) {
            bool ok=false;
            for(int l:clause)ok|=value[abs(l)]==(l>0);
            if(!ok)throw runtime_error("witness did not verify");
        }
        return true;
    }
    void print() const {
        cout<<"s SATISFIABLE\n";
        for(int i=1;i<=f.n;i++){
            if(i%20==1)cout<<"v ";
            cout<<(value[i]?i:-i)<<' ';
            if(i%20==0&&i<f.n)cout<<'\n';
        }
        cout<<"0\n";
    }
};
int main(int argc,char**argv) {
    try {
        if(argc<2||argc>5) throw runtime_error("usage: focused file.cnf [flips] [seed] [fixed|evolved]");
        const auto limit=argc>=3?stoll(argv[2]):1000000LL;
        if(limit<0||limit>1000000000)throw runtime_error("invalid flip budget");
        uint64_t seed=argc>=4?stoull(argv[3]):1;
        string mode=argc>=5?argv[4]:"fixed";
        if(mode!="fixed"&&mode!="evolved")throw runtime_error("invalid mode");
        ifstream file(argv[1]);
        if(!file)throw runtime_error("cannot open input");
        Formula f;f.read(file);Search engine(f,seed);
        if(mode=="fixed"?engine.solve<false>(int(limit)):engine.solve<true>(int(limit))) {
            engine.print();return 10;
        }
        cout<<"s UNKNOWN\n";return 0;
    } catch(const exception& e){cerr<<e.what()<<'\n';return 2;}
}
