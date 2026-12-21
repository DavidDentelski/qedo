// SPDX-License-Identifier: AGPL-3.0-only
// Joint probabilities using exact integer half-lattice sums. GNU C++17.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdint>
#include <cmath>
#include <omp.h>
using namespace std;
using U=uint64_t;
using W=unsigned __int128;
struct Big {
    U a=0,b=0,c=0,d=0;
    void add(Big v, U w) {
        W z=W(v.a)*w+a;a=U(z);
        z=W(v.b)*w+b+(z>>64);b=U(z);
        z=W(v.c)*w+c+(z>>64);c=U(z);
        z=W(v.d)*w+d+(z>>64);d=U(z);
        assert(!(z>>64));
    }
    bool operator<(Big v)const{
        if(d!=v.d)return d<v.d;
        if(c!=v.c)return c<v.c;
        if(b!=v.b)return b<v.b;
        return a<v.a;
    }
};
static_assert(sizeof(Big)==32);
ostream &operator<<(ostream& o, Big z){return o<<z.a<<" "<<z.b<<" "<<z.c<<" "<<z.d;}
using F=float __attribute__((vector_size(32)));
struct Half {
    vector<W> w;
    vector<F> f;
    void init(istream& in,int n,int bits){
        vector<int> cols(n);
        for(auto &v:cols) in>>v;
        w.assign(1<<bits,0);w[0]=1;
        W mass=1;
        for(int i=0;i<n;i+=2){
            int x=cols[i],z=cols[i+1];mass*=60;
            int a=1<<__builtin_ctz(x),b=1<<__builtin_ctz(z);
            assert(a!=b && !(x&b) && !(z&a));
            // New columns can overlap old columns. Update the four entries simultaneously.
            int sz=1<<(32-__builtin_clz(*max_element(cols.begin(),cols.begin()+i+2)));
            #pragma omp parallel for if(sz>100000)
            for(int j=0;j<sz;j++)if(!(j&(a|b))){
                W &v=w[j],&u=w[j^x],&t=w[j^z],&r=w[j^x^z];
                W sum=v+u+t+r;
                v=56*v+sum;u=56*u+sum;t=56*t+sum;r=56*r+sum;
            }
        }
        W check=0; f.resize(w.size()/8);
        for(size_t i=0;i<w.size();++i){
            assert(w[i]);check+=w[i];
            f[i/8][i%8]=float(w[i])*0x1p-56f;
        }
        assert(mass==check);
    }
};
struct Oracle{
    int d,n,k,count,ns,m,r;
    Half A,B;
    vector<U> lin,xx,zz;
    vector<int> rep,mul,rankZ;
    void load(const char* file){
        ifstream in(file);in>>d>>n>>k>>count;
        assert(in && ((d==6 && k==10 && n==24)||(d==4 && k==6 && n==12)));
        ns=d*d/2-1;m=1<<ns;r=1<<k;
        A.init(in,d*d,n);B.init(in,d*d,n);
        lin.resize(d*d+2);rep.resize(count);mul.resize(count);rankZ.resize(m);
        for(auto &v:lin)in>>v;
        for(auto &v:rep)in>>v;
        for(auto &v:mul)in>>v;
        for(auto &v:rankZ)in>>v;
        assert(in && lin[1]==1 && lin[2]==2);
        xx.resize(m);zz.resize(m);
        for(int i=1;i<m;i++){
            int h=__builtin_ctz(i);
            xx[i]=xx[i&(i-1)]^lin[4+h];zz[i]=zz[i&(i-1)]^lin[4+ns+h];
        }
    }
    U query(U s,int y=0)const {
        U v=xx[s&(m-1)]^zz[s>>ns];
        while(y){v^=lin[__builtin_ctz(y)];y&=y-1;}
        return v;
    }
    Big mass(U v)const{
        const W* a=A.w.data()+(v & ((1u<<n)-r));
        const W* b=B.w.data()+((v>>n)<<k);
        int shift=v&(r-1);
        W c0=0,c1=0,c2=0;
        for(int i=0;i<r;i++){
            W t=a[i^shift],z=b[i];
            U l=U(t),u=t>>64,q=U(z),h=z>>64;
            W ll=W(l)*q,lh=W(l)*h,hl=W(u)*q;
            c0+=U(ll);
            c1+=(ll>>64)+W(U(lh))+U(hl);
            c2+=W(u)*h+(lh>>64)+(hl>>64);
        }
        c1+=c0>>64;c2+=c1>>64;
        return Big{U(c0),U(c1),U(c2),U(c2>>64)};
    }
    // Scores only screen clearly suboptimal classes. Exact integers decide the winner.
    void approx4(U v,float* out)const{
        const F* a=A.f.data()+((v&((1u<<n)-r))>>3);
        const F* b=B.f.data()+((v>>n)<<(k-3));
        int sh=(v&(r-1))>>3;
        F s0{},s1{},s2{},s3{};
        for(int i=0;i<(r>>3);i++){
            F x=a[i^sh],y=b[i];
            if(v&4)y=__builtin_shufflevector(y,y,4,5,6,7,0,1,2,3);
            s0+=x*y;
            s1+=x*__builtin_shufflevector(y,y,1,0,3,2,5,4,7,6);
            s2+=x*__builtin_shufflevector(y,y,2,3,0,1,6,7,4,5);
            s3+=x*__builtin_shufflevector(y,y,3,2,1,0,7,6,5,4);
        }
        F sums[]={s0,s1,s2,s3};
        for(int i=0;i<4;i++){
            float total=0;
            for(int j=0;j<8;j++)total+=sums[i][j];
            out[i]=total;
        }
    }
    Big best(U v,U &tried)const{
        float vals[16];
        U base[4]={v,v^lin[0],v^lin[3],v^lin[0]^lin[3]};
        for(int i=0;i<4;i++){
            base[i]&=~U(3);
            approx4(base[i],vals+4*i);
        }
        float cut=(*max_element(vals,vals+16))*.9995f;
        Big top;
        for(int j=0;j<16;j++)if(vals[j]>=cut){
            ++tried;
            Big w=mass(base[j/4]^(j&3));if(top<w)top=w;
        }
        return top;
    }
    void all(int end){
        double t=omp_get_wtime();
        Big total; U visits=0,tried=0,syn=0;int done=0;
        end=min(end,count);
        #pragma omp parallel for schedule(dynamic,1)
        for(int i=0;i<end;i++){
            Big local; U v=0,tt=0,ss=0;
            for(int j=0;j<m;j++){
                if(rankZ[j]<i)continue;
                int scale=mul[i]*(rankZ[j]==i?1:2);
                U z=xx[rep[i]]^zz[j];v++;ss+=scale;
                local.add(best(z,tt),scale);
            }
            #pragma omp critical
            {
                total.add(local,1);visits+=v;tried+=tt;syn+=ss;done++;
                if(done%32==0||done==end)
                    cerr<<done<<"/"<<end<<" visits "<<visits<<" integral products "<<tried<<" wall "<<omp_get_wtime()-t<<"s\n";
            }
        }
        if(end==count)assert(syn==U(m)*m);
        cout<<syn<<" "<<visits<<" "<<tried<<" "<<total<<"\n";
    }
    void single(){
        vector<U> ids;U s;
        while(cin.read((char*)&s,8)){assert(s<U(m)*m);ids.push_back(s);}
        vector<Big> result(ids.size()*16);
        #pragma omp parallel for schedule(dynamic,32)
        for(size_t i=0;i<ids.size();i++){
            Big mx;U tried=0;
            for(int y=0;y<16;y++){
                Big z=mass(query(ids[i],y));result[16*i+y]=z;if(mx<z)mx=z;
            }
            if(i%100==0 || d==4){
                Big b=best(query(ids[i]),tried);assert(!(b<mx)&&!(mx<b));
            }
        }
        cout.write((const char*)result.data(),result.size()*sizeof(Big));
    }
};
int main(int argc,char**argv){
    assert(argc>=3);
    Oracle x;x.load(argv[1]);
    if(string(argv[2])=="all")x.all(argc>3?atoi(argv[3]):x.count);
    else x.single();
}
