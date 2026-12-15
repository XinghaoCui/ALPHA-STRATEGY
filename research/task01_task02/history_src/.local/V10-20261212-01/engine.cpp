#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace std;
struct Stock {
    double held=0,mark=0,quarter=0,goal=0,base=0,rate=0,hs=0,adv=0,sig=0,carryMiss=0;
};
using V=vector<double>;
static double qtile(V& v,double p){
    if(v.empty())return NAN;
    double f=p*(v.size()-1);int j=int(f);return v[j]+(f-j)*(v[min(j+1,int(v.size())-1)]-v[j]);
}
extern "C" __declspec(dllexport) int run(int N,int T,int M,const float* quotes,const double* a,
 const int* mo,const double* hedge,const double* ff,const double* cfg,double* out,double* stats,double* byname,
 double* log,int maxlog,double* daily){
    double init=cfg[0],mix=cfg[1],limit=cfg[2],Y=cfg[5],spread=cfg[6],borrow=cfg[7];
    int window=cfg[3],reset=cfg[4],pit=cfg[8],style=cfg[9],events=0;
    // style 0 is model pricing, 1 waives execution fees, 2 charges flat 10bp.
    double cash=init,market=0,fut=0,equity=init,L=0,S=0;
    vector<Stock> state(N);V parts;
    int t=0;
    for(int m=0;m<M;m++){
        if(t>=T||mo[t]!=m)return -1;
        int start=t,end=t;
        while(end<T&&mo[end]==m)end++;
        double *o=out+m*40;
        double flow=reset?init-equity:0,priorActive=equity-market;
        cash+=flow;equity+=flow;
        double E=equity,A=E*(1-mix),Mtarget=E*mix,Ftarget=A*hedge[m];
        o[0]=E;o[1]=flow;o[2]=A;o[3]=Mtarget-market;
        vector<int> active;
        double shortFee=0;
        for(int n=0;n<N;n++){
            Stock& s=state[n];const double *x=a+(m*N+n)*10;
            if(x[8]||!m)s.quarter=0;
            s.carryMiss=s.goal-s.held;
            if(!s.held&&!s.quarter&&!x[1]&&!x[2+pit]&&!s.carryMiss)continue;
            if(x[0]>0)s.mark=x[0];
            if(!(s.mark>0)){
                if(!m&&x[2+pit])return -8;
                double noPx=abs(x[1]+x[2+pit])*A;
                o[33]+=noPx;o[17]+=noPx;o[22]+=noPx;o[21]+=noPx;
                continue;
            }
            if(!m)s.quarter=x[2+pit]*A;
            else if(x[8])s.quarter=x[2+pit]*A/s.mark;
            else s.quarter*=A/priorActive;
            s.goal=s.quarter+x[1]*A/s.mark;
            s.rate=x[4]*borrow*.98+.02*.02*cfg[11];
            shortFee+=max(-s.held*s.mark,0.)*s.rate;
            s.hs=x[5];s.adv=x[6];s.sig=x[7];s.base=s.mark;
            if(!isfinite(s.goal))return -2;
            active.push_back(n);
        }
        for(;t<end;t++){
            int age=t-start;
            double rf=ff[3*t],mr=ff[3*t+1],fr=ff[3*t+2];
            double begin=equity,loan=max(0.,L+.15*S+.10*abs(fut)-(equity-market));
            double intr=(cash+loan)*rf,fin=loan*(rf+.005/252),bf=shortFee/252,roll=.002*abs(fut)/252;
            double fp=fut*fr,mp=market*mr;
            cash+=intr-fin-bf-roll+fp;market+=mp;fut+=fp;
            o[4]+=intr;o[5]+=fin;o[6]+=bf;o[7]+=roll;o[8]+=fp;o[9]+=mp;
            double tool=0;
            if(!age){
                double delta=Mtarget-market,change=Ftarget-fut;
                o[10]=abs(delta);o[11]=abs(change);
                if(style!=1){o[12]=abs(delta)*cfg[10]*.0001;o[13]=abs(change)*(style==2?.001:.0001);}
                tool=o[12]+o[13];cash-=delta+tool;market=Mtarget;fut=Ftarget;
            }
            double pnl=0,fees=0;L=S=shortFee=0;
            for(int n:active){
                Stock &s=state[n];const float* z=quotes+(t*N+n)*5;
                double px=z[0],mult=z[1],ret=z[2],volume=z[3];
                bool del=z[4]>0;
                if(!(mult>0&&isfinite(mult)))return -3;
                double prev=s.held*s.mark,miss=s.goal-s.held;
                if(isfinite(ret))o[14]+=(age?miss:s.carryMiss)*s.mark*ret;
                s.held*=mult;s.goal*=mult;s.quarter*=mult;s.base/=mult;
                s.mark=abs(px)>0?abs(px):s.mark/mult;
                double after=s.held*s.mark;
                double gain=isfinite(ret)?prev*ret:after-prev;
                cash+=prev+gain-after;pnl+=gain;
                if(!isfinite(ret)&&prev)o[34]+=1;
                if(del){
                    if(s.held||s.goal){
                        o[15]+=prev+gain;o[16]+=1;
                        double pending=abs(s.goal-s.held)*s.base;
                        if(!age&&pending>1e-9){
                            o[17]+=pending;o[18]++;o[19]+=pending;o[20]+=pending;o[21]+=pending;
                            byname[3*n]+=pending;
                            if(s.adv>0)parts.push_back(pending/s.adv);
                        }
                        if(age<window){o[35]+=pending;byname[3*n+1]+=pending;}
                        if(log){
                            if(events>=maxlog)return -5;
                            double *v=log+events*15;double row[]={double(m),double(t),double(n),s.goal,s.held,px,volume,0,0,0,0,0,6.,after,prev+gain};
                            copy(row,row+15,v);events++;
                        }
                    }
                    cash+=after;s.held=s.quarter=s.goal=0;
                    continue;
                }
                double order=s.goal-s.held;
                if(age<window&&abs(order)*s.base>1e-9){
                    double demand=abs(order)*s.base;
                    int reason=!(px>0)?1:!(volume>0)?2:!(s.adv>0)?3:!(s.sig>0&&s.hs>0&&isfinite(s.hs))?4:0;
                    double cap=reason?0:limit<0?1e60:min(s.adv*limit,volume*cfg[12]);
                    double qty=reason?0:copysign(min(abs(order),cap/px),order);
                    if(a[(m*N+n)*10+9]>0&&qty< -max(s.held,0.)){
                        qty=max(qty,-max(s.held,0.));reason=5;
                    }
                    double traded=qty*s.mark,value=abs(traded),filled=abs(qty)*s.base;
                    double hs=0,impact=0;
                    if(value>cap+1e-6||abs(qty)>abs(order)+1e-10)return -4;
                    if(value>0&&style==0){
                        hs=value*s.hs*spread;impact=value*Y*s.sig*sqrt(value/s.adv);
                    }else if(style==2)hs=value*.001;
                    if(!age){
                        o[17]+=demand;o[18]++;
                        if(s.adv>0)parts.push_back(demand/s.adv);
                        if(filled<demand-1e-8){o[19]+=demand;o[20]+=demand-filled;}
                        if(reason)o[21]+=demand;
                        byname[3*n]+=demand;
                    }
                    if(age+1==window){byname[3*n+1]+=max(0.,demand-filled);o[22]+=max(0.,demand-filled);}
                    byname[3*n+2]+=value;
                    if(log){
                        if(events>=maxlog)return -5;
                        double row[]={double(m),double(t),double(n),s.goal,s.held,s.mark,volume,cap,qty,order-qty,hs,impact,double(reason),s.adv,s.base};
                        copy(row,row+15,log+events*15);events++;
                    }
                    cash-=traded+hs+impact;s.held+=qty;fees+=hs+impact;
                    o[23]+=value;o[24]+=filled;o[25]+=age*filled;o[26]+=hs;o[27]+=impact;
                }
                double v=s.held*s.mark;
                L+=max(v,0.);S+=max(-v,0.);shortFee+=max(-v,0.)*s.rate;
            }
            equity=cash+market+L-S;
            double expected=begin+intr-fin-bf-roll+fp+mp+pnl-fees-tool;
            double err=abs(equity-expected)/E;
            if(!isfinite(equity)||!(equity>market)||err>1e-9)return -6;
            double margin=(.15*(L+S)+.10*abs(fut))/(equity-market);
            if(margin>1)o[28]++;
            o[29]=max(o[29],err);o[30]=max(o[30],margin);o[31]+=pnl;
            if(daily){
                double row[]={equity,cash,L,S,market,fut,pnl,fp,mp,intr,fin,bf,roll,fees,tool,err,margin};
                copy(row,row+17,daily+t*17);
            }
        }
        o[32]=equity;
        o[36]=o[17]-o[24];o[37]=L;o[38]=S;o[39]=cash;
        if(abs(o[36]-o[22]-o[35])>E*1e-8)return -7;
    }
    sort(parts.begin(),parts.end());
    stats[0]=qtile(parts,.95);stats[1]=qtile(parts,.99);stats[2]=qtile(parts,1);stats[3]=parts.size();
    return events;
}
