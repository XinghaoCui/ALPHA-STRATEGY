// ALPHA-LEV-01. Signed M34 ABI. No growth in stock target from unused capacity.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define N 10663
#define T 2725
#define M 130
#define hi fmax
#define lo fmin
typedef struct { double mark,split,r,event,terminal; } Day;
typedef struct { double p,c,o,h,l,vol,D,sig; } Tick;
typedef struct { double b,beta,iv,rate,w[4],D,sic,mc; } Target;
typedef struct { double rf,rm,rh,sett,cut,n,date,vm; } Cal;
typedef struct { double unit,pay,rel; } Event;
typedef struct {double rec,due,unlock,fee,sale,cover;} Flow;
typedef struct {int i,dead; double ref,rem;} Order;
static double front[]={.40,.25,.20,.10,.05};
static double pos(double x){return hi(0,x);}
static double side(double x){return (x>0)-(x<0);}
// Monthly clones, close auction only. Historical liquidation plus conditional funding cascade.
// No future-revealed information is written back into the account.
static void exits(Day*D,Tick*Q,Target*g,Cal*K,int k,double*h,Order*o,int n,double nav,double L,double S,double B,double R,double P,double M0,double F,double reserve,double*ex){
 double hard=-1,miss=0,sold=0,recall=0,call=0;
 for(int j=0;j<n;j++){
   int i=o[j].i,ix=k*N+i;double q=fabs(h[i]),p=D[ix].mark,v=p*q,d=Q[ix].D;
   if(!v)continue;
   double dt=d>0?v/d:1.e99,del=0,rec=q,ref=p;
   for(int t=k+1;t<=k+5;t++){
     int a=t*N+i;double split=D[a].split;
     q*=split;rec*=split;ref/=split;
     if(D[a].event>=0)break;
     double prev=D[a-N].mark/split;
     double fill=prev>0&&Q[a].c>0?lo(q,pos(Q[a-N].D)*.0075/prev):0;
     if(prev>0 && Q[a].c>0 && K[t].sett<=K[k].cut){double f=lo(rec,pos(Q[a-N].D)*.00375/prev);del+=f*ref;rec-=f;}
     sold+=fill*ref;q-=fill;
   }
   if(h[i]<0 && v>=.01 && (dt>hard || (dt==hard && v>call))){hard=dt;recall=del;call=v;}
 }
 ex[0]=sold/(L+S);ex[1]=call;ex[2]=recall;
 // Immediate prior-close recall, half close capacity until delivery cutoff. Settlement cutoff inherited.
 // Stress scenarios: price only, terms only, joint, joint thin liquidity, joint thin + high impact.
 for(int z=0;z<5;z++){
   double*e=ex+3+z*12;
   double a=z==1?1:.95,b=z==1?1:1.15,m=z==0?.15:.35,liq=z>=3?.20:1,im=z==4?3:1;
   double vl=L*a,vs=S*b,mkt=M0*a,f=F*a,equity=nav+(a-1)*(L+M0+F)-(b-1)*S;
   double lock[13]={reserve},minroom=1.e99,fee=0,initial=vl+vs,fill=0,liq5=0;
   double left[N];for(int j=0;j<n;j++){int i=o[j].i;left[j]=fabs(h[i])*D[k*N+i].mark*(h[i]>0?a:b);}
   int first=-1,active=0,days=0;
   for(int t=0;t<=10;t++){
     double lag=0;for(int r=hi(0,t-1);r<=t;r++)lag+=lock[r];
     double cash=equity-vl+vs-mkt-R+P;
     double H=equity-mkt-R-m*(vl+vs+B)-.1*fabs(f);
     double Q0=cash+(1-m)*vl-(1+m)*(vs+B)-.1*fabs(f)-lag;
     double room=lo(H,Q0);
     if(t==0){e[0]=equity/nav-1;e[1]=room/nav;active=room<0;}
     if(t==5)liq5=fill/initial;
     minroom=lo(minroom,room);
     if(room<0)active=1;
     if(active&&room>=.05*equity){active=0;if(first<0)first=t;}
     if(t==10){e[8]=room/nav;break;}
     // Hold shocked marks fixed. Only forced actions, fees, accrual and settlement vary.
     double debit=pos((1+m)*(vs+B)+.1*fabs(f)+lag-cash);
     equity-=((vs+B)*(z==0?.015:.10)+debit*(z==0?.005:.04))/252;
     if(!active)continue;
     days++;
     double cost=.0001*mkt+.001*fabs(f);mkt=f=0;
     for(int j=0;j<n;j++){
       int i=o[j].i;Tick q=Q[k*N+i];double D0=q.D*liq;
       if(!(D0>0 && left[j]>0 && q.c>0))continue;
       double x=lo(left[j],.0075*D0);
       cost+=x*(.001+im*.3*q.sig*sqrt(x/D0));left[j]-=x;fill+=x;
       if(h[i]>0){vl-=x;lock[t+1]+=x;}else{vs-=x;lock[t+1]+=(1+m)*x;}
     }
     fee+=cost;equity-=cost;
   }
   e[2]=minroom/nav;e[3]=days;e[4]=liq5;e[5]=fill/initial;e[6]=fee/nav;e[7]=equity/nav-1;e[9]=first;e[10]=active;e[11]=initial/nav;
 }
}
__declspec(dllexport) int run(void**a,double*cfg,double*scale,double*mix,double*out,double*clones){
 Day*D=a[0];Tick*Q=a[1];Target*G=a[2];Cal*K=a[3];double*start=a[4],*fut=a[5];Event*E=a[6];
 double nav=cfg[0],cash=nav,L=0,S=0,R=0,P=0,B=0,annual=0,M0=0,F=0,loan=0,lag=0;
 int H=cfg[1],forced=0;
 double m=cfg[2],spread=cfg[3],fee=cfg[4],impact=cfg[5],mult=cfg[6],volume=cfg[7],settle=cfg[8],rebate=cfg[9],locate=cfg[10],buffer=cfg[11];
 Flow*pd=calloc(T+200,sizeof(Flow));double*h=calloc(N,sizeof(double));Order*o=calloc(N,sizeof(Order));
 if(!o||!pd||!h)return 1;
 for(int l=0;l<M;l++){
   int b=start[l],end=start[l+1],n=0;Target*g=G+l*N;
   double capital=nav*scale[l],gm=.1*capital,gf=.9*capital*fut[l]*mix[4*l],demand=0,count=0,over=0,unpriced=0;
   for(int i=0;i<N;i++){
     double w=0;for(int j=0;j<4;j++)w+=g[i].w[j]*mix[4*l+j];
     if(!w&&!h[i])continue;
     double p=Q[b*N+i].p,ref=D[b*N+i].mark,goal=w*capital;
     double unsized=p>0?0:fabs(goal),rem=unsized>0?0:(p>0?goal/p:0)-h[i];
     demand+=fabs(rem)*ref+unsized;count+=fabs(rem)*ref+unsized>1.e-9;
     unpriced+=unsized;over+=pos(fabs(goal)-.01875*g[i].D);
     o[n++]=(Order){i,0,ref,rem};
   }
   for(int k=b+1;k<=end;k++){
     int day=k-b;Cal c=K[k];Flow e=pd[k];double*r=out+64*(k-1);
     double head=lo(cash+L-S-P-m*(L+S+B)-.1*fabs(F),cash+(1-m)*L-(1+m)*(S+B)-.1*fabs(F)-lag-e.due);
     int exit=forced,trade=day<=H||exit;
     double transfer=exit?-M0:day==1?lo(gm-M0,pos(head-buffer*nav)/1.0001):0;
     double mf=fabs(transfer)*.0001,available=head-transfer-mf-buffer*nav+.10*fabs(F);
     double next=exit?0:day==1?gf:F;
     if(!exit&&day==1&&.10*fabs(next)+.001*fabs(next-F)>available)next=side(next)*lo(fabs(next),pos((available-.001*fabs(F))/.101));
     double hf=fabs(next-F)*.001,budget=available-.10*fabs(next)-hf,bound=0;
     if(trade&&!exit)for(int j=0;j<n;j++){
       Order z=o[j];Tick q=Q[(k-1)*N+z.i];
       if(q.D>0)bound+=lo(fabs(z.rem)*z.ref,.0085*volume*q.D)*(m+.03+impact*q.sig*sqrt(.01)+fee+(settle==1?1+m:0));
     }
     double fraction=bound>0?lo(1,pos(budget/bound)):1;
     double mkt=M0*c.rm,mark=F*c.rh,roll=.002*fabs(F)/252,fin=loan*spread/252,drag=rebate*(S+B)/252;
     double interest=cash*c.rf,retired=annual*mult/252;
     double pnl=0,borrow=0,move=0,fees=0,imp=0,traded=0,fill=0,sell=0,cover=0,blocked=0,peak=0,wait=0,beta=0,shorts=0,buys=0,active=0,delist=0,stale=0,tooBig=0;
     cash+=interest-fin-drag+mark-roll-retired-transfer-mf-hf;M0+=mkt+transfer;F=next+mark;
     L=S=0;
     for(int j=0;j<n;j++){
       Order*z=o+j;int i=z->i,I=k*N+i;if(!h[i]&&!trade)continue;Day d=D[I];Tick now=Q[I],prev=Q[I-N];
       double old=h[i]*D[I-N].mark,rate=g[i].rate;
       if(old<0)borrow-=old*rate*mult/252;
       h[i]*=d.split;z->ref/=d.split;z->rem*=d.split;
       double v=h[i]*d.mark;
       if(h[i]){
          double gain=isfinite(d.r)?old*d.r:v-old;
          if(!isfinite(d.r))stale+=fabs(old);
          pnl+=gain;cash+=old+gain-v;
          if(d.event>=0){
            Event ev=E[(int)d.event];double value=v*(isfinite(d.terminal)?1+d.terminal:1),base=pos(-v);
            delist+=value-v;pnl+=value-v;R+=pos(value);P+=pos(-value);B+=base;annual+=base*rate;
            if(ev.pay>=0&&value/h[i]>0&&fabs(value/h[i]-ev.unit)<=.01){
              pd[(int)ev.pay].rec+=pos(value);pd[(int)ev.pay].due+=pos(-value);
              if(ev.rel>=0&&h[i]<0){pd[(int)ev.rel].unlock+=base;pd[(int)ev.rel].fee+=base*rate;}
            }h[i]=0;
          }
       }
       if(d.event>=0)z->dead=1;
       if(trade&&!z->dead){
         double rem=exit?-h[i]:z->rem,base=rem/(exit?1:H-day+1),ref=D[I-N].mark/d.split;
         if(!exit&&H==5){double sum=0;for(int t=day-1;t<5;t++)sum+=front[t];base=rem*front[day-1]/sum;}
         double dayq=0;
         for(int v0=0;v0<2;v0++){
           double price=v0?now.c:now.o,lim=v0?.0075:.001;
           if(!(price>0&&ref>0&&prev.D>0&&fabs(rem)>0))continue;
           double cap=lim*prev.D*volume/ref,q=lo(fabs(rem),lo(cap,fabs(base)*(v0?.9:.1))),s=side(rem);
           double reduce=s*h[i]<0?lo(q,fabs(h[i])):0;
           double inc=(q-reduce)*fraction;
           if(s<0 && rate>=locate){blocked+=inc*z->ref;inc=0;}
           q=reduce+inc;
           if(q<=0)continue;
           peak=hi(peak,.10*q/cap);
           double V=q*price,cost=fee*V,shock=impact*V*(v0?.3:1)*prev.sig*sqrt(V/(prev.D*volume));
           cash-=s*V+cost+shock;fees+=cost;imp+=shock;traded+=V;move+=s*q*(d.mark-price);
           if(s<0){sell+=reduce*price;shorts+=inc*price;}else{cover+=reduce*price;buys+=inc*price;}
           h[i]+=s*q;rem-=s*q;dayq+=q;
           if(!exit){fill+=q*z->ref;z->rem=rem;wait+=s*q*(price-z->ref);}
         }
         if(dayq>0&&(!(now.vol>0)||dayq>.10*now.vol))tooBig+=dayq*z->ref;
       }
       double x=h[i]*d.mark;L+=pos(x);S+=pos(-x);beta+=x*g[i].beta;active+=x!=0;
     }
     cash-=borrow;
     int due=(int)c.sett;
     // Conservative gross DVP or same-cycle net long proceeds. Short proceeds stay restricted.
     double reserve=settle==1?sell:settle==0?pos(sell-buys-cover):0;
     pd[due].sale+=reserve;pd[due].cover+=settle<0?0:cover;
     lag+=reserve+(settle<0?0:(1+m)*cover);
     double pre=lo(cash+L-S-P-m*(L+S+B)-.1*fabs(F),cash+(1-m)*L-(1+m)*(S+B)-.1*fabs(F)-lag-e.due);
     cash+=e.rec-e.due;R-=e.rec;P-=e.due;B-=e.unlock;annual-=e.fee;lag-=e.sale+(1+m)*e.cover;
     double req=m*(L+S+B)+.1*fabs(F),H0=cash+L-S-P-req;
     double need=(1+m)*(S+B)+.10*fabs(F)+lag-cash,Q0=(1-m)*L-need;
     loan=pos(need);double value=cash+L-S+R-P+M0;
     if(!(value>0)||!isfinite(value))return 10+k;
     double err=value-nav-(pnl+mkt+mark+move+interest-fin-drag-roll-borrow-retired-mf-hf-fees-imp);
     if(exit){for(int j=0;j<n;j++)o[j].rem=0;}
     forced=lo(H0,Q0)<(exit?.05:0)*value;
     double values[]={nav,value,cash,L,S,R,P,B,M0,F,loan,lag,H0,Q0,pre,req,pos(-need),pnl,mkt,mark,move,interest,fin,drag,roll,borrow,retired,mf,hf,fees,imp,traded,fill,sell,cover,blocked,peak,wait,beta,shorts,buys,active,delist,stale,tooBig,err,fraction,exit,forced,e.rec,e.due,e.unlock,day==1?demand:0,day==1?count:0,day==1?over:0,day==1?unpriced:0,reserve,e.sale,e.cover,scale[l],cash+loan,trade,day,l};
     memcpy(r,values,sizeof(values));nav=value;
     if(day==1&&clones)exits(D,Q,g,K,k,h,o,n,nav,L,S,B,R,P,M0,F,lag,clones+63*l);
   }
 }
 free(h);free(o);free(pd);return 0;
}



