from pathlib import Path
import os,json
B=Path(__file__).resolve().parent;S=B/'results';F=B/'figures';F.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(B/'cache/mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
font=Path(os.environ['LOCALAPPDATA'])/'Microsoft/Windows/Fonts'
for f in ['SourceSans3-Regular.ttf','SourceSans3-Semibold.ttf','SourceSans3-Bold.ttf']:fm.fontManager.addfont(str(font/f))
ink,blue,lilac,pink,peri,grey,mist='#283D65','#5271D6','#BDB2FF','#E9B5E7','#8EA8F8','#516078','#F5F5FA'
mpl.rcParams.update({'font.family':'Source Sans 3','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#BBC5DE','axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'text.color':ink,'axes.titleweight':'semibold','xtick.major.size':0,'ytick.major.size':0,'font.size':10,'axes.titlesize':11,'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y','grid.color':'#E3E6F0','grid.linewidth':.6,'pdf.fonttype':42,'svg.hashsalt':'lev01','svg.fonttype':'path','lines.linewidth':1.85,'lines.markersize':5})
def read(n):return pd.read_csv(S/(n+'.csv'))
t=read('metrics').set_index('key');b=read('frontier');z=read('reference');r=read('returns')
x=b.lev.to_numpy()
def name(l,a=100):return f'A{a}_L{l:g}_H5'
p=t.loc[['P5_'+name(l) for l in x]]
items=[]
def start(title,n=1,height=3.65):
 global f,ax,index
 f,axes=plt.subplots(1,n,figsize=(7.8,height),squeeze=False)
 index=len(items)+1
 f.subplots_adjust(left=.092,right=.974,bottom=.235,top=.78,wspace=.32)
 f.text(.02,.917,f'{index:02}',fontsize=13,weight='bold',color=blue)
 f.text(.076,.917,title,fontsize=13,weight='semibold')
 ax=axes[0,0]
 return axes[0]
def end(title,src,note):
 fn=f'{index:02}_{title}';items.append(dict(id=fn,table=src,description=note))
 f.text(.02,.035,note,fontsize=8.8,color=grey)
 for suffix in ['svg','pdf','png']:f.savefig(F/(fn+'.'+suffix),dpi=310,metadata={'Creator':'ALPHA Lab'} if suffix=='pdf' else None)
 plt.close(f)
def lines(a,seq,ys,loc='best',base=True):
 for i,(n,v) in enumerate(seq):a.plot(x,v,label=n,color=[ink,blue,grey][i],marker=['o','s','^'][i],ls=['-','--',':'][i])
 a.set(xticks=x,xticklabels=[f'{j:g}×' for j in x],ylabel=ys,xlabel='Target multiplier')
 a.legend(loc=loc,frameon=False,fontsize=9)
 if base:a.set_ylim(bottom=0)
start('Where one dollar of equity is invested',height=3.45)
a=z[['long','short','market','future','free','margin','loan']].mean().values.copy();a[1]*=-1
labels=['Long stock','Short stock','Market','Futures','Free cash','Margin','Loan']
ax.barh(labels,a*100,color=[ink,blue,peri,lilac,ink,blue,pink],height=.57)
ax.axvline(0,color=grey,lw=.8);ax.set_xlim(-60,60);ax.invert_yaxis();ax.grid(False);f.subplots_adjust(left=.17,bottom=.18,top=.83)
for j,y in enumerate(a):ax.text(100*y+np.sign(y or 1)*2,j,f'{y:.1%}',va='center',ha='left' if y>=0 else 'right',fontsize=9)
end('capital','reference','R1   /   Monthly mean, % of NAV. Cash and margin overlap the exposure accounts. Futures are notional.')
start('The attainable return falls below frictionless scaling')
for v,w,l,c,ls in [(b.idealVol,b.ideal,'Frictionless proxy',grey,':'),(b.vol,b.net,'Formation targets',ink,'-'),(p.vol,p.net,'P5 weights',blue,'--')]:ax.plot(v*100,w*100,ls,marker='o',color=c,label=l)
ax.set(xlabel='Annualized volatility (%)',ylabel='Annualized return (%)',ylim=(0,24),xlim=(0,9.5));ax.legend(frameon=False,loc='upper left')
end('cal','frontier, metrics','USD 100m   /   Monthly returns, 2015–25. Lines join tested points. High multiples include funding failures.')
for title,field,scale,axis,tag in [('More equity return, less reliable execution','net',100,'Annualized return (%)','return'),('Net Sharpe declines as leverage increases','sharpe',1,'Annualized Sharpe','sharpe'),('The maximum loss grows with risk taken','mdd',-100,'Peak-to-trough loss (%)','drawdown')]:
 start(title);lines(ax,[('Formation targets',b[field]*scale),('P5 weights',p[field]*scale)],axis,'upper left' if field!='sharpe' else 'lower left')
 end(tag,'metrics','USD 100m   /   Five sessions. Daily peak-to-trough loss.' if field=='mdd' else 'USD 100m   /   Five sessions. Monthly returns, 130 observations. Failed accounts remain visible.')
axes=start('How much of the requested stock trade gets filled?',2,3.65)
cm=LinearSegmentedColormap.from_list('lab',[ink,blue,peri,lilac,mist])
for j,a in enumerate(axes):
 data=np.array([[t.loc[('P5_' if j else '')+name(l,A),'fill'] for l in x] for A in [1,10,50,100,250]])
 a.grid(False);a.imshow(data,cmap=cm,vmin=.5,vmax=1,aspect='auto')
 a.set(xticks=range(7),xticklabels=[f'{v:g}' for v in x],yticks=range(5),yticklabels=['1','10','50','100','250'],xlabel='Target multiplier',title=['A   Formation targets','B   Frozen P5 weights'][j])
 if not j:a.set_ylabel('Initial USD millions')
 for (i,k),v in np.ndenumerate(data):a.text(k,i,f'{v*100:.1f}',ha='center',va='center',color=ink if v>.77 else 'white',fontsize=8.4)
f.subplots_adjust(left=.09,right=.985,wspace=.19,top=.74)
end('capacity','metrics','Executed / requested reference dollars (%)   /   Five sessions. No interpolation. Fill alone does not establish capacity.')
start('Borrowing changes the denominator of capital efficiency')
lines(ax,[('Return per gross dollar',b.rog*100),('Return per occupied equity dollar',b.roc*100)],'Annual excess return (%)','upper left')
end('efficiency','frontier','USD 100m   /   Occupied equity equals NAV less free cash. It saturates when the account borrows.')
start('Borrow fees are the largest recurring charge')
base=np.zeros(len(b))
for title,v,c in [('Borrow',b.borrow+b.retired,ink),('Stock fee',b.fee,blue),('Impact',b.impact,peri),('Funding spread',b.finance,pink),('Other',b.roll+b.futuresFee+b.proxyFee,lilac)]:
 ax.bar(np.arange(7),v*1e4,bottom=base,color=c,label=title,width=.66);base+=v*1e4
ax.set(xticks=range(7),xticklabels=[f'{v:g}×' for v in x],ylabel='Annual cost (bp of NAV)',xlabel='Target multiplier');ax.legend(ncol=2,frameon=False,fontsize=9)
end('costs','frontier','USD 100m   /   Each monthly expense uses opening equity. Other includes futures roll, hedge fees and market fees.')
start('Timing risk versus holding a constant exposure')
for j,(k,l) in enumerate([(name(1),'1×'),('ewma100','EWMA'),('matched_ewma100','Fixed at EWMA mean')]):
 ax.plot(np.arange(131),np.r_[1,(1+r[k]).cumprod()],label=l,color=[grey,blue,ink][j],ls=[':','--','-'][j])
ax.set(xticks=[0,35,71,107,130],xticklabels=['Jan 2015','Dec 2017','Dec 2020','Dec 2023','Nov 2025'],ylabel='Wealth per dollar');ax.legend(frameon=False)
end('wealth','returns','USD 100m   /   Monthly close. The fixed comparator uses the full-period average for attribution only.')
start('A common shock can exhaust collateral abruptly')
z1=read('shock_grid')
for j,(m,sh,n) in enumerate([(.15,-.05,'Price only'),(.35,0,'Margin only'),(.35,-.05,'Combined')]):
 v=z1[(z1.day==1)&(z1.margin==m)&(z1.longShock==sh)].set_index('key').loc[[name(l) for l in x]]
 ax.plot(x,v.calls,marker=['s','^','o'][j],ls=[':', '--','-'][j],color=[grey,blue,ink][j],label=n)
ax.set(xticks=x,xticklabels=[f'{j:g}×' for j in x],yticks=[0,25,50,75,100,130],ylabel='Shortfalls in 130 snapshots',xlabel='Target multiplier');ax.legend(frameon=False)
end('stress','shock_grid','USD 100m   /   First session. Longs, market and futures −5%, short names +15%. Equity haircut rises to 35%.')
axes=start('Capital weights differ sharply from risk contributions',2)
v=read('legs')
for j,a in enumerate(axes):
 names=['Core','IBES6','Issuance','Model']
 y=np.arange(4)
 for i,k in enumerate([['budget','rc'],['contribution','borrow']][j]):a.barh(y+(i-.5)*.36,v[k]*100,height=.33,color=[ink,peri][i],label=[['Budget','Risk share'],['Excess return','Borrow fee']][j][i])
 a.set(yticks=y,yticklabels=names,xlabel=['Share (%)','Annual contribution (%)'][j]);a.grid(False);a.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.04,.97),frameon=False,fontsize=8.5);a.invert_yaxis()
f.subplots_adjust(left=.11,top=.73,wspace=.41)
end('sleeves','legs','R1   /   Four active sleeves. Risk share is the Euler variance contribution. Model is OLS18 + IPCA6.')
start('The growth premium depends on the comparison',height=3.65)
v=read('paired');v=v[v.metric=='growth']
names=['1.5× vs 1×','P5   1.5× vs 1×','P5 vs original at 1.5×','EWMA vs matched','Smoothed vs matched','Quarterly vs matched']
for j,(k,base) in enumerate([(name(1.5),name(1)),('P5_'+name(1.5),'P5_'+name(1)),('P5_'+name(1.5),name(1.5)),('ewma100','matched_ewma100'),('smooth100','matched_smooth100'),('quarter100','matched_quarter100')]):
 q=v[(v.key==k)&(v.base==base)].iloc[0];ax.plot([q.lo*100,q.hi*100],[j,j],color=blue,lw=2);ax.scatter(q.estimate*100,j,c=ink,zorder=3)
ax.axvline(0,lw=.8,color=grey);ax.set(yticks=range(6),yticklabels=names,xlabel='CAGR difference (percentage points)',xlim=(-3,4),ylim=(5.5,-.5));f.subplots_adjust(left=.265,top=.83)
end('inference','paired','USD 100m   /   Paired 95% percentile intervals from 4,000 six-month circular block resamples. Development data.')
pd.DataFrame(items).to_csv(F/'index.csv',index=False)
from PIL import Image
out=Image.new('RGB',(1350,880),'#eeeeee')
for j,row in enumerate(items):
 im=Image.open(F/(row['id']+'.png'));im.thumbnail((445,214));out.paste(im,(j%3*450,j//3*220))
out.save(F/'preview.png')


