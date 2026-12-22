"""Draw the paper figure from logs in two subfolders."""
from pathlib import Path
import csv, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter,NullLocator
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.1,'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#596673','axes.labelcolor':'#23354a','xtick.color':'#293947','ytick.color':'#293947','axes.titleweight':'bold','axes.titlecolor':'#1a2b42','axes.titlesize':8.9,'axes.labelsize':8.2,'legend.fontsize':7.8,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6})
def read(filename):
    p=Path(__file__).parent/filename
    if not p.exists():p=p.parent.parent/'release'/p.parent.name/p.name
    return list(csv.DictReader(p.open()))
ny=read('nyc/metrics/timing.csv')
rent=read('batch/results/time_prefixes.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.08))
fig.subplots_adjust(left=.078,right=.98,bottom=.215,top=.82,wspace=.31)
for ax,ttl in zip((a,b),('A   NYC homes removed  ·  one interview','B   Rentals removed  ·  54 interviews')):
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.4,color='#e2e7eb')
    ax.set_title(ttl,loc='left',pad=7)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
color=['#006f73','#a54b19']
for idx,method in enumerate(('box','row')):
    group=[r for r in ny if r['history']=='s84031' and r['method']==method and r['stage']!='range' and 'joint' not in r['stage'][0:5] or (r['history']=='s84031' and r['method']==method and r['stage']=='joint')]
    a.plot([float(r['elapsed']) for r in group],[5426-int(float(r['kept'])) for r in group],('o-','s--')[idx],lw=1.35,ms=3.3,color=color[idx],markeredgecolor='white',mew=.45)
    g=[r for r in rent if r['arm']==('mixed','single')[idx] and r['scope']=='rental']
    b.plot([0]+[float(r['budget']) for r in g],[0]+[int(r['total_excluded']) for r in g],('o-','s--')[idx],lw=1.35,ms=3.7,color=color[idx],markeredgecolor='white',mew=.45)
a.set_xscale('log');a.set_xlim(.003,33);a.set_ylim(-160,5300);a.set_yticks([0,1200,2400,3600,4800]);a.set_xticks([.005,.02,.1,.5,2,10,30],['.005','.02','.1','.5','2','10','30']);a.xaxis.set_minor_locator(NullLocator())
a.set_xlabel('Verification time (seconds, log scale)')
b.set_xlabel('Time budget per interview (ms)')
b.set_ylim(-1800,60000);b.set_yticks([0,15000,30000,45000,60000]);b.set_xticks([0,100,200,400,600,800]);b.set_xlim(-15,830)
for x,y,t,i in [(.005,4900,'Reuse ceilings',0),(.19,2130,'Test one row',1),(.19,1670,'at a time',1)]:a.text(x,y,t,weight='bold',color=color[i],fontsize=7.4)
b.text(50,38200,'One rival',color=color[1],weight='bold',fontsize=7.5)
b.text(335,50300,'Rival mixture',color=color[0],weight='bold',fontsize=7.5)

fig.savefig(sys.argv[1],metadata={'CreationDate':None})
