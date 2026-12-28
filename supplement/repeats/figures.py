"""Build editable, vector seed-contrast plots and the supplemental distance maps."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from pathlib import Path
import csv,sys
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else root
out.mkdir(exist_ok=True,parents=True)
ink='#172F42';slate='#476072';teal='#006C63';grid='#DCE5E9'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'axes.edgecolor':grid,'xtick.color':slate,'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42,'pdf.compression':8})
arms=['native','graph_native','complete','graph_corr']
names=['DP-GS','Graph only','All pairs','GDC-GS']
scans=['scan097_39_43_47','scan105_01_34_40','scan114_05_15_29']
markers=['o','^','s'];cl=[teal,'#875426','#4068A0']
def seeds():
    data={(r['case'],r['arm'],int(r['seed'])):r for r in csv.DictReader((root/'dtu_scores.csv').open())}
    fig,axs=plt.subplots(1,2,figsize=(7.65,3.48))
    fig.subplots_adjust(left=.216,bottom=.186,right=.985,top=.873,wspace=.125)
    for col,(ax,k,sign,title) in enumerate(zip(axs,['cd20','recall'],[-1,1],['(a)  CD20 reduction (mm)','(b)  Recall gain at 1 mm (pp)'])):
        units=[]
        ax.set_title(title,fontsize=9.4,weight='bold',loc='left',pad=9,color=ink)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.65)
        ax.axvline(0,color=slate,lw=.95,zorder=1)
        for i,c in enumerate(scans):
            centre=8-i*4
            if i==1:ax.axhspan(centre-1.84,centre+1.84,color='#F0F5F6',lw=0,zorder=-2)
            for j,arm in enumerate(arms[1:]):
                y=centre+1-j
                diffs=np.array([sign*(float(data[c,arm,s][k])-float(data[c,'native',s][k])) for s in [1,2,3]])
                units.extend(diffs)
                ax.plot([min(diffs),max(diffs)],[y,y],color=cl[j],lw=1.0,zorder=2,alpha=.78)
                for u,v in enumerate(diffs):
                    ax.scatter(v,y+.215-u*.215,marker=markers[u],s=18,linewidths=.9,facecolors='white',edgecolors=cl[j],zorder=3)
                ax.scatter(diffs.mean(),y,marker='D',s=15,edgecolors='white',linewidths=.45,facecolors=cl[j],zorder=4)
                if col==0:ax.text(-.037,y,names[j+1],color=cl[j],fontsize=8.4,ha='right',va='center',transform=ax.get_yaxis_transform())
            if col==0:ax.text(-.532,centre,c[4:7],va='center',ha='left',weight='bold',fontsize=9.7,transform=ax.get_yaxis_transform())
        lo,hi=min(units+[0]),max(units+[0]);d=hi-lo
        ax.set_xlim(lo-.075*d,hi+.075*d);ax.set_ylim(-1.65,9.65);ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        ax.tick_params(axis='x',length=0,pad=5)
        for sp in ('top','right','left'):ax.spines[sp].set_visible(False)
    leg=[Line2D([],[],marker=mark,ms=4.6,markeredgecolor=ink,markerfacecolor='white',ls='') for mark in markers]
    leg+=[Line2D([],[],marker='D',ms=4.4,color=ink,ls=''),Line2D([],[],color=ink,lw=1)]
    fig.legend(leg,['Seed 1','Seed 2','Seed 3','Mean','Observed range'],loc='lower center',bbox_to_anchor=(.5,.0),ncol=5,columnspacing=1.55,handlelength=1.6,handletextpad=.35,frameon=False,fontsize=8.3)
    fig.savefig(out/'seeds.pdf');plt.close(fig)
def coverage():
    cases=scans+['rock_empty_50_1','rock_empty_65_1']
    labels=['DTU 097','DTU 105','DTU 114','Rock A','Rock B']
    records={(r['case'],r['arm']):r for fname in ('dtu_scores.csv','rock_scores.csv') for r in csv.DictReader((root/fname).open()) if r['seed']=='1'}
    stops=np.array([0,.5,1,2,5,10,20])
    lut=['#124c65','#19a899','#a0d96b','#f7d354','#ed7540','#c2343c','#6b103a']
    cmap=LinearSegmentedColormap.from_list('dist',list(zip(stops/20,lut)),N=1024)
    cmap.set_bad('#F2F5F7')
    fig,axs=plt.subplots(5,4,figsize=(7.6,7.05),gridspec_kw={'height_ratios':[560/760]*3+[504/756]*2})
    fig.subplots_adjust(left=.13,bottom=.085,right=.999,top=.954,wspace=.029,hspace=.055)
    for i,c in enumerate(cases):
        d=np.load(root/'coverage'/(c+'.npz'))
        for j,a in enumerate(arms):
            ax=axs[i,j]
            image=np.ma.masked_equal(d[a],65535).astype(float)/1000.
            ax.imshow(image,cmap=cmap,vmin=0,vmax=20,interpolation='nearest',aspect='auto')
            if j==0:
                ax.text(-.053,.56,labels[i],weight='bold',fontsize=9.5,ha='right',va='center',transform=ax.transAxes)
                ax.text(-.053,.40,'View '+str(int(d['view'])),color=slate,fontsize=8.4,ha='right',va='center',transform=ax.transAxes)
            if i==0:ax.set_title(names[j],fontsize=10.2,weight='bold',color=teal if j==1 else ink,pad=7)
            ax.text(.977,.037,'%.2f'%float(records[c,a]['reference_to_surface']),color='white',fontsize=8.1,ha='right',va='bottom',transform=ax.transAxes,bbox=dict(boxstyle='square,pad=.18',facecolor=ink,edgecolor='none'))
            ax.set_axis_off()
    ax=fig.add_axes([.379,.043,.582,.016])
    c=LinearSegmentedColormap.from_list('legend',lut)
    ax.imshow(np.linspace(0,1,1200)[None,:],aspect='auto',extent=[0,6,0,1],cmap=c)
    ax.set_yticks([]);ax.set_xticks(range(7),['0','0.5','1','2','5','10','20']);ax.tick_params(length=0,pad=3)
    for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.34,.05,'Reference to surface (mm)',ha='right',va='center',weight='bold',fontsize=8.7)
    fig.savefig(out/'coverage.pdf',dpi=360);plt.close(fig)
if __name__=='__main__':
    seeds()
    if (root/'coverage').exists(): coverage()
