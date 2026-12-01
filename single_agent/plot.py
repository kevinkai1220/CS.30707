"""Render the report figures from the archived, bank-labelled CSV tables."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
COLORS = {'GRU':'#727681', 'EQ-GRU':'#28789e', 'EQ':'#b65037'}
PLT_DIR = ROOT/'report/figures'
plt.rcParams.update({'font.size':8, 'axes.titlesize':9, 'axes.labelsize':8,
                     'axes.spines.right':False,'axes.spines.top':False,
                     'figure.dpi':150,'pdf.fonttype':42,'svg.fonttype':'none'})


def rows(name):
    with (ROOT/'results'/f'{name}.csv').open(newline='') as file:
        return list(csv.DictReader(file))


def save(fig, name):
    for ext in ('pdf','svg'):
        fig.savefig(PLT_DIR/f'{name}.{ext}', bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def panel(ax, title, label):
    ax.set_title(title, loc='left', fontweight='bold')
    ax.set_ylabel(label)
    ax.grid(axis='y', color='#e1e4e8', linewidth=.6)
    ax.set_axisbelow(True)


def learning_panels(axes):
    data=[r for r in rows('main') if r['bank']=='E0-legacy16' and r['split']=='unseen']
    for ax,arm,metric in zip(axes[:2], ('natural','success_only6'), ('F60','free_hits')):
        for model,color in COLORS.items():
            cases=[r for r in data if r['model']==model and r['arm']==arm]
            marks=sorted({int(float(r['checkpoint'])) for r in cases})
            values=lambda mark: [r for r in cases if float(r['checkpoint'])==mark]
            seeds=set.intersection(*({r['seed'] for r in values(mark)} for mark in marks))
            for seed in sorted(seeds):
                ax.plot([m/1000 for m in marks],
                        [next(float(r[metric]) for r in values(m) if r['seed']==seed) for m in marks],
                        color=color, linewidth=.55, alpha=.24)
            ax.plot([m/1000 for m in marks],
                    [mean(float(r[metric]) for r in values(m) if r['seed'] in seeds) for m in marks],
                    'o-',color=color,markersize=2.2,linewidth=1.4,label=model)
        ax.set(xlabel='Training trials (thousands)', xticks=[0,2,4,6,8])
    panel(axes[0],'(a) Natural discovery','Discovered by turn 60')
    axes[0].set(ylim=(-.01,1.04),yticks=[0,.5,1],yticklabels=['0%','50%','100%'])
    panel(axes[1],'(b) After provided success','Autonomous hits')
    axes[1].set(ylim=(-.3,28.4),yticks=[0,10,20])
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles[::-1],labels[::-1],loc='lower right',fontsize=6,frameon=False)



def e0():
    fig,axes=plt.subplots(1,3,figsize=(6.1,1.55),layout='constrained',width_ratios=[1,1,1.08])
    learning_panels(axes[:2])
    interventions={r['intervention']:r for r in rows('interventions') if
                   r['split']=='unseen' and r['protocol']=='forced' and r['bank']=='D-E0-identifiable6-paired'}
    ax=axes[2]
    panel(ax,'(c) Donor memory','Starter probability')
    for i,(field,label,color) in enumerate((('release_correct','Actual','#28789e'),('p_donor','Donor','#b65037'))):
        positions=[j+(i-.5)*.30 for j in range(2)]
        ax.bar(positions,[float(interventions[k][field]) for k in ('real','same_completion_donor')],
               width=.28,color=color,label=label,zorder=3)
    ax.set(xticks=[0,1],xticklabels=['Real','Replaced'],ylim=(0,1.10),yticks=[0,.5,1],
           yticklabels=['0%','50%','100%'],xlabel='Memory')
    ax.legend(frameon=False,loc='upper center',ncols=2,fontsize=5.7,handlelength=.8,
              handletextpad=.25,columnspacing=.7,borderaxespad=.05)
    save(fig,'e0')


def e1():
    fig,axes=plt.subplots(1,2,figsize=(6.1,1.48),layout='constrained',width_ratios=[1.02,1])
    data=sorted((r for r in rows('e1_progress') if r['model']=='EQ' and r['orbit']=='ABA'),
                key=lambda r:int(r['checkpoint']))
    ax=axes[0]
    panel(ax,'(a) Unseen ABA discovery','Discovered by turn 60')
    ax.plot([int(r['checkpoint'])/1000 for r in data],[float(r['F60']) for r in data],
            'o-',color=COLORS['EQ'],markersize=3,linewidth=1.4,label='EQ')
    uniform=float(rows('e1_uniform')[0]['F60'])
    ax.axhline(uniform,linewidth=1,color='#727681',linestyle='--',label='Uniform')
    ax.set(xlabel='Training trials (thousands)',xticks=[0,2,4,6,8],ylim=(0,1.03),
           yticks=[0,.5,1],yticklabels=['0%','50%','100%'])
    ax.legend(frameon=False,loc='upper right',fontsize=6.8)
    role_panel(axes[1],'(b) After provided ABA success')
    save(fig,'e1')


def role_panel(ax, title):
    panel(ax,title,'Correct action probability')
    selected=[r for r in rows('temporal_roles') if r['model']=='EQ' and r['bank']=='FG-dev12'
              and r['orbit']=='ABA' and r['checkpoint']=='1600' and r['intervention']=='success_empty']
    probabilities=[mean(float(r['correct_probability']) for r in selected if int(r['position'])==i)
                   for i in (1,2,3)]
    ax.bar(range(3),probabilities,color=['#28789e','#b65037','#28789e'],width=.5,zorder=3)
    for i,p in enumerate(probabilities):
        ax.text(i,p+.03,f'{100*p:.2f}%' if i==1 else f'{100*p:.1f}%',ha='center',va='bottom',fontsize=7)
    ax.set(xticks=range(3),xticklabels=['Initial A','Middle B','Final A'],ylim=(0,1.03),
           yticks=[0,.5,1],yticklabels=['0%','50%','100%'])



def results():
    fig,axes=plt.subplots(1,3,figsize=(6.1,1.65),layout='constrained')
    learning_panels(axes[:2])
    axes[0].set_title('(a) Finding AB',loc='left',fontweight='bold')
    uniform = next(float(r['F60']) for r in rows('ablations')
                   if r['model']=='Uniform' and r['bank']=='E0-legacy16'
                   and r['split']=='unseen' and r['arm']=='natural')
    baseline = axes[0].axhline(uniform, color='#424b57', ls='--', lw=.85,
                               label='Uniform random', zorder=1.5)
    axes[0].legend(handles=[baseline], loc='lower left', fontsize=6, frameon=False)
    axes[1].set_title('(b) Repeating AB',loc='left',fontweight='bold')
    role_panel(axes[2],'(c) ABA action choices')
    axes[0].set_ylabel('Success by turn 60')
    axes[1].set_ylabel('Completions after turn 6')
    for ax in axes[:2]:
        ax.set_xlabel('Training episodes (thousands)')
    save(fig,'outcomes')


def architectures():
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.transforms import Bbox

    width, height = 396, 254   # Figure coordinates in points at report width.
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.axis('off')

    ink = '#24334b'
    edge = '#708098'
    colors = {'input':'#f0f3f7','rec':'#e6effc','att':'#f5e8d9','ffn':'#ece8f8',
              'memory':'#fdf1dc','head':'#e8f1e7','local':'#e4f0f2','white':'#ffffff'}

    def label(x, y, text, size=7.4, *, bold=False, color=ink):
        ax.text(x, y, text, ha='center', va='center', fontsize=size,
                weight='semibold' if bold else 'normal', color=color, zorder=5)

    def block(left, bottom, w, h, content, kind, *, size=7.4, bold=False):
        ax.add_patch(FancyBboxPatch((left,bottom),w,h,boxstyle='round,pad=0,rounding_size=2.8',
                     facecolor=colors[kind],edgecolor=edge,lw=.56,zorder=3))
        label(left+w/2,bottom+h/2,content,size,bold=bold)

    def route(*points, arrow=True, color=edge):
        xs,ys=zip(*points)
        ax.plot(xs,ys,lw=.70,color=color,solid_capstyle='round',
                solid_joinstyle='round',zorder=2)
        if arrow:
            ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                         mutation_scale=6.6,shrinkA=0,shrinkB=0,
                         color=color,lw=.68,zorder=4))

    # The same observed history is encoded in a different form in each actor.
    block(5, 5, 386, 19,
          'Observed history  ' + r'$H_t=((a_1,r_1),\ldots,(a_t,r_t))$',
          'input',size=8.2,bold=True)
    route((198,24),(198,33),arrow=False)
    route((47,33),(261,33),arrow=False)
    for x in (47,143,261):
        route((x,33),(x,42))
        ax.plot(x,33,'o',ms=1.8,color=edge,zorder=4)

    for x, title in ((47,'GRU'),(143,'EQ-GRU'),(295,'EQ')):
        label(x,245,title,size=10.8,bold=True)
    for x in (92,194):
        ax.plot((x,x),(39,249),color='#d8e0eb',lw=.58,zorder=1)

    block(5,42,84,24,r'$[\mathbf{o}_{i-1},\,\mathbf{o}_{i},\,v_i]$' +
          '\nOne-hot action IDs','input')
    block(97,42,92,24,r'$X^c=(x_1^c,\ldots,x_t^c)$' +
          '\nPer-candidate stream','input')
    block(203,42,116,24,r'$x_i^c=[\mathbf{1}(a_i=c),\,r_i,\,v_i]$' +
          '\nCandidate-relative tokens','input')

    for x,w,hidden in ((47,84,61),(143,92,58)):
        route((x,144),(x,160))
        block(x-w/2,160,w,22,'Linear $'+str(hidden)+r'\to32$'+'\nLayerNorm','rec')
        route((x,182),(x,203))
    route((47,66),(47,114))
    block(5,114,84,30,'GRU over history\n61-d hidden state','rec',bold=True)
    block(5,203,84,18,'Linear → 4 logits','head')

    route((121,66),(121,114))
    block(131,79,58,24,r'$\mathrm{mean}_{j\ne c}\,g_{i-1}^j$' +
          '\nOther states','local',size=6.9)
    route((160,103),(160,114))
    block(97,114,92,30,'Shared GRUCell\n58-d candidate state','rec',bold=True)
    block(97,203,92,18,'Shared linear score','head')

    route((261,66),(261,74))
    block(203,74,116,16,'Linear + sinusoidal positions','input')
    route((261,90),(261,98))
    ax.add_patch(FancyBboxPatch((199,95),124,53,boxstyle='round,pad=0,rounding_size=3',
                 lw=.62,edgecolor='#8b9cb4',facecolor='#f5f8fc',zorder=1))
    block(203,98,116,22,'Causal 2-head self-attention\n+ action-equality bias','att',size=7.1)
    route((261,120),(261,125))
    block(203,125,116,15,r'FFN $32\to64\to32$','ffn')
    label(261,145,'2 blocks · pre-LN + residuals',6.7,color='#526278')

    route((261,148),(261,151),(231,151),(231,155))
    route((261,151),(291,151),(291,155))
    ax.plot(261,151,'o',ms=1.8,color=edge,zorder=4)
    block(203,155,56,16,r'Ordinary $K,V$','memory',size=7.1)
    block(263,155,56,16,r'Pinned $K^+,V^+$','memory',size=6.9)
    route((231,171),(231,181))
    route((291,171),(291,181))

    route((319,54),(353,54),(353,74))
    block(326,74,54,21,r'Latest $x_t^c$'+'\nLinear + LN','local',size=7.1)
    route((353,95),(353,112))
    block(326,112,54,18,r'Query MLP $q_c$','local',size=7.0)
    route((353,130),(353,148),(330,148),(330,191),(319,191))
    route((380,84.5),(387,84.5),(387,211.5),(382,211.5))
    label(381,100,r'$h_c$',7.2,color='#526278')

    block(203,181,116,20,'Episodic read attention\n'+r'$\mathrm{softmax}(q_cK_c^\top/\sqrt{32})V_c$', 'att',size=7.2,bold=True)
    route((261,201),(261,203))
    block(203,203,116,18,r'Hypernetwork $z_c\mapsto (w_c,b_c)$','head',size=7.35)
    route((319,212),(326,212))
    block(326,203,56,18,r'$w_c^\top h_c+b_c$','head',size=7.2)

    route((47,221),(47,226))
    route((143,221),(143,226))
    route((354,221),(354,226))
    block(5,226,84,13,'Softmax over actions','white',size=7.05)
    block(97,226,92,13,'Softmax over candidates','white',size=7.05)
    block(203,226,179,13,'Softmax over candidates','white',size=7.35)

    # Use the same drawing for the paper composite and its individual crops.
    for ext in ('pdf','svg'):
        fig.savefig(PLT_DIR/f'architectures.{ext}')
        for name,left,right in (('gru',0,92),('eq_gru',93,194),('eq',196,396)):
            fig.savefig(PLT_DIR/f'architecture_{name}.{ext}',
                        bbox_inches=Bbox.from_extents(left/72,37/72,right/72,height/72))
    plt.close(fig)


def main():
    PLT_DIR.mkdir(parents=True,exist_ok=True)
    e0()
    e1()
    results()
    architectures()


if __name__=='__main__':
    main()
