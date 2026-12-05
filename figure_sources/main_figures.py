"""Render the two manuscript plots affected by the collection-specific framing."""
import argparse
from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import beta


def draw_architecture(figdir):
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.set(xlim=(0,12.4),ylim=(0,4.2))
    ax.axis('off')
    colors = {'source':'#22556c', 'adapt':'#995225'}
    def box(x, y, w, h, words, color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.045',facecolor='white',linewidth=1.3,edgecolor=color))
        ax.text(x+w/2,y+h/2,words,ha='center',va='center',fontsize=10.2,color='#182731')
    def arrow(x1,y1,x2,y2,style='solid',color='#485963'):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'->','lw':1.35,'linestyle':style,'color':color,'shrinkA':0,'shrinkB':0})
    box(.12,2.98,2.15,.58,'Official MLRan vectors',colors['source'])
    box(.12,1.78,2.15,.76,'Raw reports\nExact-token parser',colors['source'])
    box(3.00,2.34,1.98,.78,'483 behavioral\nindicators',colors['source'])
    box(5.83,2.34,2.18,.78,'RF and LightGBM\nbase probabilities',colors['source'])
    box(8.87,2.34,1.65,.78,'Logistic\nhead',colors['source'])
    box(11.04,2.34,1.17,.78,'Fitted\nscore',colors['source'])
    arrow(2.32,3.27,2.92,2.85)
    arrow(2.32,2.16,2.92,2.58)
    arrow(5.05,2.73,5.75,2.73)
    arrow(8.08,2.73,8.80,2.73)
    arrow(10.59,2.73,10.97,2.73)
    ax.plot([4,4,9.70],[3.19,3.71,3.71],color=colors['adapt'],ls='--',lw=1.25)
    arrow(9.70,3.71,9.70,3.19,'dashed',colors['adapt'])
    ax.text(6.85,3.87,'Adapted pair also uses the raw indicators',ha='center',color=colors['adapt'],fontsize=10)
    ax.text(6.92,1.96,'Three-base comparator\nalso uses XGBoost',ha='center',va='center',fontsize=9,color=colors['source'])
    ax.plot([.15,12.15],[1.47,1.47],c='#ced6d8',lw=1)
    ax.text(.12,.90,'Source benchmark',weight='bold',color=colors['source'],va='center')
    ax.text(2.60,.90,'Fit on 3,905 MLRan records. Evaluate on the official 975-record test split.',va='center')
    ax.text(.12,.30,'Target adaptation',weight='bold',color=colors['adapt'],va='center')
    ax.text(2.60,.30,'Add 182 Nunes and up to 634 EN2025 benign training reports. Hold 283 EN2025 reports fixed.',va='center')
    fig.tight_layout(pad=.4)
    fig.savefig(figdir/'architecture_revision.png', dpi=245, facecolor='white', bbox_inches='tight', pad_inches=.09)
    plt.close(fig)


def draw_collection_results(data, figdir):
    sets = [
    ('en_retrospective_holdout_predictions', 'EN2025\n(CAPE 2.4)', 0, 283, 1),
    ('prior_nunes_holdout_predictions', 'Nunes', 0, 362, 4),
    ('prior_zirari_ransomware_predictions', 'Zirari', 1, 58, 55)]
    fig, axes = plt.subplots(1,2,figsize=(9.8,3.3))
    for i,(stem,label,klass,total,expected) in enumerate(sets):
        with (data/(stem+'.csv')).open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==total and all(int(row['y_true'])==klass for row in rows)
        k=sum(float(r['probability'])>=.5 for r in rows)
        assert k==expected
        rate,lo,hi=k/total,beta.ppf(.025,k,total-k+1),beta.ppf(.975,k+1,total-k)
        axis=axes[klass]
        y=1-i if klass==0 else .5
        axis.errorbar(rate*100,y,xerr=[[100*(rate-lo)],[100*(hi-rate)]],fmt='o',color=['#236b8e','#8b4c28'][klass],capsize=4,markersize=6)
        axis.annotate(f'{k}/{total} ({rate*100:.2f}%)',(rate*100,y),xytext=(2,10),textcoords='offset points',ha='left' if not klass else 'center',fontsize=10)
    for ax,y,labels,limits,ticks,xlabel,title in [(axes[0],[1,0],[sets[0][1],sets[1][1]],(0,4),[0,1,2,3,4],'False-alert rate (%)','(a) Reports labeled benign'),(axes[1],[.5],['Zirari'],(80,100),[80,85,90,95,100],'Recall (%)','(b) Separate ransomware collection')]:
        ax.set_yticks(y,labels)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_ylim(-.55,1.65)
        ax.set_xlabel(xlabel)
        ax.set_title(title,loc='left',pad=8,fontweight='bold',fontsize=11)
        ax.grid(axis='x',alpha=.2)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(figdir/'final_pair_external_validation.png',dpi=260,facecolor='white',bbox_inches='tight',pad_inches=.09)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True,
                        help="Root of the X-ERD repository or extracted software release")
    parser.add_argument("--out", type=Path, required=True,
                        help="Destination directory for the rendered PNG figures")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    draw_architecture(out)
    draw_collection_results(args.repository / "X_ERD_Evidence_Followup/multicollection", out)


if __name__ == "__main__":
    main()
