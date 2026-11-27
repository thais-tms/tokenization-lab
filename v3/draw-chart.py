"""Publication-ready redraw of the article's token-count comparison."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
data=json.loads((root/'assets/chart-counts.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#adb7ae','text.color':'#25313a','axes.labelcolor':'#53635a','xtick.color':'#53635a','ytick.color':'#53635a','savefig.facecolor':'#f7f6f2','figure.facecolor':'#f7f6f2','axes.facecolor':'#f7f6f2'})
for lang in ('pt','en'):
 labels=['Curto','Médio','Longo'] if lang=='pt' else ['Short','Medium','Long']
 names=['Palavras · spaCy','Subpalavras · BERT','Caracteres'] if lang=='pt' else ['Words · spaCy','Subwords · BERT','Characters']
 keys=['spacy','wordpiece','characters'];palette=['#577e6a','#6a849e','#b29470']
 fig,ax=plt.subplots(figsize=(9.2,5.4),dpi=180)
 fig.subplots_adjust(left=.09,right=.97,bottom=.19,top=.73)
 x=np.arange(3);width=.235
 for j,(key,color,name) in enumerate(zip(keys,palette,names)):
  vals=[r['counts'][key] for r in data['rows']]
  bars=ax.bar(x+(j-1)*width,vals,width,color=color,label=name,zorder=3)
  ax.bar_label(bars,labels=[str(v) for v in vals],padding=5,fontsize=10,color='#293e36')
  for k,b in enumerate(bars):b.set_gid(f'bar-{data["rows"][k]["sample"]}-{key}')
 ax.set_ylim(0,840);ax.set_yticks([0,200,400,600,800]);ax.set_xticks(x,labels)
 ax.tick_params(axis='x',length=0,pad=14);ax.tick_params(axis='y',length=0,pad=7)
 ax.set_ylabel('Número de tokens' if lang=='pt' else 'Number of tokens',labelpad=14,fontsize=10)
 ax.grid(axis='y',color='#d7ded5',linewidth=.7,zorder=0);ax.set_axisbelow(True)
 ax.spines['left'].set_visible(False);ax.spines['bottom'].set_color('#b7c3b7')
 fig.text(.09,.94,'O custo da fragmentação' if lang=='pt' else 'The cost of fragmentation',fontsize=21,weight='medium',color='#253f38')
 fig.text(.09,.875,'Os mesmos três textos, três níveis de tokenização.' if lang=='pt' else 'The same three texts, three tokenization levels.',fontsize=11,color='#59685c')
 fig.legend(loc='upper left',bbox_to_anchor=(.078,.835),ncol=3,frameon=False,fontsize=10,handlelength=1.2,columnspacing=2.2)
 fig.text(.09,.065,'Recalculado com os textos e modelos do Exemplo 3 do Markdown.' if lang=='pt' else 'Recomputed with the texts and models from Example 3 of the Markdown.',fontsize=8,color='#637367')
 fig.text(.09,.025,'spaCy en_core_web_sm 3.8.0 · bert-base-uncased · Unicode code points',fontsize=7.5,color='#718073')
 fig.savefig(root/f'assets/token-counts-{lang}.svg');fig.savefig(root/f'assets/token-counts-{lang}.png',dpi=180)
 plt.close(fig)
print('Saved chart SVG and PNG in Portuguese and English.')
