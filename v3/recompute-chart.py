"""Recompute Example 3 using the article's inputs and tokenizer models."""
from pathlib import Path
import ast, json, re
import spacy
from transformers import AutoTokenizer
root=Path(__file__).resolve().parent
source=(root/'assets/tokenization-original.md').read_text()
block=next(b for b in re.findall(r'``` python\n(.*?)```',source,re.S) if 'sentences = {' in b)
node=next(n for n in ast.parse(block).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='sentences' for t in n.targets))
sentences=ast.literal_eval(node.value)
nlp=spacy.load('en_core_web_sm')
bert=AutoTokenizer.from_pretrained('bert-base-uncased')
rows=[]
for name,text in sentences.items():
 tokens={'spacy':[t.text for t in nlp(text)],'wordpiece':bert.tokenize(text),'characters':list(text)}
 rows.append({'sample':name,'text':text,'counts':{k:len(v) for k,v in tokens.items()},'tokens':tokens})
data={'source':'https://github.com/TDRH-Undergraduate-Students/tokenization/blob/main/tokenization.md','source_example':3,'method':'Recomputed from the exact input strings, not digitized from the image.','versions':{'spacy':spacy.__version__,'spacy_model':nlp.meta['version'],'transformers':__import__('transformers').__version__,'bert_model':'bert-base-uncased'},'rows':rows}
(root/'assets/chart-counts.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
print(json.dumps([{'sample':r['sample'],**r['counts']} for r in rows]))
