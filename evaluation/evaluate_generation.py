"""Capture answer and supporting chunks for article-level human review."""
import argparse
import csv
import json
import uuid
from pathlib import Path
import requests

DATASET=Path(__file__).with_name('ground_truth_dataset.json')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-url',default='http://127.0.0.1:8000')
    ap.add_argument('--dataset',type=Path,default=DATASET)
    ap.add_argument('--output',default='generation_article_review.csv')
    args=ap.parse_args()
    cases=json.loads(args.dataset.read_text(encoding='utf-8'))['cases']
    rows=[]
    for c in cases:
        row={'id':c['id'],'content_type':c['content_type'],'question':c['question'],
             'gold_articles':'; '.join(p['document_title_prefix']+' Article '+p['article'] for p in c['gold_provisions']),
             'expected_evidence':' | '.join(c['expected_evidence']),'answer':'','sources':'',
             'faithfulness_0_or_1':'','citation_accuracy_0_or_1':'','completeness_0_or_1':'',
             'review_notes':'','error':''}
        try:
            r=requests.post(args.base_url.rstrip('/')+'/chat',json={'thread_id':str(uuid.uuid4()),'message':c['question'],'mode':'hybrid','top_k':5},timeout=180)
            r.raise_for_status(); data=r.json()
            row['answer']=data.get('answer') or ''
            row['sources']=' || '.join(str((d.get('metadata') or {}).get('filename',''))+' / '+str((d.get('metadata') or {}).get('chunk_id',''))+' / '+str(d.get('content',''))[:450].replace('\n',' ') for d in data.get('sources',[]))
            if data.get('clarification_question'):
                row['review_notes']='Unexpected clarification: '+str(data['clarification_question'])
        except (requests.RequestException,ValueError,TypeError) as exc:
            row['error']=str(exc)
        rows.append(row)
    with open(args.output,'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Saved',args.output,'- human review required; no automated legal accuracy claims.')

if __name__=='__main__':
    main()
