"""Article-oriented retrieval diagnostic. Run from project root with requests installed.
Scores are PROXIES until gold chunk IDs are manually adjudicated.
"""
import argparse
import csv
import json
import re
from pathlib import Path
import requests

DATASET = Path(__file__).with_name('ground_truth_dataset.json')

def norm(s):
    return re.sub(r'\s+', ' ', str(s).casefold()).strip()

def match_provision(doc, provision):
    meta = doc.get('metadata') or {}
    title = norm(meta.get('filename', ''))
    expected = norm(provision['document_title_prefix'])
    if expected not in title:
        return False
    # The article must appear in a heading or an explicit Article marker in content.
    article = provision['article']
    number = re.match(r'\d+', article).group()
    headings = str(meta.get('headings') or '')
    content = doc.get('content') or ''
    pattern = rf'\bArticle\s*\(?\s*{number}\s*\)?\b'
    return bool(re.search(pattern, headings + '\n' + content, re.I))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:8000')
    ap.add_argument('--dataset', type=Path, default=DATASET)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--output', default='retrieval_article_review.csv')
    args = ap.parse_args()
    if args.k < 1:
        ap.error('--k must be positive')
    cases = json.loads(args.dataset.read_text(encoding='utf-8'))['cases']
    rows = []
    for mode in ('lexical', 'semantic', 'hybrid'):
        for case in cases:
            row = {'id':case['id'], 'content_type':case['content_type'], 'mode':mode,
                   'provision_proxy_hit_at_k':'', 'provision_proxy_rr':'',
                   'evidence_anchor_hits':'', 'gold_provisions':'; '.join(p['document_title_prefix']+' Article '+p['article'] for p in case['gold_provisions']),
                   'returned_chunk_ids':'', 'retrieved_excerpts':'', 'manual_relevance_0_or_1':'', 'error':''}
            try:
                r = requests.post(args.base_url.rstrip('/')+'/search', json={'query':case['question'], 'mode':mode, 'top_k':args.k}, timeout=120)
                r.raise_for_status()
                docs = r.json()['results']
                if not isinstance(docs, list):
                    raise ValueError('results is not a list')
                matches = [i for i,d in enumerate(docs,1) if any(match_provision(d,p) for p in case['gold_provisions'])]
                row['provision_proxy_hit_at_k'] = int(bool(matches))
                row['provision_proxy_rr'] = 1/matches[0] if matches else 0.0
                text = norm(' '.join(d.get('content','') for d in docs))
                row['evidence_anchor_hits'] = sum(int(norm(a) in text) for a in case['expected_evidence'])
                row['returned_chunk_ids'] = ' | '.join(str((d.get('metadata') or {}).get('chunk_id','')) for d in docs)
                row['retrieved_excerpts'] = ' || '.join(str(d.get('content',''))[:600].replace('\n',' ') for d in docs)
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                row['error'] = str(exc)
            rows.append(row)
    with open(args.output,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for mode in ('lexical','semantic','hybrid'):
        valid=[r for r in rows if r['mode']==mode and not r['error']]
        if valid:
            print(f"{mode}: provision-marker proxy Hit@{args.k}={sum(r['provision_proxy_hit_at_k'] for r in valid)/len(valid):.3f}; proxy MRR={sum(r['provision_proxy_rr'] for r in valid)/len(valid):.3f}")
    print('IMPORTANT: article marker may occur in adjacent or referenced text. Review retrieved excerpts and mark manual_relevance_0_or_1 before treating scores as legal retrieval accuracy.')
    print('Saved',args.output)

if __name__=='__main__':
    main()
