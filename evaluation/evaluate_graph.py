"""Exercise live LangGraph routing, interrupts and resume; save review results."""
import argparse
import csv
import uuid
import requests

CASES=[
 ('G01','How do I get a license?','clarification','A taxi driver permit in Dubai'),
 ('G02','What are the requirements for licensing an autonomous vehicle in Dubai?','answer',None),
 ('G03','How do I bake a chocolate cake?','out_of_scope',None),
 ('G04','Who can change the Dubai airports departure fee?','answer',None),
 ('G05','What are the three phases for operating autonomous vehicles?','answer',None),
]

def classify(data):
    if data.get('clarification_question'): return 'clarification'
    answer=(data.get('answer') or '').lower()
    if 'out of scope' in answer: return 'out_of_scope'
    return 'answer' if answer else 'unknown'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-url',default='http://127.0.0.1:8000')
    ap.add_argument('--output',default='graph_review.csv')
    args=ap.parse_args();rows=[]
    for ident,question,expected,reply in CASES:
        thread=str(uuid.uuid4())
        row={'id':ident,'question':question,'expected_route':expected,'actual_route':'','route_pass':'','clarification_question':'','resume_answer':'','intent_preserved_manual_0_or_1':'','error':''}
        try:
            r=requests.post(args.base_url.rstrip('/')+'/chat',json={'thread_id':thread,'message':question,'mode':'hybrid','top_k':5},timeout=180)
            r.raise_for_status();data=r.json()
            row['actual_route']=classify(data);row['route_pass']=int(row['actual_route']==expected)
            row['clarification_question']=data.get('clarification_question') or ''
            if reply and row['actual_route']=='clarification':
                r=requests.post(args.base_url.rstrip('/')+'/chat/resume',json={'thread_id':thread,'clarification':reply},timeout=180)
                r.raise_for_status(); resumed=r.json()
                row['resume_answer']=resumed.get('answer') or ''
                if resumed.get('clarification_question'):
                    row['resume_answer']+=' [FOLLOW-UP: '+str(resumed['clarification_question'])+']'
        except (requests.RequestException,ValueError) as exc:
            row['error']=str(exc)
        rows.append(row)
    with open(args.output,'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    valid=[r for r in rows if not r['error']]
    print('Route accuracy:',f"{sum(int(r['route_pass']) for r in valid)}/{len(valid)}" if valid else 'no successful requests')
    print('Saved',args.output,'- review resume_answer and checkpoint resolved_query manually.')

if __name__=='__main__':
    main()
