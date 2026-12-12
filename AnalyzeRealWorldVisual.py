# Anthony Wert
# CMPSC 489
# Evaluate fixed YOLO predictions and generate graphs

from pathlib import Path
import csv
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Results/RealWorldAnalysis'
LABELS = ROOT / 'Results/FinalRealWorldTest/labels'
RANKS = ['A','2','3','4','5','6','7','8','9','10','J','Q','K']
SUITS = ['Clubs','Diamonds','Hearts','Spades']


def category(i):
    for end, name in [(10,'Numbered singles'),(18,'Face cards'),(22,'Consecutive'),(26,'Mixed'),(30,'Overlapping'),(33,'Lighting'),(36,'Angles'),(38,'Distance'),(40,'Negative')]:
        if i <= end:
            return name
    raise ValueError(i)


def percent(a,b):
    return 100*a/b if b else float('nan')


def write_csv(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bar(name, title, labels, values, ylabel='Percent (%)', limit=100):
    fig, ax = plt.subplots(figsize=(10,5))
    bars = ax.bar(labels, values)
    ax.bar_label(bars, labels=[f'{v:.1f}' if np.isfinite(v) else 'N/A' for v in values], padding=3)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if limit is not None:
        ax.set_ylim(0,limit*1.12)
    ax.tick_params(axis='x',rotation=25)
    fig.tight_layout()
    fig.savefig(OUT/name,dpi=180)
    plt.close(fig)


def confusion(name,title,labels,rows,field):
    matrix=np.zeros((len(labels),len(labels)),dtype=int)
    for r in rows:
        matrix[labels.index(r['actual_'+field]),labels.index(r['predicted_'+field])] += 1
    fig,ax=plt.subplots(figsize=(9,7))
    im=ax.imshow(matrix,cmap='Blues')
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    ax.set_xticks(range(len(labels)),labels,rotation=45)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(title)
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(OUT/name,dpi=180); plt.close(fig)


def summarize(rows):
    matched=[r for r in rows if r['status'] in ('Correct','Misclassified')]
    actual=sum(r['status']!='False positive' for r in rows)
    predicted=sum(r['status']!='Missed' for r in rows)
    correct=sum(r['status']=='Correct' for r in rows)
    return dict(actual=actual,predicted=predicted,localized=len(matched),correct=correct,
                misclassified=len(matched)-correct,missed=actual-len(matched),false_positives=predicted-len(matched),
                visual_match_precision=percent(len(matched),predicted),visual_match_recall=percent(len(matched),actual),
                rank_accuracy=percent(sum(r['actual_rank']==r['predicted_rank'] for r in matched),len(matched)),
                suit_accuracy=percent(sum(r['actual_suit']==r['predicted_suit'] for r in matched),len(matched)),
                complete_recognition=percent(correct,actual),complete_accuracy_matched=percent(correct,len(matched)))


# Actual identities read from the original photographs.
# Prediction associations were visually checked against the annotated outputs.
# Indices below refer to the actual cards, in the order listed in TRUTH.
TRUTH = ['10D', '5C', '2S', '4H', '8D', '9C', '6S', '7H', '3H', '6D', 'JH', 'KC', 'JC', 'KH', 'QH', 'QS', 'KS', 'KD', '3S 4S 5S', '2D 3D 4D', '6C 7C 8C', '8H 9H 10H', '4C 9D 6H', '10C 7D 9S', '5D 3C 5H', '2C 2H 8S', '7S 10S 9D', '7D 6H 5C', '4C 9S 10H', '7C 6C 8D 2D', '10D', '2S', '8S', 'JS', '5D', 'AH', 'AC', 'AC', '', '']
ASSOCIATIONS = {19: [2, 1, 0], 20: [2, 0, 1], 21: [1, 0, 2], 22: [0, 2, 1], 23: [2, 0, 1], 24: [2, 1, 0], 25: [0, 2, 1], 26: [2, 0, 1], 27: [0, 2], 28: [2], 29: [2, 0], 30: [1, 0, 3]}
SUIT_CODES = {'C':'Clubs','D':'Diamonds','H':'Hearts','S':'Spades'}

def main():
    from ultralytics import YOLO
    names = YOLO(str(ROOT/'models/best.pt')).names
    OUT.mkdir(parents=True, exist_ok=True)
    rows=[]; image_rows=[]
    for i, cards in enumerate(TRUTH, 1):
        image=f'Test{i:02}.png'
        group=category(i)
        truth=[(c[:-1],SUIT_CODES[c[-1]]) for c in cards.split()]
        label=LABELS/f'Test{i:02}.txt'
        preds=[]
        if label.exists():
            for line in label.read_text().splitlines():
                if line.strip():
                    cls,x,y,w,h,conf=map(float,line.split())
                    rank,suit=names[int(cls)].split(maxsplit=1)
                    preds.append((rank,suit,conf))
        indices=ASSOCIATIONS.get(i, [0] if preds and truth else [])
        if len(indices)!=len(preds) or len(set(indices))!=len(indices):
            raise ValueError(f'Unexpected prediction count for {image}; use the original final test labels.')
        current=[]
        def record(t,p,status):
            current.append(dict(image=image,category=group,status=status,actual_rank=t[0] if t else '',actual_suit=t[1] if t else '',predicted_rank=p[0] if p else '',predicted_suit=p[1] if p else '',confidence=p[2] if p else ''))
        for j,k in enumerate(indices):
            t,p=truth[k],preds[j]
            record(t,p,'Correct' if t==p[:2] else 'Misclassified')
        for k,t in enumerate(truth):
            if k not in indices: record(t,None,'Missed')
        rows.extend(current)
        stats=summarize(current)
        image_rows.append(dict(image=image,category=group,**stats,success=stats['correct']==len(truth) and len(preds)==len(truth)))
    total=summarize(rows)
    groups=list(dict.fromkeys(r['category'] for r in image_rows))
    by_group=[dict(category=g,**summarize([r for r in rows if r['category']==g])) for g in groups]
    single={r['image'] for r in image_rows if r['actual']==1}
    multi={r['image'] for r in image_rows if r['actual']>1}
    split=[dict(category=g,**summarize([r for r in rows if r['image'] in ids])) for g,ids in [('Single card',single),('Multiple cards',multi)]]
    write_csv('Summary.csv',[total]); write_csv('DetailedResults.csv',rows); write_csv('ImageResults.csv',image_rows); write_csv('CategoryResults.csv',by_group); write_csv('SingleVsMultiple.csv',split)
    metrics=['visual_match_precision','visual_match_recall','rank_accuracy','suit_accuracy','complete_recognition']
    bar('RecognitionMetrics.png','Real-world recognition metrics',['Visual match precision','Visual match recall','Rank accuracy (matched)','Suit accuracy (matched)','Complete recognition (all cards)'],[total[k] for k in metrics])
    positive=[r for r in by_group if r['actual']]
    bar('CategoryPerformance.png','Complete recognition by testing condition',[r['category'] for r in positive],[r['complete_recognition'] for r in positive])
    bar('SingleVsMultiple.png','Complete recognition by card count',[r['category'] for r in split],[r['complete_recognition'] for r in split])
    matched=[r for r in rows if r['status'] in ('Correct','Misclassified')]
    confusion('RankConfusionMatrix.png','Rank confusion matrix (visually matched cards)',RANKS,matched,'rank')
    confusion('SuitConfusionMatrix.png','Suit confusion matrix (visually matched cards)',SUITS,matched,'suit')
    confidence=[100*np.mean([r['confidence'] for r in matched if r['status']==s]) if any(r['status']==s for r in matched) else float('nan') for s in ['Correct','Misclassified']]
    bar('ConfidenceComparison.png','Mean confidence of visually matched predictions',['Correct','Misclassified'],confidence)
    counts=Counter(r['status'] for r in rows)
    outcomes=['Correct','Misclassified','Missed','False positive']
    bar('DetectionOutcomes.png','Real-world detection outcomes',outcomes,[counts[s] for s in outcomes],ylabel='Count',limit=None)
    print('\nFINAL RESULTS (visual matching, no IoU)')
    for key,value in total.items(): print(f'{key}: {value:.2f}' if isinstance(value,float) else f'{key}: {value}')
    print('Images with every card correctly detected and no extras:',sum(r['success'] and r['actual']>0 for r in image_rows))
    print('Negative images with no detections:',sum(r['actual']==0 and r['predicted']==0 for r in image_rows))
    print('Saved graphs and CSV files to',OUT)


if __name__=='__main__':
    main()
