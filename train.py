"""Train on fixed authored examples; choose rejection threshold on validation only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score
from chatbot import clean_intents, normalize, classify, ROOT

OUT=ROOT/'outputs'

def run():
    OUT.mkdir(exist_ok=True)
    data=json.loads((ROOT/'data/intents.json').read_text())
    rows,responses,log=clean_intents(data)
    df=pd.DataFrame(rows,columns=['text','intent'])
    ev=pd.DataFrame(json.loads((ROOT/'data/evaluation.json').read_text()))
    ev['text']=ev.text.map(normalize)
    if ev.text.duplicated().any() or set(df.text)&set(ev.text): raise ValueError('Duplicate across splits')
    model=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('classifier',LogisticRegression(C=12,max_iter=1000,random_state=42))])
    cv=cross_val_score(model,df.text,df.intent,cv=StratifiedKFold(4,shuffle=True,random_state=42),scoring='f1_macro')
    model.fit(df.text,df.intent)
    labels=sorted(responses)+['fallback']
    val=ev[ev.split=='validation'].copy(); test=ev[ev.split=='test'].copy()
    sweep=[]
    for threshold in np.arange(.20,.81,.05):
        pred=[classify(model,x,threshold)[0] for x in val.text]
        sweep.append({'threshold':round(float(threshold),2),'macro_f1':f1_score(val.intent,pred,labels=labels,average='macro',zero_division=0)})
    sweep=pd.DataFrame(sweep)
    threshold=float(sweep.sort_values(['macro_f1','threshold'],ascending=[False,False]).iloc[0].threshold)
    test[['predicted','score']]=pd.DataFrame([classify(model,x,threshold) for x in test.text],index=test.index)
    known=test[test.intent!='fallback']; unknown=test[test.intent=='fallback']; accepted=known[known.predicted!='fallback']
    metrics={'training_examples':len(df),'validation_examples':len(val),'test_examples':len(test),'intents':len(responses),'cv_macro_f1':float(cv.mean()),'threshold':threshold,'test_accuracy':accuracy_score(test.intent,test.predicted),'test_macro_f1':f1_score(test.intent,test.predicted,labels=labels,average='macro',zero_division=0),'known_accuracy':accuracy_score(known.intent,known.predicted),'known_coverage':len(accepted)/len(known),'accepted_known_accuracy':accuracy_score(accepted.intent,accepted.predicted) if len(accepted) else None,'unknown_rejection_rate':float((unknown.predicted=='fallback').mean())}
    report=pd.DataFrame(classification_report(test.intent,test.predicted,labels=labels,output_dict=True,zero_division=0)).T
    report.to_csv(OUT/'classification_report.csv'); test.to_csv(OUT/'test_predictions.csv',index=False); sweep.to_csv(OUT/'threshold_validation.csv',index=False)
    df.to_csv(OUT/'cleaned_training.csv',index=False)
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); (OUT/'cleaning_log.json').write_text(json.dumps(log,indent=2))
    joblib.dump({'model':model,'responses':responses,'threshold':threshold},OUT/'chatbot.joblib')
    def save(name): plt.tight_layout(); plt.savefig(OUT/name,dpi=145,bbox_inches='tight'); plt.close()
    df.intent.value_counts().sort_index().plot.barh(figsize=(7,4)); plt.title('Training examples per intent'); plt.xlabel('Examples'); save('01_intent_distribution.png')
    df.assign(tokens=df.text.str.split().str.len()).boxplot(column='tokens',by='intent',vert=False,figsize=(8,5)); plt.suptitle(''); plt.title('Training utterance lengths'); plt.xlabel('Tokens'); save('02_utterance_lengths.png')
    fig,ax=plt.subplots(figsize=(8,7)); ConfusionMatrixDisplay.from_predictions(test.intent,test.predicted,labels=labels,xticks_rotation=45,cmap='Blues',ax=ax,colorbar=False); ax.set_title('Held-out authored test messages'); save('03_confusion_matrix.png')
    report.loc[labels,['precision','recall','f1-score']].plot.barh(figsize=(8,5)); plt.xlim(0,1.05); plt.title('Per-intent test metrics'); save('04_intent_metrics.png')
    plt.figure(figsize=(7,4)); plt.plot(sweep.threshold,sweep.macro_f1,marker='o'); plt.axvline(threshold,linestyle='--',label=f'Selected {threshold:.2f}'); plt.xlabel('Rejection threshold'); plt.ylabel('Validation macro F1'); plt.legend(); plt.title('Threshold selection (validation only)'); save('05_threshold_validation.png')
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=='__main__': run()
