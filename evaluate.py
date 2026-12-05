"""Metrics use equal weight per game; uncertainty resamples complete games."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def per_game(y, probability, game_ids, elapsed, first_half=False):
    p=np.clip(np.asarray(probability,dtype=float),1e-7,1-1e-7)
    y=np.asarray(y)
    frame=pd.DataFrame({'game_id':game_ids,'elapsed':elapsed,
                        'brier':(p-y)**2,'log_loss':-(y*np.log(p)+(1-y)*np.log1p(-p)),
                        'accuracy':((p>=.5)==y).astype(float)})
    if first_half: frame=frame[frame.elapsed<=1200]
    return frame.groupby('game_id')[['brier','log_loss','accuracy']].mean()


def metrics(y, probability, game_ids, elapsed):
    all_games=per_game(y,probability,game_ids,elapsed)
    half=per_game(y,probability,game_ids,elapsed,True)
    return {'first_half_brier':float(half.brier.mean()),
            'regulation_brier':float(all_games.brier.mean()),
            'regulation_log_loss':float(all_games.log_loss.mean()),
            'snapshot_accuracy':float(all_games.accuracy.mean()),'games':len(all_games)}


def paired_bootstrap(y,p_new,p_old,game_ids,elapsed,seed=500,repeats=1000):
    new=per_game(y,p_new,game_ids,elapsed,True).brier
    old=per_game(y,p_old,game_ids,elapsed,True).brier
    difference=(new-old).to_numpy()
    rng=np.random.default_rng(seed)
    draws=rng.choice(difference,size=(repeats,len(difference)),replace=True).mean(axis=1)
    return {'difference_new_minus_old':float(difference.mean()),
            'low95':float(np.quantile(draws,.025)),'high95':float(np.quantile(draws,.975)),
            'resamples':repeats,'unit':'whole validation game',
            'scope':'Exploratory development-set interval, conditional on fitted models; not final test evidence.'}


def plots(data,predictions,out_dir,label='Development'):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    y=data['y'];times=data['elapsed'];ids=data['game_id']
    if not predictions:return
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    rows=[]
    for name,probs in predictions.items():
        prob=np.asarray(probs)
        groups=np.minimum((prob*5).astype(int),4)
        means=[];actual=[]
        for b in range(5):
            select=groups==b
            if not select.any():continue
            means.append(float(prob[select].mean()));actual.append(float(y[select].mean()))
            rows.append({'model':name,'bin':b,'predicted':means[-1],'observed':actual[-1],
                         'snapshots':int(select.sum()),'distinct_games':len(np.unique(ids[select]))})
        axes[0].plot(means,actual,marker='o',label=name,alpha=.8)
        qmeans=[]
        for quarter in range(4):
            select=(times>quarter*600)&(times<=(quarter+1)*600)
            pg=per_game(y[select],prob[select],ids[select],times[select])
            qmeans.append(float(pg.brier.mean()))
        axes[1].plot([1,2,3,4],qmeans,marker='o',label=name)
    axes[0].plot([0,1],[0,1],color='gray',ls='--',lw=1)
    axes[0].set(xlabel='Mean predicted home win probability',ylabel='Observed home win rate',
                title=f'{label} calibration',xlim=(0,1),ylim=(0,1))
    axes[1].set(xlabel='Quarter',ylabel='Brier score (lower is better)',title=f'{label} error by quarter',xticks=[1,2,3,4])
    axes[1].legend(fontsize=6)
    fig.savefig(out/'calibration_and_quarters.png',dpi=180);fig.savefig(out/'calibration_and_quarters.pdf');plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'calibration_bins.csv',index=False)
    # Reproducible example selection: earliest two validation game IDs, not hand-picked successes.
    selected=sorted(np.unique(ids))[:2]
    fig,axes=plt.subplots(2,len(selected),figsize=(5*len(selected),5.5),squeeze=False,layout='constrained')
    for col,gid in enumerate(selected):
        use=ids==gid;t=times[use]/60
        for name,prob in predictions.items():axes[0,col].plot(t,np.asarray(prob)[use],label=name,lw=1.1)
        axes[0,col].set(title=f'Game {gid}; home win = {int(y[use][0])}',ylabel='Home win probability',ylim=(0,1))
        axes[1,col].plot(t,data['state'][use,0]*30,color='black');axes[1,col].axhline(0,color='gray',ls='--')
        axes[1,col].set(xlabel='Elapsed game-clock minutes',ylabel='Home minus away score')
    axes[0,0].legend(fontsize=6)
    fig.savefig(out/'example_games.png',dpi=180);fig.savefig(out/'example_games.pdf');plt.close(fig)

