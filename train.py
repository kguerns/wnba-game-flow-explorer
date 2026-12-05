"""Simple baselines and paired PyTorch CNNs. Imports torch only for neural training."""
from __future__ import annotations
import copy
import importlib.metadata
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from data_pipeline import write_json
from evaluate import metrics, paired_bootstrap, plots


def load_data(processed):
    train=dict(np.load(Path(processed)/'train.npz',allow_pickle=False))
    val=dict(np.load(Path(processed)/'validation.npz',allow_pickle=False))
    if set(train['game_id']) & set(val['game_id']):raise AssertionError('Split overlap')
    return train,val


def save_predictions(out,val,predictions):
    frame=pd.DataFrame({k:val[k] for k in ['game_id','elapsed','y','z','z_mask']})
    for name,p in predictions.items():frame[name]=p
    frame.to_csv(Path(out)/'validation_predictions.csv.gz',index=False)


def baselines(processed,out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    train,val=load_data(processed)
    summary=json.loads((Path(processed)/'data_summary.json').read_text())
    split_config=json.loads((Path(processed)/'config.json').read_text())
    models={
        'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42)),
        # Disable sklearn's random row validation; chronological validation is evaluated outside the estimator.
        'boosted_tree':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,
                               l2_regularization=1,early_stopping=False,random_state=42)}
    predictions={'constant':np.full(len(val['y']),float(train['y'].mean()))}
    records=[{'model':'constant',**metrics(val['y'],predictions['constant'],val['game_id'],val['elapsed'])}]
    for name,model in models.items():
        started=time.perf_counter()
        with threadpool_limits(limits=2):
            model.fit(train['state'],train['y'])
        prob=model.predict_proba(val['state'])[:,1];predictions[name]=prob
        row={'model':name,**metrics(val['y'],prob,val['game_id'],val['elapsed']),
             'fit_seconds':time.perf_counter()-started}
        print(json.dumps(row),flush=True);records.append(row)
        import pickle
        with (out/(name+'.pkl')).open('wb') as f:pickle.dump(model,f)
    result={'data_kind':summary['data_kind'],'test_accessed':False,
            'split':f'{split_config["validation_year"]} chronological development set; no 2025 test evaluation',
            'records':records,'seed_count':0,'neural_completed':False}
    write_json(out/'metrics.json',result);save_predictions(out,val,predictions)
    plots(val,predictions,out/'figures')
    versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','matplotlib']}
    write_json(out/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),'packages':versions})
    return result,predictions


AUX_TASKS={'margin':('z','z_mask'),'next':('next_home','next_mask')}


def neural(processed,out_dir,seeds=(42,),epochs=12,patience=3,lambdas=(1.0,),batch=256,device_name='auto',
           aux=('margin','margin_shuffled','next','next_shuffled')):
    """Paired CNNs. Every CNN for a seed shares initial weights and batch order; only the auxiliary loss differs.
    aux variants: 'margin' (2-minute margin change, MSE), 'next' (next team to score, BCE); suffix '_shuffled'
    permutes that target across valid training snapshots, keeping its distribution but breaking its link to the game."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from evaluate import per_game
    out=Path(out_dir);train,val=load_data(processed)
    result=json.loads((out/'metrics.json').read_text())
    saved=pd.read_csv(out/'validation_predictions.csv.gz',dtype={'game_id':str})
    predictions={name:saved[name].to_numpy() for name in ['constant','logistic','boosted_tree']}
    if device_name=='auto':device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; try --device cpu.')
    print(f'PyTorch {torch.__version__}; device={device}; training snapshots={len(train["y"])}; '
          f'validation snapshots={len(val["y"])}',flush=True)
    if device.type=='cuda':print(f'GPU: {torch.cuda.get_device_name(0)}',flush=True)
    torch.set_num_threads(2)
    mask=train['z_mask'].astype(bool)
    zmean=float(train['z'][mask].mean());zstd=max(float(train['z'][mask].std()),1e-6)
    next_rate=float(train['next_home'][train['next_mask']>0].mean())
    def columns(data,shuffle_seed=None):
        z=((data['z']-zmean)/zstd).astype(np.float32);n=data['next_home'].astype(np.float32)
        zs,ns=z.copy(),n.copy()
        if shuffle_seed is not None:
            rng=np.random.default_rng(shuffle_seed)
            for target,m in [(zs,data['z_mask']>0),(ns,data['next_mask']>0)]:
                idx=np.flatnonzero(m);target[idx]=target[rng.permutation(idx)]
        return [torch.as_tensor(v,dtype=torch.float32) for v in
                [data['state'],data['events'],data['y'],z,data['z_mask'],n,data['next_mask'],zs,ns]]
    val_tensors=columns(val)
    class Network(nn.Module):
        def __init__(self,with_events):
            super().__init__();self.with_events=with_events
            self.state=nn.Sequential(nn.Linear(train['state'].shape[1],32),nn.ReLU())
            if with_events:
                self.conv=nn.Sequential(nn.Conv1d(train['events'].shape[2],32,3,padding=1),nn.ReLU(),
                                        nn.Conv1d(32,64,3,padding=1),nn.ReLU())
            self.shared=nn.Sequential(nn.Linear(96 if with_events else 32,64),nn.ReLU(),nn.Dropout(.1))
            self.win=nn.Linear(64,1);self.score=nn.Linear(64,1);self.next=nn.Linear(64,1)
        def forward(self,state,events):
            rep=self.state(state)
            if self.with_events:
                valid=events[:,:,-1].unsqueeze(1)
                enc=self.conv(events.transpose(1,2))*valid
                pooled=enc.sum(dim=2)/valid.sum(dim=2).clamp_min(1)
                rep=torch.cat([rep,pooled],dim=1)
            rep=self.shared(rep)
            return self.win(rep).squeeze(1),self.score(rep).squeeze(1),self.next(rep).squeeze(1)
    def set_seed(seed):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends,'cudnn'):
            torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    def infer(model):
        model.eval();outs=[];zs=[];ns=[]
        loader=DataLoader(TensorDataset(*val_tensors[:2]),batch_size=4096,shuffle=False)
        with torch.no_grad():
            for state,events in loader:
                a,b,c=model(state.to(device),events.to(device))
                outs.append(torch.sigmoid(a).cpu().numpy());zs.append(b.cpu().numpy()*zstd+zmean)
                ns.append(torch.sigmoid(c).cpu().numpy())
        return np.concatenate(outs),np.concatenate(zs),np.concatenate(ns)
    def aux_metrics(task,zprob,nprob):
        if task=='margin':
            v=val['z_mask'].astype(bool)
            return {'aux_margin_mae_points':float(np.mean(np.abs(zprob[v]-val['z'][v]))),
                    'aux_margin_zero_change_mae_points':float(np.mean(np.abs(val['z'][v])))}
        v=val['next_mask'].astype(bool);t=val['next_home'][v];p=np.clip(nprob[v],1e-6,1-1e-6)
        ll=lambda q:float(-np.mean(t*np.log(q)+(1-t)*np.log(1-q)))
        return {'aux_next_log_loss':ll(p),'aux_next_base_rate_log_loss':ll(np.full_like(p,next_rate)),
                'aux_next_accuracy':float(np.mean((p>.5)==(t>.5))),
                'aux_next_base_rate_accuracy':float(np.mean((next_rate>.5)==(t>.5)))}
    histories=[];individual={}
    specs=[('state_mlp',False,None,False,0.0),('cnn_win_only',True,None,False,0.0)]
    for variant in aux:
        task=variant.replace('_shuffled','');shuffled=variant.endswith('_shuffled')
        if task not in AUX_TASKS:raise ValueError(f'Unknown auxiliary variant {variant}')
        for lam in lambdas:specs.append((f'cnn_aux_{variant}_{lam:g}',True,task,shuffled,float(lam)))
    for seed in seeds:
        set_seed(seed);initial=copy.deepcopy(Network(True).state_dict())
        train_tensors=columns(train,shuffle_seed=1000+seed)
        for name,with_events,task,shuffled,lam in specs:
            set_seed(seed);model=Network(with_events)
            if with_events:model.load_state_dict(initial)
            model=model.to(device);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            generator=torch.Generator().manual_seed(seed)
            loader=DataLoader(TensorDataset(*train_tensors),batch_size=batch,shuffle=True,generator=generator)
            best=float('inf');best_epoch=0;best_state=None;stale=0;started=time.perf_counter();history=[]
            for epoch in range(1,epochs+1):
                model.train();total=0.;aux_total=0.;count=0
                for state,events,y,z,zmask,n,nmask,zs,ns in loader:
                    state,events,y,z,zmask,n,nmask,zs,ns=[v.to(device) for v in [state,events,y,z,zmask,n,nmask,zs,ns]]
                    optimizer.zero_grad();logits,zpred,nlogit=model(state,events)
                    winloss=nn.functional.binary_cross_entropy_with_logits(logits,y)
                    if task=='margin':
                        target=zs if shuffled else z
                        aux_loss=((zpred-target).square()*zmask).sum()/zmask.sum().clamp_min(1)
                    elif task=='next':
                        target=ns if shuffled else n
                        each=nn.functional.binary_cross_entropy_with_logits(nlogit,target,reduction='none')
                        aux_loss=(each*nmask).sum()/nmask.sum().clamp_min(1)
                    else:aux_loss=torch.zeros((),device=device)
                    loss=winloss+lam*aux_loss
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
                    loss.backward();optimizer.step()
                    total+=float(loss.detach())*len(y);aux_total+=float(aux_loss.detach())*len(y);count+=len(y)
                probability,zprob,nprob=infer(model)
                m=metrics(val['y'],probability,val['game_id'],val['elapsed'])
                row={'model':name,'seed':seed,'epoch':epoch,'training_combined_loss':total/count,
                     'training_aux_loss':aux_total/count if task else None,
                     'validation_first_half_brier':m['first_half_brier'],'validation_regulation_brier':m['regulation_brier']}
                if task:row.update(aux_metrics(task,zprob,nprob))
                history.append(row);print(json.dumps(row),flush=True)
                score=m['first_half_brier']
                if score<best-1e-6:
                    best=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
                if stale>=patience:break
            model.load_state_dict(best_state)
            prob,zprob,nprob=infer(model);individual[(name,seed)]=prob
            row={'model':name,'seed':seed,**metrics(val['y'],prob,val['game_id'],val['elapsed']),
                 'best_epoch':best_epoch,'fit_seconds':time.perf_counter()-started,
                 'parameters':sum(p.numel() for p in model.parameters()),'lambda':lam,
                 'aux_task':task,'aux_shuffled':shuffled}
            if task:row.update(aux_metrics(task,zprob,nprob))
            result['records'].append(row);histories.extend(history)
            torch.save({'state_dict':best_state,'seed':seed,'with_events':with_events,'lambda':lam,'aux_task':task,
                        'aux_shuffled':shuffled,'z_train_mean':zmean,'z_train_std':zstd,'next_train_rate':next_rate,
                        'best_epoch':best_epoch},out/f'{name}_seed{seed}.pt')
            result['neural_completed']=True;result['device']=str(device)
            result['seed_count']=len(set(r.get('seed') for r in result['records'] if 'seed' in r))
            write_json(out/'metrics.json',result);pd.DataFrame(histories).to_csv(out/'training_history.csv',index=False)
    comparisons={}
    for name,with_events,task,shuffled,lam in specs:
        if not task:continue
        differences=[]
        for seed in seeds:
            comparisons[f'{name}_seed{seed}']=paired_bootstrap(val['y'],individual[(name,seed)],
                individual[('cnn_win_only',seed)],val['game_id'],val['elapsed'])
            new=per_game(val['y'],individual[(name,seed)],val['game_id'],val['elapsed'],True).brier
            old=per_game(val['y'],individual[('cnn_win_only',seed)],val['game_id'],val['elapsed'],True).brier
            differences.append((new-old).to_numpy())
        d=np.mean(differences,axis=0);rng=np.random.default_rng(500)
        samples=rng.choice(d,size=(1000,len(d)),replace=True).mean(axis=1)
        comparisons[f'{name}_mean_across_seed_pairs']={'difference_new_minus_old':float(d.mean()),
            'low95':float(np.quantile(samples,.025)),'high95':float(np.quantile(samples,.975)),
            'resamples':1000,'seeds':list(seeds),'scope':'Exploratory validation interval, conditional on trained models.'}
    result['comparisons']=comparisons;result['z_normalization']={'mean':zmean,'std':zstd}
    result['next_score_train_home_rate']=next_rate
    result['training']={'epochs_max':epochs,'patience':patience,'batch_size':batch,'lr':.001,'optimizer':'Adam',
                        'lambdas':list(lambdas),'aux_variants':list(aux),'seeds':list(seeds),
                        'checkpoint_metric':'validation first-half Brier'}
    write_json(out/'metrics.json',result)
    for (name,seed),prob in individual.items():predictions[f'{name}_s{seed}']=prob
    save_predictions(out,val,predictions)
    display={k:v for k,v in predictions.items() if k in ['logistic','boosted_tree'] or
             k in [f'{n}_s{seeds[0]}' for n in ['cnn_win_only','cnn_aux_margin_1','cnn_aux_next_1']]}
    plots(val,display,out/'figures')
    fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
    hist=pd.DataFrame(histories)
    for (name,seed),rows in hist[hist.seed==seeds[0]].groupby(['model','seed']):
        ax.plot(rows.epoch,rows.validation_first_half_brier,label=name)
    ax.set(xlabel='Epoch',ylabel='First-half Brier',title=f'Development curves, seed {seeds[0]}');ax.legend(fontsize=7)
    fig.savefig(out/'figures'/'training_curves.png',dpi=180);fig.savefig(out/'figures'/'training_curves.pdf');plt.close(fig)
    env=json.loads((out/'environment.json').read_text());env.update({'torch':torch.__version__,'device':str(device),
                'gpu_name':torch.cuda.get_device_name(0) if device.type=='cuda' else None})
    write_json(out/'environment.json',env)
    return result
