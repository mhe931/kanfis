#!/usr/bin/env python3
"""ICAT3360 KANFIS: reviewed exploratory experiment. Run in an output directory."""
import os
os.environ.setdefault("MPLBACKEND", "Agg")


# # ICAT3360 Computational Intelligence: KANFIS implementation and demonstration
# **Daniel Ebrahimzadeh Esfahani | University of Vaasa**  
# **Paper:** Yong et al. (2026), *KANFIS: A Neuro-Symbolic Framework for Interpretable and Uncertainty-Aware Learning*, ICML, PMLR 306.  
# **Dataset:** Wisconsin Diagnostic Breast Cancer, selected to implement the paper's 30-feature BCW setting.
# 
# This notebook asks whether an additive fuzzy model can classify BCW records while exposing its membership functions, feature gates and signed output contributions. It implements Type-1 and Interval Type-2 (IT2) models, compares them with an MLP and logistic regression, and runs a controlled regularization ablation.
# 
# This is an independently coded teaching implementation. It does not reproduce the authors' exact code or experimental protocol. Published figures and local measurements are labelled separately. The earlier draft's test results were inspected before revising gate initialization and regularization, so this remains an **exploratory fixed-split study**, not a pristine confirmatory test. The review below freezes the inherited model settings and corrects the ablation and interpretation; it does not search for a better test score.
# 
# Sources: [Yong et al.](https://proceedings.mlr.press/v306/yong26a.html), [scikit-learn data documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), and [UCI dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

# ## 1. Environment and fixed configuration
# Run cells in order. The dataset is bundled with scikit-learn; no data download is needed. The experiment runs on CPU and saves its configuration, package versions, split indices, predictions and trained IT2 parameters. The configuration is written before training. Neural model initialization and minibatch order use separate fixed seeds so the result does not depend on the order in which models are trained.
# 
# The local output label is **1 = malignant**, **0 = benign**. This is a classification exercise; it is not a diagnostic system.

import sys, json, random, platform, hashlib, copy, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import torch
from torch import nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay, classification_report)

CONFIG = dict(split_seed=42, model_seed=42, minibatch_seed=2026,
              features=30, rules=12, basis=2, epochs=200, learning_rate=0.004,
              batch_size=64, patience=28, patience_min_delta=0.00015,
              entropy_weight=0.0015, mean_gate_weight=0.25,
              distinctness_weight=0.0008, gate_summary_threshold=0.5,
              probability_threshold=0.5)
SEED = CONFIG['split_seed']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(CONFIG['model_seed'])
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
FIG = Path('figures'); FIG.mkdir(exist_ok=True)
environment = {'python':sys.version.split()[0], 'torch':torch.__version__,
               'numpy':np.__version__, 'pandas':pd.__version__,
               'scikit-learn':sklearn.__version__, 'matplotlib':matplotlib.__version__,
               'platform':platform.platform(), 'device':'CPU', 'torch_threads':1}
Path('experiment_config.json').write_text(json.dumps(CONFIG,indent=2))
print(json.dumps(environment,indent=2))
print('Configuration saved before training. Fixed split, exploratory evaluation.')


# ## 2. Dataset and disjoint partitions
# The paper uses the abbreviation BCW. This implementation explicitly selects the UCI/scikit-learn **Diagnostic** version: 569 records, 30 numerical measurements, 212 malignant and 357 benign samples [2,3]. The supplied paper does not establish exact variant, row or split equivalence, so this mapping remains a documented implementation choice. The 80/20 split leaves 114 records for evaluation. Holding out 20% of the development portion gives 364 training and 91 validation records. `StandardScaler` is fitted on training rows only. Assertions check that the three sets are disjoint and cover every record.
# 
# The evaluation rows do not enter gradient updates or checkpoint selection. However, the earlier draft had already inspected their scores during development. Keeping that history visible is more accurate than calling these rows an untouched test set.

dataset=load_breast_cancer()
X=np.asarray(dataset.data, dtype=np.float32)
y=(np.asarray(dataset.target)==0).astype(np.int64)
names=np.asarray(dataset.feature_names)
indices=np.arange(len(y))
trainval_idx,test_idx=train_test_split(indices,test_size=0.20,random_state=SEED,stratify=y)
train_idx,val_idx=train_test_split(trainval_idx,test_size=0.20,random_state=SEED,stratify=y[trainval_idx])
scaler=StandardScaler().fit(X[train_idx])
Xt=torch.tensor(scaler.transform(X[train_idx]), dtype=torch.float32)
Xv=torch.tensor(scaler.transform(X[val_idx]), dtype=torch.float32)
Xtest=torch.tensor(scaler.transform(X[test_idx]), dtype=torch.float32)
yt=torch.tensor(y[train_idx],dtype=torch.float32)
yv=torch.tensor(y[val_idx],dtype=torch.float32)
partitions=[set(train_idx),set(val_idx),set(test_idx)]
assert all(partitions[i].isdisjoint(partitions[j]) for i in range(3) for j in range(i+1,3))
assert set.union(*partitions)==set(indices)
assert (len(train_idx),len(val_idx),len(test_idx))==(364,91,114)
assert np.isfinite(X).all() and set(np.unique(y))=={0,1}
assert np.allclose(scaler.mean_,X[train_idx].astype(np.float64).mean(axis=0))
data_digest=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()
Path('split_indices.json').write_text(json.dumps({
    'train':train_idx.tolist(),'validation':val_idx.tolist(),'evaluation':test_idx.tolist()},indent=2))
print('Rows x features:',X.shape,'Malignant:',int(y.sum()),'Benign:',int((1-y).sum()))
print('train/validation/evaluation:',len(train_idx),len(val_idx),len(test_idx))
print('Data SHA-256:',data_digest)


fig,ax=plt.subplots(figsize=(6,3.3))
ax.bar(['Benign','Malignant'], [(y==0).sum(),(y==1).sum()],color=['#21a5a2','#cc7459'])
ax.set(ylabel='Number of records',title='BCW class distribution (all 569 records)')
for patch in ax.patches: ax.text(patch.get_x()+patch.get_width()/2,patch.get_height()+5,str(int(patch.get_height())),ha='center',fontsize=10)
fig.tight_layout(); fig.savefig(FIG/'01_class_distribution.png',dpi=180); plt.show()

# ## 3. Equations and implementation choices
# Section 3 of the paper defines Gaussian membership functions, the mean of IT2 lower and upper bounds, additive edge aggregation, a linear output, gate entropy and rule distinctiveness [1, Eqs. (1)-(13)]. This implementation uses one layer, 12 hidden units and two Gaussian bases per feature-to-unit connection:
# 
# $$\phi_{ijk}(x_i)=\exp\left[-\frac{(x_i-c_{ijk})^2}{2\sigma_{ijk}^2}\right],\quad
#  e_{ij}(x_i)=\sum_k\phi_{ijk}(x_i),\quad
#  h_j=\sum_i m_{ij}e_{ij}(x_i),\quad z=b+\sum_j w_jh_j.$$
# 
# For IT2, each basis uses the mean of the lower and upper memberships. The lower width is `softplus(raw_lower) + 0.05`; the upper width adds a positive `softplus(raw_gap)`. Therefore the upper Gaussian membership is never below the lower membership. A sigmoid converts the final **logit** $z$ to a malignant-class score.
# 
# The code makes these choices explicit:
# 
# - Sigmoid gates remain **soft**: a gate below 0.5 still contributes. Counts above 0.5 are descriptive summaries, not applied pruning or computational savings.
# - An explicit mean-gate penalty with coefficient 0.25 is added beyond the formal entropy objective in Eqs. (11)-(12). Figure 2 also mentions L1 sparsity schematically; the local choice and coefficient are not an author configuration. Entropy alone favours both zero and one.
# - The 66 pairwise cosine similarities for 12 units are **averaged**, whereas Eq. (13) sums them. The coefficient therefore uses a different scale.
# - The width floor, initialization, one-layer architecture, BCE objective and validation-based checkpoint selection are local choices, not recovered author settings.
# 
# These additive units are called *rule-like pathways* because addition does not implement a conventional fuzzy AND conjunction. For this single-layer form, the logit is additive in the input features; it does not represent arbitrary feature interactions.

class KANFIS(nn.Module):
    def __init__(self, features=30, rules=12, basis=2, interval_type2=False):
        super().__init__()
        if features<1 or rules<2 or basis<1:
            raise ValueError('features >= 1, rules >= 2 and basis >= 1 are required')
        self.features, self.rules, self.basis = features,rules,basis
        self.interval_type2=interval_type2
        start=torch.linspace(-0.8,0.8,basis)
        self.centers=nn.Parameter(start.repeat(features,rules,1)+torch.randn(features,rules,basis)*0.07)
        self.log_sigma_lower=nn.Parameter(torch.full((features,rules,basis),-0.1))
        if interval_type2:
            self.log_sigma_gap=nn.Parameter(torch.full((features,rules,basis),-0.4))
        self.mask_logits=nn.Parameter(torch.full((features,rules),0.3)+torch.randn(features,rules)*0.04)
        self.out=nn.Linear(rules,1)
        nn.init.normal_(self.out.weight,mean=0.,std=.02)
        nn.init.zeros_(self.out.bias)

    def memberships(self,x):
        delta=(x[:,:,None,None]-self.centers[None,:,:,:]).square()
        lower_sigma=torch.nn.functional.softplus(self.log_sigma_lower)+0.05
        low=torch.exp(-delta/(2*lower_sigma[None,:,:,:].square()))
        if self.interval_type2:
            upper_sigma=lower_sigma+torch.nn.functional.softplus(self.log_sigma_gap)
            high=torch.exp(-delta/(2*upper_sigma[None,:,:,:].square()))
        else:
            high=low
        return low,high

    def forward(self,x,return_components=False):
        low,high=self.memberships(x)
        edges=(0.5*(low+high)).sum(dim=3)
        gates=torch.sigmoid(self.mask_logits)
        activations=(edges*gates[None,:,:]).sum(dim=1)
        logits=self.out(activations).squeeze(1)
        if return_components: return logits,activations,edges,gates
        return logits

    def regularization(self,x):
        _,activation,_,mask=self.forward(x,return_components=True)
        p=mask.clamp(1e-6,1-1e-6)
        entropy=(-(p*torch.log(p)+(1-p)*torch.log(1-p))).mean()
        mean_mask=p.mean()
        normalized=torch.nn.functional.normalize(activation.T,dim=1,eps=1e-8)
        cosine=normalized@normalized.T
        distinctness=torch.triu(cosine,diagonal=1).sum()/(self.rules*(self.rules-1)/2)
        return entropy,mean_mask,distinctness

# Mathematical invariants: finite gradients, ordered IT2 bounds, and exact logit sum.
torch.manual_seed(CONFIG['model_seed'])
probe_model=KANFIS(interval_type2=True)
probe_x=Xt[:8].clone().requires_grad_(True)
probe_z,probe_h,probe_edges,probe_gates=probe_model(probe_x,return_components=True)
lo,hi=probe_model.memberships(probe_x)
assert probe_z.shape==(8,) and probe_h.shape==(8,12)
assert torch.all((lo>=0)&(lo<=hi+1e-7)&(hi<=1))
assert torch.allclose(probe_z,(probe_h*probe_model.out.weight[0]).sum(1)+probe_model.out.bias[0],atol=1e-6)
(nn.BCEWithLogitsLoss()(probe_z,yt[:8])+sum(probe_model.regularization(probe_x))).backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in probe_model.parameters())
assert torch.isfinite(probe_x.grad).all()
print('Passed: ordered memberships, finite gradients, tensor shapes and output decomposition.')
print('IT2 trainable parameters:',sum(p.numel() for p in probe_model.parameters()))


# ## 4. Train the comparison models and paired ablation
# Each neural model starts with model seed 42. A separate local generator supplies minibatch seed 2026. BCE is minimized on training batches; the lowest validation BCE determines the saved checkpoint. Patience is 28 epochs with a 0.00015 meaningful-improvement tolerance and a cap of 200 epochs.
# 
# The regularized and unregularized IT2 models start from **identical parameters** and use identical minibatch sequences for their common epochs. They use the same optimizer settings and validation-selection rule. The ablation removes all three penalties together; it cannot identify the effect of the mean-gate term alone. The comparison remains one seed and one split.
# 
# The MLP has layers 30-32-16-1 and ReLU activations. Logistic regression uses L2 regularization with `C=1.0`. Architecture capacities differ, so this is not a matched-parameter benchmark.

class MLP(nn.Module):
    def __init__(self,dim=30):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x): return self.net(x).squeeze(1)

def make_model(factory):
    torch.manual_seed(CONFIG['model_seed'])
    return factory()

def state_digest(model):
    return hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes()
                                 for p in model.state_dict().values())).hexdigest()

def train_model(model,regularized=False):
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'])
    criterion=nn.BCEWithLogitsLoss()
    generator=torch.Generator().manual_seed(CONFIG['minibatch_seed'])
    best=float('inf'); significant_best=float('inf'); best_state=None; stale=0
    history=[]; order_digests=[]; best_epoch=0; initial_digest=state_digest(model)
    started=time.perf_counter()
    for epoch in range(CONFIG['epochs']):
        model.train()
        order=torch.randperm(len(Xt),generator=generator)
        order_digests.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
        for batch in order.split(CONFIG['batch_size']):
            optimizer.zero_grad()
            loss=criterion(model(Xt[batch]),yt[batch])
            if regularized:
                entropy,mean_gate,distinctness=model.regularization(Xt[batch])
                loss=loss+CONFIG['entropy_weight']*entropy+CONFIG['mean_gate_weight']*mean_gate+CONFIG['distinctness_weight']*distinctness
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss=criterion(model(Xt),yt).item()
            val_loss=criterion(model(Xv),yv).item()
        history.append((epoch+1,train_loss,val_loss))
        if val_loss<best:
            best=val_loss; best_epoch=epoch+1
            best_state=copy.deepcopy(model.state_dict())
        if val_loss<significant_best-CONFIG['patience_min_delta']:
            significant_best=val_loss; stale=0
        else:
            stale+=1
        if stale>=CONFIG['patience']: break
    model.load_state_dict(best_state); model.eval()
    info={'epochs_run':len(history),'best_epoch':best_epoch,'best_validation_BCE':best,
          'initial_state_sha256':initial_digest,'minibatch_order_sha256':order_digests,
          'trainable_parameters':sum(p.numel() for p in model.parameters()),
          'training_seconds':time.perf_counter()-started}
    return model,np.asarray(history),info

models={}; histories={}; training_info={}
base_it2=make_model(lambda:KANFIS(interval_type2=True))
regularized_it2=copy.deepcopy(base_it2)
unregularized_it2=copy.deepcopy(base_it2)
assert state_digest(regularized_it2)==state_digest(unregularized_it2)
training_plan=[('MLP',make_model(MLP),False),
               ('T1-KANFIS',make_model(KANFIS),True),
               ('IT2-KANFIS',regularized_it2,True),
               ('IT2-KANFIS (no penalties)',unregularized_it2,False)]
for label,model,penalties in training_plan:
    models[label],histories[label],training_info[label]=train_model(model,penalties)
    info=training_info[label]
    print(f'{label:27} epochs={info["epochs_run"]:3d} selected_epoch={info["best_epoch"]:3d} validation_BCE={info["best_validation_BCE"]:.4f}')
paired_a=training_info['IT2-KANFIS']; paired_b=training_info['IT2-KANFIS (no penalties)']
shared_epochs=min(paired_a['epochs_run'],paired_b['epochs_run'])
assert paired_a['initial_state_sha256']==paired_b['initial_state_sha256']
assert paired_a['minibatch_order_sha256'][:shared_epochs]==paired_b['minibatch_order_sha256'][:shared_epochs]
print('Paired ablation verified: identical initial state and common-epoch minibatch order.')
logistic=LogisticRegression(C=1.0,max_iter=1000,random_state=SEED).fit(Xt.numpy(),yt.numpy())
pd.concat([pd.DataFrame(h,columns=['epoch','train_BCE','validation_BCE']).assign(Model=k)
           for k,h in histories.items()],ignore_index=True).to_csv('validation_history.csv',index=False)


# ## 5. Evaluate the frozen models
# The following cell measures accuracy, malignant-positive binary F1, AUROC, malignant recall, specificity and confusion counts on the 114 reserved evaluation rows. No changes are made from these scores. The earlier development exposure still means the estimates are exploratory. One prediction changes accuracy by approximately 0.88 percentage points.
# 
# The paper's Table 1 reports BCW IT2-KANFIS accuracy 0.9912 and AUROC 0.9990 [1, p. 5]. Its F1 averaging convention and exact split are not specified in the supplied paper, so the local binary F1 and the published F1 should not be treated as directly matched measurements.

scores={}; predictions={}; probabilities={}
model_order=['Logistic (sklearn)','MLP','T1-KANFIS','IT2-KANFIS']
for label in model_order+['IT2-KANFIS (no penalties)']:
    if label=='Logistic (sklearn)':
        prob=logistic.predict_proba(Xtest.numpy())[:,1]
    else:
        with torch.no_grad(): prob=torch.sigmoid(models[label](Xtest)).numpy()
    pred=(prob>=CONFIG['probability_threshold']).astype(int)
    predictions[label]=pred; probabilities[label]=prob
    tn,fp,fn,tp=confusion_matrix(y[test_idx],pred,labels=[0,1]).ravel()
    scores[label]={'Accuracy':accuracy_score(y[test_idx],pred),'F1':f1_score(y[test_idx],pred),
      'AUROC':roc_auc_score(y[test_idx],prob),'Recall malignant':tp/(tp+fn),
      'Specificity':tn/(tn+fp),'Errors':int(fp+fn),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}
results=pd.DataFrame({label:scores[label] for label in model_order}).T
print(results.round(4).to_string())
print('Published Table 1: IT2-KANFIS BCW accuracy 0.9912 / AUROC 0.9990; different experimental conditions.')
results.to_csv('test_metrics.csv',index_label='Model',float_format='%.9f')
Path('test_metrics.json').write_text(json.dumps({label:scores[label] for label in model_order},indent=2))
prediction_rows=[]
for label,probs in probabilities.items():
    for idx,truth,prob,pred in zip(test_idx,y[test_idx],probs,predictions[label]):
        prediction_rows.append({'Model':label,'dataset_index':int(idx),'truth_malignant':int(truth),
                                'score_malignant':float(prob),'predicted_malignant':int(pred)})
pd.DataFrame(prediction_rows).to_csv('test_predictions.csv',index=False)
assert results['Accuracy'].between(0,1).all() and results['AUROC'].between(0,1).all()


fig,axes=plt.subplots(1,2,figsize=(11.5,4))
colors=['#8993a1','#7a8ec1','#26a0a0','#1b637f']
for label,color in zip(model_order,colors):
    fpr,tpr,_=roc_curve(y[test_idx],probabilities[label])
    axes[0].plot(fpr,tpr,label=f'{label} (AUC {scores[label]["AUROC"]:.3f})',color=color,lw=2)
axes[0].plot([0,1],[0,1],'k--',alpha=.4)
axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Exploratory evaluation: ROC')
axes[0].legend(fontsize=8,loc='lower right')
axes[1].barh(model_order,[scores[k]['Accuracy'] for k in model_order],color=colors)
axes[1].set(xlim=(0,1.08),xlabel='Accuracy',title='Same 114 evaluation records')
axes[1].invert_yaxis()
for i,label in enumerate(model_order):
    axes[1].text(scores[label]['Accuracy']+.012,i,f'{scores[label]["Accuracy"]:.3f}',va='center',fontsize=9)
fig.tight_layout();fig.savefig(FIG/'02_model_comparison.png',dpi=180);plt.show()


fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,label in zip(axs,['T1-KANFIS','IT2-KANFIS']):
    mat=confusion_matrix(y[test_idx],predictions[label],labels=[0,1])
    ConfusionMatrixDisplay(mat,display_labels=['Benign','Malignant']).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set_title(label+' - exploratory evaluation')
fig.tight_layout();fig.savefig(FIG/'03_confusion_matrices.png',dpi=180);plt.show()


fig,ax=plt.subplots(figsize=(8,4))
for label in ['MLP','T1-KANFIS','IT2-KANFIS']:
    hist=histories[label]
    ax.plot(hist[:,0],hist[:,2],label=label,linewidth=1.8)
ax.set(xlabel='Epoch',ylabel='Validation binary cross-entropy',title='Validation selects the checkpoint')
ax.legend();fig.tight_layout();fig.savefig(FIG/'04_training_curves.png',dpi=180);plt.show()


# ## 6. Inspect gates and fuzzy memberships
# Gates and memberships are part of the prediction calculation. A larger gate is not proof of greater global feature importance: the membership values and the signed final output weights also affect the prediction. Correlated BCW features make a causal interpretation especially difficult.
# 
# The heatmap ranks features by their **mean gate value**, not by causal importance. Every positive soft gate remains in the forward pass. The 0.5 threshold is only a way to summarize the learned values. Membership-width intervals are fuzzy footprints, not confidence intervals for the predicted class.

mod=models['IT2-KANFIS']
with torch.no_grad():
    mask=torch.sigmoid(mod.mask_logits).numpy()
mean_gate_by_feature=mask.mean(axis=1)
top=np.argsort(mean_gate_by_feature)[::-1][:12]
gate_summary=pd.DataFrame({'Feature':names,'Mean gate':mean_gate_by_feature})
gate_summary.sort_values('Mean gate',ascending=False).to_csv('feature_gate_summary.csv',index=False)
print(gate_summary.iloc[top].to_string(index=False))
print('Mean gates >= 0.50 per unit:',float((mask>=0.5).sum(axis=0).mean()))
print('All 30 features still contribute through nonzero soft gates; no hard pruning is applied.')
fig,ax=plt.subplots(figsize=(10.5,7.2))
im=ax.imshow(mask[top,:],aspect='auto',vmin=0,vmax=1,cmap='viridis')
ax.set_yticks(range(len(top)),names[top],fontsize=9)
ax.set_xticks(range(mod.rules),[f'R{i+1}' for i in range(mod.rules)])
ax.set(xlabel='Rule-like hidden unit',title='IT2 soft gates: 12 largest feature means')
fig.colorbar(im,ax=ax,label='Soft gate (not an importance score)')
fig.tight_layout();fig.savefig(FIG/'05_rule_masks.png',dpi=180);plt.show()


f=int(top[0]); ri=int(np.argmax(mask[f])); xx=np.linspace(-3,3,200)
mu0=mod.centers.detach().numpy()[f,ri]
sl=torch.nn.functional.softplus(mod.log_sigma_lower.detach()).numpy()[f,ri]+0.05
su=sl+torch.nn.functional.softplus(mod.log_sigma_gap.detach()).numpy()[f,ri]
fig,ax=plt.subplots(figsize=(7,3.8))
for k in range(mod.basis):
    lo=np.exp(-((xx-mu0[k])**2)/(2*sl[k]**2))
    hi=np.exp(-((xx-mu0[k])**2)/(2*su[k]**2))
    ax.fill_between(xx,lo,hi,alpha=.18,label=f'Basis {k+1} FOU')
    ax.plot(xx,(lo+hi)/2,lw=2,label=f'Basis {k+1} type-reduced mean')
ax.set(xlabel=f'Standardized {names[f]}',ylabel='Fuzzy membership',ylim=(0,1.03),title=f'Learned IT2 membership footprint — rule R{ri+1}')
ax.legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'06_it2_memberships.png',dpi=180);plt.show()

# ## 7. Paired ablation of all penalties
# Both IT2 variants were already trained above from the same initial state with matched minibatch order and the same validation-selection rule. Here the comparison shows what changes when the entropy, mean-gate and distinctiveness terms are removed together. It does not isolate a single term. Different selected epochs are allowed by the same predeclared early-stopping rule and are reported.
# 
# The count is **mean gates at or above 0.5 per unit**. Smaller values show a shift in soft gates; they do not prove that computation or input dimensionality has been reduced. The model still uses all 30 features.

with torch.no_grad():
    regmask=torch.sigmoid(models['IT2-KANFIS'].mask_logits).numpy()
    abmask=torch.sigmoid(models['IT2-KANFIS (no penalties)'].mask_logits).numpy()
ablation=pd.DataFrame([
    {'Variant':'With all penalties','Test accuracy':scores['IT2-KANFIS']['Accuracy'],
     'Mean gates >= 0.5 per unit':float((regmask>=.5).sum(axis=0).mean()),'Mean gate':float(regmask.mean()),
     'Selected epoch':training_info['IT2-KANFIS']['best_epoch']},
    {'Variant':'Without penalties','Test accuracy':scores['IT2-KANFIS (no penalties)']['Accuracy'],
     'Mean gates >= 0.5 per unit':float((abmask>=.5).sum(axis=0).mean()),'Mean gate':float(abmask.mean()),
     'Selected epoch':training_info['IT2-KANFIS (no penalties)']['best_epoch']}
])
print(ablation.to_string(index=False))
ablation.to_csv('ablation.csv',index=False)
fig,ax=plt.subplots(figsize=(7,3.8))
values=ablation['Mean gates >= 0.5 per unit'].to_numpy()
ax.bar(ablation['Variant'],values,color=['#1b637f','#cc7459'])
for i,value in enumerate(values):ax.text(i,value+.35,f'{value:.2f}',ha='center',fontsize=11)
ax.set(ylabel='Mean gates >= 0.5 per unit',title='Paired ablation: soft-gate summary',ylim=(0,32))
fig.tight_layout();fig.savefig(FIG/'07_ablation.png',dpi=180);plt.show()


# ## 8. Demonstrate a prediction with its signed contributions
# A large hidden activation can have a small or negative influence after multiplication by the output weight. The next cell therefore reconstructs the logit from **signed unit contributions** $w_jh_j$ and the bias, then reconstructs it again from **signed feature contributions** $\sum_j w_jm_{ij}e_{ij}(x_i)$. Both sums must match the model output.
# 
# These are exact algebraic contributions to this model's logit. They are not causal effects, calibrated clinical risk or comparisons with a reference patient. A sigmoid score is printed alongside the class and the true public dataset label. The most influential unit is selected by the absolute value of its signed contribution, not by activation alone.

sample_id=0
with torch.no_grad():
    logit,activations,edges,gates=mod(Xtest[sample_id:sample_id+1],return_components=True)
    probability=torch.sigmoid(logit).item()
    unit_contributions=activations[0]*mod.out.weight[0]
    feature_contributions=(edges[0]*gates*mod.out.weight[0][None,:]).sum(dim=1)
    bias=mod.out.bias[0].detach()
    assert torch.allclose(logit[0],unit_contributions.sum()+bias,atol=1e-5)
    assert torch.allclose(logit[0],feature_contributions.sum()+bias,atol=1e-5)
unit_idx=int(unit_contributions.abs().argmax())
feature_order=feature_contributions.abs().argsort(descending=True)[:5]
demo={'dataset_index':int(test_idx[sample_id]),'truth_malignant':int(y[test_idx[sample_id]]),
      'score_malignant':probability,'prediction_malignant':int(probability>=0.5),
      'logit':float(logit[0]),'bias':float(bias),'largest_absolute_unit':unit_idx+1,
      'unit_contributions':unit_contributions.tolist(),
      'feature_contributions':dict(zip(names.tolist(),feature_contributions.tolist()))}
Path('demo_prediction.json').write_text(json.dumps(demo,indent=2))
print('Dataset row:',demo['dataset_index'],'truth:', 'Malignant' if demo['truth_malignant'] else 'Benign')
print('Malignant score:',round(probability,6),'prediction:', 'Malignant' if probability>=0.5 else 'Benign')
print('Logit:',round(demo['logit'],6),'= unit contributions + bias:',round(float(unit_contributions.sum()+bias),6))
print('Largest absolute signed unit contribution: R'+str(unit_idx+1),round(float(unit_contributions[unit_idx]),6))
print('Five largest absolute feature contributions to this logit:')
for i in feature_order.tolist():print(' ',names[i],round(float(feature_contributions[i]),6))
print(classification_report(y[test_idx],predictions['IT2-KANFIS'],target_names=['Benign','Malignant'],zero_division=0))


# 
# ## 9. Save and reload the demonstration model
# The checkpoint stores tensor weights, scaler parameters and feature order. Reloading it must reproduce the same evaluation logits. The prediction CSV preserves every model's row-level evidence. Runtime and package details accompany the results. Reproducibility is expected with the recorded CPU environment; different library versions can still change numerical results.
# 
# 
# Verification here used sequential execution of every plain-Python code cell, with actual text and plot outputs captured in the notebook. The workspace blocked Jupyter kernel sockets, so the interactive Jupyter/Colab interface was not tested.

checkpoint={'state_dict':mod.state_dict(), 'model_kwargs':{'features':30,'rules':12,'basis':2,'interval_type2':True},
            'scaler_mean':torch.tensor(scaler.mean_),'scaler_scale':torch.tensor(scaler.scale_),
            'feature_names':names.tolist(),'positive_class':'malignant'}
torch.save(checkpoint,'IT2_KANFIS_checkpoint.pt')
loaded=torch.load('IT2_KANFIS_checkpoint.pt',map_location='cpu',weights_only=True)
restored=KANFIS(**loaded['model_kwargs']);restored.load_state_dict(loaded['state_dict']);restored.eval()
raw_eval=torch.tensor(X[test_idx],dtype=torch.float64)
scaled=((raw_eval-loaded['scaler_mean'])/loaded['scaler_scale']).float()
with torch.no_grad():
    expected=mod(Xtest); actual=restored(scaled)
assert torch.allclose(actual,expected,atol=5e-5,rtol=1e-5)
manifest={'revision':'reviewed-2026-11-30','executed_at_utc':datetime.now(timezone.utc).isoformat(),
          'scope':'exploratory fixed-split study; prior evaluation exposure disclosed',
          'configuration':CONFIG,'environment':environment,'dataset_sha256':data_digest,
          'split_counts':{'train':364,'validation':91,'evaluation':114},
          'training':training_info,'main_results':{k:scores[k] for k in model_order},
          'ablation':ablation.to_dict(orient='records'),
          'checks':{'disjoint_partitions':True,'ordered_IT2_memberships':True,
                    'finite_gradients':True,'paired_initialization':True,'paired_minibatches':True,
                    'signed_logit_decomposition':True,'checkpoint_reload':True},
          'checkpoint_max_abs_logit_difference':float((actual-expected).abs().max()),
          'demo':demo}
Path('run_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Verified checkpoint reload. Saved run_manifest.json, predictions, splits and exact settings.')

# ## References, limits and AI assistance
# 1. Yong, B., Pei, H., Shen, J., Li, H., Zhou, Q., & Su, Z. (2026). *KANFIS: A Neuro-Symbolic Framework for Interpretable and Uncertainty-Aware Learning.* ICML, PMLR 306, 149464-149479. https://proceedings.mlr.press/v306/yong26a.html
# 2. scikit-learn developers. *load_breast_cancer documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
# 3. UCI Machine Learning Repository. *Breast Cancer Wisconsin (Diagnostic).* https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
# 
# **What this run can establish:** the implemented operations train, produce inspectable memberships and signed contributions, and can be evaluated under a documented split. **What it cannot establish:** author-level replication, a consistent advantage for IT2, semantic or causal validity of the pathways, calibrated clinical uncertainty, or generalization to another hospital. Soft-gate counts do not measure actual pruning. The paired ablation changes three penalties together and uses one seed. The earlier design changes followed inspection of evaluation scores, so an independent confirmatory dataset or outer evaluation would be needed for stronger claims.
# 
# AI assistance supported the code, analysis, figures and explanatory draft. The executed outputs show what the program actually did. They do not establish that the student has already reviewed or demonstrated it. Daniel should review the implementation and follow any course-specific AI-use requirements before submission. No claim is made that an external evaluation or oral demonstration has already taken place.
