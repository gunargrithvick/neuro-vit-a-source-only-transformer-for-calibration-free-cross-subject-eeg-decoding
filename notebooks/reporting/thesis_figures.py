# CELL 11 - THESIS FIGURES AND EXPORTS (NO TRAINING)
# Requires successful Cell 10. Saves figures for all five datasets, showing OpenBMI and the cross-cohort summary inline.
# Confusion matrices/ROCs are pooled trial-level displays for seed 42, not participant-macro estimators.
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve
try:
    from IPython.display import display, Image
except ImportError:
    display = Image = None
require(jobs==96 and checked==534 and len(report_rows)==801, 'Complete Cell 10 first')
figure_paths = []
palette = dict(zip(report_arms, ['#555555','#286b9c','#a35c33','#5695bc','#be8367']))
def publish_figure(fig,name,show=False):
    path = REPORT_OUTPUT / (name+'.png')
    fig.tight_layout()
    fig.savefig(path,dpi=220,bbox_inches='tight')
    plt.close(fig)
    figure_paths.append(path)
    if show and display is not None:
        display(Image(filename=str(path)))
for key, label in report_names.items():
    arms = [a for a in report_arms if (key,a) in plot_trials]
    inline = key=='lee2019_mi'
    # Each saved held-out trial is counted once in this seed.
    fig, ax = plt.subplots(1,len(arms),figsize=(3.1*len(arms),3.15),squeeze=False)
    rocfig, rocax = plt.subplots(figsize=(6.2,4.1))
    for axis,arm in zip(ax[0],arms):
        y,pred,prob = [np.concatenate(t) for t in zip(*plot_trials[key,arm])]
        require(len(y)==CONFIG['datasets'][key]['trials'],'Seed 42 has missing or duplicated target trials')
        cm=confusion_matrix(y,pred,labels=[0,1]); rates=cm/cm.sum(1,keepdims=True)
        axis.imshow(rates,vmin=0,vmax=1,cmap='Blues')
        for i in range(2):
            for j in range(2):
                axis.text(j,i,f'{cm[i,j]:,}\n{rates[i,j]:.1%}',ha='center',va='center',color='white' if rates[i,j]>.55 else 'black')
        axis.set(title=report_arms[arm],xticks=[0,1],yticks=[0,1],xticklabels=['Left','Right'],yticklabels=['Left','Right'],xlabel='Predicted')
        fpr,tpr,_=roc_curve(y,prob)
        rocax.plot(fpr,tpr,label=f'{report_arms[arm]} (AUC {roc_auc_score(y,prob):.3f})',color=palette[arm])
    ax[0,0].set_ylabel('True class')
    fig.suptitle(f'{label}: pooled held-out trials, seed 42')
    publish_figure(fig,key+'_confusion_seed42',inline)
    rocax.plot([0,1],[0,1],'--',color='gray',linewidth=.8)
    rocax.set(title=f'{label}: pooled ROC, seed 42',xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.02))
    rocax.legend(loc='lower right',fontsize=9);rocax.grid(alpha=.2)
    publish_figure(rocfig,key+'_roc_seed42',inline)
    # Full fitting history contains source-training loss and source-validation BA.
    fig, ax=plt.subplots(1,2,figsize=(9.5,3.5))
    for arm in arms:
        h=np.asarray(source_traces[key,arm]).mean(0); epochs=np.arange(1,len(h)+1)
        ax[0].plot(epochs,h[:,0],label=report_arms[arm],color=palette[arm])
        ax[1].plot(epochs,100*h[:,1],color=palette[arm])
    ax[0].set(xlabel='Epoch',ylabel='Source-training cross-entropy')
    ax[1].set(xlabel='Epoch',ylabel='Source-validation BA (%)')
    ax[0].legend(fontsize=8)
    for a in ax:a.grid(alpha=.2)
    fig.suptitle(label+' — mean source learning trajectories')
    publish_figure(fig,key+'_learning_curves',inline)
    # Validation loss is recorded at the selected checkpoint, not every epoch.
    fig,ax=plt.subplots(figsize=(7.4,3.7));x=np.arange(len(arms))
    ls=np.asarray([np.asarray(selected_losses[key,a]).mean(0) for a in arms])
    ax.bar(x-.18,ls[:,0],.36,label='Source training panel',color='#577d99')
    ax.bar(x+.18,ls[:,1],.36,label='Source validation',color='#a35c33')
    ax.set(xticks=x,xticklabels=[report_arms[a] for a in arms],ylabel='Cross-entropy',title=f'{label}: selected checkpoint')
    ax.set_ylim(0,ls.max()*1.2);ax.legend(loc='upper center',ncol=2,fontsize=8);ax.grid(axis='y',alpha=.2)
    publish_figure(fig,key+'_selected_checkpoint_loss',inline)
    scope=paper_verified['datasets'][key]['scopes']['all_eligible']
    effect=scope['paired']['cz_mix_minus_car_mix']
    values=sorted(effect['participant_delta_pp'].values())
    fig,ax=plt.subplots(figsize=(7.2,3.3))
    ax.bar(range(1,len(values)+1),values,color=['#a35c33' if x<0 else '#286b9c' for x in values])
    ax.axhline(0,color='#444',linewidth=.8);ax.axhline(effect['mean_pp'],linestyle='--',color='#444',label=f"Mean {effect['mean_pp']:+.2f} pp")
    ax.set(title=label+': paired seed-averaged participant effects',xlabel='Participants ordered by effect',ylabel='Cz minus CAR WCR (pp)')
    ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
    publish_figure(fig,key+'_participant_effects',inline)
# Cross-cohort contrasts remain separate, including IV-2a matched distortion.
rows=[]
for key,label in report_names.items():
    scope=paper_verified['datasets'][key]['scopes']['all_eligible']
    for contrast, suffix in [('cz_mix_minus_car_mix',''),('cz_matched_minus_car_matched',' (matched)')]:
        if contrast in scope['paired']:
            rows.append((label+suffix,scope['paired'][contrast]['mean_pp'],*scope['conditional_trial_bands_pp'][contrast]))
fig,ax=plt.subplots(figsize=(7.8,4.0))
for i,(label,m,lo,hi) in enumerate(rows):
    ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4,color='#286b9c' if i==0 else '#596b77')
ax.axvline(0,color='#999',linewidth=1);ax.set_yticks(range(len(rows)),[r[0] for r in rows]);ax.invert_yaxis()
ax.set_xlabel('Cz minus CAR worst-class recall (percentage points)')
ax.set_title('Conditional paired trial-resampling bands; no pooled estimate')
ax.grid(axis='x',alpha=.2)
publish_figure(fig,'cross_dataset_wcr_contrasts',True)
# Reproducibility record for the reporting-only outputs (outside the frozen training directory).
files=[REPORT_OUTPUT/'participant_seed_metrics.csv',REPORT_OUTPUT/'cohort_metrics.csv',*figure_paths]
manifest=dict(study_id=FINAL_RUN_ID,complete_jobs=jobs,verified_artifact_hashes=checked,
              metric_unit='participant then seed; fractions in CSV',plot_seed=42,
              uncertainty='conditional paired fixed-prediction trial resampling',
              validation_loss='selected-checkpoint only; not a full epoch trajectory',
              files={p.name:sha_file(p) for p in files})
(REPORT_OUTPUT/'reporting_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Reporting outputs:',REPORT_OUTPUT)
print(len(figure_paths),'figures saved. No fitting, target calibration or threshold changes.')

