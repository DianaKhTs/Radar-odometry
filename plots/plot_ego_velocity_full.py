"""Plot full-time speed, signed/absolute errors and split-wise error summaries."""
import csv
import json
import os
from pathlib import Path
import argparse
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    with (a.input/'frame_estimates.csv').open() as f:rows=list(csv.DictReader(f))
    benchmark=json.loads((a.input/'metadata.json').read_text())
    with Path(benchmark['camera_source']).open() as f:camera={int(r['radar_timestamp_ns']):r for r in csv.DictReader(f)}
    times=np.array([float(r['time_s']) for r in rows]);split=np.array([r['split'] for r in rows])
    ref=np.array([float(camera[int(r['timestamp_ns'])]['camera_speed_m_s'])
                  if camera[int(r['timestamp_ns'])]['camera_valid']=='True' else np.nan for r in rows])
    state=np.array([camera[int(r['timestamp_ns'])]['rgb_motion_state'] for r in rows])
    methods={'OLS':'ols_speed','Weighted LS':'wls_speed','RANSAC':'ransac_speed','Random forest':'rf_speed'}
    colors={'OLS':'#7b2cbf','Weighted LS':'#e68a00','RANSAC':'#148567','Random forest':'#cf3651'}
    values={m:np.array([float(r[key]) for r in rows]) for m,key in methods.items()}
    common=np.isfinite(ref)
    for v in values.values():common &= np.isfinite(v)
    a.output.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(a.output/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c1,c2=benchmark['chronological_boundaries_s'];gap=benchmark['boundary_gap_s']

    def decorate(ax,legend=False):
        ax.axvspan(0,c1-gap,color='#e6f1e8',alpha=.35)
        ax.axvspan(c1+gap,c2-gap,color='#fff0d4',alpha=.4)
        ax.axvspan(c2+gap,times[-1],color='#e4edf8',alpha=.4)
        ax.axvline(c1,color='gray',ls='--',lw=.8);ax.axvline(c2,color='gray',ls='--',lw=.8)
        ax.set_xlim(times[0],times[-1]);ax.grid(alpha=.2)
        if legend:ax.legend(ncol=3,fontsize=9)

    fig,axes=plt.subplots(2,1,figsize=(15,9),sharex=True,layout='constrained')
    for ax in axes:
        for m,v in values.items():ax.plot(times,v,lw=.65,alpha=.8,color=colors[m],label=m)
        ax.plot(times,ref,'k.',ms=2,label='Provisional camera speed')
        ax.set_ylabel('Speed magnitude (m/s)');decorate(ax)
    axes[0].legend(ncol=5,fontsize=9)
    axes[0].set_title('Entire recording: all estimates and all spikes')
    axes[1].set_ylim(0,25)
    counts={m:int(np.sum(v>25)) for m,v in values.items()}
    axes[1].set_title('Detail view, 0-25 m/s. Above-range samples: '+', '.join(f'{m}: {n}' for m,n in counts.items()))
    axes[1].set_xlabel('Time from first radar frame (s)')
    fig.suptitle('Speed comparison: RF training / validation / held-out test',fontsize=16)
    fig.supxlabel('Green: train. Amber: validation. Blue: test. RF training predictions are in-sample. Camera gaps remain empty.',fontsize=10)
    fig.savefig(a.output/'speed_all_time.png',dpi=170);plt.close(fig)

    for absolute in (False,True):
        fig,axes=plt.subplots(4,1,figsize=(15,10),sharex=True,sharey=True,layout='constrained')
        for ax,(m,v) in zip(axes,values.items()):
            error=v-ref
            if absolute:error=np.abs(error)
            ax.plot(times,error,'.',ms=2,color=colors[m])
            ax.axhline(0,color='black',lw=.7)
            ax.set_ylabel(m+'\n(m/s)')
            ax.set_yscale('symlog',linthresh=.5)
            decorate(ax)
        axes[-1].set_xlabel('Time from first radar frame (s)')
        fig.suptitle(('Absolute' if absolute else 'Signed')+' speed error against provisional camera, entire recording',fontsize=16)
        fig.supxlabel('Error = estimate minus camera speed. Symmetric-log scale is linear near zero. Only paired valid estimates are shown.',fontsize=10)
        fig.savefig(a.output/('absolute_errors_all_time.png' if absolute else 'signed_errors_all_time.png'),dpi=170)
        plt.close(fig)

    def stats(pred,mask):
        keep=mask&np.isfinite(pred)&np.isfinite(ref)
        e=pred[keep]-ref[keep]
        return dict(n=int(keep.sum()),mae=float(np.mean(abs(e))) if len(e) else None,
                    rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                    bias=float(np.mean(e)) if len(e) else None,
                    abs_p95=float(np.percentile(abs(e),95)) if len(e) else None)
    result={}
    for m,v in values.items():
        result[m]={'all_valid_frames':int(np.isfinite(v).sum()),'spikes_above_25_m_s':counts[m],
                   'spikes_above_40_m_s':int(np.sum(v>40)),
                   'max_speed_m_s':float(np.nanmax(v)),
                   'all_camera_common':stats(v,common),
                   'split_common':{s:stats(v,common&(split==s)) for s in ('train','validation','test')},
                   'test_motion_common':{s:stats(v,common&(split=='test')&(state==s)) for s in ('moving','low_motion','uncertain')}}
    with (a.output/'errors_all_frames.csv').open('x',newline='') as f:
        keys=['frame','timestamp_ns','time_s','split','camera_speed','common_valid']
        keys += [f'{m}_{k}' for m in methods for k in ('speed','signed_error','absolute_error')]
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for i,r in enumerate(rows):
            record=dict(frame=r['frame'],timestamp_ns=r['timestamp_ns'],time_s=times[i],split=split[i],camera_speed=ref[i],common_valid=bool(common[i]))
            for m,v in values.items():
                e=v[i]-ref[i]
                record.update({f'{m}_speed':v[i],f'{m}_signed_error':e,f'{m}_absolute_error':abs(e)})
            w.writerow(record)
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True,layout='constrained')
    for ax,s in zip(axes,('train','validation','test')):
        labels=list(methods);metrics=[result[m]['split_common'][s]['mae'] for m in labels]
        ax.bar(labels,metrics,color=[colors[m] for m in labels])
        ax.set_title(s.capitalize()+f' (n={np.sum(common&(split==s))})')
        ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('MAE against camera (m/s)')
    fig.suptitle('Common support within each split. RF training error is in-sample.',fontsize=15)
    fig.savefig(a.output/'error_by_split.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
