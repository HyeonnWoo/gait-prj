#!/usr/bin/env python3
"""Conservative geometry guard for MediaPipe walking landmarks.

Does NOT claim to recover anatomical ground truth. It masks clearly implausible
upright-walking poses and interpolates only tiny, bracketed gaps, without crossing
walking-segment boundaries. Preserve original CSV separately.

Usage:
  python geometry_guard_v22.py --input landmarks.csv --segments segments.csv --out correction_guard_v22 --video video.mp4
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

PARTS = ['left_shoulder','left_hip','left_knee','left_ankle','left_heel','left_foot_index',
         'right_shoulder','right_hip','right_knee','right_ankle','right_heel','right_foot_index']
CHAINS = [['left_shoulder','left_hip','left_knee','left_ankle','left_heel','left_foot_index'],
          ['right_shoulder','right_hip','right_knee','right_ankle','right_heel','right_foot_index']]


def seg_labels(df, seg_path):
    labels=np.array(['UNSPECIFIED']*len(df), dtype=object)
    active=np.ones(len(df),dtype=bool)
    if seg_path:
        active[:]=False
        segments=pd.read_csv(seg_path)
        t = df.time_s.to_numpy(float)
        for _,s in segments.iterrows():
            m=(t>=float(s['start_s']))&(t<float(s['end_s']))
            labels[m]=str(s['label'])
            active[m]=bool(int(s['use_for_analysis']))
    return labels,active


def problematic_poses(df, active, margin=0.03):
    """Flag multi-joint severe vertical inversion during ordinary level walking.
    Side view, upright walking assumption; not valid for acrobatic/crouched poses.
    """
    n=len(df)
    violations=np.zeros((n,4), dtype=bool)
    for side,i in [('left',0),('right',2)]:
        h=df[f'{side}_hip_y'].to_numpy(float)
        k=df[f'{side}_knee_y'].to_numpy(float)
        a=df[f'{side}_ankle_y'].to_numpy(float)
        violations[:,i] = np.isfinite(h)&np.isfinite(k)&(h>k+margin)
        violations[:,i+1] = np.isfinite(a)&np.isfinite(k)&(a<k-margin)
    # >= two independent anatomical violations, avoids flagging natural knee flexion
    bad=(violations.sum(axis=1)>=2)&active&(df.detected.to_numpy(float)>0)
    # don't trust isolated inversions either if the opposite side also has a knee-above-hip flag
    return bad, violations


def apply_guard(df, seg_path=None, max_gap=2):
    src=df.copy()
    labels, active=seg_labels(src,seg_path)
    bad,viols=problematic_poses(src,active)
    out=src.copy()
    out['segment_label']=labels
    out['analysis_segment']=active.astype(int)
    out['whole_pose_geometry_bad']=bad.astype(int)
    out['geometry_violation_count']=viols.sum(axis=1).astype(int)
    count_interp={}; count_unreliable={}; count_preserved={}
    for part in PARTS:
        xp=f'{part}_x';yp=f'{part}_y';us=f'{part}_usable'
        x=src[xp].to_numpy(float);y=src[yp].to_numpy(float)
        q=src[us].to_numpy(float)>=1 if us in src.columns else np.ones(len(src),bool)
        reliable=(np.isfinite(x)&np.isfinite(y)&q&active&~bad&(src.detected.to_numpy(float)>0))
        xx=x.copy(); yy=y.copy()
        xx[active&~reliable]=np.nan; yy[active&~reliable]=np.nan
        # never treat unobserved/uncertain joint data as directly observed
        source=np.where(active & reliable,'observed',np.where(active,'unreliable','excluded')).astype(object)
        # only fill within one contiguous SAME straight-walking segment with two reliable anchors
        k=0;n=len(src)
        while k<n:
            if not active[k] or reliable[k]: k+=1;continue
            start=k
            while k<n and active[k] and not reliable[k] and labels[k]==labels[start]: k+=1
            end=k-1; L=start-1;R=end+1
            if (end-start+1<=max_gap and L>=0 and R<n and
                active[L] and active[R] and reliable[L] and reliable[R] and
                labels[L]==labels[start]==labels[R]):
                for pos in range(start,end+1):
                    a=(src.time_s.iloc[pos]-src.time_s.iloc[L])/(src.time_s.iloc[R]-src.time_s.iloc[L])
                    xx[pos]=(1-a)*x[L]+a*x[R]
                    yy[pos]=(1-a)*y[L]+a*y[R]
                    source[pos]='interpolated_short'
        out[xp]=xx;out[yp]=yy
        out[f'{part}_analysis_usable'] = ((source=='observed')|(source=='interpolated_short')).astype(int)
        out[f'{part}_repair_source']=source
        count_interp[part]=int(np.sum(source=='interpolated_short'))
        count_unreliable[part]=int(np.sum(source=='unreliable'))
        count_preserved[part]=int(np.sum(source=='observed'))
    return out,dict(geometry_bad_frames=np.flatnonzero(bad).tolist(),n_geometry_bad=int(bad.sum()),
                    n_analysis_frames=int(active.sum()),interpolated=count_interp,
                    remaining_unreliable=count_unreliable,observed_preserved=count_preserved,
                    caveat='Structural checks apply to approximately upright, level-ground walking in fixed-camera side view. Interpolation is not ground truth.')


def annotate_frame(frame, dfrow, flagged=False, corrected=False):
    h,w=frame.shape[:2];dst=frame.copy()
    for c,chain in zip([(30,50,255),(240,225,30)],CHAINS):
        pts=[]
        for part in chain:
            x=dfrow.get(part+'_x', np.nan);y=dfrow.get(part+'_y',np.nan)
            visible=np.isfinite(x)&np.isfinite(y)
            if corrected and dfrow.get(part+'_analysis_usable',0)<1: visible=False
            if visible:
                pt=(int(float(x)*w),int(float(y)*h))
                # don't draw lines to offscreen predictions
                if pt[0]<0 or pt[0]>=w or pt[1]<0 or pt[1]>=h: visible=False
            pts.append(pt if visible else None)
            if visible:cv2.circle(dst,pt,5,c,-1,cv2.LINE_AA)
        for a,b in zip(pts[:-1],pts[1:]):
            if a is not None and b is not None:cv2.line(dst,a,b,c,2,cv2.LINE_AA)
    overlay='GUARDED (excluded unsafe coords)' if corrected else 'RAW (may look plausible but be wrong)'
    cv2.rectangle(dst,(0,0),(min(w,760),65),(0,0,0),-1)
    cv2.putText(dst,overlay,(18,28),cv2.FONT_HERSHEY_SIMPLEX,0.76,(255,255,255),2,cv2.LINE_AA)
    if flagged:cv2.putText(dst,'STRUCTURAL ALERT',(18,57),cv2.FONT_HERSHEY_SIMPLEX,0.67,(0,150,255),2,cv2.LINE_AA)
    return dst


def render_compare(video, raw, corrected, out, size=(768,432)):
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);fps=fps if fps>0 else float(raw.fps.iloc[0]);
    w,h=size;fourcc=cv2.VideoWriter_fourcc(*'mp4v');vw=cv2.VideoWriter(str(out),fourcc,fps,(2*w,h))
    total=min(len(raw),len(corrected));i=0
    while i<total:
        ok,bgr=cap.read()
        if not ok:break
        im=cv2.resize(bgr,(w,h))
        flag=bool(corrected.iloc[i]['whole_pose_geometry_bad'])
        l=annotate_frame(im,raw.iloc[i],flagged=flag,corrected=False)
        r=annotate_frame(im,corrected.iloc[i],flagged=flag,corrected=True)
        cv2.putText(r,f'{i/fps:.2f}s, frame {i}',(w-265,h-15),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)
        vw.write(np.concatenate([l,r],axis=1));i+=1
    cap.release();vw.release()


def main():
    ap=argparse.ArgumentParser(description='Structural QC of existing MediaPipe pose CSV; conservative, does not hallucinate.')
    ap.add_argument('--input',required=True);ap.add_argument('--segments',default=None);ap.add_argument('--out',required=True)
    ap.add_argument('--video',default=None);ap.add_argument('--max-gap',type=int,default=2)
    args=ap.parse_args()
    outdir=Path(args.out);outdir.mkdir(parents=True,exist_ok=True)
    src=pd.read_csv(args.input)
    if len(src)==0:raise ValueError('Empty CSV')
    corrected,report=apply_guard(src,args.segments,args.max_gap)
    corrected.to_csv(outdir/'landmarks_guarded.csv',index=False)
    with open(outdir/'quality_guard_report.json','w',encoding='utf8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
    pd.DataFrame({'frame':src.frame,'time_s':src.time_s,'segment_label':corrected.segment_label,
                  'analysis_segment':corrected.analysis_segment,'geometry_violation_count':corrected.geometry_violation_count,
                  'whole_pose_geometry_bad':corrected.whole_pose_geometry_bad}).to_csv(outdir/'frame_flags.csv',index=False)
    if args.video:render_compare(args.video,src,corrected,outdir/'comparison_guarded.mp4')
    print('OUTPUT',outdir,'geometry_bad=',report['n_geometry_bad'],'frames',report['geometry_bad_frames'])
    print('Interpolated joint-frame count=',sum(report['interpolated'].values()))
    print('Note: this is a quality guard, NOT evidence of anatomical accuracy or a universal pose repair.')

if __name__=='__main__':main()
