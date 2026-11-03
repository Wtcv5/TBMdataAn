"""Synthetic checks for guidance-layout classification, without raw data."""
import numpy as np
import pandas as pd
from g0_layout_probe import classify


def main():
    header=['before','roll','导向盾首里程','next','pre_x','导向盾首X',
            'head_y','head_z','导向盾中X','middle_y','middle_z','pre_ring','导向掘进环数']
    a=np.zeros((3,len(header)))
    a[0,2]=1010000
    a[0,5:8]=[515000,3350000,3700]
    a[0,8:11]=[515010,3350000,3700]
    a[0,12]=30
    a[1,1]=1010000
    a[1,4:7]=[515000,3350000,3700]
    a[1,7:10]=[515010,3350000,3700]
    a[1,11]=30
    d=pd.DataFrame(a,columns=header)
    mode,pos,xyz,ring,size=classify(d,header)
    assert list(mode)==['header','left_one','unresolved']
    assert np.all(pos[:2]==1010000) and np.isnan(pos[2])
    assert np.all(ring[:2]==30) and np.isnan(ring[2])
    assert np.allclose(xyz[0],xyz[1])
    assert np.allclose(size[:2],10)
    prefix=classify(d.iloc[:2],header)
    assert list(prefix[0])==list(mode[:2])
    changed=d.copy();changed.iloc[2]=999
    assert np.allclose(classify(changed,header)[1][:2],pos[:2])
    empty=pd.DataFrame({'time':[0,1]})
    m,p,*_=classify(empty,list(empty.columns))
    assert (m=='unresolved').all() and np.isnan(p).all()
    print('PASS: header/left layouts, head XYZ and ring recovery, invalid rejection, prefix independence, missing columns')


if __name__=='__main__': main()
