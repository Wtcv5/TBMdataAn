"""Synthetic checks for first-passage archive and support maturity accounting."""
import numpy as np
import pandas as pd
from g0_geometry_availability import episodes, availability


def main():
    d=pd.DataFrame({'time':pd.date_range('2024-01-02',periods=10,freq='20s'),
                    'position_candidate':np.arange(10.),'time_conflict':False,
                    'source_id':1,'F':1.,'T':2.,'v':3.})
    t=episodes(d,5).set_index('bin_id')
    s=episodes(d.assign(time=d.time-pd.Timedelta(days=1)),5).set_index('bin_id')
    q=availability(t,s,.8)
    assert t.loc[0,'bounded_crossing']
    assert t.loc[0,'completion_time']==d.time.iloc[5]
    assert t.loc[0,'active_rows']==5
    assert t.loc[1,'status']=='not_closed'
    assert q.loc[0,'source_archive_ready']
    assert q.loc[0,'mature_support_count']==0
    assert q.loc[1,'mature_support_count']==1
    broken=d.copy();broken.loc[5:,'time']+=pd.Timedelta(hours=1)
    assert not episodes(broken,5).set_index('bin_id').loc[0,'bounded_crossing']
    # A late revisit cannot modify a cell already closed at its first crossing.
    revisit=d.copy()
    revisit.loc[len(revisit)]=[pd.Timestamp('2024-01-03'),0.,False,1,1.,999.,3.]
    future=episodes(revisit,5).set_index('bin_id')
    assert future.loc[0,'active_rows']==t.loc[0,'active_rows']
    assert future.loc[0,'T_mean']==t.loc[0,'T_mean']
    # Source data arriving after the query must not become a ready archive.
    delayed=episodes(d.assign(time=d.time+pd.Timedelta(days=1)),5).set_index('bin_id')
    z=availability(t,delayed,.8)
    assert not z.source_archive_ready.any()
    assert (z.mature_support_count==0).all()
    print('PASS: crossing closure, unclosed cell, archive availability, support maturity, gap rejection, late revisit, future-source rejection')


if __name__=='__main__': main()
