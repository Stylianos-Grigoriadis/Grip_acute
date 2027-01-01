"""Read the unfiltered force samples and sparse target events, in kg."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GROUPS = {'Sine':'Blocked', 'Pink':'Structured', 'White':'Random'}

def locate():
    roots = list(Path.home().glob('OneDrive*/My Files/PhD/Projects/Grip training older adults/Data'))
    if len(roots)!=1:
        raise ValueError('Specify --data pointing to the study Data folder')
    return roots[0]

def mvc_table(data):
    return pd.read_excel(data/'Signals/Participants.xlsx').loc[lambda d: d.ID.isin([p.name for p in (data/'Valid Data').iterdir()])].set_index('ID',verify_integrity=True).MVC

def read(data, table, participant, trial):
    folder = data/'Valid Data'/participant/'Grip data'
    df = pd.read_csv(folder/f'Training_{trial}.csv',skiprows=2)
    for a,b in [('Time','Performance'), ('ClosestSampleTime','Target')]:
        if (df[a].isna() != df[b].isna()).any():
            raise ValueError(f'Incomplete {a}/{b} pair')
    t,force = df[['Time','Performance']].dropna().to_numpy(float).T
    u,target = df[['ClosestSampleTime','Target']].dropna().to_numpy(float).T
    if not all(np.isfinite(v).all() for v in (t,force,u,target)):
        raise ValueError('Nonfinite recording')
    target,u = target[u>=0],u[u>=0]
    mvc = float(table.loc[participant])
    if not (0<mvc<np.inf and len(t)>1 and len(u)>1 and np.all(np.diff(t)>0) and np.all(np.diff(u)>0)):
        raise ValueError(f'Check MVC or timestamps for {participant} set {trial}')
    # Vectorized equivalent of Anestis nearest-sample alignment, earlier sample on ties.
    j = np.searchsorted(t,u).clip(1,len(t)-1)
    j -= (u-t[j-1]<=t[j]-u)
    events = pd.DataFrame(dict(ClosestSampleTime=u,Target_kg=target,Time=t[j],Performance_kg=force[j]))
    return t,force,u,target,mvc,events


