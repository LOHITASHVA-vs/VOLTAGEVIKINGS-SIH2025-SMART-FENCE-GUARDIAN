import numpy as np
import pandas as pd
import time
import json
from datetime import datetime

# config
SAMPLE_RATE = 10  # Hz
DURATION_MIN = 30

def base_normal(t):
    # returns V, I, L, vib_energy, ac_energy
    V = 700 + 10*np.sin(2*np.pi*(t/60))   # baseline fence voltage RMS (example)
    I = 0.8 + 0.05*np.sin(2*np.pi*(t/30))
    L = 0.01 + 0.005*np.random.randn()  # leakage baseline
    vib = 0.02 + 0.01*np.random.rand()
    ac = 0.01 + 0.005*np.random.rand()
    return V,I,L,vib,ac

def simulate_event(event_type, t0, length_s=3):
    # returns a list of (timestamp, features, label)
    samples = int(length_s * SAMPLE_RATE)
    out = []
    for i in range(samples):
        dt = i / SAMPLE_RATE
        if event_type == 'cut':
            # abrupt V drop, I->0, acoustic spike, vib spike
            V = 0 + 5*np.random.randn()
            I = 0 + 0.02*np.random.randn()
            L = 0.0 + 0.002*np.random.randn()
            vib = 1.0 * np.exp(-dt) + 0.1*np.random.randn()
            ac = 2.0 * np.exp(-dt*0.8) + 0.1*np.random.randn()
        elif event_type == 'ground':
            V = 300 + 30*np.random.randn()
            I = 0.9 + 0.1*np.random.randn()
            L = 0.8 + 0.1*np.random.randn()  # leakage spike
            vib = 0.05 + 0.03*np.random.randn()
            ac = 0.02 + 0.01*np.random.randn()
        elif event_type == 'brush':
            V,I,L,vib,ac = base_normal(t0+dt)
            vib += 0.3*np.sin(10*dt) + 0.05*np.random.randn()
            ac += 0.1*np.random.randn()
        else:
            V,I,L,vib,ac = base_normal(t0+dt)
        ts = datetime.utcnow().isoformat()
        out.append({'ts':ts,'V':float(V),'I':float(I),'L':float(L),'vib':float(vib),'ac':float(ac),'label':event_type})
    return out

def generate_dataset():
    rows = []
    t = 0
    # normal baseline
    for _ in range(2000):
        V,I,L,vib,ac = base_normal(t)
        rows.append({'ts':datetime.utcnow().isoformat(),'V':float(V),'I':float(I),'L':float(L),'vib':float(vib),'ac':float(ac),'label':'normal'})
        t += 1/SAMPLE_RATE
    # add events
    for _ in range(120):
        rows += simulate_event('cut', t, length_s=3)
        t += 3
    for _ in range(100):
        rows += simulate_event('ground', t, length_s=3)
        t += 3
    for _ in range(200):
        rows += simulate_event('brush', t, length_s=2)
        t += 2
    df = pd.DataFrame(rows)
    df.to_csv('synth_dataset.csv', index=False)
    print("Saved synth_dataset.csv rows:", len(df))

if __name__ == "__main__":
    generate_dataset()
