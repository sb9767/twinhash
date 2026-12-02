import time, subprocess, statistics
P=["/sys/class/powercap/intel-rapl:0/energy_uj","/sys/class/powercap/intel-rapl:1/energy_uj"]
M=[int(open(p.replace("energy_uj","max_energy_range_uj")).read()) for p in P]
def rd(): return [int(open(p).read()) for p in P]
def watts(dur, spin=False):
    proc = subprocess.Popen(["taskset","-c","50","./spin",str(dur)]) if spin else None
    a=rd(); t0=time.time(); time.sleep(dur); b=rd(); t1=time.time()
    if proc: proc.wait()
    return sum(((y-x)%m)/1e6 for x,y,m in zip(a,b,M))/(t1-t0)
idle=[];spin=[]
for k in range(4):
    idle.append(watts(8)); spin.append(watts(8, spin=True))
idle.append(watts(8))
print("idle W:", [round(x,1) for x in idle])
print("spin W:", [round(x,1) for x in spin])
d=[s-(i0+i1)/2 for s,i0,i1 in zip(spin, idle[:-1], idle[1:])]
print("delta per spin window (W):", [round(x,2) for x in d], "mean", round(statistics.mean(d),2), "sd", round(statistics.stdev(d),2))
