import time, subprocess, statistics
P=["/sys/class/powercap/intel-rapl:0/energy_uj","/sys/class/powercap/intel-rapl:1/energy_uj"]
M=[int(open(p.replace("energy_uj","max_energy_range_uj")).read()) for p in P]
def rd(): return [int(open(p).read()) for p in P]
def window(dur, cores):
    procs=[subprocess.Popen(["taskset","-c",str(c),"./spin",str(dur+0.5)]) for c in cores]
    time.sleep(0.25); a=rd(); t0=time.time(); time.sleep(dur); b=rd(); t1=time.time()
    for p in procs: p.wait()
    return sum(((y-x)%m)/1e6 for x,y,m in zip(a,b,M))/(t1-t0)
base_cores=[52,53,54,55]   # package already awake (as with a serving engine's CPU threads)
b=[];s=[]
for k in range(4):
    b.append(window(8, base_cores)); s.append(window(8, base_cores+[50]))
b.append(window(8, base_cores))
d=[x-(y0+y1)/2 for x,y0,y1 in zip(s,b[:-1],b[1:])]
print("4 cores busy W:", [round(x,1) for x in b]); print("5 cores busy W:", [round(x,1) for x in s])
print("marginal W of one more polling core:", [round(x,2) for x in d], "mean", round(statistics.mean(d),2), "sd", round(statistics.stdev(d),2))
