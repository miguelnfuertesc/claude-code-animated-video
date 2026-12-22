"""Acting, lip sync and camera -> anim.bin (60 rows per second)."""
import numpy as np, wave, json
from scipy.ndimage import gaussian_filter1d as gf
R=60; START=[0.95,4.30,6.75,8.95,12.55]; CUT=[0,4.02,6.52,8.68,12.0]; END=16.4
WHO='LRLRL'
N=int((END+.2)*R); t=np.arange(N)/R
names='SHOT LION ROBOT CX CY CZ TX TY TZ FOV FOCUS APER LX LZ LYAW LP LY LR JAW LIP EY EP BL BR EAL EAR RX RZ RYAW RP RY RR REX REY RBL'.split()+[f'L{i}' for i in range(11)]+'SUNX SUNY SUNZ BGX BGY'.split()
A=np.zeros((N,len(names)),'f4'); C={n:i for i,n in enumerate(names)}
def rd(f):
    w=wave.open(f); return np.frombuffer(w.readframes(w.getnframes()),'<i2')/32768
def ss(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def bump(c,w): return np.exp(-((t-c)/w)**2)
def nz(seed,f,amp):
    r=np.random.default_rng(seed); k=int(N/R*f)+4; return amp*gf(np.interp(t*f,np.arange(k),r.uniform(-1,1,k)),R/f*.35)
jaw=np.zeros(N); leds=np.zeros((N,11)); dur=[]
for i,w in enumerate(WHO):
    x=rd(f'v{i}.wav'); dur.append(len(x)/48000); i0=int(START[i]*R)
    F=int(len(x)/800); 
    for k in range(F+1):
        s=x[max(0,k*800-1000):k*800+1000]
        if len(s)<200: continue
        S=abs(np.fft.rfft(s*np.hanning(len(s)),4096))/300; f=np.fft.rfftfreq(4096,1/48000)
        if w=='L':
            f1=S[(f>330)&(f<1100)].sum(); f0=S[(f>70)&(f<330)].sum(); jaw[i0+k]=min(1,(f1*1.25+f0*.25)/5.2)
        else:
            e=np.geomspace(150,5200,7); b=[min(1,(S[(f>=e[q])&(f<e[q+1])].sum()*[.35,.4,.5,.8,1.1,1.5][q])/1.6) for q in range(6)]
            for q in range(11): leds[i0+k,q]=b[abs(q-5)]
jaw=np.clip(gf(jaw,1.5)*1.12,0,1)**.85
for q in range(11):
    v=leds[:,q].copy()
    for k in range(1,N): v[k]=max(v[k],v[k-1]*.80)
    leds[:,q]=gf(v,.8)
def put(n,v): A[:,C[n]]=v
shot=np.zeros(N,int)
for i,c in enumerate(CUT): shot[t>=c-1e-6]=i
put('SHOT',shot)
blinkL=sum(bump(c,.065) for c in(.55,2.55,6.95,8.25,12.35)); blinkR=blinkL.copy()
wink=ss(15.02,15.14,t)*(1-ss(15.42,15.60,t)); blinkR=np.clip(blinkR+wink,0,1)
rb=sum(bump(c,.05) for c in(2.0,4.95,9.6,10.9))
talk=gf(jaw,6)
put('JAW',.004+.27*jaw+.05*bump(14.9,.3)); put('BL',np.clip(.21+blinkL*.8+.18*wink,0,1)); put('BR',np.clip(.21+blinkR*.8,0,1))
put('EAL',nz(1,1.2,.05)+.30*bump(4.0,.12)+.35*bump(7.0,.13)-.25*bump(12.25,.12)); put('EAR',nz(2,1.2,.05)+.22*bump(1.2,.12)+.3*bump(7.05,.13)+.35*bump(15.25,.10))
put('LX',np.where(shot==0,-1.22,-1.55)); put('LZ',0); put('RX',np.where(shot==0,1.28,1.55)); put('RZ',.35)
put('SUNX',.55); put('SUNY',.36); put('SUNZ',-.75); put('APER',.03)
hp=nz(3,.8,.045)+.07*talk; hy=nz(4,.6,.05); hr=nz(5,.6,.03)
LP=hp; LY=hy; LR=hr; LYAW=np.zeros(N); EY=nz(6,1.5,.035); EP=nz(7,1.5,.02)
RP=nz(8,.8,.02); RY=nz(9,.7,.03); RR=nz(10,.6,.02); RYAW=np.zeros(N); REX=nz(11,1.4,.06); REY=nz(12,1.2,.03)
def cam(i,p,q,tp,tq,fov,foc):
    m=shot==i; a=CUT[i]; b=(CUT+[END])[i+1]; u=((t[m]-a)/(b-a))[:,None]; P=np.array(p)*(1-u)+np.array(q)*u; T=np.array(tp)*(1-u)+np.array(tq)*u
    for k,n in enumerate(('CX','CY','CZ')): A[m,C[n]]=P[:,k]
    for k,n in enumerate(('TX','TY','TZ')): A[m,C[n]]=T[:,k]
    f=np.array(foc); A[m,C['FOV']]=fov[0]*(1-u[:,0])+fov[1]*u[:,0]; A[m,C['FOCUS']]=np.linalg.norm(P-f,axis=1)
    A[m,C['BGX']]=-12+24*u[:,0]; A[m,C['BGY']]=4-8*u[:,0]
for i in range(5):
    m=shot==i; A[m,C['LION']]=i in(0,2,4); A[m,C['ROBOT']]=i in(0,1,3)
s0=shot==0
LYAW[s0]=.62; LY[s0]+=.22; EY[s0]+=.04; LR[s0]+=.03; RYAW[s0]=-.62; RY[s0]-=.12
RP+=np.where(s0,.10*ss(1.0,1.5,t)-.03,0); RR+=np.where(s0,.14*ss(2.2,2.7,t),0)
cam(0,(0,.35,17.2),(0,.30,16.0),(.05,-.72,0),(.05,-.62,0),(29.5,29.0),(-.9,.1,1.0))
s1=shot==1
RYAW[s1]=-.42; RY[s1]+=-.10+.10*ss(5.0,5.4,t[s1]); RP[s1]+=.05-.10*bump(4.75,.22)[s1]; RR[s1]+=-.08+.20*ss(5.05,5.5,t[s1])
cam(1,(1.35,.25,11),(1.42,.22,10.2),(1.52,-.32,.3),(1.52,-.28,.3),(19.5,19.5),(1.5,.05,.85))
s2=shot==2
LYAW[s2]=.40; LY[s2]+=.12-.30*ss(7.5,7.95,t[s2]); LP[s2]+=-.03+.10*bump(6.95,.22)[s2]+.09*ss(7.4,7.8,t[s2]); LR[s2]+=.10*ss(7.5,8.0,t[s2]); EY[s2]+=.04
cam(2,(-1.75,.15,12),(-1.72,.18,11.2),(-1.42,-.34,0),(-1.42,-.28,0),(20.5,20.5),(-1.2,.2,1.0))
s3=shot==3
RYAW[s3]=-.30; RY[s3]+=-.12+.22*ss(10.1,10.5,t[s3]); RP[s3]+=.03+.10*ss(9.0,9.4,t[s3])*(1-ss(10.0,10.4,t[s3])); RR[s3]+=.06-.16*ss(10.1,10.6,t[s3])
cam(3,(1.1,-.05,9.6),(1.05,0,8.9),(1.50,-.15,.3),(1.50,-.10,.3),(18.5,18.5),(1.5,.05,.85))
s4=shot==4; tt=t[s4]
turn=ss(13.35,14.0,tt)
LYAW[s4]=.30; LY[s4]+=.28-.58*turn; LP[s4]+=.02-.10*bump(12.35,.3)[s4]+.10*ss(14.0,14.6,tt)-.05*bump(15.25,.25)[s4]; LR[s4]+=.05-.03*turn+.12*bump(15.3,.3)[s4]; EY[s4]=EY[s4]*.5+.16*(1-turn); EP[s4]=EP[s4]*.4-.05*ss(14.0,14.6,tt)
cam(4,(-1.6,.10,11.5),(-1.57,.20,9.9),(-1.22,-.36,0),(-1.60,-.22,0),(22.5,22.0),(-1.5,.2,1.0))
for n,v in(('LYAW',LYAW),('LP',LP),('LY',LY),('LR',LR),('EY',EY),('EP',EP),('RYAW',RYAW),('RP',RP),('RY',RY),('RR',RR),('REX',REX),('REY',REY),('RBL',np.clip(rb,0,1))): put(n,v)
for q in range(11): put(f'L{q}',leds[:,q])
A.tofile('anim.bin'); json.dump(dict(start=START,dur=dur,cut=CUT,end=END,who=WHO),open('t.json','w')); print(A.shape,[round(s+d,2) for s,d in zip(START,dur)])
