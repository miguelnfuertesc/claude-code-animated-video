"""Everything except the voices is synthesised: wind, crickets, grass, servos, growl, music."""
import numpy as np, wave, json
from scipy.signal import butter, sosfilt, fftconvolve
SR=48000; J=json.load(open('t.json')); END=J['end']; N=int(END*SR); rng=np.random.default_rng(8)
t=np.arange(N)/SR
flt=lambda x,fc,k,o=2: sosfilt(butter(o,fc,k,fs=SR,output='sos'),x)
def rd(f): w=wave.open(f); return np.frombuffer(w.readframes(w.getnframes()),'<i2')/32768
out=np.zeros((N,2)); wet=np.zeros((N,2)); mus=np.zeros((N,2))
def put(b,x,at,g=1,p=0):
    i=int(at*SR); x=x[:max(0,N-i)]; a=(p+1)*np.pi/4; b[i:i+len(x),0]+=x*g*np.cos(a)*1.414; b[i:i+len(x),1]+=x*g*np.sin(a)*1.414
rms=lambda x:np.sqrt((x**2).mean())
# voices
pan={'L':-.22,'R':.22}; vb=np.zeros(N)
for i,w in enumerate(J['who']):
    x=rd(f'v{i}.wav')
    if w=='R':                                   # keep consonants crisp through the metal effect
        d=rd(f'dry{i}.wav'); n=min(len(d),len(x)); x=x[:n]*.8+flt(d[:n],2600,'high')*1.5+d[:n]*.35
        if i==3: k=int(.34*SR); x[:k]+=flt(d[:k],3000,'high')*2.2
    e=np.convolve(abs(x),np.ones(2400)/2400,'same'); x=x/rms(x[e>.05*e.max()])*.16
    x=np.tanh(x*1.6)/1.6; p=pan[w] if i==0 else pan[w]*.35; put(out,x,J['start'][i],1.0,p); put(wet,x,J['start'][i],.10,p); k=int(J['start'][i]*SR); vb[k:k+len(x)]=1
# ambience
gu=.55+.3*np.sin(2*np.pi*.11*t+1)+.15*np.sin(2*np.pi*.27*t)
for c in(0,1):
    n=rng.normal(size=N); out[:,c]+=flt(n,[120,620],'band')*.020*gu+flt(rng.normal(size=N),[2200,7000],'band')*.0042*gu**2
for f,r,p,g in((4350,17.0,-.7,.0045),(4720,14.2,.75,.0038),(3900,21.0,.2,.0026)):
    ch=np.sin(2*np.pi*f*t)*np.clip(np.sin(2*np.pi*r*t),0,1)**2*(np.sin(2*np.pi*(.42+.07*p)*t+p*4)>-.25); ch=np.convolve(ch,np.ones(24)/24,'same'); put(out,ch,0,g,p); put(wet,ch,0,g*.6,-p)
for at,f0,p in((.35,2300,.6),(3.95,2750,-.6),(11.75,2500,.5)):   # distant bird
    for k in range(3): d=np.arange(int(.11*SR))/SR; put(wet,np.sin(2*np.pi*(f0*d+900*np.sin(np.pi*d/.11)*d))*np.sin(np.pi*d/.11)**2,at+k*.17,.022,p)
# robot servos on its head moves
def servo(d,a,b): x=np.arange(int(d*SR))/SR; u=x/d; f=a+(b-a)*np.sin(np.pi*u*.5); ph=2*np.pi*np.cumsum(f)/SR; return (np.sin(ph)+.5*np.sign(np.sin(ph*2.01))*.4+.25*np.sin(ph*3.98))*np.sin(np.pi*u)**.6
for at,d,a,b,p in((1.0,.45,240,420,.35),(2.2,.45,420,300,.35),(4.62,.26,300,460,0),(5.05,.45,460,310,0),(8.98,.36,260,430,0),(10.1,.5,430,280,0)):
    s=flt(servo(d,a,b),[300,5200],'band'); put(out,s,at,.013,p); put(wet,s,at,.012,p)
for at in(4.15,8.80): 
    for k,f in enumerate((1320,1760)): d=np.arange(int(.09*SR))/SR; put(out,np.sin(2*np.pi*f*d)*np.sin(np.pi*d/.09),at+k*.075-.02,.035,.05); put(wet,np.sin(2*np.pi*f*d)*np.sin(np.pi*d/.09),at+k*.075-.02,.03)
# low purr-growl before the lion's last line, and after the wink
def purr(d,f): x=np.arange(int(d*SR))/SR; p=np.clip(np.sin(2*np.pi*f*x+1.2*np.sin(2*np.pi*2.2*x)),0,1)**5; n=flt(rng.normal(size=len(x)),[70,420],'band'); return (n*p*3+.5*np.sin(2*np.pi*f*2*x)*p)*np.sin(np.pi*x/d)
put(out,purr(.75,25),11.95,.055,-.05); put(out,purr(.95,23),15.33,.060,0)
# music: warm pad + kalimba, D major pentatonic; stops for the punchline, answers the wink
f=lambda m:440*2**((m-69)/12)
def pad(ms,d):
    x=np.arange(int(d*SR))/SR; y=sum(np.sin(2*np.pi*f(m)*2**(c/1200)*x+m)+.35*np.sin(4*np.pi*f(m)*x+c) for m in ms for c in(-6,5)); return y*np.minimum(1,x/1.1)*np.minimum(1,(d-x)/1.2)/len(ms)
def kal(m,d=1.5): x=np.arange(int(d*SR))/SR; return (np.sin(2*np.pi*f(m)*x)+.35*np.sin(2*np.pi*f(m)*2.76*x)*np.exp(-x*16)+.2*np.sin(2*np.pi*f(m)*5.4*x)*np.exp(-x*40))*np.exp(-x*3.6)*np.minimum(1,x*500)
for at,ms in((0,[50,57,62,66]),(4.0,[47,54,62,66]),(8.0,[43,55,59,66])): put(mus,pad(ms,4.9),at,.017)
put(mus,pad([45,57,61,64],2.6),11.9,.013); put(mus,pad([50,57,62,66,69],1.75),14.75,.024)
pat=[74,69,78,76,74,81,78,69,71,74,78,76,74,71,66,69,67,71,74,79,78,74,71,69]
for k,m in enumerate(pat): put(mus,kal(m),.05+k*.5,.030 if k%4==0 else .021,.5*np.sin(k*1.7)); put(wet,kal(m),.05+k*.5,.018,-.5*np.sin(k*1.7))
for k,m in enumerate((74,78,81,86)): put(mus,kal(m,2),15.06+k*.085,.045,-.3+.2*k); put(wet,kal(m,2),15.06+k*.085,.03)
duck=1-.45*np.convolve(vb,np.ones(9600)/9600,'same'); mus*=duck[:,None]
ir=rng.normal(size=(int(1.4*SR),2))*np.exp(-np.arange(int(1.4*SR))/SR*4.6)[:,None]; ir=flt(ir.T,[250,4800],'band').T; ir/=np.sqrt((ir**2).sum(0))
m=out+mus+fftconvolve(wet,ir,axes=0)[:N]*.8
m*=(np.minimum(1,t/.25)*np.minimum(1,(END-t)/.5))[:,None]; m*=.85/abs(m).max()
w=wave.open('mix.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((m*32767).astype('<i2').tobytes()); w.close()
nov=vb<.5; print('voice rms',round(20*np.log10(rms(m[vb>.5])),1),'gaps rms',round(20*np.log10(rms(m[nov])),1))
