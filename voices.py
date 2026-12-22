import numpy as np, wave
from scipy.signal import resample_poly, butter, sosfilt
from kokoro_onnx import Kokoro
SR=48000; D='models/'
_k=None
def tts(v,s,sp=1.0,lang='es-419'):
    global _k
    _k=_k or Kokoro(D+'kokoro-v1.0.onnx',D+'voices-v1.0.bin')
    a,sr=_k.create(s,voice=v,speed=sp,lang=lang); return resample_poly(np.array(a,float),SR,sr)
def flt(x,fc,k): return sosfilt(butter(2,fc,k,fs=SR,output='sos'),x)
def trim(x):
    e=np.convolve(abs(x),np.ones(480)/480,'same'); i=np.where(e>.012*e.max())[0]; return x[max(0,i[0]-960):i[-1]+2400]
def f0(x):
    r=[]
    for i in range(0,len(x)-4096,2048):
        s=x[i:i+4096]*np.hanning(4096)
        if (s**2).mean()<1e-4: continue
        a=np.fft.irfft(abs(np.fft.rfft(s,8192))**2); k=np.argmax(a[120:900])+120
        if a[k]>.4*a[0]: r.append(SR/k)
    return np.median(r) if r else 0
def slow(x,r):
    n=int(len(x)*r); return np.interp(np.arange(n)/r,np.arange(len(x)),x)
def lion(x,r=1.27):                       # bigger throat: pitch and formants drop together, plus growl
    y=slow(x,r); t=np.arange(len(y))/SR
    env=np.convolve(abs(y),np.ones(1200)/1200,'same'); env/=env.max(); y=y/abs(y).max()
    p=f0(y)
    g=np.sin(2*np.pi*p/2*t+.6*np.sin(2*np.pi*3.1*t))
    y=y*(1+.35*g*np.clip(env*1.5,0,1))
    br=flt(np.random.default_rng(1).normal(size=len(y)),[90,520],'band')
    y=y+br*env*.16*(.6+.4*np.sin(2*np.pi*27*t))+.8*flt(y,170,'low')
    y=np.tanh(1.8*y/abs(y).max()); return y/abs(y).max()
def robot(x):
    t=np.arange(len(x))/SR; y=x/abs(x).max(); c=np.zeros_like(y)
    for d,g in((.0042,.55),(.0071,.38),(.0113,.26)): n=int(d*SR); c[n:]+=y[:-n]*g
    y=y+c; y=.7*y+.3*y*np.sin(2*np.pi*58*t)
    y=flt(y,[180,6800],'band'); y/=abs(y).max(); y=np.round(y*64)/64; return y
LINES=[('L',"Oye, robot. ¿Tú crees que yo soy real?",1.12),('R',"Negativo. Eres puro código.",1.0),
 ('L',"¿Código? ¿Y esta melena?",1.12),('R',"Seiscientos mil pelos. Los conté, uno por uno.",1.05),
 ('L',"Entonces péiname, que estoy en cámara.",1.12)]
def save(n,x):
    w=wave.open(n,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x,-1,1)*32000).astype('<i2').tobytes()); w.close()
if __name__=='__main__':
    for v in ('em_santa','em_alex','ef_dora'):
        x=trim(tts(v,LINES[0][1])); print(v,'f0',round(f0(x)),'dur',round(len(x)/SR,2))
    for i,(w,s,sp) in enumerate(LINES):
        x=trim(tts('em_santa' if w=='L' else 'em_alex',s,sp)); save(f'dry{i}.wav',x*.9/abs(x).max())
        y=lion(x) if w=='L' else robot(x); save(f'v{i}.wav',y*.9); print(i,w,round(len(y)/SR,2),'f0',round(f0(y)))
