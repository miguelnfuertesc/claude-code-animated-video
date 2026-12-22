"""Sunset savanna, painted in linear light and thrown out of focus with a real lens-disc blur. One plate per shot."""
import numpy as np, cv2, sys
W,H=1240,2080
def fbm(w,h,sx,sy,seed,o=5):
    r=np.random.default_rng(seed); out=np.zeros((h,w),np.float32); a=1
    for k in range(o):
        n=r.random((max(2,int(h/sy*2**k))+3,max(2,int(w/sx*2**k))+3)).astype(np.float32)
        out+=a*cv2.resize(n,(w,h),interpolation=cv2.INTER_CUBIC); a*=.5
    return out/(2-2**(1-o))
def disc(im,r):
    k=np.zeros((2*r+1,2*r+1),np.float32); yy,xx=np.mgrid[-r:r+1,-r:r+1]; k[xx**2+yy**2<=r*r]=1; k[(xx**2+yy**2<=r*r)&(xx**2+yy**2>(r*.86)**2)]=1.25
    return cv2.filter2D(im,-1,k/k.sum(),borderType=cv2.BORDER_REFLECT)
def tree(m,x,y,s,r):
    cv2.line(m,(int(x),int(y)),(int(x+s*.05),int(y-s*.62)),1,max(2,int(s*.055)))
    for d in (-.42,-.2,.22,.45): cv2.line(m,(int(x+s*.02),int(y-s*.36)),(int(x+s*d),int(y-s*.74)),1,max(1,int(s*.03)))
    for _ in range(70): cv2.ellipse(m,(int(x+r.normal()*s*.33),int(y-s*(.78+r.random()*.11))),(int(s*r.uniform(.06,.17)),int(s*r.uniform(.02,.05))),0,0,360,1,-1)
def plate(i,sun,hor,blur,seed,bright=1.0):
    r=np.random.default_rng(seed); y,x=np.mgrid[0:H,0:W].astype(np.float32); v=np.clip((hor-y)/hor,0,1)[...,None]
    z=np.array([.20,.27,.44],np.float32); m=np.array([.95,.50,.27],np.float32); h=np.array([1.75,.88,.34],np.float32)
    im=np.where(v>.35,m+(z-m)*np.clip((v-.35)/.65,0,1)**.8,h+(m-h)*(v/.35)**.8)
    d=np.hypot(x-sun[0],(y-sun[1]))[...,None]
    im=im+np.array([3.0,1.45,.48])*np.exp(-d/250)+np.array([1.0,.42,.12])*np.exp(-d/700)
    c=fbm(W,H,900,120,seed+1); c=np.clip((c-.50)*5,0,1)[...,None]*np.clip(v*4,0,1)*np.clip(1.4-v,0,1)
    im=im*(1-.5*c)+c*(np.array([1.7,.78,.42])*.55+np.array([2.0,1.0,.4])*np.exp(-d/500))
    im=im+np.array([26,15,6.5])*(d<54)
    haze=np.array([1.35,.70,.32],np.float32)
    for k,(amp,off,f,mixk) in enumerate(((95,70,520,.72),(60,28,330,.50))):   # hazy ridges
        rd=hor-off-amp*(fbm(W,1,f,1,seed+5+k)[0]-.35); msk=(y>rd[None,:])[...,None]
        im=np.where(msk,haze*mixk+np.array([.10,.06,.05])+.35*im*np.exp(-d/300)*.4,im)
    g=np.clip((y-hor)/(H-hor),0,1)[...,None]; tex=fbm(W,H,34,150,seed+9,4)[...,None]; t2=fbm(W,H,240,50,seed+11)[...,None]
    gr=(np.array([.92,.50,.17])*(1-g)**2.2+np.array([.23,.125,.045]))*(.30+1.25*tex*t2*2)
    gr=gr+np.array([1.5,.70,.2])*np.exp(-np.abs(x-sun[0])[...,None]/260)*(1-g)**5
    im=np.where((y>hor)[...,None],gr,im)
    far=np.zeros((H,W),np.uint8)
    for _ in range(9): tree(far,r.uniform(0,W),hor+r.uniform(2,16),r.uniform(60,150),r)
    im=np.where(far[...,None]>0,np.array([.20,.10,.05])+.12*haze,im)
    im=disc(im.astype(np.float32),max(3,int(blur*.7)))
    near=np.zeros((H,W),np.uint8)
    for tx,ts in ((.13,420),(.93,560)) if i%2==0 else ((.86,430),(.05,600)): tree(near,W*tx,hor+55,ts,r)
    n=disc(near.astype(np.float32),blur)[...,None]; im=im*(1-n)+n*np.array([.075,.036,.018])
    hl=np.zeros((H,W,3),np.float32)                                          # sunlit grass tips -> bokeh
    for _ in range(150):
        px,py=int(r.uniform(0,W)),int(hor+20+r.random()**1.6*(H-hor)*.8); s=r.uniform(.2,1)**2*np.exp(-abs(px-sun[0])/700)
        cv2.circle(hl,(px,py),3,tuple(float(q) for q in np.array([1.0,.52,.15])*s*150*(blur/22)**2/2.2),-1)
    im=im+disc(hl,int(blur*1.15))
    im=cv2.GaussianBlur(im.astype(np.float32),(0,0),2.2)*bright*.78; im=np.clip(im,0,None)*np.array([1.04,.96,.86],np.float32)
    im.astype('<f4').tofile(f'bg{i}.f32')
    p=im*.62; p=np.clip(p*(2.51*p+.03)/(p*(2.43*p+.59)+.14),0,1)**(1/2.2); cv2.imwrite(f'bg{i}.jpg',(p[...,::-1]*255).astype('u1'))
plate(0,(640,840),1190,15,3)
plate(1,(930,760),1180,26,14)
plate(2,(250,700),1250,28,25)
plate(3,(1010,900),1200,28,36)
plate(4,(330,620),1300,28,47)
