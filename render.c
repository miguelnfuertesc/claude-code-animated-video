// Tiny film renderer: SDF modelling -> meshes, individual hairs, volumetric hair shadows, accumulation AA/motion blur/DOF.
// gcc -O3 -march=native -ffast-math r.c -o r -lm      ./r anim.txt bgprefix f0 f1 step passes > raw rgb24
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
typedef struct{float x,y,z;}V;
#define V_(a,b,c) ((V){(a),(b),(c)})
static inline V add(V a,V b){return V_(a.x+b.x,a.y+b.y,a.z+b.z);} static inline V sub(V a,V b){return V_(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline V mul(V a,float s){return V_(a.x*s,a.y*s,a.z*s);} static inline V mulv(V a,V b){return V_(a.x*b.x,a.y*b.y,a.z*b.z);}
static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;} static inline V cross(V a,V b){return V_(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
static inline float len(V a){return sqrtf(dot(a,a));} static inline V nrm(V a){return mul(a,1.f/(len(a)+1e-9f));}
static inline V mixv(V a,V b,float t){return add(mul(a,1-t),mul(b,t));} static inline float mixf(float a,float b,float t){return a+(b-a)*t;}
static inline float cl(float x,float a,float b){return x<a?a:x>b?b:x;} static inline float ss(float a,float b,float x){x=cl((x-a)/(b-a),0,1);return x*x*(3-2*x);}
static inline float gau(float d2,float s){return expf(-d2/(s*s));}
static uint32_t rs=12345; static inline float rnd(){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return (rs>>8)*(1.f/16777216.f);}
static inline float h3(int x,int y,int z){uint32_t h=x*374761393u+y*668265263u+z*2147483647u*3u;h=(h^(h>>13))*1274126177u;h^=h>>16;return (h&0xffffff)/16777216.f;}
static float noise(V p){int x=floorf(p.x),y=floorf(p.y),z=floorf(p.z);float fx=p.x-x,fy=p.y-y,fz=p.z-z;fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);fz=fz*fz*(3-2*fz);
 #define L(a,b,t) ((a)+((b)-(a))*(t))
 return L(L(L(h3(x,y,z),h3(x+1,y,z),fx),L(h3(x,y+1,z),h3(x+1,y+1,z),fx),fy),L(L(h3(x,y,z+1),h3(x+1,y,z+1),fx),L(h3(x,y+1,z+1),h3(x+1,y+1,z+1),fx),fy),fz);}
static float fbm(V p){return .5f*noise(p)+.25f*noise(mul(p,2.03f))+.125f*noise(mul(p,4.1f))+.0625f*noise(mul(p,8.2f));}
// ---------- SDF toolkit
static inline float smin(float a,float b,float k){float h=fmaxf(k-fabsf(a-b),0)/k;return fminf(a,b)-h*h*k*.25f;} static inline float smax(float a,float b,float k){return -smin(-a,-b,k);}
static inline float ell(V p,V c,V r){V q=sub(p,c);V a=V_(q.x/r.x,q.y/r.y,q.z/r.z),b=V_(a.x/r.x,a.y/r.y,a.z/r.z);float k0=len(a),k1=len(b);return k0*(k0-1)/(k1+1e-6f);}
static inline float cap(V p,V a,V b,float ra,float rb){V pa=sub(p,a),ba=sub(b,a);float h=cl(dot(pa,ba)/dot(ba,ba),0,1);return len(sub(pa,mul(ba,h)))-mixf(ra,rb,h);}
static inline float rbox(V p,V c,V b,float r){V q=sub(p,c);q=V_(fabsf(q.x)-b.x+r,fabsf(q.y)-b.y+r,fabsf(q.z)-b.z+r);V m=V_(fmaxf(q.x,0),fmaxf(q.y,0),fmaxf(q.z,0));return len(m)+fminf(fmaxf(q.x,fmaxf(q.y,q.z)),0)-r;}
static inline float cyl(float r2,float h,float R,float H,float r){float a=r2-R+r,b=fabsf(h)-H+r;float x=fmaxf(a,0),y=fmaxf(b,0);return sqrtf(x*x+y*y)+fminf(fmaxf(a,b),0)-r;}
// ---------- lion anatomy (z = forward, y = up, x mirrored)
#define EYR .150f
static inline V bend(V p){p.y+=.27f*ss(.58f,1.38f,p.z);return p;}
static const V EYE={.350f,.262f,.632f};
static float eyeq(V p,float*ex,float*ey){float dx=fabsf(p.x)-.362f,dy=p.y-.258f;float c=.966f,s=.26f;float a=c*dx+s*dy,b=-s*dx+c*dy;if(ex){*ex=a;*ey=b;}b+= .9f*a*a;return sqrtf(a*a/(.138f*.138f)+b*b/(.078f*.078f));}
static float sdHead(V p){p=bend(p);V q=V_(fabsf(p.x),p.y,p.z);
 float d=ell(q,V_(0,.14,-.36),V_(.82,.66,.98));
 d=smin(d,ell(q,V_(0,.30,.28),V_(.50,.33,.48)),.28f);
 V b=V_(q.x*.86f,q.y,q.z); d=smin(d,cap(b,V_(0,.25,.52),V_(0,-.035,1.30),.275f,.185f),.18f);
 d=smin(d,ell(q,V_(0,-.17,.80),V_(.42,.31,.58)),.18f);
 d=smin(d,ell(q,V_(.162,-.235,1.19),V_(.228,.220,.31)),.10f);
 d=smin(d,ell(q,V_(.47,-.08,.22),V_(.36,.42,.50)),.26f);
 d=smin(d,ell(q,V_(.37,.415,.62),V_(.21,.080,.20)),.12f);       // brow
 d=smin(d,ell(q,V_(.40,.10,.66),V_(.20,.09,.17)),.12f);         // lower lid / cheekbone
 d=smax(d,-(sqrtf(q.x*q.x+0)+fabsf(q.z-1.50f)*.35f-.022f+fmaxf(0,q.y+.08f)*2),.05f); // philtrum
 float ex,ey;float e=eyeq(p,&ex,&ey);
 float carve=(e-1.0f)*.085f; carve=fmaxf(carve,.45f-q.z); d=smax(d,-carve,.035f);
 float cav=ell(q,V_(0,-.44,.92),V_(.25,.13,.52)); d=smax(d,-cav,.03f);
 return d;}
static float sdJaw(V p){p=bend(p);V q=V_(fabsf(p.x),p.y,p.z);
 float d=ell(q,V_(0,-.56,.70),V_(.30,.17,.60)); d=smin(d,ell(q,V_(0,-.555,1.16),V_(.19,.155,.185)),.12f);
 d=smin(d,ell(q,V_(.36,-.40,.12),V_(.26,.32,.42)),.2f);
 float cav=ell(q,V_(0,-.38,.86),V_(.17,.10,.40)); return smax(d,-cav,.04f);}
static float sdNose(V p){p=bend(p);V q=V_(fabsf(p.x),p.y,p.z);
 float d=ell(q,V_(.085,.025,1.445),V_(.125,.085,.115)); d=smin(d,ell(q,V_(0,-.055,1.475),V_(.075,.085,.085)),.07f); d=smin(d,ell(q,V_(0,.05,1.42),V_(.14,.075,.13)),.06f);
 float n=ell(q,V_(.098,.005,1.560),V_(.042,.034,.075)); n=fminf(n,cap(q,V_(.12,-.01,1.53),V_(.19,.035,1.47),.018f,.008f)); d=smax(d,-n,.025f);
 d=smax(d,-(q.x*1.f+fabsf(q.z-1.57f)*.5f-.010f+fmaxf(0,q.y-.0f)),.02f); return d;}
static float sdEar(V p){ // local: base at origin, y up, z = opening
 float o=ell(p,V_(0,.17,0),V_(.27,.30,.135)); float i=ell(p,V_(0,.20,.11),V_(.205,.235,.14)); float d=smax(o,-i,.05f); return smin(d,ell(p,V_(0,-.05,-.03),V_(.22,.16,.14)),.1f);}
static float sdBody(V p){V q=V_(fabsf(p.x),p.y,p.z);
 float d=cap(q,V_(0,-.15,-.65),V_(0,-1.7,-1.35),.72f,.95f); d=smin(d,ell(q,V_(0,-2.5,-1.1),V_(1.10,1.5,1.1)),.5f);
 d=smin(d,ell(q,V_(.62,-3.3,-.95),V_(.50,1.5,.62)),.4f); d=smin(d,ell(q,V_(0,-1.95,-3.0),V_(1.05,1.05,2.2)),.5f); return d;}
static float sdTongue(V p){p=bend(p);V q=V_(fabsf(p.x),p.y,p.z);float d=ell(q,V_(0,-.455,.80),V_(.15,.055,.42));return smax(d,-(q.x-.006f+fmaxf(0,-.42f-q.y)),.03f);}
static float cone(V p,V a,V b,float r){return cap(p,a,b,r,.008f);}
static float sdTeethU(V p){p=bend(p);V q=V_(fabsf(p.x),p.y,p.z);float d=cone(q,V_(.160,-.30,1.25),V_(.156,-.500,1.270),.040f);for(int i=0;i<3;i++)d=fminf(d,cone(q,V_(.022+i*.040,-.36,1.335-i*.012),V_(.022+i*.040,-.392-i*.006,1.34-i*.012),.019f));
 for(int i=0;i<3;i++)d=fminf(d,cone(q,V_(.225,-.36,1.02-i*.14),V_(.22,-.46,1.02-i*.14),.05f));return d;}
static float sdTeethD(V p){p=bend(p);V q=V_(fabsf(p.x),p.y,p.z);float d=cone(q,V_(.112,-.48,1.255),V_(.120,-.365,1.275),.032f);for(int i=0;i<3;i++)d=fminf(d,cone(q,V_(.018+i*.032,-.48,1.28-i*.008),V_(.018+i*.032,-.445,1.285-i*.008),.016f));return d;}
// ---------- robot
static float rShell(V p){float d=rbox(p,V_(0,0,0),V_(.74,.54,.50),.17f);V q=V_(fabsf(p.x),p.y,p.z);
 float g=fmaxf(fabsf(q.z+.08f)-.009f,-(d+.03f));d=fmaxf(d,-g); g=fmaxf(fmaxf(fabsf(q.x-.30f)-.008f,-(d+.03f)),q.z+.08f);d=fmaxf(d,-g);
 d=smax(d,-rbox(p,V_(0,.0,.52),V_(.615,.375,.085),.10f),.02f);
 d=fminf(d,rbox(p,V_(0,.545,-.24),V_(.26,.035,.17),.03f));
 return d;}
static float rVisor(V p){return rbox(p,V_(0,0,.405),V_(.60,.36,.05),.045f);}
static float rBolts(V p){V q=V_(fabsf(p.x),fabsf(p.y),p.z);float d=len(sub(q,V_(.675,.455,.40)))-.030f;d=fminf(d,len(sub(q,V_(.72,.36,-.2)))-.034f);d=fminf(d,len(sub(q,V_(.72,.36,-.38)))-.034f);d=fminf(d,len(sub(V_(q.x,p.y,p.z),V_(.21,.575,-.12)))-.02f);return d;}
static float rRing(V p){V q=V_(fabsf(p.x)-.265f,p.y-.055f,p.z-.475f);float r=sqrtf(q.x*q.x+q.y*q.y);float d=fmaxf(cyl(r,q.z,.185f,.055f,.016f),-(r-.135f));d=fmaxf(d,-fmaxf(fabsf(r-.165f)-.005f,-(q.z-.045f)));return d;}
static float rGlow(V p){V q=V_(fabsf(p.x)-.265f,p.y-.055f,p.z-.470f);float r=sqrtf(q.x*q.x+q.y*q.y);return fmaxf(cyl(r,q.z,.134f,.030f,.008f),-(r-.112f));}
static float rLens(V p){V q=V_(fabsf(p.x)-.265f,p.y-.055f,p.z-.36f);return fmaxf(len(q)-.165f,-(q.z-.02f));}
static float rPods(V p){V q=V_(fabsf(p.x)-.79f,p.y,p.z+.02f);float r=sqrtf(q.y*q.y+q.z*q.z);float d=cyl(r,q.x,.235f,.075f,.025f);d=fminf(d,cyl(r,q.x-.08f,.15f,.04f,.015f));d=fmaxf(d,-fmaxf(fabsf(r-.19f)-.008f,-(q.x-.055f)));
 V a=V_(p.x-.80f,p.y,p.z+.02f);d=fminf(d,cap(p,V_(.83,.12,-.02),V_(.86,.86,-.06),.018f,.011f));return d;}
static float rTip(V p){return len(sub(p,V_(.862,.90,-.063)))-.042f;}
static float rNeck(V p){float r=sqrtf(p.x*p.x+p.z*p.z);return (cyl(r,p.y+.72f,.215f+.028f*sinf(p.y*62),.30f,.02f))*.6f;}
static float rTorso(V p){V q=V_(fabsf(p.x),p.y,p.z);float d=rbox(p,V_(0,-1.80,-.05),V_(.98,.86,.58),.24f);d=smin(d,cyl(sqrtf(p.x*p.x+p.z*p.z),p.y+.98f,.36f,.09f,.03f),.04f);
 d=fminf(d,cyl(sqrtf(p.x*p.x+p.z*p.z),p.y+3.2f,.42f,.7f,.05f));float g=fmaxf(fabsf(rbox(p,V_(0,-1.70,.45),V_(.56,.40,.3),.10f))-.008f,-(d+.03f));d=fmaxf(d,-g);
 for(int i=0;i<4;i++)d=fmaxf(d,-rbox(q,V_(0,-1.52-i*.085,.55),V_(.26,.020,.10),.018f));return d;}
static float rJoint(V p){V q=V_(fabsf(p.x),p.y,p.z);float d=len(sub(q,V_(1.10,-1.42,-.05)))-.25f;d=fminf(d,cyl(sqrtf(p.x*p.x+p.z*p.z),p.y+.885f,.31f,.03f,.012f));V b=V_(fabsf(p.x),-1.70f+fabsf(p.y+1.70f),p.z);d=fminf(d,len(sub(b,V_(.47,-1.385,.53)))-.028f);return d;}
static float rArm(V p){V q=V_(fabsf(p.x),p.y,p.z);return cap(q,V_(1.17,-1.55,-.05),V_(1.28,-2.6,0),.20f,.18f);}
static float sBar(V p){return rbox(p,V_(0,0,0),V_(.017,.5,.012),.008f);}
// ---------- meshes via surface nets
typedef struct{V lo;float h;int nx,ny,nz;float*d;}Vol;
static float vols(Vol*g,V p){float x=(p.x-g->lo.x)/g->h,y=(p.y-g->lo.y)/g->h,z=(p.z-g->lo.z)/g->h;if(x<0||y<0||z<0||x>=g->nx-1||y>=g->ny-1||z>=g->nz-1)return 1;int i=x,j=y,k=z;x-=i;y-=j;z-=k;
 #define D(a,b,c) g->d[((k+c)*g->ny+(j+b))*g->nx+i+a]
 return L(L(L(D(0,0,0),D(1,0,0),x),L(D(0,1,0),D(1,1,0),x),y),L(L(D(0,0,1),D(1,0,1),x),L(D(0,1,1),D(1,1,1),x),y),z);}
enum{SKIN,NOSE,EYEB,LID,MOUTH,TOOTH,PAINT,RUBBER,METAL,VISOR,GLOW,LENS,TIP,BAR,ORANGE};
enum{P_HEAD,P_JAW,P_EARL,P_EARR,P_BODY,P_EYEL,P_EYER,P_LIDL,P_LIDR,P_LLIDL,P_LLIDR,P_RH,P_RB,P_BAR0,P_GRASS=P_BAR0+11,NP};
typedef struct{int nv,nt,mat,part;V*p,*n;float*ao,*ed,*sh;int*t;Vol v;V*c0,*c1,*wn,*wp;float (*f)(V);}Mesh;
static Mesh M[64];static int nM;
static V grad(float(*f)(V),V p,float e){return nrm(V_(f(V_(p.x+e,p.y,p.z))-f(V_(p.x-e,p.y,p.z)),f(V_(p.x,p.y+e,p.z))-f(V_(p.x,p.y-e,p.z)),f(V_(p.x,p.y,p.z+e))-f(V_(p.x,p.y,p.z-e))));}
static void aomesh(Mesh*m,float R){for(int i=0;i<m->nv;i++){V p=m->p[i],n=m->n[i];float o=0;float w=0;for(int k=1;k<=5;k++){float h=R*k/5;float d=m->f(add(p,mul(n,h)));float ww=1.f/k;o+=ww*cl((h-d)/h,0,1);w+=ww;}m->ao[i]=1-o/w; float e=0;e=m->f(sub(p,mul(n,.035f)))+.035f;m->ed[i]=cl(e/.012f,0,1);}}
static Mesh* alloc(int nv,int nt){Mesh*m=&M[nM++];m->nv=nv;m->nt=nt;m->p=malloc(nv*sizeof(V));m->n=malloc(nv*sizeof(V));m->c0=malloc(nv*sizeof(V));m->c1=malloc(nv*sizeof(V));m->wn=malloc(nv*sizeof(V));m->wp=malloc(nv*sizeof(V));m->ao=malloc(nv*4);m->ed=calloc(nv,4);m->sh=calloc(nv,4);m->t=malloc(nt*12);return m;}
static Mesh* build(float(*f)(V),V lo,V hi,float h,int mat,int part,float aoR){
 int nx=(hi.x-lo.x)/h+2,ny=(hi.y-lo.y)/h+2,nz=(hi.z-lo.z)/h+2;float*d=malloc(4l*nx*ny*nz);
 for(int k=0;k<nz;k++)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++)d[(k*ny+j)*nx+i]=f(V_(lo.x+i*h,lo.y+j*h,lo.z+k*h));
 int*id=malloc(4l*nx*ny*nz);memset(id,-1,4l*nx*ny*nz);int nv=0,cv=1<<16;V*P=malloc(cv*sizeof(V));
 for(int k=0;k<nz-1;k++)for(int j=0;j<ny-1;j++)for(int i=0;i<nx-1;i++){int o=(k*ny+j)*nx+i;int a[8]={o,o+1,o+nx,o+nx+1,o+nx*ny,o+nx*ny+1,o+nx*ny+nx,o+nx*ny+nx+1};int m=0;for(int q=0;q<8;q++)m|=(d[a[q]]<0)<<q;if(m==0||m==255)continue;
  V s=V_(0,0,0);int c=0;static const int E[12][2]={{0,1},{2,3},{4,5},{6,7},{0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7}};
  for(int e=0;e<12;e++){int u=E[e][0],v=E[e][1];if(((m>>u)&1)==((m>>v)&1))continue;float t=d[a[u]]/(d[a[u]]-d[a[v]]);s=add(s,V_(mixf(u&1,v&1,t),mixf((u>>1)&1,(v>>1)&1,t),mixf(u>>2,v>>2,t)));c++;}
  if(nv==cv){cv*=2;P=realloc(P,cv*sizeof(V));}V p=V_(lo.x+h*(i+s.x/c),lo.y+h*(j+s.y/c),lo.z+h*(k+s.z/c));id[o]=nv;P[nv++]=p;}
 int nt=0,ct=1<<17;int*T=malloc(ct*12);
 for(int k=1;k<nz-1;k++)for(int j=1;j<ny-1;j++)for(int i=1;i<nx-1;i++){int o=(k*ny+j)*nx+i;int st[3]={1,nx,nx*ny};for(int ax=0;ax<3;ax++){int s0=d[o]<0,s1=d[o+st[ax]]<0;if(s0==s1)continue;int u=st[(ax+1)%3],v=st[(ax+2)%3];int q[4]={id[o-u-v],id[o-v],id[o],id[o-u]};if(q[0]<0||q[1]<0||q[2]<0||q[3]<0)continue;if(nt+2>ct){ct*=2;T=realloc(T,ct*12);}
   int A[6]={0,1,2,0,2,3};for(int w=0;w<6;w++)T[nt*3+w]=q[A[w]];nt+=2;}}
 Mesh*m=alloc(nv,nt);memcpy(m->t,T,nt*12);m->f=f;m->mat=mat;m->part=part;m->v=(Vol){lo,h,nx,ny,nz,d};
 for(int i=0;i<nv;i++){V p=P[i];V g=grad(f,p,.004f);for(int q=0;q<2;q++){float e=f(p);e=cl(e,-h,h);p=sub(p,mul(g,e*.8f));}m->p[i]=p;m->n[i]=grad(f,p,.006f);}
 aomesh(m,aoR);free(P);free(T);free(id);return m;}
static void patch(int part,int mat,float r,float a0,float a1){ // lid: part of a sphere turning around x
 int A=24,B=36;Mesh*m=alloc((A+1)*(B+1),A*B*2);m->mat=mat;m->part=part;for(int i=0;i<=A;i++)for(int j=0;j<=B;j++){float a=mixf(a0,a1,(float)i/A),b=(j/(float)B-.5f)*3.0f;V n=V_(sinf(b),cosf(b)*sinf(a),cosf(b)*cosf(a));int q=i*(B+1)+j;m->n[q]=n;m->p[q]=mul(n,r+.012f*(i==0));m->ao[q]=1;m->ed[q]=(float)i/A;}
 int t=0;for(int i=0;i<A;i++)for(int j=0;j<B;j++){int q=i*(B+1)+j;int T[6]={q,q+1,q+B+2,q,q+B+2,q+B+1};memcpy(m->t+t*3,T,24);t+=2;}}
static void sphere(int part,int mat,float r){int A=48,B=64;Mesh*m=alloc((A+1)*(B+1),A*B*2);m->mat=mat;m->part=part;for(int i=0;i<=A;i++)for(int j=0;j<=B;j++){float a=M_PI*i/A,b=2*M_PI*j/B;V n=V_(sinf(a)*cosf(b),sinf(a)*sinf(b),cosf(a));int q=i*(B+1)+j;m->n[q]=n;m->p[q]=mul(n,r*(1+.025f*ss(.80f,1.f,n.z)));m->ao[q]=1;}
 int t=0;for(int i=0;i<A;i++)for(int j=0;j<B;j++){int q=i*(B+1)+j;int T[6]={q,q+1,q+B+2,q,q+B+2,q+B+1};memcpy(m->t+t*3,T,24);t+=2;}}
// ---------- coat: colour, length per region (head space)
static const V TAW={.47f,.275f,.125f},CRM={.80f,.68f,.51f},DRK={.030f,.018f,.012f},GLD={.50f,.265f,.090f},BRN={.115f,.050f,.022f},RUS={.30f,.125f,.042f};
static float maneMask(V p){float a=fabsf(p.x);float edge=.02f+.30f*ss(.42f,.80f,p.y)*ss(.75f,.2f,a)+.34f*ss(.05f,-.40f,p.y);edge+=.06f*(noise(mul(p,6))-.5f);float s=ss(edge+.06f,edge-.10f,p.z);return s;}
static V coat(V p,float*ln,float*dens){float ex,ey,e=eyeq(p,&ex,&ey);p=bend(p);float ax=fabsf(p.x);V c=TAW;float n=fbm(mul(p,3.2f));c=mul(c,.80f+.5f*n);
 c=mixv(c,V_(.33,.175,.075),.55f*ss(.25f,.9f,p.z)*gau(ax*ax,.17f)*ss(-.1f,.2f,p.y));                 // darker nose bridge
 c=mixv(c,V_(.36,.19,.08),.5f*ss(.40f,.7f,p.y));
 float str=.5f+.5f*sinf(ax*46+3*n);c=mul(c,1-.22f*str*ss(.42f,.7f,p.y)*ss(.2f,.5f,p.z));
 float cm=0;cm=fmaxf(cm,ss(.02f,-.14f,p.y-.12f*ss(.1f,.3f,ax))*ss(.80f,1.02f,p.z)*ss(.05f,.12f,ax+fmaxf(0,-p.y-.1f)));cm=fmaxf(cm,.85f*gau((ax-.36f)*(ax-.36f)*.7f+(p.y-.075f)*(p.y-.075f)*2.2f,.12f)*(p.z>.4f));
 cm=fmaxf(cm,.75f*gau((ax-.30f)*(ax-.30f)*.8f+(p.y-.43f)*(p.y-.43f)*3.f,.10f)*(p.z>.4f)); cm=fmaxf(cm,.55f*ss(-.15f,-.45f,p.y));cm=fmaxf(cm,ss(-.42f,-.52f,p.y));
 c=mixv(c,CRM,cl(cm,0,1));
 float rim=ss(1.62f,1.12f,e)*(p.z>.4f); float tx=ax-.235f+.55f*(p.y-.17f)*-.35f; float tear=ss(.045f,.012f,fabsf(tx-.0f+.12f*(.18f-p.y)))*ss(.23f,.19f,p.y)*ss(-.06f,.10f,p.y)*(p.z>.6f)*.42f; c=mixv(c,DRK,fmaxf(rim,tear));
 if(p.z>1.0f&&p.y<-.06f&&p.y>-.40f&&ax>.08f){float ro=(p.y+.10f)/-.062f;float rr=roundf(ro);float cx=(ax-.10f-.02f*rr)/.058f+ (p.z-1.2f)*-3.f*0;float rc=roundf(cx);float dd=(ro-rr)*(ro-rr)*.0038f+(cx-rc)*(cx-rc)*.0034f;if(rr>=0&&rr<=4)c=mixv(c,DRK,.75f*ss(.00032f,.00010f,dd));}
 c=mixv(c,DRK,.85f*ss(.045f,.01f,fabsf(p.y+.455f+.10f*(p.z>1.f?0:(1.f-p.z)*.4f)))*ss(.6f,.9f,p.z)*(p.y>-.47f)); // dark lip line
 float l=mixf(.105f,.030f,ss(.15f,.95f,p.z));l=mixf(l,.30f,ss(.42f,.0f,p.z)*ss(.15f,-.25f,p.y));l=mixf(l,.17f,ss(.35f,.05f,p.z)*ss(.0f,.3f,p.y));l=mixf(l,.045f,ss(-.05f,-.2f,p.y)*ss(.9f,1.1f,p.z));if(p.z>.4f)l*=mixf(.42f,1,ss(1.05f,2.2f,e));l=mixf(l,.12f,ss(-.52f,-.66f,p.y)*ss(.5f,.9f,p.z));
 float d=1;if(e<1.10f&&p.z>.4f)d=0;*ln=l;*dens=d;return c;}
// ---------- hair storage
typedef struct{int o;unsigned char n,part,off;float w,wind,sd;V nn;}Strand;static V curN;
static Strand*S;static int nS,cS;static V*HP,*H0,*H1,*HW,*HC;static float*HR;static V*HA;static int nH,cH;
static int newS(int n,int part,float w,float wind){if(nS==cS){cS=cS?cS*2:1<<18;S=realloc(S,cS*sizeof(Strand));}while(nH+n>cH){cH=cH?cH*2:1<<21;HP=realloc(HP,cH*sizeof(V));HA=realloc(HA,cH*sizeof(V));}S[nS]=(Strand){nH,n,part,0,w,wind,rnd(),curN};nH+=n;return nS++;}
static V tang(V d,V n){return sub(d,mul(n,dot(d,n)));}
static V rv(){return V_(rnd()-.5f,rnd()-.5f,rnd()-.5f);}
typedef struct{V p,n;}Root;
static Root* sample(Mesh*m,int N){float*c=malloc(4l*(m->nt+1));c[0]=0;for(int i=0;i<m->nt;i++){V a=m->p[m->t[i*3]],b=m->p[m->t[i*3+1]],d=m->p[m->t[i*3+2]];c[i+1]=c[i]+len(cross(sub(b,a),sub(d,a)));}
 Root*r=malloc(N*sizeof(Root));for(int i=0;i<N;i++){float u=rnd()*c[m->nt];int lo=0,hi=m->nt;while(hi-lo>1){int k=(lo+hi)/2;if(c[k]<=u)lo=k;else hi=k;}float a=sqrtf(rnd()),b=rnd();int*t=m->t+lo*3;float w0=1-a,w1=a*(1-b),w2=a*b;
  #define BL(f) add(add(mul(m->f[t[0]],w0),mul(m->f[t[1]],w1)),mul(m->f[t[2]],w2))
  r[i].p=BL(p);r[i].n=nrm(BL(n));}free(c);return r;}
static int inner(Mesh*m,V p,V n){p=bend(p); // mouth lining, no fur there
 if(m->part==P_HEAD)return n.y<-.25f&&p.y<-.30f&&fabsf(p.x)<.27f&&p.z>.35f&&p.z<1.42f&&ell(V_(fabsf(p.x),p.y,p.z),V_(0,-.44,.92),V_(.27,.15,.54))<.02f;
 if(m->part==P_JAW)return n.y>.2f&&p.y>-.60f&&fabsf(p.x)<.22f&&p.z>.35f&&p.z<1.30f&&ell(V_(fabsf(p.x),p.y,p.z),V_(0,-.38,.86),V_(.185,.115,.42))<.02f;return 0;}
static void shortFur(Mesh*m,int N,float wid){Root*r=sample(m,N);for(int i=0;i<N;i++){V p=r[i].p,n=r[i].n;float l,d;V c=coat(p,&l,&d);
  if(m->part==P_HEAD){if(sdNose(p)<.012f)continue;if(maneMask(p)>rnd()*1.4f+.2f)continue;}if(inner(m,p,n)||d<rnd())continue; if(m->part==P_JAW&&maneMask(p)>.85f)continue;
  V f=nrm(sub(p,V_(0,-.20,1.66)));V t=nrm(tang(f,n));if(bend(p).y<-.5f&&p.z>.5f)t=nrm(tang(add(t,V_(0,-1.4,-.2)),n)); V cn=rv();
  float nz=noise(add(mul(p,9),V_(7,3,1)))-.5f;V side=cross(n,t);t=nrm(add(t,mul(side,nz*.9f)));
  l*=.65f+.7f*rnd();int K=l>.06f?6:4;curN=n;int s=newS(K,m->part,wid*(.75f+.5f*rnd()),.02f);V*q=HP+S[s].o,*a=HA+S[s].o;V dir=nrm(add(add(mul(n,.46f),t),mul(cn,.42f)));V x=sub(p,mul(n,.004f));float v=.72f+.55f*rnd();
  float tip=(rnd()<.18f)?.35f:1.25f;
  for(int k=0;k<K;k++){float u=(float)k/(K-1);q[k]=x;V cc=mul(c,v*mixf(.62f,tip,u*u));a[k]=cc;x=add(x,mul(dir,l/(K-1)));dir=nrm(add(dir,mul(sub(t,mul(n,.22f)),.9f/(K-1))));}}
 free(r);}
static void earFur(Mesh*m,int N,float wid){Root*r=sample(m,N);for(int i=0;i<N;i++){V p=r[i].p,n=r[i].n;int in=n.z>.25f&&p.z>-.03f&&len(V_(p.x/.21f,(p.y-.2f)/.24f,0))<1.02f;float l=in?.16f+.12f*rnd():.055f+.03f*rnd();if(in&&rnd()<.45f)continue;V c=in?mixv(CRM,TAW,.35f+.4f*rnd()):mixv(TAW,DRK,ss(.05f,-.10f,p.z)*.85f);
  V t=in?nrm(add(V_(p.x>0?-.6:.6,.25,1.0),mul(rv(),.5f))):nrm(tang(V_(p.x*1.5f,1,.1),n));int K=in?8:5;curN=n;int s=newS(K,m->part,wid*(.8f+.5f*rnd()),in?.05f:.02f);V*q=HP+S[s].o,*a=HA+S[s].o;V d=nrm(add(add(mul(n,in?.5f:.55f),t),mul(rv(),.4f)));V x=p;float v=.75f+.5f*rnd();
  for(int k=0;k<K;k++){float u=(float)k/(K-1);q[k]=x;a[k]=mul(c,v*mixf(.5f,1.15f,u));x=add(x,mul(d,l/(K-1)));d=nrm(add(d,mul(t,.5f/(K-1))));}}free(r);}
typedef struct{V p,n;V q[16];float l;}Guide;
static void maneDir(V p,V n,int part,V*d,float*l,V*c){ // p in head space for both
 float top=ss(.35f,1.0f,p.y),low=ss(-.35f,-1.6f,p.y),bk=ss(-.3f,-1.4f,p.z);float ax=fabsf(p.x);
 *d=nrm(add(mul(n,1.0f),V_(p.x*.55f,.34f*top-.45f*(1-top)-.75f*low,mixf(.28f,-.35f,bk)-.25f*top)));
 *l=mixf(.86f,.62f,top);*l=mixf(*l,1.25f,low);*l*=mixf(1,.8f,bk); float edge=ss(-.35f,.08f,p.z)*(part==P_HEAD);*l*=mixf(1,.46f,edge);
 float n1=fbm(add(mul(p,1.6f),V_(5,1,9)));V a=mixv(GLD,RUS,cl(n1*1.7f-.35f,0,1));a=mixv(a,BRN,cl(low*.75f+bk*.7f+.45f*ss(.5f,.75f,n1)+.25f*top*(1-edge),0,.93f));a=mixv(a,V_(.56,.33,.135),edge*.75f);*c=a;}
static void mane(Mesh*m,int N,float wid,int NG){Root*r=sample(m,N*3);Root*g0=sample(m,NG*3);Guide*G=malloc(NG*3*sizeof(Guide));int ng=0;const int K=16;
 #define OK(R) ((m->part==P_HEAD)?(maneMask((R).p)>.5f&&len(sub(V_(fabsf((R).p.x),(R).p.y,(R).p.z),V_(.70,.66,.05)))>.27f):((R).p.y>-3.1f&&(R).p.z>-2.1f&&!((R).p.y>.2f&&(R).p.z>-.4f)&&sdHead((R).p)>.02f))
 for(int i=0;i<NG*3&&ng<NG;i++){if(!OK(g0[i]))continue;Guide*g=G+ng++;g->p=g0[i].p;g->n=g0[i].n;V d,c;float l;maneDir(g->p,g->n,m->part,&d,&l,&c);l*=.75f+.5f*rnd();g->l=l;d=nrm(add(d,mul(rv(),.75f)));V x=g->p;float ph=rnd()*6.3f,fr=5+4*rnd(),am=.35f+.5f*rnd();V sd=nrm(cross(d,V_(.2,1,.3)));
  for(int k=0;k<K;k++){g->q[k]=x;float u=(float)k/(K-1);V dd=add(d,mul(sd,am*sinf(ph+fr*u)*u*.6f));x=add(x,mul(nrm(dd),l/(K-1)));d=nrm(add(d,V_(g->n.x*.5f/(K-1),-(2.15f)*(.35f+u)/(K-1)*1.25f,-.35f*g->n.y/(K-1))));}}
 int made=0;for(int i=0;i<N*3&&made<N;i++){if(!OK(r[i]))continue;made++;V p=r[i].p,n=r[i].n;float bd=1e9f;int bi=0;for(int j=0;j<ng;j++){V e=sub(G[j].p,p);float q=dot(e,e);if(q<bd){bd=q;bi=j;}}Guide*g=G+bi;
  V d,c;float l;maneDir(p,n,m->part,&d,&l,&c);float ls=.72f+.42f*rnd();int fly=rnd()<.05f;curN=n;int s=newS(K,m->part,wid*(.7f+.6f*rnd()),1.f);V*q=HP+S[s].o,*a=HA+S[s].o;V off=sub(p,g->p);V jit=mul(rv(),.09f+(fly?.22f:0));float ph=rnd()*6.3f,fr=8+9*rnd();float v=.65f+.75f*rnd();V cj=c;if(rnd()<.12f)cj=mul(c,1.6f);if(rnd()<.10f)cj=mixv(c,BRN,.6f);float cj2=noise(mul(g->p,37));cj=mul(cj,.75f+.5f*cj2);
  for(int k=0;k<K;k++){float u=(float)k/(K-1)*ls;float fk=u*(K-1);int k0=fk;if(k0>K-2)k0=K-2;V gx=mixv(g->q[k0],g->q[k0+1],fk-k0);float spread=mixf(1.f,.34f+(fly?.6f:0),ss(0,.85f,u));V x=add(add(gx,mul(off,spread)),mul(jit,u*1.2f));x=add(x,mul(V_(sinf(ph+fr*u),cosf(ph*1.3f+fr*u),sinf(ph*.7f+fr*.8f*u)),.016f*ss(0,.3f,u)));q[k]=x;a[k]=mul(cj,v*mixf(.55f,1.22f,u));}}
 free(r);free(g0);free(G);}
static void bodyFur(Mesh*m,int N,float wid){Root*r=sample(m,N);for(int i=0;i<N;i++){V p=r[i].p,n=r[i].n;if(p.z>-1.2f&&p.y>-2.6f)continue;V c=mixv(TAW,CRM,.15f);V t=nrm(tang(V_(0,-.7,-1),n));float l=.09f+.05f*rnd();curN=n;int s=newS(4,m->part,wid*1.6f,.02f);V*q=HP+S[s].o,*a=HA+S[s].o;V d=nrm(add(add(mul(n,.5f),t),mul(rv(),.35f)));V x=p;float v=.75f+.5f*rnd();for(int k=0;k<4;k++){q[k]=x;a[k]=mul(c,v*(.6f+.2f*k));x=add(x,mul(d,l/3));}}free(r);}
static void whiskers(){for(int sd=-1;sd<=1;sd+=2)for(int r=0;r<4;r++)for(int c=0;c<4;c++){V p=V_(sd*(.13f+.05f*c+.01f*r),-.38f-.055f*r,1.62f);for(int k=0;k<60;k++){float d=sdHead(p);p.z-=d*.6f;}if(p.z<.9f)continue;V n=grad(sdHead,p,.01f);V d=nrm(add(mul(n,.55f),V_(sd*1.25f,.10f-.16f*r+.1f*(rnd()-.5f),-.05f-.12f*c)));float l=.55f+.45f*rnd()+.08f*c;curN=n;int s=newS(16,P_HEAD,.0040f,.10f);V*q=HP+S[s].o,*a=HA+S[s].o;V x=p;for(int k=0;k<16;k++){q[k]=x;a[k]=V_(.66,.60,.52);x=add(x,mul(d,l/15));d=nrm(add(d,V_(0,-.028f,-.028f)));}}
 for(int sd=-1;sd<=1;sd+=2)for(int c=0;c<5;c++){V p=V_(sd*(.30f+.04f*c),.45f,1.2f);for(int k=0;k<60;k++)p.z-=sdHead(p)*.6f;V d=nrm(V_(sd*.5f,.9f,.65f)),n=d;curN=n;int s=newS(10,P_HEAD,.0022f,.05f);V*q=HP+S[s].o,*a=HA+S[s].o;V x=p;float l=.28f+.1f*rnd();for(int k=0;k<10;k++){q[k]=x;a[k]=V_(.8,.74,.62);x=add(x,mul(d,l/9));d=nrm(add(d,V_(sd*.04f,-.05f,-.09f)));}}}
static int gr0;static void grass(int N){gr0=nS;for(int i=0;i<N;i++){float z=mixf(-3.2f,3.4f,powf(rnd(),.8f));V p=V_((rnd()-.5f)*9.5f,-4.6f,z);float l=1.35f+1.05f*rnd()+.35f*sinf(p.x*2.1f+z)-.10f*fmaxf(0,z);V n=V_(0,1,0);int s=newS(9,P_GRASS,.010f+.013f*rnd(),.55f);curN=n;V*q=HP+S[s].o,*a=HA+S[s].o;V d=nrm(V_((rnd()-.5f)*.5f-.12f,1,(rnd()-.5f)*.4f)),x=p,bn=V_((rnd()-.62f)*.9f,-.25f,(rnd()-.5f)*.5f);V c=mixv(V_(.30,.19,.065),V_(.13,.10,.035),rnd());float v=.6f+.7f*rnd();for(int k=0;k<9;k++){float u=k/8.f;q[k]=x;a[k]=mul(c,v*mixf(.35f,1.25f,u));x=add(x,mul(d,l/8));d=nrm(add(d,mul(bn,.16f*u)));}}}
// ---------- rigid transforms
typedef struct{V x,y,z,t;}X;static V ap(X*m,V p){return add(add(add(mul(m->x,p.x),mul(m->y,p.y)),mul(m->z,p.z)),m->t);}static V ad(X*m,V p){return add(add(mul(m->x,p.x),mul(m->y,p.y)),mul(m->z,p.z));}
static X mm(X a,X b){X r;r.x=ad(&a,b.x);r.y=ad(&a,b.y);r.z=ad(&a,b.z);r.t=ap(&a,b.t);return r;}
static X I(){return(X){V_(1,0,0),V_(0,1,0),V_(0,0,1),V_(0,0,0)};}static X T(V t){X m=I();m.t=t;return m;}
static X RX(float a){float c=cosf(a),s=sinf(a);X m=I();m.y=V_(0,c,s);m.z=V_(0,-s,c);return m;}static X RY(float a){float c=cosf(a),s=sinf(a);X m=I();m.x=V_(c,0,-s);m.z=V_(s,0,c);return m;}static X RZ(float a){float c=cosf(a),s=sinf(a);X m=I();m.x=V_(c,s,0);m.y=V_(-s,c,0);return m;}
static V inv(X*m,V p){p=sub(p,m->t);return V_(dot(p,m->x),dot(p,m->y),dot(p,m->z));}
static X about(V c,X r){return mm(T(c),mm(r,T(mul(c,-1))));}
// ---------- animation table (60 rows/s)
enum{A_SHOT,A_LION,A_ROBOT,CX,CY,CZ,TX,TY,TZ,FOV,FOCUS,APER,LX,LZ,LYAW,LP,LY,LR,JAW,LIP,EY,EP,BL,BR,EAL,EAR_,RX_,RZ_,RYAW,RP,RY_,RR,REX,REY,A_RBL,RL0,SUNX=RL0+11,SUNY,SUNZ,BGX,BGY,NA};
static float*A;static int nA;static void anim(float t,float*o){float f=t*60;if(f<0)f=0;int i=f;if(i>nA-2)i=nA-2;f-=i;f=cl(f,0,1);float*a=A+i*NA,*b=a+NA;if(a[0]!=b[0])b=a;for(int k=0;k<NA;k++)o[k]=mixf(a[k],b[k],f);}
static void pose(float*a,X*P){P[P_GRASS]=I();X w=mm(T(V_(a[LX],0,a[LZ])),RY(a[LYAW]));P[P_BODY]=w;V nk=V_(0,-.25,-.6);X h=mm(w,about(nk,mm(RY(a[LY]),mm(RX(-a[LP]),RZ(a[LR])))));P[P_HEAD]=h;P[P_JAW]=mm(h,about(V_(0,-.22,.02),RX(a[JAW])));
 P[P_EARL]=mm(h,mm(T(V_(-.70,.56,-.06)),mm(RZ(.62f+a[EAL]),mm(RY(-.35f-a[EAL]),RX(-.12f)))));P[P_EARR]=mm(h,mm(T(V_(.70,.56,-.06)),mm(RZ(-.62f-a[EAR_]),mm(RY(.35f+a[EAR_]),RX(-.12f)))));
 for(int s=0;s<2;s++){float sg=s?1:-1;X e=mm(h,T(V_(sg*EYE.x,EYE.y,EYE.z)));P[P_EYEL+s]=mm(e,mm(RY(a[EY]),RX(-a[EP])));X k=mm(e,mm(RY(sg*.22f),RZ(sg*.30f)));float b=s?a[BR]:a[BL];P[P_LIDL+s]=mm(k,RX(b*1.02f+a[EP]*-.35f*(1-b)));P[P_LLIDL+s]=mm(k,RX(-b*.18f));}
 X rb=mm(T(V_(a[RX_],0,a[RZ_])),RY(a[RYAW]));P[P_RB]=rb;X rh=mm(rb,about(V_(0,-.62,0),mm(RY(a[RY_]),mm(RX(-a[RP]),RZ(a[RR])))));P[P_RH]=rh;for(int i=0;i<11;i++){X s=I();s.y.y=.02f+.16f*a[RL0+i];s.t=V_((i-5)*.052f,-.225f,.462f);P[P_BAR0+i]=mm(rh,s);}}
// ---------- light & environment
static V SUN,KEY;static const V SUNC={5.6f,3.15f,1.35f},KEYC={1.75f,1.28f,.88f};
static V env(V d,float r){float y=d.y;V z=V_(.16,.24,.46),h=V_(1.55,.80,.34),g=V_(.16,.095,.045);V c=mixv(h,z,ss(-.05f-r*.4f,.62f+r*.5f,y));float s=fmaxf(0,dot(d,SUN));float w=.02f+r*r*.9f;c=add(c,mul(V_(5,2.7,1.0),expf(-(1-s)/w)*fminf(1.f,.12f/(w))));c=add(c,mul(V_(.9,.42,.14),powf(s,4)));
 if(r<.5f){float b=.05f*(noise(V_(atan2f(d.x,d.z)*7,3,0))-.3f)+.04f;c=mixv(c,V_(.05,.03,.02),(1-r*2)*ss(b+.03f,b,y)*ss(-.12f,-.02f,y)*.8f);} c=mixv(c,g,ss(.02f+r*.45f,-.06f-r*.35f,y));
 float k=fmaxf(0,dot(d,KEY));c=add(c,mul(V_(1.5,1.15,.85),ss(.90f-r*.8f,.95f+r*.05f,k)*(1-r*.6f)));return c;}
// ---------- hair density volume
#define GN 104
#define GS (GN*GN*GN)
static float *gd,*gs,*gk,*ga,*gt;static V glo;static float gh;
static inline float gsamp(float*g,V p){float x=(p.x-glo.x)/gh,y=(p.y-glo.y)/gh,z=(p.z-glo.z)/gh;if(x<0||y<0||z<0||x>=GN-1||y>=GN-1||z>=GN-1)return 1;int i=x,j=y,k=z;x-=i;y-=j;z-=k;float*q=g+(k*GN+j)*GN+i;return L(L(L(q[0],q[1],x),L(q[GN],q[GN+1],x),y),L(L(q[GN*GN],q[GN*GN+1],x),L(q[GN*GN+GN],q[GN*GN+GN+1],x),y),z);}
static void sweep(float*o,V l,float k){float ax=fabsf(l.x),ay=fabsf(l.y),az=fabsf(l.z);int m=ax>=ay&&ax>=az?0:ay>=az?1:2;float lm=m==0?l.x:m==1?l.y:l.z;V st=mul(l,1/fabsf(lm));float ds=len(st)*gh;int st3[3]={1,GN,GN*GN};int u=(m+1)%3,v=(m+2)%3;float su=u==0?st.x:u==1?st.y:st.z,sv=v==0?st.x:v==1?st.y:st.z;int dir=lm>0?1:-1;
 int s0=dir>0?GN-1:0;for(int s=0;s<GN;s++){int c=s0-dir*s;for(int b=0;b<GN;b++)for(int a=0;a<GN;a++){int o0=c*st3[m]+a*st3[u]+b*st3[v];float T0=1;if(s){float fa=a+su,fb=b+sv;int ia=floorf(fa),ib=floorf(fb);if(ia>=0&&ib>=0&&ia<GN-1&&ib<GN-1){fa-=ia;fb-=ib;int q=(c+dir)*st3[m]+ia*st3[u]+ib*st3[v];
   #define TT(q) (o[q])
   T0=L(L(TT(q),TT(q+st3[u]),fa),L(TT(q+st3[v]),TT(q+st3[u]+st3[v]),fa),fb);}}
   o[o0]=T0*gt[o0];}}}
static void setdens(float k){for(int i=0;i<GS;i++)gt[i]=expf(-gd[i]*k);}
// ---------- frame
#define W 1080
#define H 1920
static float zb[W*H],cb[W*H][3],acc[W*H][3];static int tb[W*H];static short mb[W*H];static float ba[W*H][2];
static float*BG[8];static int BW=1240,BH=2080;
static V aces(V c){c=mul(c,.62f);V r;float*i=&c.x,*o=&r.x;for(int k=0;k<3;k++){float x=i[k];o[k]=cl((x*(2.51f*x+.03f))/(x*(2.43f*x+.59f)+.14f),0,1);}return r;}
static V CP;static float RBL,GLINT;static float ledv[11];
static V shade(Mesh*m,int t,float b1,float b2){int*q=m->t+t*3;float b0=1-b1-b2;
 #define AT(f) add(add(mul(m->f[q[0]],b0),mul(m->f[q[1]],b1)),mul(m->f[q[2]],b2))
 V p=AT(p),n=nrm(AT(wn)),wp=AT(wp);float ao=m->ao[q[0]]*b0+m->ao[q[1]]*b1+m->ao[q[2]]*b2,ed=m->ed[q[0]]*b0+m->ed[q[1]]*b1+m->ed[q[2]]*b2;V v=nrm(sub(CP,wp));if(dot(n,v)<0&&m->mat==LID)n=mul(n,-1);
 V alb=V_(.3,.3,.3);float rough=.6f,F0=.04f,metal=0,cc=0;V em=V_(0,0,0);float Ts=1,Tk=1,Ta=1;int robot=m->mat>=PAINT;
 if(!robot){V o=add(wp,mul(n,.05f));Ts=gsamp(gs,o);Tk=gsamp(gk,o);Ta=gsamp(ga,o);}
 float nv=fmaxf(0,dot(n,v));
 switch(m->mat){
 case SKIN:{float l,d;V c=m->part==P_HEAD||m->part==P_JAW?coat(p,&l,&d):m->part==P_BODY?mul(BRN,.7f):V_(.25,.14,.09);if((m->part==P_HEAD||m->part==P_JAW)&&inner(m,p,m->n[q[0]])){c=V_(.20,.050,.042);rough=.3f;ao*=.35f;}else {c=mul(c,.5f);if(m->part<=P_JAW&&maneMask(p)>.5f)c=mul(BRN,.5f);if(m->part==P_HEAD&&p.z>1.2f)c=mixv(V_(.045,.024,.019),c,ss(.012f,.040f,sdNose(p)));if(m->part==P_HEAD&&eyeq(p,0,0)<1.5f&&p.z>.4f){c=DRK;rough=.28f;}}alb=c;break;}
 case NOSE:{float k=fbm(mul(p,46));alb=mul(V_(.060,.031,.026),.7f+.8f*k);alb=mixv(alb,V_(.115,.055,.045),.5f*ss(-.02f,.05f,p.y));rough=.50f+.22f*k;n=nrm(add(n,mul(V_(noise(mul(p,90))-.5f,noise(add(mul(p,90),V_(9,9,9)))-.5f,0),.42f)));float hole=ell(V_(fabsf(p.x),p.y,p.z),V_(.098,.005,1.560),V_(.046,.038,.08));alb=mul(alb,mixf(.06f,1,ss(-.01f,.012f,hole)));ao*=mixf(.12f,1,ss(-.02f,.015f,hole));break;}
 case EYEB:{V d=nrm(p);float r=acosf(cl(d.z,-1,1)),an=atan2f(d.y,d.x);float R=.98f,pu=.30f;float f=noise(V_(an*9,r*5,1))*.6f+noise(V_(an*26,r*9,4))*.4f;V ir=mixv(V_(.60,.30,.045),V_(.26,.095,.014),ss(.35f,.72f,r+.2f*(f-.5f)));ir=mixv(V_(.80,.52,.12),ir,ss(.26f,.44f,r+.1f*f));ir=mul(ir,.65f+.75f*f);ir=mul(ir,mixf(1,.12f,ss(R-.12f,R,r)));alb=r<R?ir:V_(.045,.024,.015);alb=mixv(alb,V_(.045,.024,.015),ss(R-.02f,R+.04f,r));alb=mul(alb,ss(pu-.02f,pu+.025f,r)*.997f+.003f);
   float sh=ss(.10f,-.055f,p.y*0+dot(sub(wp,V_(0,0,0)),V_(0,0,0)));(void)sh;float up=dot(n,V_(0,1,0));ao=mixf(1,.32f,ss(.15f,.62f,up));alb=mul(alb,ao*1.15f);V hl=nrm(add(KEY,v));cc=1;rough=.04f;ao=mixf(ao,1,.4f);float g=powf(fmaxf(0,dot(n,hl)),900);em=mul(V_(1.0,.92,.8),g*9);
   float back=fmaxf(0,dot(nrm(V_(d.x,d.y,0)),V_(-KEY.x*.7f,-.6f,0)));if(r<R)em=add(em,mul(ir,back*.55f*ss(pu,R,r)*Tk));break;}
 case LID:{alb=mixv(DRK,mul(TAW,1.05f),ss(.10f,.24f,ed));float k=noise(V_(p.x*160,ed*14,m->part));alb=mul(alb,.6f+.7f*k);rough=.85f;F0=.012f;break;}
 case MOUTH:alb=V_(.42,.13,.11);rough=.28f;ao*=.55f;n=nrm(add(n,mul(V_(noise(mul(p,80))-.5f,0,noise(mul(p,83))-.5f),.5f)));break;
 case TOOTH:alb=mixv(V_(.72,.62,.44),V_(.42,.28,.14),ss(-.40f,-.35f,p.y)*0);rough=.22f;break;
 case PAINT:case ORANGE:{float n1=fbm(mul(p,5)),n2=fbm(add(mul(p,24),V_(3,1,2))),n3=noise(V_(p.x*8+p.y*3,p.y*70+p.x*9,p.z*8));V c=V_(.035,.20,.20);if(m->mat==PAINT&&p.y>-1&&fabsf(p.y-.0f)<2&&p.x<-.30f&&p.x>-.44f&&p.z>-.08f*0-.6f&&p.y>.3f)c=V_(.75,.36,.05);
   if(m->part==P_RB&&fabsf(p.x)>.60f&&fabsf(p.x)<.72f)c=V_(.72,.34,.05);
   float wear=ss(.42f,.62f,ed*.85f+(n2-.45f)*1.5f-.05f);wear=fmaxf(wear,ss(.70f,.76f,n2+.10f*n1));float scr=ss(.90f,.94f,n3)*ss(.5f,.62f,n1);c=mul(c,.75f+.6f*n1);alb=mixv(c,V_(.30,.25,.21),fmaxf(wear,scr*.7f));metal=fmaxf(wear,scr*.6f)*.9f;rough=mixf(.34f+.30f*n1,.42f,wear);
   float dirt=cl((1-ao)*1.6f+.55f*ss(.45f,.65f,n1)*ss(.2f,-.5f,p.y),0,1);alb=mixv(alb,V_(.17,.095,.045),dirt*.62f);rough=mixf(rough,.85f,dirt*.8f);metal*=1-dirt*.7f;float rust=ss(.52f,.60f,n2)*ss(.25f,.9f,wear+dirt*.4f);alb=mixv(alb,V_(.22,.07,.02),rust*.7f);cc=(1-wear)*(1-dirt)*.6f;
   n=nrm(add(n,mul(V_(n2-.47f,noise(mul(p,30))-.5f,noise(mul(p,31))-.5f),.07f)));break;}
 case RUBBER:alb=V_(.028,.026,.025);rough=.55f;break;
 case METAL:{float n1=fbm(mul(p,14));alb=mul(V_(.50,.45,.40),.55f+.7f*n1);metal=1;rough=.22f+.35f*n1;float d=cl((1-ao)*1.4f,0,1);alb=mixv(alb,V_(.10,.055,.03),d*.7f);metal*=1-d*.6f;break;}
 case VISOR:{alb=V_(.006,.007,.008);rough=.07f+.10f*ss(.45f,.7f,fbm(mul(p,7)));F0=.022f;break;}
 case GLOW:em=mul(V_(1.0,3.6,3.9),RBL*(1.15f));alb=V_(.02,.05,.05);break;
 case TIP:em=mul(V_(5.5,1.6,.25),.35f+.65f*GLINT);alb=V_(.2,.05,.02);break;
 case BAR:em=mul(V_(1.0,3.6,3.9),(.35f+.9f*ledv[m->part-P_BAR0]));break;
 case LENS:{V c=V_(p.x>0?.265f:-.265f,.055,.36);V d=nrm(sub(p,c));V e=nrm(V_(ledv[9]*0+GLINT*0,0,1));(void)e;extern float REXv,REYv;V ax=nrm(V_(REXv,REYv,1));float r=acosf(cl(dot(d,ax),-1,1));alb=V_(.004,.006,.008);float ap=.23f+.02f*GLINT;float ringv=ss(ap,ap+.03f,r)*ss(.62f,.50f,r);em=mul(V_(.10,.75,.85),RBL*ringv*(.55f+.45f*sinf(atan2f(d.y,d.x)*12))*.55f);em=add(em,mul(V_(.5,2.6,2.9),RBL*ss(.10f,.05f,r)*1.2f));rough=.03f;F0=.07f;break;}
 }
 float sunsh=Ts,keysh=Tk;if(robot){sunsh=1;keysh=1;float a=ao;for(int k=0;k<1;k++)sunsh=ss(.10f,.55f,a);
   sunsh*=m->sh[q[0]]*b0+m->sh[q[1]]*b1+m->sh[q[2]]*b2;}
 V sp=mixv(V_(F0,F0,F0),alb,metal),df=mul(alb,1-metal);float a2=rough*rough;a2*=a2;
 float ns=dot(n,SUN),nk=dot(n,KEY);float wr=robot?0:.15f;V c=V_(0,0,0);
 c=add(c,mul(mulv(df,SUNC),cl((ns+wr)/(1+wr),0,1)*sunsh));c=add(c,mul(mulv(df,KEYC),cl((nk+wr)/(1+wr),0,1)*keysh));
 V am=env(nrm(add(n,V_(0,.15,0))),1.f);c=add(c,mulv(df,mul(am,.62f*ao*Ta)));
 float fr=powf(1-nv,5);V F=add(sp,mul(V_(1,1,1),(1-rough*.7f)*fr*(1-fmaxf(sp.x,sp.y))*.8f));V R=sub(mul(n,2*dot(n,v)),v);float so=cl(ao*ao*1.2f,0,1)*mixf(.35f,1,Ta);if(robot)so=cl(ao*1.3f-.2f,0,1);
 c=add(c,mulv(F,mul(env(R,rough),so)));
 for(int k=0;k<2;k++){V Lx=k?KEY:SUN,lc=k?mul(KEYC,.7f):SUNC;float nl=cl(k?nk:ns,0,1),shd=k?keysh:sunsh;V hh=nrm(add(Lx,v));float nh=fmaxf(0,dot(n,hh));float dd=nh*nh*(a2-1)+1;float D_=a2/(3.14f*dd*dd+1e-7f);D_=fminf(D_,60);float vis=.25f/((nl*(1-rough*.5f)+rough*.5f)*(nv*(1-rough*.5f)+rough*.5f)+.02f);c=add(c,mul(mulv(F,lc),D_*vis*nl*shd));}
 if(cc>0){float f=.04f+.96f*fr*.8f;V e=env(R,.05f);if(m->mat==EYEB)e=mul(e,.55f*ao);c=add(mul(c,1-f*cc),mul(e,f*cc*so));}
 return add(c,em);}
float REXv,REYv;static X Pcur[NP];static float KX;
float robShadow(V p,V wp,int part){ // short march through the robot's own volumes
 static Mesh*sh,*to,*nk,*pd;if(!sh)for(int i=0;i<nM;i++){if(M[i].f==rShell)sh=M+i;if(M[i].f==rTorso)to=M+i;if(M[i].f==rNeck)nk=M+i;if(M[i].f==rPods)pd=M+i;}
 V lh=V_(dot(SUN,Pcur[P_RH].x),dot(SUN,Pcur[P_RH].y),dot(SUN,Pcur[P_RH].z)),lb=V_(dot(SUN,Pcur[P_RB].x),dot(SUN,Pcur[P_RB].y),dot(SUN,Pcur[P_RB].z));V ph=inv(&Pcur[P_RH],wp),pb=inv(&Pcur[P_RB],wp);float r=1;for(float t=.05f;t<1.8f;t*=1.25f){float d=vols(&sh->v,add(ph,mul(lh,t)));d=fminf(d,vols(&pd->v,add(ph,mul(lh,t))));d=fminf(d,vols(&to->v,add(pb,mul(lb,t))));r=fminf(r,.5f+9*d/t);if(r<=0)return 0;}return cl(r,0,1);}
static void rasterMesh(Mesh*m,int mi,float u,float F,float jx,float jy,float lx,float ly,float fd){static V*sc;static int cap_;if(cap_<m->nv){cap_=m->nv;sc=realloc(sc,cap_*sizeof(V));}
 for(int i=0;i<m->nv;i++){V c=mixv(m->c0[i],m->c1[i],u);float iz=1/fmaxf(c.z,.1f);float k=iz-1/fd;sc[i]=V_(W*.5f+F*(c.x*iz-lx*k)+jx,H*.5f-F*(c.y*iz-ly*k)+jy,iz);}
 for(int t=0;t<m->nt;t++){int*q=m->t+t*3;V a=sc[q[0]],b=sc[q[1]],c=sc[q[2]];float x0=fminf(a.x,fminf(b.x,c.x)),x1=fmaxf(a.x,fmaxf(b.x,c.x)),y0=fminf(a.y,fminf(b.y,c.y)),y1=fmaxf(a.y,fmaxf(b.y,c.y));if(x1<0||y1<0||x0>=W||y0>=H)continue;int ix0=fmaxf(0,ceilf(x0-.5f)),ix1=fminf(W-1,floorf(x1-.5f)),iy0=fmaxf(0,ceilf(y0-.5f)),iy1=fminf(H-1,floorf(y1-.5f));if(ix1<ix0||iy1<iy0)continue;float ar=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);if(fabsf(ar)<1e-9f)continue;float ia=1/ar;
  for(int y=iy0;y<=iy1;y++)for(int x=ix0;x<=ix1;x++){float px=x+.5f,py=y+.5f;float w1=((px-a.x)*(c.y-a.y)-(py-a.y)*(c.x-a.x))*ia,w2=((b.x-a.x)*(py-a.y)-(b.y-a.y)*(px-a.x))*ia;if(w1<0||w2<0||w1+w2>1)continue;float z=a.z+(b.z-a.z)*w1+(c.z-a.z)*w2;int o=y*W+x;if(z>zb[o]){zb[o]=z;tb[o]=t;mb[o]=mi;ba[o][0]=w1;ba[o][1]=w2;}}}}
static int nSf;static void rasterHair(float u,float F,float jx,float jy,float lx,float ly,float fd){
 for(int s=0;s<nSf;s++){Strand*st=S+s;if(st->off)continue;int n=st->n;V*c0=H0+st->o,*c1=H1+st->o,*col=HC+st->o;V p0;for(int k=0;k<n;k++){V c=mixv(c0[k],c1[k],u);float iz=1/fmaxf(c.z,.1f);float e=iz-1/fd;V p=V_(W*.5f+F*(c.x*iz-lx*e)+jx,H*.5f-F*(c.y*iz-ly*e)+jy,iz);
   if(k){V a=p0,b=p;V ca=col[k-1],cbb=col[k];float dx=b.x-a.x,dy=b.y-a.y;if(!((a.x<-3&&b.x<-3)||(a.y<-3&&b.y<-3)||(a.x>W+3&&b.x>W+3)||(a.y>H+3&&b.y>H+3))){float tw=1-(k-.5f)/(n-1);float hw=.5f*st->w*F*a.z*(st->wind<.04f?.12f+1.0f*tw:tw>.45f?1:.22f+1.73f*tw);
     int ym=fabsf(dy)>=fabsf(dx);if(!ym){float q=a.x;a.x=a.y;a.y=q;q=b.x;b.x=b.y;b.y=q;q=dx;dx=dy;dy=q;}if(dy<0){V q=a;a=b;b=q;q=ca;ca=cbb;cbb=q;dy=-dy;dx=-dx;}
     if(dy>1e-6f){float sl=dx/dy;hw*=sqrtf(1+sl*sl);int M0=ym?H:W,M1=ym?W:H;int y0=ceilf(a.y-.5f),y1=ceilf(b.y-.5f);if(y0<0)y0=0;if(y1>M0)y1=M0;for(int y=y0;y<y1;y++){float t=(y+.5f-a.y)/dy;float xc=a.x+dx*t,z=a.z+(b.z-a.z)*t;int x0=ceilf(xc-hw-.5f),x1=ceilf(xc+hw-.5f);if(x0<0)x0=0;if(x1>M1)x1=M1;for(int x=x0;x<x1;x++){int o=ym?y*W+x:x*W+y;if(z>zb[o]){zb[o]=z;mb[o]=-2;cb[o][0]=ca.x+(cbb.x-ca.x)*t;cb[o][1]=ca.y+(cbb.y-ca.y)*t;cb[o][2]=ca.z+(cbb.z-ca.z)*t;}}}}}}
   p0=p;}}}

static float gust(float t,V p,float sd){return .55f*sinf(t*1.35f+p.x*.9f+p.y*.7f)+.3f*sinf(t*2.7f+p.y*1.7f-p.x*1.1f+1.3f)+.22f*sinf(t*4.9f+sd*5+p.z*2);}
static void frame(float t,int passes,float shut){float a[NA],b[NA],l1[NA];anim(t,a);anim(t+shut,b);if(b[0]!=a[0])memcpy(b,a,sizeof a);anim(t-.10f,l1);if(l1[0]!=a[0])memcpy(l1,a,sizeof a);
 nSf=a[0]<.5f?nS:gr0;static X P0[NP],P1[NP],PL[NP];pose(a,P0);pose(b,P1);pose(l1,PL);memcpy(Pcur,P0,sizeof P0);
 SUN=nrm(V_(a[SUNX],a[SUNY],a[SUNZ]));V cam[2],R[2],U[2],Fw[2];for(int k=0;k<2;k++){float*q=k?b:a;cam[k]=V_(q[CX],q[CY],q[CZ]);Fw[k]=nrm(sub(V_(q[TX],q[TY],q[TZ]),cam[k]));R[k]=nrm(cross(Fw[k],V_(0,1,0)));U[k]=cross(R[k],Fw[k]);}CP=cam[0];
 KEY=nrm(add(add(mul(Fw[0],-1),mul(R[0],SUN.x*R[0].x+SUN.z*R[0].z>0?-.75f:.75f)),V_(0,.55f,0)));
 REXv=a[REX];REYv=a[REY];RBL=1-a[A_RBL];GLINT=.5f+.5f*sinf(t*4.2f);for(int i=0;i<11;i++)ledv[i]=a[RL0+i];
 float F=(H*.5f)/tanf(a[FOV]*.5f*M_PI/180),fd=a[FOCUS],aper=a[APER];int lion=a[A_LION]>.5f,rob=a[A_ROBOT]>.5f;
 #define CAM(k,w) ({V e_=sub(w,cam[k]);V_(dot(e_,R[k]),dot(e_,U[k]),dot(e_,Fw[k]));})
 for(int i=0;i<nM;i++){Mesh*m=M+i;int isr=m->part>=P_RH;if(isr?!rob:!lion)continue;X*x0=P0+m->part,*x1=P1+m->part;for(int v=0;v<m->nv;v++){V w0=ap(x0,m->p[v]),w1=ap(x1,m->p[v]);m->wp[v]=w0;m->wn[v]=ad(x0,m->n[v]);m->c0[v]=CAM(0,w0);m->c1[v]=CAM(1,w1);if(isr)m->sh[v]=robShadow(m->p[v],add(w0,mul(nrm(m->wn[v]),.02f)),m->part);}}
 if(lion){
  glo=V_(a[LX]-2.7f,-3.4f,a[LZ]-3.2f);gh=5.4f/(GN-1);memset(gd,0,4l*GS);
  Mesh*hd=0,*bd=0,*jw=0;for(int i=0;i<nM;i++){if(M[i].f==sdHead)hd=M+i;if(M[i].f==sdBody)bd=M+i;if(M[i].f==sdJaw)jw=M+i;}
  for(int k=0;k<GN;k++)for(int j=0;j<GN;j++)for(int i=0;i<GN;i++){V p=V_(glo.x+i*gh,glo.y+j*gh,glo.z+k*gh);if(vols(&hd->v,inv(P0+P_HEAD,p))<-.03f||vols(&bd->v,inv(P0+P_BODY,p))<-.03f||vols(&jw->v,inv(P0+P_JAW,p))<-.03f)gd[(k*GN+j)*GN+i]=70;}
  float iv=1/(gh*gh*gh);
  for(int s=0;s<nSf;s++){Strand*st=S+s;int n=st->n;V*p=HP+st->o,*w=HW+st->o;X*x0=P0+st->part,*x1=P1+st->part,*xl=PL+st->part;float g0=0,g1=0;int big=st->wind>.05f;V pr=p[0];if(big){V wr=ap(x0,pr);g0=gust(t,wr,st->sd);g1=gust(t+shut,wr,st->sd);}
   V ln0=V_(0,0,0);for(int k=0;k<n;k++){float u=(float)k/(n-1);V w0=ap(x0,p[k]),w1=ap(x1,p[k]);if(big){float f=u*sqrtf(u)*st->wind;w0=mixv(w0,ap(xl,p[k]),.55f*u*u*fminf(1,st->wind*3));w1=mixv(w1,mixv(ap(xl,p[k]),w0,.3f),.55f*u*u*fminf(1,st->wind*3));w0=add(w0,mul(V_(-.16f,.035f,.05f),f*(g0+.45f)));w1=add(w1,mul(V_(-.16f,.035f,.05f),f*(g1+.45f)));}
     w[k]=w0;H0[st->o+k]=CAM(0,w0);H1[st->o+k]=CAM(1,w1);
     if(k){float l=len(sub(w0,ln0));int i=(w0.x-glo.x)/gh+.5f,j=(w0.y-glo.y)/gh+.5f,q=(w0.z-glo.z)/gh+.5f;if(i>=0&&j>=0&&q>=0&&i<GN&&j<GN&&q<GN)gd[(q*GN+j)*GN+i]+=st->w*l*iv*(st->wind>.5f?1.f:.05f);}ln0=w0;}}
  setdens(gh*.62f);sweep(gs,SUN,1);sweep(gk,KEY,1);setdens(gh*.40f);memset(ga,0,4l*GS);static float*tmp;if(!tmp)tmp=malloc(4l*GS);V dd[5]={{.05,1,.05},{.8,.5,.1},{-.8,.5,.1},{0,.35,.9},{Fw[0].x*-1.f,.1f,-Fw[0].z}};float ww[5]={.28,.17,.17,.13,.25};for(int k=0;k<5;k++){sweep(tmp,nrm(dd[k]),1);for(int i=0;i<GS;i++)ga[i]+=ww[k]*tmp[i];}
  V skyA=mul(env(V_(0,1,0),1),1.05f),sideA=V_(.72,.47,.30),gnd=V_(.20,.12,.06);
  for(int s=0;s<nSf;s++){Strand*st=S+s;int n=st->n;V*w=HW+st->o,*al=HA+st->o,*c=HC+st->o;int mn=st->wind>.5f;V N=ad(P0+st->part,st->nn);{V a_=H0[st->o],b_=H0[st->o+n-1],m_=H0[st->o+n/2];float m=140;
   #define OUT(e) (F*(e).x/(e).z<-W*.5f-m)
   #define SX(e) (F*(e).x/fmaxf((e).z,.1f))
   #define SY(e) (F*(e).y/fmaxf((e).z,.1f))
   float x0=fminf(SX(a_),fminf(SX(b_),SX(m_))),x1=fmaxf(SX(a_),fmaxf(SX(b_),SX(m_))),y0=fminf(SY(a_),fminf(SY(b_),SY(m_))),y1=fmaxf(SY(a_),fmaxf(SY(b_),SY(m_)));st->off=x1<-W*.5f-m||x0>W*.5f+m||y1<-H*.5f-m||y0>H*.5f+m;
   if(st->wind<.03f&&st->part<=P_JAW&&dot(N,nrm(sub(CP,w[0])))<-.35f)st->off=1;if(st->off)continue;}V ref=mn?V_(0,0,0):add(w[0],add(mul(N,.085f),mul(sub(w[n-1],w[0]),.6f)));float Ts=1,Tk=1,Ta=1;if(!mn){Ts=gsamp(gs,ref);Tk=gsamp(gk,ref);Ta=gsamp(ga,ref);}
   float nws=mn?.30f:.78f;float nls=cl((dot(N,SUN)+.25f)/1.25f,0,1),nlk=cl((dot(N,KEY)+.30f)/1.30f,0,1);float na=.5f+.5f*N.y;float sh1=.055f+.03f*(st->sd-.5f);
   for(int k=0;k<n;k++){V T_=nrm(k<n-1?sub(w[k+1],w[k]):sub(w[k],w[k-1]));V v=nrm(sub(CP,w[k]));if(mn){V o=add(w[k],mul(N,.02f));Ts=gsamp(gs,o);Tk=gsamp(gk,o);Ta=gsamp(ga,o);}V col=al[k];V sq=V_(sqrtf(col.x),sqrtf(col.y),sqrtf(col.z));
    float tv=dot(T_,v),cv=sqrtf(fmaxf(0,1-tv*tv));V o=V_(0,0,0);float root=mn?1:mixf(.45f,1,(float)k/(n-1));
    for(int q=0;q<2;q++){V Lx=q?KEY:SUN,lc=q?KEYC:SUNC;float Tr=q?Tk:Ts;if(Tr<.004f)continue;float tl=dot(T_,Lx),c1=sqrtf(fmaxf(0,1-tl*tl));float nl=q?nlk:nls;float dif=mixf(c1*.62f,nl,nws)*.72f;float th=asinf(cl(tl,-1,1))+asinf(cl(tv,-1,1));float r1=th-2*sh1,r2=th+3*sh1;float sR=expf(-r1*r1/(2*.10f*.10f)),sT=expf(-r2*r2/(2*.20f*.20f));float cphi=dot(nrm(tang(Lx,T_)),nrm(tang(v,T_)));float Np=.5f*fmaxf(0,.5f+.5f*cphi);float tt=powf(fmaxf(0,.5f-.5f*cphi),5)*expf(-th*th/(2*.30f*.30f));float gate=mn?1:nl;
      V e=mul(col,dif*root);e=add(e,mul(V_(1,1,1),sR*Np*.17f*gate));e=add(e,mul(sq,sT*Np*.30f*gate));e=add(e,mul(mulv(sq,sq),tt*1.9f*(mn?1:.55f*(nl>0?1:.6f))));o=add(o,mul(mulv(e,lc),Tr));}
    V am=mixv(gnd,mixv(sideA,skyA,na),cl(.35f+.65f*na,0,1));o=add(o,mulv(col,mul(am,.95f*Ta*(mn?1:root))));c[k]=o;}}}
 int sh=a[0];float*bg=BG[sh];memset(acc,0,sizeof acc);
 for(int ps=0;ps<passes;ps++){memset(zb,0,sizeof zb);memset(mb,-1,sizeof mb);float jx=fmodf(ps*.7548777f+.5f,1)-.5f,jy=fmodf(ps*.5698403f+.5f,1)-.5f;float u=(ps+.5f)/passes;float lr=aper*sqrtf((ps+.5f)/passes),la=ps*2.39996f;float lx=lr*cosf(la),ly=lr*sinf(la);u=fmodf(ps*.618034f+.3f,1);
  for(int i=0;i<nM;i++){int isr=M[i].part>=P_RH;if(isr?!rob:!lion)continue;rasterMesh(M+i,i,u,F,jx,jy,lx,ly,fd);}if(lion)rasterHair(u,F,jx,jy,lx,ly,fd);
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){int o=y*W+x;float*q=acc[o];if(mb[o]==-2){q[0]+=cb[o][0];q[1]+=cb[o][1];q[2]+=cb[o][2];}else if(mb[o]>=0){V c=shade(M+mb[o],tb[o],ba[o][0],ba[o][1]);q[0]+=fminf(c.x,24);q[1]+=fminf(c.y,24);q[2]+=fminf(c.z,24);}
   else{float fx=x+80+a[BGX],fy=y+80+a[BGY];int ix=fx,iy=fy;fx-=ix;fy-=iy;ix=cl(ix,0,BW-2);iy=cl(iy,0,BH-2);float*g=bg+(iy*BW+ix)*3;for(int k=0;k<3;k++)q[k]+=L(L(g[k],g[k+3],fx),L(g[k+BW*3],g[k+BW*3+3],fx),fy);}}}
 float ip=1.f/passes;for(int o=0;o<W*H;o++)for(int k=0;k<3;k++)acc[o][k]*=ip;
 // drifting dust
 for(int i=0;i<46;i++){float r1=h3(i,1,sh),r2=h3(i,2,sh),r3=h3(i,3,sh);float x=fmodf(r1*1400+t*(18+50*r3)+40*sinf(t*.7f+i),1400)-160,y=r2*H-t*(10+24*r3)+26*sinf(t*.9f+i*2);y=fmodf(y+3*H,H);float R_=1.8f+8*r3*r3*r3*r3;float in=.30f*(.4f+.6f*sinf(t*1.6f+i*3)*sinf(t*1.6f+i*3))/(1+R_*.32f);int R2=R_+2;for(int yy=-R2;yy<=R2;yy++)for(int xx=-R2;xx<=R2;xx++){int X_=x+xx,Y_=y+yy;if(X_<0||Y_<0||X_>=W||Y_>=H)continue;float d=sqrtf(xx*xx+yy*yy);float k=ss(R_+1,R_-1.2f,d)*in;float*q=acc[Y_*W+X_];q[0]+=k*1.5f;q[1]+=k*.95f;q[2]+=k*.5f;}}
 // bloom
 enum{w4=W/4,h4=H/4};static float bl[2][w4*h4][3],b2[w4*h4][3];for(int y=0;y<h4;y++)for(int x=0;x<w4;x++)for(int k=0;k<3;k++){float s=0;for(int j=0;j<4;j++)for(int i=0;i<4;i++)s+=fminf(acc[(y*4+j)*W+x*4+i][k],7);s/=16;bl[0][y*w4+x][k]=s*ss(.7f,2.6f,s)+.10f*s;}
 for(int lv=0;lv<2;lv++){if(lv)memcpy(bl[1],bl[0],sizeof bl[0]);int r=lv?22:5;for(int it=0;it<3;it++){for(int k=0;k<3;k++){for(int y=0;y<h4;y++){float s=0;for(int x=-r;x<=r;x++)s+=bl[lv][y*w4+(x<0?0:x)][k];for(int x=0;x<w4;x++){b2[y*w4+x][k]=s/(2*r+1);int p=x+r+1,m=x-r;s+=bl[lv][y*w4+(p>=w4?w4-1:p)][k]-bl[lv][y*w4+(m<0?0:m)][k];}}
   for(int x=0;x<w4;x++){float s=0;for(int y=-r;y<=r;y++)s+=b2[(y<0?0:y)*w4+x][k];for(int y=0;y<h4;y++){bl[lv][y*w4+x][k]=s/(2*r+1);int p=y+r+1,m=y-r;s+=b2[(p>=h4?h4-1:p)*w4+x][k]-b2[(m<0?0:m)*w4+x][k];}}}}}
 static unsigned char out[W*H*3];rs=1234567+(uint32_t)(t*3000)*7919;for(int y=0;y<H;y++)for(int x=0;x<W;x++){int o=y*W+x;float fx=(x+.5f)/4-.5f,fy=(y+.5f)/4-.5f;fx=cl(fx,0,w4-1.001f);fy=cl(fy,0,h4-1.001f);int ix=fx,iy=fy;fx-=ix;fy-=iy;V c;float*pc=&c.x;for(int k=0;k<3;k++){float s=0;for(int l=0;l<2;l++){float*g=&bl[l][iy*w4+ix][k];s+=(l?.16f:.13f)*L(L(g[0],g[3],fx),L(g[w4*3],g[w4*3+3],fx),fy);}pc[k]=acc[o][k]*.93f+s;}
  float vx=(x-W*.5f)/W,vy=(y-H*.5f)/H;c=mul(c,1-.62f*ss(.18f,.95f,vx*vx*1.5f+vy*vy*1.6f));c=aces(c);float lu=dot(c,V_(.3,.59,.11));float gr=(rnd()+rnd()-1)*.026f;for(int k=0;k<3;k++){float v=powf(pc[k],1/2.2f);float l2=powf(lu,1/2.2f);v=l2+(v-l2)*1.06f;v+=gr*(1-.5f*v);out[o*3+k]=cl(v*255+.5f,0,255);}}
 fwrite(out,1,sizeof out,stdout);}
int main(int c,char**v){FILE*f=fopen(v[1],"rb");fseek(f,0,2);nA=ftell(f)/4/NA;rewind(f);A=malloc(4l*nA*NA);fread(A,4,nA*NA,f);fclose(f);if(getenv("NAQ")){printf("%d\n",NA);return 0;}
 for(int i=0;i<8;i++){char n[300];sprintf(n,"%s%d.f32",v[2],i);f=fopen(n,"rb");if(!f)continue;BG[i]=malloc(12l*BW*BH);fread(BG[i],12,BW*BH,f);fclose(f);}
 float q=getenv("LOW")?1.8f:1;float hq=getenv("LOW")?.45f:1;
 Mesh*hd=build(sdHead,V_(-1.15,-1.05,-1.5),V_(1.15,1.1,1.75),.020f*q,SKIN,P_HEAD,.22f),*jw=build(sdJaw,V_(-.8,-1.2,-.5),V_(.8,.05,1.5),.018f*q,SKIN,P_JAW,.2f),*bd=build(sdBody,V_(-1.6,-4.6,-4),V_(1.6,.8,.5),.05f*q,SKIN,P_BODY,.3f);
 Mesh*el=build(sdEar,V_(-.4,-.35,-.3),V_(.4,.6,.3),.016f*q,SKIN,P_EARL,.15f),*er=build(sdEar,V_(-.4,-.35,-.3),V_(.4,.6,.3),.016f*q,SKIN,P_EARR,.15f);
 build(sdNose,V_(-.35,-.52,1.2),V_(.35,.02,1.7),.0075f*q,NOSE,P_HEAD,.08f);build(sdTongue,V_(-.25,-.9,.3),V_(.25,-.3,1.3),.012f*q,MOUTH,P_JAW,.1f);build(sdTeethU,V_(-.35,-.9,.6),V_(.35,-.25,1.45),.009f*q,TOOTH,P_HEAD,.08f);build(sdTeethD,V_(-.3,-.85,1.05),V_(.3,-.5,1.4),.009f*q,TOOTH,P_JAW,.08f);
 for(int s=0;s<2;s++){sphere(P_EYEL+s,EYEB,EYR);patch(P_LIDL+s,LID,EYR*1.065f,.50f,2.2f);patch(P_LLIDL+s,LID,EYR*1.06f,-.56f,-1.9f);}
 build(rShell,V_(-.85,-.65,-.6),V_(.85,.7,.6),.012f*q,PAINT,P_RH,.12f);build(rVisor,V_(-.7,-.45,.3),V_(.7,.45,.5),.012f*q,VISOR,P_RH,.06f);build(rBolts,V_(-.85,-.6,-.5),V_(.85,.7,.5),.009f*q,METAL,P_RH,.05f);build(rRing,V_(-.5,-.2,.35),V_(.5,.3,.6),.0065f*q,METAL,P_RH,.05f);build(rGlow,V_(-.45,-.15,.4),V_(.45,.25,.55),.0065f*q,GLOW,P_RH,.05f);build(rLens,V_(-.5,-.2,.3),V_(.5,.3,.6),.009f*q,LENS,P_RH,.05f);build(rPods,V_(-1.05,-.35,-.35),V_(1.05,.95,.35),.0105f*q,METAL,P_RH,.1f);build(rTip,V_(.78,.82,-.13),V_(.95,.98,.02),.007f,TIP,P_RH,.05f);
 build(rNeck,V_(-.35,-1.1,-.35),V_(.35,-.35,.35),.010f*q,RUBBER,P_RB,.08f);build(rTorso,V_(-1.1,-3.6,-.75),V_(1.1,-.8,.65),.017f*q,PAINT,P_RB,.2f);build(rJoint,V_(-1.45,-2.3,-.45),V_(1.45,-.8,.65),.013f*q,METAL,P_RB,.12f);build(rArm,V_(-1.6,-2.9,-.4),V_(1.6,-1.2,.4),.018f*q,PAINT,P_RB,.15f);for(int i=0;i<11;i++)build(sBar,V_(-.03,-.52,-.03),V_(.03,.52,.03),.006f*2,BAR,P_BAR0+i,.02f);
 shortFur(hd,640000*hq,.0031f/sqrtf(hq));shortFur(jw,90000*hq,.0031f/sqrtf(hq));earFur(el,17000*hq,.0036f/sqrtf(hq));earFur(er,17000*hq,.0036f/sqrtf(hq));mane(hd,58000*hq,.0040f/sqrtf(hq),1000);mane(bd,80000*hq,.0043f/sqrtf(hq),1300);bodyFur(bd,30000*hq,.005f);whiskers();grass(38000);
 long tv=0,tt=0;for(int i=0;i<nM;i++){tv+=M[i].nv;tt+=M[i].nt;}fprintf(stderr,"strands %d hairverts %d meshverts %ld tris %ld\n",nS,nH,tv,tt);
 H0=malloc(nH*sizeof(V));H1=malloc(nH*sizeof(V));HW=malloc(nH*sizeof(V));HC=malloc(nH*sizeof(V));gd=malloc(4l*GS);gs=malloc(4l*GS);gk=malloc(4l*GS);ga=malloc(4l*GS);gt=malloc(4l*GS);
 if(c>7){for(int i=6;i<c;i++)frame(atof(v[i]),atoi(v[5]),1.f/85);return 0;}
 int f0=atoi(v[3]),f1=atoi(v[4]),ps=atoi(v[5]);for(int i=f0;i<f1;i++){frame(i/30.f,ps,1.f/85);fflush(stdout);}return 0;}
