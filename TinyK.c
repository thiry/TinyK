#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>

typedef struct V { int t; double n; int len, np; struct V **a; char *body; char prm[3][16]; } V;
#define MAXV 1200000
static V pool[2][MAXV], zero;
static V *kids[2][MAXV];
static int np, nk, sp;
static V *fwdmap[MAXV];
static char *nm[64];
static V *vl[64];
static int nv;
static const char *src;

static V *S(double x){ if(np>=MAXV||nk>=MAXV){ fprintf(stderr,"K: espace de valeurs plein\n"); exit(1); } V *v=&pool[sp][np++]; v->t=0; v->n=x; return v; }
static V *L(V **a, int n){ if(np>=MAXV||nk+n>=MAXV){ fprintf(stderr,"K: espace de valeurs plein\n"); exit(1); } V *v=&pool[sp][np++]; v->t=1; v->len=n; v->a=&kids[sp][nk]; nk+=n; memcpy(v->a,a,n*sizeof(V*)); return v; }
static V *F(const char *b, int pn, char (*p)[16]){
  if(np>=MAXV){ fprintf(stderr,"K: espace de valeurs plein\n"); exit(1); }
  V *v=&pool[sp][np++]; v->t=2; v->body=strdup(b); v->np=pn;
  for(int i=0;i<pn;i++) strcpy(v->prm[i],p[i]);
  return v;
}
static V *gcopy(V *v){
  if(!v || v==&zero) return v;
  int oi=(int)(v-pool[sp]);
  if(oi>=0 && oi<np && fwdmap[oi]) return fwdmap[oi];
  if(np>=MAXV || nk+v->len>=MAXV){ fprintf(stderr,"K: espace de valeurs plein (GC)\n"); exit(1); }
  V *w=&pool[sp^1][np++]; *w=*v;
  if(oi>=0 && oi<np) fwdmap[oi]=w;
  if(v->t==1){
    w->a=&kids[sp^1][nk]; nk+=v->len;
    for(int i=0;i<v->len;i++) w->a[i]=gcopy(v->a[i]);
  }
  return w;
}
static void gc(void){
  if(np<MAXV/2) return;
  memset(fwdmap,0,(size_t)np*sizeof(V*));
  np=0; nk=0;
  for(int i=0;i<nv;i++) vl[i]=gcopy(vl[i]);
  sp^=1;
}
static V *get(const char *s){ for(int i=nv-1;i>=0;i--) if(!strcmp(nm[i],s)) return vl[i]; return &zero; }
static void set(const char *s, V *v){
  for(int i=0;i<nv;i++) if(!strcmp(nm[i],s)){ vl[i]=v; return; }
  nm[nv]=strdup(s); vl[nv++]=v;
}
static V *at(V *v, int i){ return v->t ? v->a[i % v->len] : v; }

static void flat(V *x, V **out, int *k);
static V *enlist(V*,V*);
typedef V *(*Op)(V*, V*);
static V *add(V*x,V*y){ return S(x->n+y->n); }
static V *mul(V*x,V*y){ return S(x->n*y->n); }
static V *sub(V*x,V*y){ return S(x->n-y->n); }
static V *quo(V*x,V*y){ return S(x->n/y->n); }
static V *neg(V*x,V*y){ (void)y; return S(-x->n); }
static V *len(V*x,V*y){ (void)y; return S(x->t ? x->len : 1); }
static V *mx(V*x,V*y){ return S(x->n>y->n?x->n:y->n); }
static V *mn(V*x,V*y){ return S(x->n<y->n?x->n:y->n); }
static V *lt(V*x,V*y){ return S(x->n<y->n); }
static V *gt(V*x,V*y){ return S(x->n>y->n); }
static V *eqv(V*x,V*y){ return S(x->n==y->n); }
static V *absv(V*x,V*y){ (void)y; return S(x->n<0?-x->n:x->n); }
static V *sqrv(V*x,V*y){ (void)y; return S(sqrt(x->n)); }
static V *cat(V*x,V*y){ V *f[65536]; int k=0; flat(x,f,&k); flat(y,f,&k); return L(f,k); }
static V *enlist(V*x,V*y){ (void)y; V *b[1]={x}; return L(b,1); }
typedef struct { char c; Op dy, mon; } Verb;
static Verb vb[]={{'+',add,0},{'*',mul,0},{'-',sub,neg},{'%',quo,0},{'|',mx,absv},{'&',mn,0},{'<',lt,0},{'>',gt,0},{'=',eqv,0},{'^',0,sqrv},{',',cat,enlist}};
static Verb *find(char c){ for(int i=0;i<11;i++) if(vb[i].c==c) return &vb[i]; return 0; }
static int isverb(char c){ return c=='+'||c=='*'||c=='-'||c=='%'||c=='#'||c=='!'||c=='|'||c=='&'||c=='<'||c=='>'||c=='='||c=='^'||c==','; }
static int isadv(char c){ return c=='/'||c=='\\'||c=='\''||c=='_'||c==':'; }

static V *map2(Op f, V *x, V *y){
  if(!x->t && !y->t) return f(x,y);
  int nx=x->t?x->len:1, ny=y->t?y->len:1, n=nx>ny?nx:ny;
  V *b[4096];
  for(int i=0;i<n;i++) b[i]=map2(f,at(x,i),at(y,i));
  return L(b,n);
}
static V *map1(Op f, V *x){
  if(!x->t) return f(x,x);
  V *b[4096];
  for(int i=0;i<x->len;i++) b[i]=map1(f,x->a[i]);
  return L(b,x->len);
}
static V *fold(Op f, V *x){
  if(!x->t) return x;
  V *r=x->a[0];
  for(int i=1;i<x->len;i++) r=map2(f,r,x->a[i]);
  return r;
}
static V *scan(Op f, V *x){
  if(!x->t) return x;
  V *r=x->a[0]; V *b[4096]; b[0]=r;
  for(int i=1;i<x->len;i++){ r=map2(f,r,x->a[i]); b[i]=r; }
  return L(b,x->len);
}
static V *iota(V *x){
  int n=(int)x->n;
  V *b[4096];
  for(int i=0;i<n;i++) b[i]=S(i);
  return L(b,n);
}

static V *expr(char st);
static V *call(V *f, V **args, int na){
  int save=nv;
  set("x", na>0?args[0]:&zero);
  set("y", na>1?args[1]:&zero);
  set("z", na>2?args[2]:&zero);
  for(int i=0;i<f->np;i++) set(f->prm[i], i<na&&args[i]?args[i]:&zero);
  const char *s=src; src=f->body;
  V *r=&zero;
  while(*src){
    while(isspace((unsigned char)*src)) src++;
    if(!*src) break;
    r=expr(0);
    while(isspace((unsigned char)*src)) src++;
    if(*src==';'){ src++; continue; }
    break;
  }
  src=s; nv=save;
  return r;
}
static V *each(V *f, V *x, V *y){
  if(!x->t){ V *a[2]={x,y}; return call(f,a,y?2:1); }
  V *b[4096];
  for(int i=0;i<x->len;i++){ V *a[2]={x->a[i], y?at(y,i):0}; b[i]=call(f,a,y?2:1); }
  return L(b,x->len);
}
static V *idx(V *v, V **ix, int ni){
  if(ni==1){
    if(!ix[0]) return v;
    if(!ix[0]->t) return at(v,(int)ix[0]->n);
    V *b[4096]; int n=ix[0]->len;
    for(int i=0;i<n;i++) b[i]=at(v,(int)ix[0]->a[i]->n);
    return L(b,n);
  }
  V *r=ix[0]?at(v,(int)ix[0]->n):v;
  if(!ix[1]) return r;
  int j=(int)ix[1]->n;
  if(ix[0]) return at(r,j);
  V *b[4096];
  for(int i=0;i<v->len;i++) b[i]=at(v->a[i],j);
  return L(b,v->len);
}
static V *apply(V *f, char adv, V *x, V *y){
  if(f->t==2){ if(adv=='\'') return each(f,x,y); V *a[2]={x,y}; return call(f,a,y?2:1); }
  Verb *b=find(f->n);
  if(adv=='/') return fold(b->dy,x);
  if(adv=='\\') return scan(b->dy,x);
  return map2(b->dy,x,y);
}
static V *drop(V *x, int k){
  if(!x->t) return &zero;
  int n=x->len;
  if(k<0){ k=-k; if(k>=n) return L((V*[1]){0},0); V *b[4096]; for(int i=0;i<n-k;i++) b[i]=x->a[i]; return L(b,n-k); }
  if(k>=n) return L((V*[1]){0},0);
  V *b[4096]; for(int i=k;i<n;i++) b[i-k]=x->a[i]; return L(b,n-k);
}
static void flat(V *x, V **out, int *k){
  if(!x->t) out[(*k)++]=x;
  else for(int i=0;i<x->len;i++) flat(x->a[i],out,k);
}
static V *reshape(V *sh, V *v){
  V *f[65536]; int nf=0; flat(v,f,&nf);
  int dim[8], nd=0, tot=1;
  V *s = sh->t ? sh : L((V*[1]){sh},1);
  for(int i=0;i<s->len && nd<8;i++){ dim[nd]=(int)s->a[i]->n; tot*=dim[nd]; nd++; }
  V **cur=malloc((size_t)(tot?tot:1)*sizeof(V*));
  for(int i=0;i<tot;i++) cur[i]=f[nf?i%nf:0];
  int sz=tot;
  for(int d=nd-1;d>=0;d--){
    int m=dim[d], q=sz/m;
    V **nxt=malloc((size_t)(q?m:1)*sizeof(V*));
    for(int i=0;i<q;i++){ V *b[4096]; for(int j=0;j<m;j++) b[j]=cur[i*m+j]; nxt[i]=L(b,m); }
    free(cur); cur=nxt; sz=q;
  }
  V *r=nd?cur[0]:&zero;
  free(cur); return r;
}
static V *transpose(V *x){
  if(!x->t) return x;
  int nr=x->len, nc=x->a[0]->t?x->a[0]->len:1;
  V **rows=malloc((size_t)nc*sizeof(V*));
  for(int j=0;j<nc;j++){ V *b[4096]; for(int i=0;i<nr;i++) b[i]=at(x->a[i],j); rows[j]=L(b,nr); }
  V *r=L(rows,nc); free(rows); return r;
}
static V *prefix(char c, char a, V *x){
  if(c=='+' && a==':') return transpose(x);
  if(c==',') return enlist(x,x);
  if(c=='#') return len(x,x);
  if(c=='!') return iota(x);
  Verb *b=find(c);
  if(a=='/') return fold(b->dy,x);
  if(a=='\\') return scan(b->dy,x);
  return b->mon ? map1(b->mon,x) : x;
}
static V *verb(char c, char a, V *x, V *y){
  V f=zero; f.n=c;
  if(a=='\''){
    if(!x->t && !y->t) return apply(&f,0,x,y);
    int nx=x->t?x->len:1, ny=y->t?y->len:1, n=nx>ny?nx:ny;
    V *b[4096];
    for(int i=0;i<n;i++) b[i]=apply(&f,0,at(x,i),at(y,i));
    return L(b,n);
  }
  if(c=='#' && !a) return reshape(x,y);
  if(c==',' && !a) return cat(x,y);
  return apply(&f,a,x,y);
}
static V *atom(char st){
  while(isspace((unsigned char)*src)) src++;
  char c=*src;
  if(isdigit(c) || (c=='-' && (isdigit((unsigned char)src[1]) || src[1]=='.'))){
    V *b[4096]; int k=0;
    for(;;){
      double sg=1;
      if(*src=='-'){ sg=-1; src++; }
      double n=0;
      while(isdigit((unsigned char)*src)) n=n*10+(*src++-'0');
      if(*src=='.'){ src++; double f=0.1; while(isdigit((unsigned char)*src)){ n+=f*(*src++-'0'); f/=10; } }
      b[k++]=S(sg*n);
      const char *q=src; int sp=0;
      while(isspace((unsigned char)*q)){ q++; sp=1; }
      if(sp && *q=='-' && (isdigit((unsigned char)q[1]) || q[1]=='.')){ src=q; continue; }
      if(!isdigit((unsigned char)*q) && !(*q=='.' && isdigit((unsigned char)q[1]))) break;
      src=q;
    }
    return k==1 ? b[0] : L(b,k);
  }
  if(c=='"'){
    src++; const char *b=src; while(*src && *src!='"') src++;
    V *v=&pool[sp][np++]; v->t=3; v->body=malloc((size_t)(src-b)+1);
    memcpy(v->body,b,src-b); v->body[src-b]=0; if(*src) src++;
    return v;
  }
  if(c=='('||c=='['){
    char cl = c=='(' ? ')' : ']';
    src++; V *it[1024]; int k=0;
    for(;;){
      while(isspace((unsigned char)*src)) src++;
      if(*src==cl){ src++; break; }
      it[k++]=expr(';');
      while(isspace((unsigned char)*src)) src++;
      if(*src==';'){ src++; continue; }
      if(*src==cl){ src++; break; }
      break;
    }
    return k==1 ? it[0] : L(it,k);
  }
  if(c=='{'){
    src++; char p[3][16]; int pn=0;
    if(*src=='['){
      src++;
      while(*src!=']'){
        int k=0;
        while(*src && *src!=';' && *src!=']'){ if(k<15) p[pn][k++]=*src; src++; }
        p[pn++][k]=0;
        if(*src==';') src++;
      }
      src++;
    }
    const char *b=src;
    int d=1;
    while(d && *src){
      if(*src=='{') d++;
      else if(*src=='}') d--;
      if(d) src++;
    }
    char *body=malloc((size_t)(src-b)+1);
    memcpy(body,b,(size_t)(src-b)); body[src-b]=0;
    src++;
    V *f=F(body,pn,p); free(body);
    return f;
  }
  if(c=='_' && src[1]=='t' && !isalnum((unsigned char)src[2])){
    src+=2; struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return S(ts.tv_sec + ts.tv_nsec*1e-9);
  }
  if(c=='_' && src[1]=='s' && !isalnum((unsigned char)src[2])){
    src+=2; struct rusage ru; getrusage(RUSAGE_SELF,&ru);
    V *b[4]={S(ru.ru_utime.tv_sec+ru.ru_utime.tv_usec*1e-6),
             S(ru.ru_stime.tv_sec+ru.ru_stime.tv_usec*1e-6),
             S(ru.ru_minflt),S(ru.ru_maxrss)};
    return L(b,4);
  }
  if(isalpha(c)){
    char id[32]; int k=0;
    while(isalnum((unsigned char)*src)) id[k++]=*src++;
    id[k]=0;
    if(!strcmp(id,"do") && *src=='['){
      src++; while(isspace((unsigned char)*src)) src++;
      V *n=expr(';'); while(isspace((unsigned char)*src)) src++;
      if(*src==';') src++;
      const char *body=src; int d=1;
      while(d && *src){ if(*src=='[') d++; else if(*src==']') d--; if(d) src++; }
      size_t bl=(size_t)(src-body);
      char *b=malloc(bl+1); memcpy(b,body,bl); b[bl]=0;
      if(*src==']') src++;
      const char *save=src; V *r=&zero; int ne=(int)n->n;
      for(int i=0;i<ne;i++){
        gc();
        const char *s2=src; src=b;
        while(*src){
          while(isspace((unsigned char)*src)) src++;
          if(!*src) break;
          r=expr(0);
          while(isspace((unsigned char)*src)) src++;
          if(*src==';'){ src++; continue; }
          break;
        }
        src=s2;
      }
      free(b); src=save; return r;
    }
    if(*src==':'){ src++; V *v=expr(st); set(id,v); return v; }
    V *v=get(id);
    if(v->t==2 && *src=='['){
      src++; V *args[3]={0,0,0}; int na=0;
      for(;;){
        while(isspace((unsigned char)*src)) src++;
        if(*src==';' || *src==']'){
          if(na<3) args[na]=0;
          na++;
          if(*src==']'){ src++; break; }
          src++; continue;
        }
        if(na<3) args[na]=expr(';'); else expr(';');
        na++;
        while(isspace((unsigned char)*src)) src++;
        if(*src==';'){ src++; continue; }
        if(*src==']'){ src++; break; }
        break;
      }
      return call(v,args,na);
    }
    if(*src=='['){
      src++; V *ix[2]={0,0}; int ni=0;
      for(;;){
        while(isspace((unsigned char)*src)) src++;
        if(*src==';' || *src==']'){ if(ni<2) ix[ni]=0; ni++; if(*src==']'){ src++; break; } src++; continue; }
        if(ni<2) ix[ni]=expr(';'); else expr(';');
        ni++;
        while(isspace((unsigned char)*src)) src++;
        if(*src==';'){ src++; continue; }
        if(*src==']'){ src++; break; }
        break;
      }
      return idx(v,ix,ni);
    }
    return v;
  }
  return S(0);
}
static V *expr(char st){
  while(isspace((unsigned char)*src)) src++;
  {
    const char *q=src; int neg=0;
    if(*q=='-'){ neg=1; q++; }
    int k=0; while(isdigit((unsigned char)*q)) k=k*10+(*q++-'0');
    if(q>src && *q=='_'){
      src=q+1; while(isspace((unsigned char)*src)) src++;
      return drop(expr(st), neg ? -k : k);
    }
  }
  char pf[8][2]; int pn=0;
  while(isverb(*src)){
    if(*src=='-' && (isdigit((unsigned char)src[1]) || src[1]=='.')) break;
    pf[pn][0]=*src++; pf[pn][1]=0;
    if(isadv(*src)) pf[pn][1]=*src++;
    pn++;
    while(isspace((unsigned char)*src)) src++;
  }
  if(pn){
    V *x=expr(st);
    for(int i=pn-1;i>=0;i--) x=prefix(pf[i][0],pf[i][1],x);
    return x;
  }
  V *x=atom(st);
  while(isspace((unsigned char)*src)) src++;
  while(*src=='\''){
    src++; V *y=0,*z=0;
    if(*src=='['){
      src++; y=expr(';');
      if(*src==';'){ src++; z=expr(']'); }
      if(*src==']') src++;
    } else y=expr(st);
    x=apply(x,'\'',y,z);
    while(isspace((unsigned char)*src)) src++;
  }
  if(isverb(*src)){
    char c=*src++; char a=0;
    if(isadv(*src)) a=*src++;
    V *y=expr(st);
    x=verb(c,a,x,y);
  }
  return x;
}
static void show(V *v, int deep){
  if(v->t==0){ printf("%g",v->n); return; }
  if(v->t==2){ printf("{...}"); return; }
  if(v->t==3){ fputs(v->body,stdout); return; }
  putchar('(');
  for(int i=0;i<v->len;i++){
    if(i && v->a[i]->t==1) putchar('\n');
    else if(i) putchar(' ');
    if(v->a[i]->t==1 && !deep) putchar(' ');
    show(v->a[i],deep+1);
  }
  putchar(')');
}
int main(int argc, char **argv){
  static char buf[4194304];
  size_t n=0;
  if(argc>1){
    for(int a=1;a<argc && n<sizeof(buf)-2;a++){
      FILE *f=fopen(argv[a],"r"); if(!f){ perror(argv[a]); return 1; }
      n+=fread(buf+n,1,sizeof(buf)-1-n,f); fclose(f);
      buf[n++]='\n';
    }
  } else n=fread(buf,1,sizeof(buf)-1,stdin);
  buf[n]=0;
  set("x",&zero); set("y",&zero); set("z",&zero);
  src=buf;
  while(*src){
    while(isspace((unsigned char)*src)) src++;
    if(!*src) break;
    const char *line=src;
    while(*src && *src!='\n') src++;
    const char *end=src;
    int dep=0;
    for(const char *q=line;q<end;q++){
      if(*q=='"'){ q++; while(q<end && *q!='"') q++; continue; }
      if(*q=='{') dep++; else if(*q=='}') dep--;
      else if(*q=='[') dep++; else if(*q==']') dep--;
    }
    while(dep>0){
      if(*src) src++;
      while(isspace((unsigned char)*src)) src++;
      if(!*src) break;
      const char *q=src;
      while(*src && *src!='\n') src++;
      for(;q<src;q++){
        if(*q=='"'){ q++; while(q<src && *q!='"') q++; continue; }
      if(*q=='{') dep++; else if(*q=='}') dep--;
      else if(*q=='[') dep++; else if(*q==']') dep--;
      }
      end=src;
    }
    if(*src) src++;
    char sup=0;
    while(end>line && isspace((unsigned char)end[-1])) end--;
    while(line<end && isspace((unsigned char)*line)) line++;
    if(line<end && *line=='/') continue;
    if(end>line && end[-1]==';') sup=1;
    char *s=malloc((size_t)(end-line)+1);
    memcpy(s,line,(size_t)(end-line)); s[end-line]=0;
    int inq=0;
    for(char *p=s;*p;p++){
      if(*p=='"'){ inq=!inq; continue; }
      if(!inq && *p=='\n') *p=';';
    }
    gc();
    const char *save=src; src=s;
    V *r=expr(0);
    if(!sup){ show(r,0); putchar('\n'); }
    src=save; free(s);
  }
  return 0;
}
