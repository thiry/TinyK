/ MLP OCR 0/1 : 64 -> 8 -> 1, leaky ReLU, descente de gradient par lot
sqr:{[x] x*x}
avg:{[x] (+/x)%#x}
relu:{[x] x|0.1*x}
drelu:{[x] 0.1+0.9*(0<x)}
dot2:{[a;b] +/ a*b}
mv:{[M;v] {[a;b] dot2[a;b]}'[M;,v]}
scale:{[a;b] a*b}
sumrows:{[D;M] (+/ scale'[D;M])%#M}
fwd:{[Xb;W1;W2]
  Z1:{[r] mv[W1;r]}'Xb
  H:relu' Z1
  Hb:{[r] r,1.0}'H
  Z2:{[r] dot2[r;W2]}'Hb
  (Z2;Z1;Hb)}

Xb:{[r] r,1.0}'X;
n:#X;
lr:0.15;
epochs:200;
W1:(8;65)#WS[!520];
W2:WS[520+!9];
O0:fwd[Xb;W1;W2];
E0:avg[sqr' O0[0]-Y];
t0:_t;
s0:_s;
do[epochs;
  O:fwd[Xb;W1;W2]
  Z2:O[0]
  Z1:O[1]
  Hb:O[2]
  D:Z2-Y
  dD:2.0*D
  dW2:sumrows[dD;Hb]
  dH:{[z] z * (-1_ W2)}'dD
  dZ1:(drelu' Z1)*dH
  dW1:{[c] sumrows[c;Xb]}' (+: dZ1)
  W1:W1-lr*dW1
  W2:W2-lr*dW2
  ];
Of:fwd[Xb;W1;W2];
E1:avg[sqr' Of[0]-Y];
t1:_t;
s1:_s;
"initial error"
E0
"final error"
E1
"train accuracy"
Ptrain:{[x] 0.5<x}' Of[0];
(+/ Ptrain=Y)%n
"test accuracy"
Xbt:{[r] r,1.0}'Xt;
Ot:fwd[Xbt;W1;W2];
Ptest:{[x] 0.5<x}' Ot[0];
(+/ Ptest=Yt)%#Yt
"training time (s)"
t1-t0
"peak RSS (KB)"
s1[3]
