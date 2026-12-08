#!/usr/bin/env python3
"""Track 2: Orthogonal C=45 HMR=144 Planted-Subspace & Hyperplane Attack on k=7, 1, 5 (+ sanity k=11).

Implements codex_hmr144_design.md cleanly in Python + C99+OpenMP on Kaggle 4-core CPU:
  1. Lifts Aaron Flouro's angle_k_{k}.kmb (k=11 sanity, k=7, 1, 5 targets).
  2. Stacks BOTH forward (old_k) and reverse (new_k) 1,219-row truth tables -> 2,438 rows (39 u64 limbs).
  3. Verifies exact incumbent reconstruction (diff_all == 0 fwd & rev) before search.
  4. C99+OpenMP Step A-B: reduces incumbent P products mod F; computes U_A = {[A & B] in S : B in F}
     in parallel over candidate left operands A (incumbent operands, A^B, pairwise XORs).
  5. C99+OpenMP Step C: searches sparse & ker(D^T)-sampled hyperplanes lambda (wt=1,2,3,4 + random ker)
     AND bank-aware quadratic pair fallback for equal-signature pairs (s*v + t*u = w + st mod V+C).
  6. Option II: repeats masked A-C on strict_dead mask (k=7 has 45 strict-dead words, checking k+1!).
  7. Emits valid Q<=128 circuits using the exact physical 144-cache skeleton (reusing live wires +
     word readout sandwich), verifies exact forward & reverse involution via kickmix, and runs
     unmodified official dfthcsos/verify.py!
"""
from __future__ import annotations

import base64
import ctypes
import glob
import io
import json
import lzma
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

OUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")
BUNDLE_SHA = "8ad8ecbd7ce0f61abeaaae849d93c7ce86a9a7ac509bf2d6f2321f3eca1a5d01"
AARON_COSTS = {1: 240, 5: 240, 7: 240, 11: 239}

TOOLS_B85 = "{Wp48S^xk9=GL@E0stWa761SMbT8$j<VKV4{#^hU3)}>NP%<X&9eo?~^2;;q?D#kE>ehPQICdLWA9ZfB*?N@nX=g$95=iMg-lHzr5%-KFZkHQEtH-~110!OvZP9|CnBo#USRqtF{TuWW`%1Vn8|cZggDj=>opVa?oG-8Cgc;p*L?sS=kd$tk;161lO8O_GQqLl5S@$lz#!y_k2+vuD>;~Y37Pmm~jth3{D_5`>;Fr%D3bvzq|NDi{9KGA}6KT#QUDXCTtcb?^%TD$eDI)5S3WO0LDh*GqEy>K2ExPhdp`@%u9Jgk9sMQbMN2Z#aNOIyIV`_buoH}3(6^9USJqz;rzGF?-29k=tmf%Jt)?en-tMx!r+0ZEHw&&$n%liDBrMz<iLiJ3tysUjED$o7;qIEOMraM6&A*+R=jAwnc4s_kw=)EK1lX#uO#E%Smm+q=?03-onYW;*?Vh>0j4BO{T%Wy3=_=L3e9&$}Q9xISl!kS<@xB^NzuSa)b%ZQf-h=|)A(Llj&DvW)AX^QNfC85ub?7tVs-ddk>fB{smcGF)9w1M4?@!Zxe%{Hqz*Ae+PADHt-YNnNvCZLKy4}mP`(AVww*=6*|Q(Kp09|@8J6&RFF7!W-T@UR5;Lun3dClx0X?u&!FpRJ97(0plg$GaYq7k(%6Q2|PEGt*m&T5<v36AiYL$PuJ>m8_4Qlo(Jrj^e+G4!<PXlc|prAYl%%Q<rd1OgNT)_wA<0RvG-*uL<?|4Y-M!ZBakYQ^n(=0z%DzVvF7t_SSa_bj!&MJIi&%SHQ#cCe$6(s$FZfOdO}ImuGbmi?IY#*@DOS!QqoXy%&EuCOaIj-;_l*LD;Z`9WR_XHPimy=W2T_{{UZxa|Ay|j<=ixII{`-bv6JmNb~UweNOc(ax0AGlC2_DeV6k2Viqk`Ed0CrWxWNvi{YiCN;k@X=0H5s4#KsU6vf^k(}jP~ZPV;TarpCdh{C|ZUq*6V;+%+J;DumygLi?P5rgLiLaI5=HhCjmjA3W3Hz-$ig5AIB8tHWoQ%FV!<QEB*XS*jH8g0u5gDz`Jsp#Gc%Y0N&;{!=ZN2!Xmqv|IKBG?W(r_o8*<OI0wtHv29Z&ND!$@&z*!eV1zD5iFqj|iQkixV;a623QrhxVCDs}q~H=ZL?N${JYDMla-Ol!8o5pOVaIte}+Jr#9@M8f8q)?JvlBvEJ^l;gT*ds%f<E>$43m8u&?u0(yAEG{#9&7Q+%N4Td3wX^}9rnEs+lGTSuyQA!_MQ(gR@8(oKGk<MDnDjQEBv~!Ei4nN&bF!(>=wWe0MMz)8Um%zVzz6So&SM|@g_L8{aY^vWX&J@YA2lUT%w2Rc3dy$9oTRQd-rMlH58%CMLC&-;l(w{9bc#O3#xbB8ASCPCx;)@l8o`Gd<fk0HSn}mmA8NUHKD{yB#nhp%m!++Tj>rV5%#f}-a3A<q-R<+)8t)X7W7|4w0Tfv=VRc?u4tSr<Uq)vSvQVi0@qZBm!=Y!3|J5mo4llf6v-X{srX1x?Dzx}&=NThO&8Od&7gXukiJZ1@G{^dpS;tQtHr6rx3cYt>Jq`aCyMW-ln|L+0L!g=nzl(5vx=EcmlK5~}nD_CdAI{sZ~ky8fgOWiIL0W9^Ft1N8Xqp}RxEAfsu=E}GOb+E-m_xt!S#y3b7xBzcv{)l_Gy*sp_0k%d<{>c(eyS(QMPSs9e1}g0%>eRtI+=5I8+Jd_9e+AhD@3<r?_i_XI2~(~&O|4RMVm6R}K<pi$MR`?o#KMp;C8ZQ_uOkpUuF_X0Y)(?=#{PvvZEFdOhchS@nrid_3YXO<DBpukuSzOYc?J{ho$YzQ^#X)uuF_vthZ3d+@~P-+V?6Xs_J}7U&U{yKdRed(3%hI;;#jF})2*wn3{>Tc$hHi^KEP~R#JTnxV;W$X+tQvPVdl5<q5%zu6_@Y!i_9$z-e~@w3ZsrGLy+*SMk0P{`geIIcPqdqL&zzo-HbK&voEp{!=IV*UMN!@Jtr((j;sWTSa_gY$`8HhWJ>8jO~}-h;5uBhHc?Hw<r(&!L8>?eW5Z=ZUT$!!*YXxITDV+FUX8n--vyKGZ0w1xkUV!C?_ny;PIC0dZ<YWI1#H+XMOb~B+X4xBrx!fjDb?$y;eDk%q7rItpp@11cSW46)kx8{`C6<6qIjTNp_>?MQkA^HNwE>>`}oTl`0L6J5`Cx1Sd(ansCtu)3LZxHFxkA4Uq*w<x$9L4N0fjXz!iJ+aF2d6Z~3SdDYV{FH-3XRq$w)L*0~M;b=dmw@t<h%@YHQJpWqntp8m@pV<!N2%_o?U0Aq3HO@OhSi+1RbWvlm4DN&FW>YkY`43R6_$+lV~bY_QsXY;;iZhrh~TxneUICbJ0?J>;RYG8^l<l1(QHTAfOVE&lqCfdK^iht~M+WY?I+=0G1Prar446(f)6s$I6RSWK}6C5Dsz~u@s>$Dr<$z<W{JCdkVhHu3SzHI^DWz;rcf#)<GP?Vl5>jh{JP+swlEM=wrwTzi$9xWC$kMruf^4*C~k7od1QcFackJx+fPQ&&RS*+&t<Q`9H7wqU`WYo@=)5P7!Q8jke@>8WOK_jUlYizh0Nzu5~@?3Yb$f!4hYTv?mdf?94MUrZ?SEuzs)<gXtSwYQmK|-uPqXz<0olaoOKpd;(X<skI8mWzu>95{@*hiO6@vCiaAqy<>A@ixj9sKxhuC{Qlot#>ZI^PQ59HaeAM9PgfLJR%phj=9{w4%4H#ZLzhhwa9Bs|#c*4p1t-XnEZ9>2B=Kp(C7RVQRPnGh@vOUc@v_1W0FW1v+Ntm>i3h#<JmgI>z(rJOwP39FEt=<A(v4Ep1t#efHJ7s#p$Zah+{G9{f;Fb3rRWR!6j*1T-hz8WI6oVJ@F^P2PJCcm@9}lPk<Fixv+v#s#D8mTrlANd5h7{hqdOhTF0$>n7K&AGy76Px%^6C}<nmnUPcbH)u~^wX1Q)fQnXQ*}j_h>Zxw8zmv4_x%jBNLXbXHmj3yzm#-h~>4+MeCMj7!j$YW*XTZ+ik?Yt|uHg7wRSpXg@80cbvEy_m&r4yovbGnF0C{no>J_F8h_{ozp=_JYXi&95gt~FXj12DK!3a1jo8K!(tII9-C24bGPi$w2m9jNF=-uaIbk1j8$<_oHUXdvw?^eK0{628$Fce*+j_&fD<p0Bi5_Fg{*A*2CilT%JL^%G-@g3nrpiFg}G#mN1hSm6>r39?gV^`X+#<3G19f?T@j*_!2A!EkFR2X~0&~b&`&EXYo$U{F`E!`7M(zQb0eV>SV_sXnf!*%fp1c$HVYdFtsO8N4T+*B!rTUn;F+V2L;Jj?{+p;s;Coj2?c4{d-j#I)|ctxaUnB}9&0q?J9b^Q5M{jgo$W1zG%1QZd&WucgAa7zQN-Eh<`6oSvI455w}CIt-p!l9*d)!+R?Jej4y~%X0nqxc}U+Mxu^=Wf&KCC#of&4p0KganI5-vip@?9QB4&=Bq!Hn#r$>Lu}B4g0xu7%u~)ZEz-_+^zC?W@7oJu%|nqS^fi_3`u_C^v{#ZX-ylB^(2hRy92A^EVi1Z6uWAbw@VV%oY;Y(`QaMl@R<p_03-IzX$l|o{9NzQqhY`Gt(SZfHR)KI6*@UIiG~P54Ks|&$ydHFuP0b$lr;LNP0Kt0(LCF{6T-_@s`aOElIQ|lKatPhPl#bSH#mct+!$gvRUA6&;YKDSSH5H56TvC!8W{V|SXOAjTLsQX1?`Y?*ZIMXB8Si<hDm(B1ZpF=thktHU%64kCd7uovTrZfvR(isb#^-xP1uqd@aq+&2StnAmbk_=(=t%o!UJp1@r@#4~{A^+C(ERIul`4@3uN^1UkHI~LW+t|nP`bftd>Eniz8VBkESOF6ucvIbhSrxsfJ9xM4C>3TY4wEfB<nF4C4}0U?k*_A^^#^)^N)|1AVM^4MXU<uv=J!xf@<Xu10#y7l%v};)rA9OBh8?73vap><isw72;R=m;55Ox#2~d-;mXt9DiPI3<a|lwR@4-*(CxpAEVZv=HosQNz1fL$@fusrKuS*9E|AI%6E1n}2;FB6G^^h*bbx~9Z6c_w<qD>JHM-qYPYjk0f*+b7v_YB~<nt`U@cnw2@P=UON7=9?F_GfOLOxQ>S^r83s|k|~0LN9c;vaN^0aTbeV?n>-Pu$^JMe}C-`AWD|J2fV|1~EMjvOMturMRyLq#IZm{n!0Sob}Tp(_yaH2fbDO&1~Kz^}r13lG?8Bs|YKRs7IQI`yoinVtjW{;YyE;dvg#{1{bc%<^N%C&xa6a3nKN`*!@E`yfv($kAfiJdPy!=iOQ6=7s|S_NIKUr4spgI4Dz7nj`M^jym16BDC+hF&D@E-zF^?lqUZTVPBnq=LOoIENuhJ?BL0DAo>EYZ`viGDO2R~~4a!4>KurhK6TA>S-HciZQs$fGP<E7v4enhQf8}x%`{ZBe@xONzV&1h9Ed&tEg9`4I+4<eI$PE@^skqyJT_sBIRmk6A<?J(e*qR?wClWnhuAi^N77#fP{U=$7ljee*_Zjr~bCjOqq3xsIq;_Q2@IYk(T*$%Lg5ceg=KL!1Z_PkzPOM)|Kse@*5tNoMmo%OVxswJl(eZof#&=hYsg4DR&5*8r-&M{V0N5RV+#4Ba^mn*Jv!T(aOV+2Cj!o$GSASqF?E{77ay@(hkY1l<2$s)mP406WQ<p8FVgir#ckl^O+VPSEZ$H-+a_Q+78JA!uK+~0<X>sf|`T3y&udG@&5(>7CZymxA!%jdN`r6H@`MwUmyI7IC)KTjk8}iiJ4G(7~$x>dQRH%~{%kL%hCrvW}&~^FM)rS;mlba5QzWTs-f*7W(%*3oDOyD)7J}NCrOmU|1(PCLrPs);11Nm}>SutUW)^}Nw0qFcd;{RXfH@mRWGdVWmaHJ5vv%`DY9nh&<DAe4m%LnI&e&(E-L#{Jq^T16tHR{)!<_883JT^v}!%N)QR64n!dmXggdaoe8t?7Y7u)Z@@V_x&(lfaiVf+(H$iXrK2$=ZrXaH|zEips!S@QoVm*0u}Y;EKbi)|)1LU7S}mb*X&0TUpNupFBxPr}KRF5bVYcHcDE}x}>^6Qqx%u-?GMUcYhFiRNC;nSx42J#EhI~)@e)U&*t@Ltzq%jU;*KadDX^(RcKJa37-U3T<<<ff7fuF&%!}Ilw#y@1+tN^C7!&0G@2UnaQaD6+azzM!&Dd*Sxpl|!E@c0aaKq0kFa2-9(_fx1Y(~F$h@I}-^s@_-a%^1)|O&Eij$uh@@BZ9DZA&*Fp73=dUKG`9$lQi&3Rf|S#@+0>FhUo7OWIS6EOv3+mu%DlAQ{=F^j95*aA$XA^?1>6ON!;k*&&i)p&OikAjlcknpRqtUsI^EKtYzdg@E!l!h=Xs@P(L+&m&YuA3J0G)sO*kT~?Wcc}=vvc)@zH&oHd?}IVg4%O=m|AozDgM$@gk#SO@UqC@^_p$eL0nx3%v|w4-8Xvj6A5t4lhDifglg;~JUuXRL?#QFt0$ZC?BeV_s2h!?V#Si@)YMTD_9273Q-Bb(QJyU<^kcu4YO^5IRJJf2}!#;|_6ru|@5m;8qAm{1I`tnlTGX%!4Vg<PHMmjY08waGJ|MjS8Sln7pI8?Z%#VLbG!0#sly%j_$4OuSZeSCZ87WtPDGdJ^k+<c<C3l#lgQXA-EiVAZ?T&6JQK^gQeMaA=9V!(2yfb%kf$^><rFuvjjFfr?)fjnX0fl&(!pKW_6mPO$5B}ORt${}hNmOh92+WUMt&CC8wU$Yq%d&R=cSJdkA5?aPtlxy@l?(FTJ<vK{zG>ZWT3t6Ru5^_>$sj%aJigQe==$l9vC6y~A_aFay*?*fQZSVGRgd(68yB*fR-Y9IRYPS#HbO-85F9<KcsU@p5MMbTJ;%H=fLm122nub`hK>^|KVacA+qc0_Xd;Bx4s8d3s2H^w>5i>SD23<pjGfA<DI*HjFgB572<<N<V{r5+Koji7qzC7@Xf1t6lQLqN*bll;8HLfzwzKteg{7!&t-!H%;@zdv<o~Z$<cZl3+#Hm-dLU7!!bfu)}o+y5%Fu~nbsc{C!14*`bxn-UI62E`2l1C=Y%9(LBMkKXI2eM+Kp?#}@jQCsrig&O~N#G>-6y{b>%T8aE9<Ee82gwkg_tmfHaGnOlo6~RbV*_v@c?R(?cSrK#UT?%{aW2tpOD~$uw}P{JLkfjQ+bebQPfTmtn-%e3{7h(Yc_YoPawR1zODV7P!{zrv32da)_W)dU;?7VlKtejc=(}i+p*@Oc@$6Vw*D-^54yF;RuT|%k-oAlerx-YDNLgd%&W0zyhUu#tep1x3^+e^4hU%<}7av=;gW(umjb{-{)n|TUB}OhAysVlOzj^ibes=(tzG>IplAXDlTqekb`>J8h(&pdCO`v5k#~+{WLGGAS{PYiqdU#&BQ_jsK2#Pa>gr^~z?HQTNVmkwlI)oo2+D}%jm-CoDsg4*KUQ1VHsvtl7Mittt&Jf-+;+~0EL3e5sVwo@fWlseQ`!{}|dM7BXbftT23+Cj^T8_h=X&k#Bzw-p+3|E%`$Ge6+>r~D@-wvMehH#fxLlkdv$l?%09B0WWz<BWQE8WxlJT{g~p9j)QA|?S(cB5-pipas4E{k@o^!9-IH=dl^3eBaTyMwN_ybhJ+51a{v2ro{m)p(B|*fRt%pAksD(YuL?P;kzpyIm_`2Pyw2R_NqY`zpx*jJUZ-kRhG3(`H@Kinw(7k8U4My=1v~O?lmRT|9JlXot@p0w<=~J*5DLE44_Cvd8wf+$!C)gdiOd+T)(YBvC%8sR!EFvs>;)7W%f&xdh6J&@@L@FO`uTvf=`O`!3noaf|QQSvNYT`}Hy$Q7E>jec&)u?uLF$6RrIc{N87DFlKoS`Ev*p(Bj!oEmT?Mk(C0eVpek0bahRWndgZ?(nIBEiIduBRW@AWK*H*BR&E+ZYU3MqnsXMg@D`7fc-mNc-XVk2&ya*2sa@(yP8XSFB4r%%p1>^oD<q$mwIb|T-G{)O`{~a>Q=7rj>-qlv31@q3p0~$V5zc)NtGWmAYmElYb#~qI4{f*oz*X4~pun^1K292nf8q!rVqL5Guo<W<7gMt36*VPZ>wf7kDX$#Q+Qg48KDw0tvY%Kl-o~#bA0POJT<#@QGT}rM0sOS<t1NACem2kgZ`gt&sE+(NzgDh&4O7qL1REr>FJ*TCG7_{u&L(YU&uV?yh=`*Kw%WuW;T?udwJphVK`%tGrAo725TpxeNAc64d|;1u@+A`_*N>8k^Ybw^Bo-HYqDs)!jNV#2-8^t=bd?#-2T3OV%m#>|-v04~_GgYqyG|fvY?>|l%aV|$pO>}?J{uqYP^;C578O0s-U3T^_tJgia~dbDoPsrJpCd;t7G>DX^JZdp(iKYFbpDkb0UWwb<t!%?ZCrs`=O{D`#&pN|uM<rb`-MOz{@(6cSQC0zAC}mw1;yB!9eozdQFAz}x-6HzthUDt$=)MBmSWfeH%WoyaXux>91_RaL6g(`XP)QnSAWa<7#~uaNSB70mANVgidS{U$G~0_j>&|=91C(XHV-2X%mn8ADo#C@Jg55dYz%qsjE8fUg17IeUKXgGC3?gn&j<#q?R$XL`E-EommtN{B$BVEwJB&v(pchkro~v$+rpOZ52e7W+-k+jM<XgSbzrU0J6a0rM?832W0>^e>lk!Y(<YY{`AJ(mfPlM0>A#v?+uK=zqS<s1PbE;*Ix{^S&SMT|nW`AA?vAL9j{f7sH}sOvU5x!{R7(vM;Z%+=v`GJGv^{;l6qZYOe(&?=Sfrrg`0MeBYziAf6{$Eq<p0Cx4*yg-I;&eL&v6M46PIxQ-`YEsnlW<Yl%QIY0;?ny3i`2^-<XP}16EF(a;xpd_W|8Ih6<$oo|mKke@f{~`BULb&VDypa5})9X3Yhq_QZ0N`Nd$vQ75fMYx2n@6Da0lo|+=K{H^{~pCsIsC3FLyxmp-f;YgS0tNxG~qg9l}W-nj=)HNcVJ%}9?g74a(swbon*+&Yq40XksJ;^LoF3>QV2UwU#?Y<T7h-t{m2vL9Yw~fYaPs7%W5@TL&Tf6UD;IFfO<o+y{^O?>krX>Em!S;7FOph->8?OC*I2x`^YzL@9-#0A6!_WuW*3*OVY5;NWOI`S+#<~{qC!k%eh{WDEk{*($4#nK*?Js?yx(nRMIg(|wLed&5)cSlp&UC;1@}44$kO`3Wl<R9l{__dMy&wq=Xh>j9=xU_c8F=x>E*yv_7`{#f?To#&W3iCd({EH;i31I?cp*qQG00=Dv<=sRZ{U^WF2(<y&;ociJG!H(4FBKjstnukSTbK&7@Z%6?k1{>Up749Y|A>PaQ88tfB-sXT(lJlsHrzR%q<E~8$?dbD-z<dMRF3x)$>!U0ktiGa?jSLH$&8LG|R_jFJTbp1B)_0+xfN^BT;YU^{fTw&lsqA7^C#eX?gGfZippk1^-@l5{EBi{k%Pc?1B~)iGD6!Xm#rCFUHgIR&`L>@hJ%m`psWm982~ykxZ$>C|`Ko0~9n2lghuvQY*pgTa!36lg4={#Rgb~1X{6mUilhv=7l<9A0Ei*C7BmOv@8?DU@)}spJL)(3b3YHzFcA;N-$8yn-K_<r-Va&*Z)PAbq))6XS97!z&SV^EBK~KC^K1`{T0^hX3G1y<3D7+j*CPm=PFr{sjGWECMwXS9hip^g@cPW?j3cq##^~4ta{*?W!K2lOO+tp=ekn66_L0Ts?cf~1TpgE<WM*4cH|86(A|5v7U`C;KhF7S4)B(&Qf)6T7!BHzEf|aVMX$W%Q=abw19oVc3MPbuCN;W0i@$cH-2wr>e}#F0z|g0L1+2Q28Jr`voI+R?g+JV^iyDe?6t=H92`A-fYW6SX^;|<ZvuT<iqqh=k$G0IyRCZMyi4T>F7qMTRNX*dxiWNVd+}AF}?0p+(c$2d|S`QO|d#pagb@kq1U~B5_>{1_`x1(t)z8q-7`Z@7ZV$G`)@+_Dv>Sa)~?o=6Pj5>Hi$Frm?T9}@Vn3NC|oob5jIPF8ZIz^nfa=oobS7h0l9o)K75rK@;YRv2@T8EF~(EwN~vTD<7=3dt#kFqY!iWPZN=LxqT3GK2<CLk5rnLQ)7ZiyWIL(<{!Z@hZx{givmev?7~ZbnoQ?p>gA*NkHZizj36m;f`}V&mQ~V7XY?^vjqH`!6ifC)S`?!t6Gll&NZ*69;UmbN6dg_Nd03{Bq@AjfxigXTpbSMK>ga^Z>gnXL6t8d?-k_#9M?mNZE9}P!$fw?Jb%)cW1rpQ;Ez1Aq+v4_)7J)U1##SJHQ(L4S6n1>4FlxrNoBPNYom_1?2^=JFG_}k{-_R@&g0Sv5rQ|1ZW)1rAcH|0rYL74FVUIvEjtONSFgL!hBpZy&esya)HE4jA`o+%YV1Z!0o2Da{xsph7nj|c;^FZ#x%LxwRxIjTma<5Q6|px$ze$QLYcD@6}tz|U`ZVqsMP*xj;-PIj=x^IMMVMAfC7g^jd)sD5whXAn6y5C-VUvhS}*uWl0UjRKfwA^G0{>|%&GqjgYtc}H6;pSCmfEMDxsr>jkGZUmLo*NRQr;02y+h)lDN$0qS6bS>)lg=_ZaS{URsm`PD7JcQ;-Nt`hdbE6PQClz?8QziYWY9wP68P8PPUkG=<1WXB|SKujK;{5M4Z&{>`r(jtMYAY;g8Gf1@i<_f>LNc%m^3Do=mQ_%!cB{M3MlMcKaYB#qwIo!pH89rxc!S7SMBGklL*G!dvLps?_^#+HB*dnJ~LO5amSrN;EFS%BZAAZy9t%HoCuB<5gfW@ZvQG8i+_K7vuiJv6+WI&a(Z;f1Reu4hVYE((shYPp$eI1#ZeN<ki91U?5eTkEGCOHvib)CtHV5VbwZO^k2Z)cz>M(h@b>ch9Tw0Fa$}>>9*p)aA8E=r!Mh@WjgII_k0xud9F}IalvnvA?l981Y*aKmfSx)XepSb0|h<{@3iS0~&tL1EYrR{~2OzC6)@TV{DP9pX@Hp=K?M|{zIxY*oAbjXqP~R>%8Tnz*&Z;(b1V-ye;2N^y9tA-3r|7{7;!n1T0qq)>lwt6tf^a7hqpCwztgEPJ6szTJ2vDTg$k%^pQp60Sn@EA*Dh2;jtw35le`-+qo?*aUH|%?)Wy8A*bnLVFB&(_8+ML@F=(kY7V^1R<_d{LSs>8cl<7+hA1{y_7LwLU&!d;^}kOhlAuo5DvkHetCNh}?bGNyFMm_khV$YCw)r~}AErDSycOT!fB2GYzD58ZqT}c5zKl?-Ty6<0M(lGs_>ras^6}M59fRbDgnGtu0;Z~C%)o^oZ31$%(@c!c%4TdbZ;tJ7T5tJQTn*`nb(~?x=KRjYCf$K|c}u3d#~6c$MC}=U>Z&YwIsR{sb*l3re!++75V{#Tg<VV39;4sd^PFArX9o6bP<DDx=A6lBf`^Xt@haW$qRB=U8JH!!-u0r9dYB@b?}AqzC7LIHyW6sZ45j!z1tg}yPcgbS$^nIDa1;??Fc?nKPjbtxwa>pzbJhibi~(04hp^Jus^V+u-B6Cwu=2s}le;=_1$-nZ%GqZ8Zi9V-!319Zkde$*6dB7k4j*jtQU9pNDSV;`QlW}i;#?Tj%Ug=-3m8W`P>YfwBZ^K|(D14o=hLrTrLG)%7fVeZNQ39jY()5~U9{FZq1KuMiDQ?Tzyp0w4v%kF?_b$0S27~;@tBS$k`KvVG~kX%`<!TjRL=mh@tSx2sy@2gBQz*3nz;p<hsx(&&qg+UeA8&=zRfHdy%h<UK#J>0;EJv13=J2Ht@1T#K5gSM_~N$BRNFE%1t}t&##cz2lc4Qoe)NMc>JH{mybQXR`hl7}VojQ@fg~bXj+-3O|LO;NR!LDcmu+!*xvRZnXCZ;G2*-~xFb=(qZuRp!q<sO2(|TOP8^B061VoR{$p($C4p6<Zi<M6K<_dJLF}FWk>%oSjD9z&cOKB0&_i9d?IZf|Nr%Z7v=5X=etvFx#fT!O0WvFX#aMK^>{3qDMECHj1Ei)woL#u%_uhFGjayib|_^GuM&7>7{1YS6%?pFsd_m*gDRX}|Ux}@#9Sk;Q<?C;^PmV7zXaou$gE!%}VguoTIr4>iLb*1O=d8t3KKznLR)NRie0WE+`J$T<LjgSbzC|eh64Ai`yleL0B>>LEYC(G{|8FT}^a}r@Krvh3miWsbrYDdQ$@~+gIV1>aFayLvvhHQ!xk~tuLR3B>7vq45$0hFDR#h9{uN`1d!Gmvf+m>e8)hY4Bn6+GMR8&pHXLFRza*&-^v{&~<mTS1I1ou;R`E0YlogIn87eVV}FmnPR;D9G%dd0xov`iQc@c;Q0{GRO~CS7UjS3H<=W#(Z=V7Nr!w4Uu=6j}>+(p}?d;1eUczx@$8&`iJWZ-7lyU8wz`%Z6#Q002hIPX2Xso_Jc8*NciNue)}oBXZ(xs%-Due>fblhL&6}**v!}12&9{UH9;8IdOqk^^b$meny8!<bx8eN6EliziE#rEgWQwZpkgajf_b7?fHZN`siZ(0HCTFJU4avdA+do{$yI!ul=pGG#8yUbXb~{bh+bENL|Fnz!5upx_iI;J#~~Ef@k2`6z-gW6FR*F@Sjnk%X4DZxQ`sC5)yB@yqiO2;;o;R_5)8R_1z@YQs+F}YXY>PF0l}P@`23&hR_g@9?E+<r$oInrXVj1>%A`OScIS!+sQ=zM^Vw%*&BJlujhr{{tDCQl1xr6O{=t%sJ=Wb2fr2JM*f5slU&yLa1m$?WsQkp^?y`YvIW{31XR@|R*o@dIGr|?3a#5%ENVp-}oEv*o#_m`JEw^EI!DsU1O6|6EKZ<>PN<`7X{sXo@NLHsbG3{{IrT1zPwCM?B=&0Q?myUM>&MLNW2kW)P@1op|pG*z9M^ukiAx&?uAbzr8bJyQ;6+<Wm4mMV5wXFARn7t6Wn>3%<U1gLR%`yI|YySH+W)YK3pXDr_>)?r}2N?76skTfaqI!{VXKhYfG%YT3j{)FShC!8;zpJK#1%sJ?m{x?J<uWhSM8?wK3>oOzBUeT+2+SHh_a<#fWnXng2Jh7)qGPL3NTysgU{ODdA3^7EOdC5Tr&f)&de%uy&b*wnSjwPj?KVl1#k==4cF*ZHizX?~w+E+tl%8*kwE0}jst7&pzzt~670cI?E@VejMToU}63`8m!`p;%>1H4hpk@(8YvD0{4=rfR<nP{;?6+kB6<SuF2X#>>?4Dw$wvGFk0$&N+9%sulL03aJeDF6Wfj@jCL?~nWsTu?0C>7g(S2iFnl|G9mDbGBEn*mGh1uGj|NP;jCyMUGyQCy*M5raclNDCXvcm<<_b-D(u<D8+^hKE@(TUdB?t~ne-jxt(Ge`Fz0S4c~V7}is&GMAMQIGH(%kS<y-Zi15enK^z%Z%UMC5dW=1{3miz^hs=<_9@VyM>0WiC6?*z_$*~Y!I5Q6{K-lWkLI4-ze?U=VR{x>R82Tqoor)dXHNxcsY(|~Mc}ru!_cPNr^KZKi-ur9hEecCd1Et-t^2JBNuXPhDaAen=p<b!gmkZye8{n9AVd})v4>1i^cP!nR$%zSN#X7I-{M=jmfyKo$tr}qL`#Cx|I|^<-$vPo`3VRJwOqD3SMGgIyI`WIiywvFfL|fm=a)*ZIME(lJDs3qTB+m}ciPWAU=Uc)^m(-g1V|B~!d;&i8p#{~6%w>4?!_PE^`c=MG+!)%MlG~%9yoFe^3Pua0Y);F4ITF(J-C<0A8wwLx1kgc{W<p{Q$8MY05rv(VO5*}lgb^QGOo_p*F>~n{N@VpRYa85egeBtEl2_Y9FiP(dYx)@wNCtc2@GPVhz@%A&!fp0PW2WM6a;9WfKQS6uIH(g$F)*fSS|&zZQ_v*#3LKSp)<@<zEKC^4sp+iWe(vdL~%+LlAd&rv2ba6YI<KE7yN=t`N1C+bO7kzV2@?cGMMNS$8fTEq9*DYXB!nnv-1=*7l)xndMwR7yPN<cK<eY^^^i@!*MAhZr%%pUHCFMI6au&=9ZQ>IbwVa2qGMSJ174tp6laE-LJ)HF!umitB=6C_8ePl?u<4H_+p77&Jnf?4{sTYQ5FFpIWU;25x;mufeqJLaroNCd$=3hZSgpQl*)hF{_<Uu7buMP*GAvr2OFz}~Kj7XRl$*v3JhJtwSv`FJ_4{>vsn^jM?~c9wGcMnBOydU!3~U1aWE23?%)>JZ&Lmi0tunaf7I6_2tf=nPxLr}4LMX4o3YXbU=+!$)s!Tks>7;+-8@&(fqX3nxfA?(7GQu@+fx^~9CmIl}g6fjZWf83Gh;(gfhL>iCy17G+dX_F&CysrGu-L6oXi<5^#}{7>n9C4+j6LCW(v1sYQm+kh61U5FD9zBF4~4)7ItF4Ox;m=V8xkN48X2c~${Zk}dUXy4sWbhX4`?*1;K6KPSj6oNP|03pSnNwTU%rE#cv8Er#5Go{k0MAY8);Ny&x@oj_m?GgP(lF|Ee2e*g-%u}vp#3kG7{SjVw+Gr+sRALB)Dz^!5p|oir@7U*4Lh1r4B&~u%34QM)R!_V-MRBG=q48l?szsn*_N8`7;&o({U$&EiH~nCRGAp!A^tq4&!?CuE?$7e0s|4A5L`@5@91zylRGZLBWfXCe#enGK<iN3qG;A@o!57Oi0DI_QO)|)Rh3I(wYfWK^-yO!d9_#6}Zi(c`rlovJvI;B{DI`qw`7oC|~UXZsU;BjJkC95Y*|@{bw|OnMCyb!0B^Q`4j0GdFyg-V$ox3gSc^y$rjnUXSphg+ryGkfqWF9u&X!gn*qiNqAanG!xD5v0$b4~7Dl8iAPYV%KO(pps{wgG|9Z^CQ6&c@!Hk}KB_Q~R)L`IJV(F>08r}7j8)JX=Z5vrH^wGPM1;t2^1=(lJaam^*2F)e`M}R>I_Rv-nLAWCl)f(sr6Q4MZU^?MJ=Jc{Brk7jJ6mBFoRVt5*y$9{T#FA`rq;1x~n|L@G`6iAfpxOZQ8;;d~1&UA2+`Sj2?-4gbvcp0^`jE2+R7$Q$CKqKrGP(w%xA*nr$x=cNG!<7wW-?()${J`Yrsw%DybYXSE382*>+$-LC?#^Mt+-Y!V?aE5t=s9LcUj>ava)>83p${`0V0|5ii~4n5Ai2HgS>O{JhLmBXsD>4F-x$kXw2Hn@t@HCqX)A*4F>JdS`feEkx3Zs?CK;CniTthtNKC0J#)!V-MYS~;9Z5E)DuJYHU+;aNo04iuls&bn)bqe*s-hvEGuuohf0)x<Co^U<6!LmrV?qfweWGS{1JqZ;NV9+JO>p(x;}bR`;|^45f?BvVrT5EU*pg7((_c%?fL>Zi++myI_d(Q3B<Zb)6h5>OV+w$or&M8Ev#xvVRX`UXZDU)Rs)33Y3SeC6d&(5;c$qBUugM-^j4h_!++cnA29iIAgLY#<v}3;_#{^zSRe&r<^;mXQmHt?(jsWkOY9<q5Q5^rcvi4s6U4oR<taqo<O9BbnPR~L%&3t60e_D9FOc0sqf0)}K6xQ|LyG6A6tf&R^T9Aaw1^1QCK2npC6kmikQ|d_<M4~l;*YUwJKKB?92D7Exg#g8|Cu3-^DoE{9D95(!^kZfST1!xtA=@W^akjpV!G)kTV)^8>(?P3*Nd651@%zEO+T6QaZ6O64Uvw$;*b?F;#Y0B5R9_rap-O1Lxlgxb<YWpf`gi|Jp{3YH1=`7=Ng3hi?cS<9AF6y8P|tqOCDoJ)bxp*#Zf>`M~5J_4RF+qoxK=C+3;M3F>H)q>*V4{_g1`Fp<yHW)N7}djg_%<UL)M?hJf<c$Xz{PYE^oDq?r;J6N&n~45s<2->Tp?qKw_+L=EUHIZ~3{I0alzaZmH=5gqS5q!ltx3mH;@tFvVc1DU%*2^tqHbTTSLs7oEp*7+Fq*%O){IDPH+`1W>)&#(OYv(2Iz>quv-At_sLHor!KmWNW$pvUO>#(VW_p#Rr~GKqR%BRKBUk*G4P_k=`qbOL`URk`YbhM%Lu|NftqZNTrS@dhsL6i9bJ*v3=nH9?~cRL?d6&x-=Ssm10|$N1LeF#XGDdg`tUGI5<52||;pROsc@Z)xpcY~aw)F9<w}$Rc%YXOIoaAMvy-c+0O93)YUWzAR;us8-es=kOxKF#vulsaQf1_!w%fmA5{<@`*&<H}*aSucCIF3N5TK)7+4D{|0X&NHw&6zb|1=Y+8N**AX+Gkq5!!c3IO|1O`|}i|^u+CHvf<(IL@EAsKAw7&0lnwfpk#r7$H#N32bVm0LOIWhudcOpka~UdZgfzy!An_>Cy(mMl2tQYBjCjV4PGD2zo}P_p9@q}ux9#M!=Y1{#dW-JBsI9}rCQrh+IXtfE-2|NV=-dq2Uk!Ngdsn`|KGBgVM;JCEgy`+mX_<gY(v7+lUY!`b{W%vx18D!q#7)ARTKG4%Qhj*d;{@_jSfR2gyT5R?GtjU|DIzBj5Liv(DkA6sI&*I4L0X*`1&u0+sGTWi;2G)rmY=36$2+SpqzX1;mbGpU(&pygJ9B|L?BTHqqb&6G}`#4W4-rX2eDb3++EDzWLuUP2jKo|vh0Zt_8tyFs-Q$%sW@%y^94$mfC$hSeQY;p2gG0H3+~y7c4wQZMos3C@tdZ`iYUFvfHMv)6%^4EA)Et@yiHuf~SWZV4T&XK?w~SWx`J$er)H@5rdMzhva<x<FS*kh*li?%8!7J{nnoPffU^P^8g0lQTQYK;j46jklcW%mh)))^vcF1eIq=Xxrk9VK`rfW)Qn1WcOR#SZ|QP_m)FFi`Hvfd)0FvJ+KY8ptJ>L$eF$`l%s7zBnvj12jU6-)iKW9VY$||V$-$s5s}~<J|t)W`e)wuAHzZ33Pb)2Z9D#>)nSnI4H{VeOGaF_)K5z<Y@F!Uudoi{7N@%3>%)PXV0e}SmcP%CT!kyMEo9=U$*Aln#>rU6xR?*t`CBM;bJ%wnt$X5jIs%wDBZ}XdM-d7u9k<_)Kll2C^%%NoV7PA^c)(^a0UDl!XtcNmPtfI@Z<R^%ZptP3=+w&b*+yf=an(sWh?zajSri*lI^=+-?_`fmb6vxL*Jk7vp(OsPw+5g}9gxh;5#UUj{?f&vtIk~YGzXSxe)%Gp9tv5F#O>Yqk3{DYq^Fs7(?MgI<#as7jE6kp8X#CMa0)suWy&vH=i&t}b)C!abcySX%uE-QSB*coV`_<*`MSkB9{Mav{o)>gv60a_Db_!;r~nswx7Z`<A`1K}pO@q5!1z!$|0SGjvYmxn<<uS<Ie@%X^Vu32+R(bhi%yI3AP{g?TaCmw5c!A5J_LxH%Or+X6Yd;OC$-KdPW2f%-|7~x)%A<Ct9eGQpGr56-!_6RExzMn1j4Jle)dWlB`!95LHtY1ZcF@iNprp}+!I!X+!S5d135uzWoQP^s&b+_H0ie)!ZteI0PBzKnwCJ7gStZxHgtn%U;CC&U~-319Ia}d^4^A~Dd=TM0T7ybZj<YwbCyW%AM|6>NpN;7JB8*mtX4sCh{|TrQEaWiY^|3)=p0>Y)O|GOqT6_xXvmhMF}Sh|z+-OZ_*08z)rDBzcTX~PMf~5dRV_aV6|oSxjLl*23U?9`>G{*)$c;*{VcSdyfIdok$JDkZnF-8s{T+SY{vct6^VkKkE;$dw_liIpj}kS$hkmapt4-%XjQN*kes{bKjH3d5?0Z2s?~HISx0JYz7W}K6C6P0%Z^62t+q$^h-{OWk&+1|P%|UwY>w9j~=c*<iv(Qu3$KW4sCs>+fe%agUdBF?3Te>HHjsnL*wSb|-U0Hlwe%d6-0M9Ur-+QTB^F9u|NYoek#hUfQ1^3DhuqF5a&Gq%N-qZ5@%*p|2)^{cu7V}M{wX2T21-QNXLI;nxEF&eB5$lExBW6w)-Q54IJjmbUfUb_G<er_v+6B-n6APF53E?_#idT7LzQDrj$CW2IuKj2E2hvZ~^w^PyZRGd7h={GmK~ZZsL`SCH$qxqmIaR(!P;@CGZz1(QLSE4}Zq&g%!qhjSMo91-<g})ifx!zh-8NuPl1X;1E0TKSB>qC4Rx8AzJsfx!q@M2$r8auLfKGVVMZbGFCV%JIaW@uI+b3^T=b4Q|t_;LmIgAyfjvbh)P6#ASa_?9wI-A$2Jp^_)D(Z#m2nislEiTUOIk>8dB_Np;u*##@+`}3aR21JO!(G7}bPMVsz91-{w(<PRW1z97jf_&wYcCdcJQm`n(_O`Z*-twvO*BiBt*h?@f#SaMgD2q<6Lbv~xw=|@euku4mTijC7AI0-s~O1<MLEGm$Pp@Hn~PY!i&UvrPT?qzc9P1P6j(U}&7NB&oC89nH~<Kswht%#o&%3B8UB(yr{%L5%!}!LUXnwNX8A9R+Hh5Dq`uYv3sgP6*jWqEr=5fv$8NB)123ZQ5Y-!AWZVpm#4oZ6Z&MO9(xaQMf7}+vUZ3=y_|o~cs?pmI0WMs5JYQFG9eW#p5nBHVx>yVAzC6C?YVOV!80Ffy*t|nvogKMO*wPqBZ6TlDZo?#esZU*=^&QJ-3cb3yEcATCnIu>unoDRv_mr5n|1D8`i)Dq+c)>x?vZLc8ea}ulH3)87-8tb%VX=`zz+M>FY@XO|e)qRGKad7+i#{sW`>pX|SllRVN?uYxRWx`so+{4|C+qM5neYw-53^C%E!j_Mo8^Dgmx<K)xr6-aDEK`V_&L|!1jeoD^6y%8r)w%b^i@~7q!>nf@6)i)_IFmObK@^peJinuQa1GDm>VrdpDt<Tr1iAKTkB$9%^j>z0B)MeNGflErZ;D&(d!NbrH+f3*0*A?CXG8y<%C2#79WqS8RaJ#=c>=YifSFvSgGIWhJQ%owx4KVU?NT6M$I+Lpu?TH>a6!zz)Ls1vdEkxzKP=HfBV`Xtq57R)gqa=f@v#EtbFOjSJaOnMB3q*WPm}<)8~z1l2fHlfXQNfT5PrymCCY!_E}E(tv~+i!J>>OmGwLLACSN@9b!RjV}Du^rNjVC+*(qbe}yvRAxe=WM0Bn(9jaP-F{Q1GN>5Wn1&LIm%t>~sYQy-DfZ~TFuldxjyeV&?QPgvU0SDpMN>_VRgOYiK*uK2hqF^vnl3HzF+Z6b!SJRdUJEq-rJ-lBve7b2uIV&kgWVGsUuvhyJ%E238DlfmBl=D2|XjS_?#&KB49%X<zQ77y!^0evjtLY6~7n`Pb@@z3?(MJWFmfNoR!C~6?g$V=LrbeI63ViPLM*sLaqu1Dqkt=>!hCvqjtDz5fx-^g>A%vF<!cK={!T!Pz6#jK3Cc|smVb9>>NLu0#{8G>U&z65c|9YGxJUM`7oYl2hcmjC$i$xl6C*~{E`lV+{?xBb3u(_G1h+q6ec}B?xy0hJ0Z^qS+$BnD-J)380)XK12{nEQQ#AJX2DEY0C@m`;7d0S?uIvZbzFkbdj1F*OW>+g}$Pl-DcWIk$eyH+x#P-wWil}`IagHG66;-X(iq<Kz9<)`r|3TW4k<idz?(UBx4kdM0vE3sLUyG#yJ6cV^p6WCB_vne?<IJ1&_m((3UKhoeP3s0iPvq@1j8qh*c1=ijwu2*2Du?06&2&rtNLQwrC3l5#r%NKldU0_z<&lZtdT?9t&XF0V~S5v|X`N_df_UiX_WY=@v0j>|)N`fMkXgib8&haWK!Kfnzj){~oW7=Ill;fD<Smm|ZY{@*PckM8Jg=~w(NF0xPH?<!LUefoAQ<AHt7eLY1&7r8|3*;lfmw*Bra4&fLLr0UXS5dpHSh(k4|NW>U<QBu(OtkG!wqLqOEj$u1$@!(3EEX<X2!G_nTxa?|WqkTs%->ii!Y6|S7s|B6z@ON;C<gh%>*E$;q=1GH`N;&j4m_thEJYCt5^oI+hyG1d7-w{4Cp6KJoyGQ?uuAKGl%8sBX{U~S++=#PtI1UF$yjso(kvXJ7U{&2j!F<tnH#BgNmd)cA$QbmfIfpKlb-;`DkB<Xw`WOw?}FI4t0I5;v(^=*NotI(sy~W_yUcr{Kc1dsxVwjGgw~8IYQ>KJMI*IIGsHLT-9;k>%kDc}yu3+-{3CJ_a%b#x-AMGoNb-IAsGd62CCNLB+WHnSGfO8Ph{(vwRlrMuk89Mbin<_{a!WRIiRpf$ev<u?$@%n?-AOSAa3RpDjgkc}?ly)K?%TEO7<1?Bw$YkS>|#XlA!5@vYJZi0?uu{zi30sl0l~*8v4VKQ66<3@Y0n?38RR)Cn>z^5Ic5G~rzzRVE23&}4Rg4!^=p5kx|+>CK%aBTPM9z!t}ZTtzQ4tRe~v-O#~TgzI7=<PXSLD#;sM6zp~AARb%e_bSpHUlB8x1&v65Y?`v3k9x&^$OzhI^X!LDma&xUpFOW_3+h3r^I>0AVY*zcDxr~H9{LPl-%<>S8Q%|n0mR-W7o#12G!Ili!jRPRp^%ml6BgDMRXroLVR!y0}khFkW1mAZC%vSCr^dMH)u2MPQlb34)uP}hsXX{|@k78Af0mAHF2`uY*1PQL`mi=f1L@DaXGY0d7r-M8VpS*H5eMc=dTy?qbt_Xl0Ct|lAcry;%DcL~OUK|QY3bL+k^rcFsg<SdhQ@ew*XUd4PlIvR;am;FaFCAs8OFf8hJ>ljRNf>`{Z6@gd85rvqGe(@8%CtZ(1z`;TUg{l8Xe!me^@>Au(HnvEG@u!PM{s}1LVSH46NV-!Za6|XS9J56eBqN?rc;WueEMu1+kmns*@j24JeoHkenJNPnI~)JO_;g<-2;@31c(a_U1Hd%$YbVw4hOKH0I7t3#twSQw(nMCSsQymf8kex^6_z#PR^I|mF?gp8IkIySTfE(L_qYr7kTQUn$9<T_N%M6gb)qjdKXYl(W&Out{5C9lEaHo`KM&uxR78#1?Ck3QMvvo$s?S^bqaDyq)UIG(0&IYV<12|Zq|z3QyimC3{6mQ=`WmrE2+6IEeQp-j?`wj46dJ>G%aQzmYd`N*t-k_q6FXQcXGK{ZLFS=Y_W^&_{L)&YkQk#c4HoWN=0jnE<(LX2alh#cKHPFYgkXTC&fE)RsP(2YZA%j7)a)T3spCg~A)*3lhdMp5MUw)*Jm9kwkFJd6!|$&~N`zKK*01b25LSxsonPON_eI`QT5G^Gm|35sm0}<Y<84XGQG}*PI?4{f+zQj=>MT$6{GDbr>d0zqzW(9=jh@PRo&%*YO66ARjAjxea`zP?S^IV7^30Pz6Q|>8Wg7LL)L2)4MS1hDbl4y|v2{Dhr^3*m56LE@%aVUp;X5q4K0N`Y>1}Xe|ILJ-h6GIhE^k4?XuAcSWX>xSPt;BO3Drbr(Iw8jKsDt#yo9fVu(2zmY!5hF4n|h}+&adcgF%GehKiGM^;ysD9XCz30hM83yQQd8B)k_t+&+s15Yj8Ihxoc?N-Mc9)6*WC;}8=yi<8~svse`;;w?!>&Lp9AGV-nG3KS1wkAGSM^K@}LiK@}vb#8U~z<GVwP)vjDIfiT$9RlEmN4S9i&^uyNWdgY~c!U=K?8>UJ(n<2o`?u=MHeU+<{1{IqurqsWqIsVAF2L&Tw>;HZC5}d0Lwb0|0Q6HR*KXbTXFDXT9*<EFBfCBXw-K}!(|Q)ER#rf$xws5C`b%OM3)LNcqCYq2em42C3jsHa$^4(8N{Gun5&{f7_dh-GfBmUx2(U5YBn;+Y!#80lbqu9RPEhQ$Se8uZK0)gL-J6pKRy^z_^!A@DKc4n`!sD8hb5)2+sDy>)MJf@kjQ#zBvMRcX-;CX&D6Q3S7kSf7%f8zK+%e&*u<<-?!M)5q%=o1^)d^KB(#JGDW@#?ySzvoloB(BWCY_u&a0aCkxF&E27HulX9b(=R?+M)fSW=-Ia91Fbw-US#@?a7Rwds=xf{16W*;gVX;_`fH)ZoGregoDpxvIIlC|Ke2r6ogblH<Ht{1Y<RKJ_)Tf!2l?fzw$73q4(WBXQ^k?JjLtjCiu!m7B<Q9)hZi=f&{T8-oV&Z?esD-%&ZMvgrDpAYsP+?~Ik7pmo9)rT2Pi9?lF*!+<-ClR%f`GSBLIVINme{Iq@JUNPyR>El~%bdVO7!*<Ki18TyJ?W!3Ay^$wj62VS|SJ_^Qy(9C@{;}IbDo=*s$dB%Ydgavpc9~4CUiA6fBcykS0tLQjW7Y;;a_ZySkX3yyV?EwOQHnGNPt^ib-NUEW9<HX40ix&KFDkkrfv2^mbB)Q8d?lrW!XbxQ6I!*&*q2vjQ+)<G5UL=v;-uVi#U;IU^8VH^<4_Q?iHEl>uksFdHXOKlT(YhET|JKOX0BbE7JM;;JMA8<dFS`gvZL8$xC%l?2-kLEi{au$Fmfqv%@ta1=((ub<zO5l$>(fMwt@(+&}BPJ1mc;QQ*N@KgK@Lh7^`q>7OwXsL%fFox0P~Y4nHMR-<hu$IoGSfqT5{t<H;Pon()=;lGzGIzNf@l85Tv|{<B`xdc*1@<_{5ldNR*P<e(8cb6DaEeh$w>t?zYOGditV>TpV>%bN4iT4+p@&cG{2AnZGpYs?qwgwABZK{&}=Dfj#hvj#zOJKMF{etn0vfh}s0{fal9Qztb58)O1X_7*iy@0szYuF~<KsdhZ*-l>h<sC)6X?_`qunC#PLK>CcDi@=*UIdOg+KaOMFvkW=HDFxK7j5gF<009a^aHF^r1f4~iG1&hG&|pjLPNxMaex)c<Ai&df*H!D=M+&`Wm#yKgx--~dEJ~GFG8I+iIf|*Nt<E1gbCqxx7ByMiA!T`#682-$914&cXXPfHG!##&hm%;(KLnLSp$YQihK1Nfh#41K40U#^P8GL@a9*u+_hsN2#kw^KI`?J0p044;>d?o=Du_Zv<VAGVi-7&gb5zF8iQbvmd@?1|{rpOo#!>JQ<Q4}k>w4{}9O0jM|J<|X^g6*g2iW<62KvDcEb&QE^PVsqi-1$f)lTZ96C;pzgWs^Nm}fl1<j<&nU3Xg2MIT$n>arsZ%_e!I4<AE5a1yll@NxMmv|KA;5e}X!Z1pIlKk)2WC4gzc)|{3|Ve8V0UC)nH!i?xq6Q}gV4V3@2Fib7u7W88xhJAR&Xk2B2<H9ypN@5C-!|S{6fsY;RZ$K)GhvE1Ejrq6Z^HFvtY{WuzoRFZvJxpJe-*|!kbGYNF8rytt+FUe1{;qZP*vwwIr4M%+v4f|<+h>X26hh-wusy`dmTb`p(m=<2Lv;LU+idHCTKc+hXi;m20xc`$WttJkAuMD%dRt?QsPBO2nn7guY?2`VFC)$sp*~Y>s^XAsYpj{~F|4zwlqoC43Md17XNqQkbk)jFo5dz%R3aP#H9q`G1nIAZ%GV@5Jrft|!ij^5rWHnIfG`@y7ow7uB$F3=OwPTFBHBQedy2%?(RDQewGor<;$UhCci)!~vvrJZCqOg%%^M<dc@32?2iZ8yBp}C1!qYrmOJdbyt<Rrs!w%gQSJ=scfefJr%h@UU5KE@+L<q)z3<rg8Au|!=dWZeuB9-b*#SREDe_?qk^>bvlxL}j;c`S3f4YJ}mKLF(}C~BG)7shMgr~`GceO+d{qU%N(=Q<KRePBFxkI;*RGlMAKPXK`T?g_0#Yl#$cVXK*}v?DrX|2O{0wL}fANcT#wk(h2gx-<gn1h3V6un>1=!GKf=N)Fa2lc~>UiD4r=Oh82upwwH5QS<dT_V~+x*Ku*6sIUspBuI;Xny@7*z&g53LLNWueyQs`xUI~xDE6B$x+L}eW_=6CfO#3(JoecvWaJ8Wvec^1ebFvh<kN3DE>(cDLz5ju_7$>>x0-plFX+?6axE-NQ%RbnGudG<-jjZv_xvALat3||Wbzm(d}bB!U?KP!evI_HKFJEBI`@YboK52mSEuQpKSyDy>pU0|M;j-@s6XEPO(B`5A;3qWp>Iba9aA44%)Uuut(1UrdRekaICMc!RgH*o8!@@aBC^y7C9#VcCWq<X=^M(j=eo9`GZ+Cr9hdC`Q#8;Rc8sIowmS10T}{*hS>h{6j&FbX)3o{^PN8_&pk$MW4AS)^5{QUln^A$rj=6zHa5gqUJ%oa|p}SyA{6sGan_{NBVC**Sl;Fpj0>nz%lAqV_6k;;?a6317F+Ivi;d$DMrS+;Y^<chd?fxSBC4cMt;?zj7@JBSmE>#@5S%nt-u_Y>SaS*=yLCeN;@I1;)UyC@`v{Fn3tDchfZya6l%GRLEDY}W)(I(C$tuQVydwS>c^WNKwQrBpD^oQ_)ju&sv7WFxU@eylWK7LD_Iarpgr*^g-)XlNU@OKgas;Xn;=0<MFE=m93=9fHZPj!dJA4KLsaxPwWJ;J9}_$CzcUYOZSSh%}A(u%6<J4Bvc62z_dEEmeIxA9gPW%k42-r7kBNx`3RH*vEHGf^{|W{Piw`^NfXmD`S`5dOajfv!$#QVQrYD$56Wxjal!J*E7T`R6y>P-u_4In=}Zx|9#;iuXu3e1wJtKsYLik<H6@?Ujz!_%lDF%O!ASnPG?(=U)3UQe%;SEL7oDYu+DK<~MX7$dvvWl$j~TD1SxMW)hKIl--G(3*m_9p4ej0nM5hkEzKkL1iX(Bw)79CoQQunh>OS0`9ad$hR<2IVsGkDm|4wjFTa*HL|eVSUW3?FL)^5`_#|sqTFc9_XvfNxGZB}=O?-opJijNu+aslvGDd0fT8ZBb<CHru=!}d_xCXBn-xuHLCbp5hRwN^hqV|cQCm>VzEHkB2>6Uh<YxP`auzCa*UyZ>eATtzW7<mMUlqBKjO_QY#AkVsz%!teRtvfnlQ<t88vJ^y;&jB`G>@4;w)sq*1?}j}|33li~wf0@)Bpr<ZYl`+x+i#ZkC~%`8ro}Md^P_w~>am&c2|R?l?p{;RQGC(uR8eF|^J7mmms!ID>cGOC-Ue6frx}!Pl6rkHfbaoN+`R63S~28I+8Bo=VT-iVwk`P|XXtQSfcBQ=eeb9rjnzl;V9N=1`jhqf<LT@VG^2$eCTmMXuYh6BA)mD1GgyM|V=fWkAHdm&4#D0HA^Ntphs=k$zV{twyxNbenv-K$DY%myJKX|*-&cOjl455%dM2U(4muE$IE|`zGe+30JH^da$6M3w^W0}AZvd5GFPdI_6V^+Kq#8CwV7-!FZInqvT|b-xDNi?;;u#Oa!x-K@oF8*Ua)?sg0jMx?5SlX?Jx^`LIMGjCrwslcnATh5T$#iLjOL;KjV8rK4y60>p;;JlsUX+Aa-gBzhu9q5kVspwHZ>z4E_T3gdY`iCNq!ziy#(sBd)qx>mI+oI#A3TT{Lb|#Q`0bq>Hx@g+3q1%{<3c37thD2us04_I!xGX3eM)Hgsb#VWf(S9X`cC!cXQF?tS<4C%YD@e(>SL_riUnD3u`up&tuk0r?GjE!c1n-);DXkgyGzPWa;f?rlQ*#tUgSiitFK;!^g;%#K74^fgH(B&~Q_>0*v|OGK3)_I~1AjBQcbTGuSB6z62#1_??2|p`xB$bcP+ZDf0pzUp~>asF+Zt>w<2h?Su7SfK3j^vounl1YAo-({Q>~V@jiT0QCkMtM&%xc?EI|Voq1Il<w6*<+HX^ptEN@MD-Czn<NsgMYiA10JefW_mdZ&7v#juY<|h$5#RDp6`kTW#k{{_j8|X!AHR7;nb~n{A8_+Xc+rh_YfTD+&^1+h|FH1m<&%jasS*y6{C{kBG9GJmi14aX8M}}~G`PoQ(u9)*{6Ik=R4D%ww>Yz~A))T4n|6TYJ$Sn~&MbMcPb)Ow|B3M^DK<$#xd;6c+5Rd}K&aXjpMHQSxT+40?@d09AsZbNfj4Ql5DQQUm$1Ni8uct}FF}eRrds(BM=`Z`$r0?`og`A$TDdj6V^&fYyyeHq*ETIj9r(#Kgh(#V7770(&kK^^Scn4r6B0;NYhcAsLF|9fq`xv~5f?srynAi1__?ti@$7mQ%>ExJL6ifGM>dHJEod4>R(N>`#Uuz5*Fp7H3qA*dXfzH!o&i1F6h7CHmKHXbj^9D3-s_XD{H%4|jZbp>K%8PhQXMniN7+?4gwwMHSWMM6i`O6G?FcGH6j~w|ZU1PDbyjbUdj-v4v}Y>tfz``k_x?uZmGX*cV|GPl*|;-rl0!lzF(}!RM~RC`B86F}@_34z0zRp$HYUw;_h6(rE`*FX;?Zt-nqp|o2A8;a8(axg!SeQ*-4K*8!-@@3por8_70V|iHTAysG;0?UmI&!qc?HYV**FCEV6rdpF&_`7AmL!LFLb_)r3-8ifVes%&IDpfad!*@p+#<yUpQrlDRuWy`>DMFC#+4k8gmR5c}M`v1RseW2ER|87k)jR9olF-qz2GpD}*rkpoJfzoRd}&1U5KWeyxdZams_&PLhdc6$ctT-aN-u`NI;F+KMgER&NiwN_0^n3hbrJNe70yb7Vk^xBQGkV`<!~@(^Y*1W$Qw4k$^ic^5CT$bH*uoACI^6>rWH?m~D3W*P|?>bsK}`pmtBH=VA6Ha^ZIo17F29G~5*TY900pYM?y_)1vrQalSRP0ZVIicF9Vs-=fn(sqkCQ@UE6!vSoZ?>;ZosOAE>bxs1fN6uJb6v);_zA)4R#%HS?VJTwp!8k(3>~0iYJ6VIar<dAVAH3D;krrC^;F};iZBE$eE1561<K+J$ZH>6Xw^nXndK@-&1fWOor|W$!rp9(WSY?2*a<&E%95T8noW=)Jvv(Okk7nE!3nnF7+F6tynA=7HCP!CU<9oseXwq;Q_fLbNK9&n_{^k7(3`53erA<AYFit+{lE3pS3JXAql{Ii{(u_?umfKr8jPH?@nb+g|W!peFh0u-@-y0{!4*0uq^Djn)QMFet3&v(8wF9tZk=qg1D1(D->njqtrG^ov5jr?Wd1%iZuXazgjD7W}Pc@)#8NZ{<>qi04BoV@De2suIKO;rN=S8Lg{fHP$xuY;_$}}V3Ra;2r7>gRyZnWKlNLhwufk3(q{}#ZLS)8q|RbLqcP<Y5Xy9%$BR_E%uYIWC@Dg;WW_>K7eK<vL@-Z*qrD<T``akSrx9HPHZd?ZLtoAmZB$Cj7NduB#VEjkCo%>5qlCb^sxf-P)%&pDAX;VdSH1Mr5e!4xpa`(ov%N@AI#3T-^uNzr1c8h#>3_wHd6mMXI;byv*Fz(>WY@oMppb`8-@ja`Wbwm*LJGNxHT@dnI<WzhqgX6o-IaNCTR<tOwYqbO)_h+BP%t1WCNv*7l>!J^DP9<-*_H2W+qhpUH{85X3me{g~5r$Gj~D}$YkCwS>emcyeOZdGgH$dezJFQ6AQgY_|878ay<V0kpXevz;zN)+j_U5DXj_-RGK#n;LDy(Nt{E&f_vSY*idAJMz^UKL%OLFAGQg!eQ}_9R<xiJeMw?0b6WtNmJlDhWw>;wm4uE={daDjg=5HuK(M&`^gr&Zcxe4Ed0igY&RKzggnG5)>%pf+00^P9?t%J@O<<Sw_VbK79xJ?s|3Yc@6LAh4f(mxP{S3gpp@#^z_T|WR#juuB5IhYYQlh85wveNJXioa0r^@E@B%O52Dq2NbuVB-G3kYman>@ev5?6lCzWgGV2i`rdwn|$Tl>T<+h@WiwaR-o8K;pz0sM)<Jg7$jB5sfQ^nWegq3QiOPKossZo3S)aeU;0SV<RHgs^dgmESHefeKRrtP)wfIa8)KU)*5EUTSOnW<Uh21k=BGE~8#R`%rI9*FRS2d^;_6!P6uC%f8f+rR0y(PbtW;uSdyFVHOVlUw*#Ewd%?@Vl?G&Mhny)9*1#Xkwdu$>2HToH$_?dy{uKMjMjPcTW!=c_I-s$V#~~v!&-_2|A#SmG)YD9sXR}mw#{!KM(p0UEPl8?&@9XoP;`cmY7r>hi0hA-^bVg?i!iaS3)qQwDr5&YmQe27hvj%ZV4{i<$xPbyGtc`;=R@~=x>p`R4IY)J6fe~>G#U50j+D*9*A*f4{jw`WC8?Q0Yk%RFh)=##;|jEDdbNp=Mh&x(yBJZd(bnPS^$(gO=|ybk9f7+UXp}z%dm~FJ$4uV(2%mniL_m-E!41e4PTZg1v<$>Wu0P}WB&lUY!<pN4;<j>V-%TD_k-!(-r8kCeW!a0o*x@!0{M}y%iBv3uzw{6U`YAj$=Wo4=<>0<kU|<OOxz5tccyTx%WPWFkTZTqc<GBN`L)3w>aGZfO^#BqrL71}A-x}h<$8|gNNc5%Ypm8h;W38Cos@@XlwY+>_16>~2h-TN{4H!-+uC0$yTjgerCOf@!S-+a#cOWO6|i(VaKJx{HlpA+5NC5wx)2C9_LtbHc1hD#YlTT7!%{d`W&t+8cqNmItQRJkgV4<e!>a|<t2cS#E1<Lz_R{`)^~G>ZU>X4f!O#3jGI)Gd1+h6s$H<-{EJC1Erpjdh*rEdreI@uNv1K`9uD5wA<sjm8@$L%;tEL9<ikYDNM~lKN=A1w?{K`YeMuYJW-|YeSH6bjt*l*?b4=H}%89SQ5+{NIV^oGQDNUa$4H*h^LJAALH@~pF45lhmdF{r@gyrXF?UzD%4dD79nqcG&^hBxU>8c|)ZpiUlM6*UwO-Uo}PQcvnb?hI^@D$zQpb|kT=iiGG6om@1w*SBsls%P0Cx1c==Hh|FY38a^fXh7$5;V_c$K3w7vQ;goeA{q3Fu!ZLoODj$ceNeWXMs{UODvNyJwb!WS|JXSswApEmQ$ZLbgQscq`nn?GmG%*QV%9>o1-q)2a1(#n`E3gxjrBguy%ucj;q;HyZzQX7{IK&!&coy;$GD1l390e1D8Hf;Bo}K-Zg9)Osqj!8UUf4jP9{d42ZSC)DJ8!K=;DungNi_tSB8hQVwDh?H768w7gThDuCR`^uiSNSSRukQ0f^z_dmJnXxp?rGdrKRg!A(OHM;r<xbbi@@uO>$|)*IC$G0Tn+6c3LLu;~JJpTP_mSgta-OGO**!?6>I>wh)R>whqMCFxmvP@B`6RxW7y@W5>IHI#t061*$hlKZhnau&Cu8@l3&SQCr=9c;Q~OkeD32D_^^u4d&@(*+fsOEIsqmkl&lA2}VjPGR->sWF*ti;0;2Sxw|aJY2fYI^wvL6GWm7eORy}eF427uoC8Xwyi7-+lGUd>E0bMr^!}3eQcz+|3zS4g#s@p4m8DU$0klq1Ea9-ZFNBEULRn1^BYlU4<f<L0`G>2uIPN(L=}(&bzCoW>Xj!T!>?O~G0l>m5c%{nG7~_&n65vKzQ}_qhCGq}rwZ?@#&jV%A*y^vvwrqd#4=P=Lsd5W%qOwQ5h=g@dgc-DO1G7BMSAdwo*hy5&cX&iz_4n27AF2_yROUZFvmc1dK6g#KZ{+X_@cc@8GZRRGVXGEt)@kY%MQCzZ+>Jr<lf5iLA$C-0bMPUZL<fPj(N8!(`L2>U%I6H3v!%t9j?{v)8ighrr!^#IOxHE%mTfN*1ySF&7j3Yd|c(f|JA6A3+FWbwL`A>?-b4M`tr6}=-Q-~VCje1CGYAdw0(|VhDMC<>1}RWp_}(*414%!?Yf!=Ej%elA7I>&Si6kf60bMgJqlAc%Rjz}bxslTR?n7fkHnuaA}iwBo*osoGA<gmm(QFVGJrW|nr?gDJ>ZaQShM8M;%*m;jznh9p^l~z%@xxoPhrbpsk7H}1vx|VPcgBrf4&Mxe1R=P<nxk$9Vn?L)jcV_H^hT2*8W{yWNSqr*6$M=L1>?4ZD{x!4tK70t;}mJ(sDPk{M8ril^Y$0t<eu{gk@@XB42gGrlPex?oVi1AH^p-I6?+JTxd{-vbkBcJo3+V-$I%i{~+MMWTENy4V7v=H)xSAOn5Rnp{u8FXuhvDvSkV~62V)K<(_)=B&>t1pRhgTMh5D%u2Fn1h=miNF|rovA2XaGh@;<25IUw$SFse+QoOygjj%5#jOW6}yaNFnITVOI2sXZxP5C&<XV6Z&_9v^P9X-!b)cd<sm@hto*!Yu!B=bi20&523$8UxB58@iGLgN;_Uw(cyJk!#S+Kg{MspR-7RJQVP(u7*d=#xWGBhm9sf4O$zB>i<(Oo^`0wwmUqkAKvym9d!EbP!K`GEVx89dhihscz40kGp3t9JsIi`@8^VR+|V#e153-%Nz0_u}_??aQDs*Wp}YA)Bn11xoQ)v;qEgl9UxaRBxN};sfbsRTWf4<?v&#>a*i2_!GKpT5c12iWdi>dj5)ySS9XD_^Px6lUAaD98I4GbuNG(`$zpBsHEfd?y@u}>w3yj9?*!TR1Ak&|+^TR}Yxf26LNvb;Sxa_c(<)#~D?~w?8%&vb2!4}E6*kPC8JtsHQ?BkjnV|5!BHnP=`wGOA-NHJq2pg(~k1o&YCmNAFtA#Fl_nRetyZKM!Et~h~bKG?ADEr7p2kR4jXyd@%r5@s*V5*oeTO+YHC|20=6WFP&cYGfZda{O!3!IOfL?{K9f_1%F1xB#dA4ynW`!?XOx+|P$CxH$bRF081AVMPuT$I+(uHh~E9o6pkJYOE1&HCyb5KmM}!0>w-tqWwtWS|z-#0lW31<cD}=c#Bsz<%jsY#|OizZqtE=uW-A!AgSZ-pI}5-6Q?VkIGAaPUm5rQnOcT1>oGBie%06;9mc>U0YtqvJj1JT+C7c+7E@^yD-Z2!%a}!a49-biqVYVt~s3V-y*lH+|up<KL>9k@)f8X#kB~#m8lpV1qcK=oiDq%{}BFiP_WIV39oomMNzw=4wV*9v^9Y}rN+&WJ8!a)z+yemueHTPn!TvtE1mblO{-f<2eg=n*zJ2JF>9w^SjnzC>ONV_(E6^<mT`HnG5!E0b;4CB6S#Z#&m9VhnUj45vQ3?wY?vrch9ml$jto6-Xdp`4k2!|JS8C~;_@;r&2}KP%NMfTb{?YhYIPyS8COiX*F>)h-PTVjWKr*y1dc~H~1XN*k92rwwLV@hO4$s{6I$+)8(CDRCCLz>=3LVBe6^GMY6PlOB>He%srm}G-b<Ehm_mx+Bkfe{*lrkg%W}+=e8mtM}Y&Jp@O_tnDY|=g`&N_rF?3OG<N@I)=<`;!*Bisqt&Q+BKPd|{FJp`0W7qv<yE5zaKWO%3Y#$sAs8PHMjPUe-eMEh7)1;{im=-vZ-jF~#SQzDUodD`ibfL0LAT^4<W*ZA<(qTXWL0b}|aK3E;49P8}g#79iAj+w0#Mv`;HcZt6ulalM@?IY>CORHQvcVn?8X%lpRBS<xfp2%S(;GPyaSnhAyn`QjELtkn2a<RX7is?2&qS#nt-+Y{+UkP9@pw62weyF?-=q%7-uKO09={@mwLxJqh?N=YiJ{z84OvLe&{$}Omh0%apl#iDd?6O95)jAS})xh14{>tAqnT9UPQYR9O_IWY2>a1w!6`o(}w)TR2cS7e^bcSxZ;B)W!Mik-9(8A4%d#-3fEgb$*W`?JHKrn$-ds6&esplw|-@{|{Pe89AR%!1?zJ47gkIO|IP*-Xl?ctN$5_`vRd=hV;JB$iIm<%ZR$3>U&GlRL;fmyypQ7A3Qo_Y$5-hXV|j#tC%b{jZ1Won=qi^c(^rF^J0GWZ{{tIT=>`Aud1WDIAM1*MV~G^sL+u0A>1N_hSmK5NfBGb{<7zD*48#AQ;<FOyvWYg|hlwtF*B!JokId|AN;!o6E)qTyLphuTg@FLsQw{4@|+-$k@9ozt}b_pCk-Mo&)SUOCj$^Uzsfkew8p0L~>@|1GNiLvcksWTP4<_xZ#+9;3FvVl$n8d7=TQvv$H_6wUhaQzWw2Qk<_pUh5GBQ^UM(BvNKrEC_)vcX6`s{p25&0xG#c9*yh)F-_Q+^N^{2MsRS5u;Hq(cPac=;O^ab;H0Lo0_WrEke2}ywVTl^Sh*51c?ONEWWOGOiCgUUYXA!4^9kt;@4@LUaag!Ty&}$p&>URfi851c_V(<XTp?Fi-%aW$u3G5e)66XyLufZrbu)7f0Mz`-=BEy_Xf{b+If>q2*X~YLYnf*Y4W>~b1#vctpp!bRNd94T%CEZds<C=mMjr4&@)9GyY+ZN!X;ol&e<od-MJA={?HplXHHT<WTv^)gbX*w>OQ4PMGb@d0ezwdH8Iw0L&|{w?r7uYQ`hIMZpul&|1Z!_VGayaX4JjPbychy;@E*MR;%R!-rh3<{KU)D$0J)Ru50U$hU5t87;3e-tAl>Uj)FXO~>h~4d^C(Ur%a9LKcRQ_b`Ca+kGOxG`>t3VsN%OAZm?_Y3fuPtHsc<J_L%S@$D8(GdMyyH~=Xs|382&$D$<F8xF%C{hl5n;%k4=30HC67$k8#aYHl3rH@G?fEC_>TS#87Aq=3rvNClfb@IM?60qpS*&<Q1AY&#J$a2f6*bpzapzaxf*rx8U*$XFjzg;vNZqg^6o?ki1`Gm(`QYtLDctKNk%=_`dJu6bqzjLj(G;IB@mfbIY!qSww;@nkL5hncH;mu06(jdMoG<J{2vT8wD5eQ;(mt5e`{{<GxHeF0h{?;PYjZp4zb+%cNs$z9KLq7&Yb-%2cV?NAR94wPOuG{VGbv&+lvjr1FAWH)f*=W4j>V9EUI6I1*#217>UASOkAlx*}ISDF2USj(-#qRN;iKK-%*o`5wsU;=}Z&zcK1a;g4%jNuhThnz}*8eGZOeeRcPd=Gt4So4|fAd^~1>cx}tmm#-rk(Co;cZRyTo7&9!KxoY4$xd#2+M~rnWW&?xxz*JGJwgh^fRxX6@;??a4!!%>0)E(+TZ8xBauk?=z{77CZTtM~o$*UbwhB=&N3{>rq10-m|Nois-KkQPB3z`f`?<MJMWC2P`mr4%fV5gY`4>2)Qq%FBdMgBd;c(6^QzWIlF`r-QXgM>$$auk5D>z(6zXQ(Tktma<YsjXyXV58*lGStN(ye<GV2)Hrh{*W(j#8<m<g^C)pbe%U@kXOT+bB<{s`0oSe5Ql;LYM(nyOp<Ya)>i^!4M<GVGNGVr*wG_lbzBOSm!KrZx>BOVLjvww$){ZYb=M`av4uE2CCM4m(yhY{o?_`{?N(GQA#YHgh<RT+ulFJd&<b^^&K+$LtJc9xh}NhWtfeiBUHeaSkUNJf>CBO^n56U_wkZXSp*pxfTAXZ9mb8=cAqhQs;Te|g9i5ecZn5{jcJqFwtdFzN9Zrg@;|@B)L~s=p-ucM+=DHRqq^dv02~zLY!3PdQ>Ty7bZbGn)kr_#;o@q%v)C=Q?AGjH(smBNm$d1kmrXp|L?c4^6JS%Zyumu2KQ{g3$?&q6gxv$6AoLR^jDJSKdqQTx%h&YW9ZzL|kyrBaF4w=m{nPI6(mfw}4yDqRBl#t6Ek4VjZ_3~i&2_~+~2c_2%)<E)vPd5K|9Loxg<X)FQn&gH%H|VJLY8x5P@-I(K)*z51@ewFH8ey|IgL-xy;uD+HXYa=NPngS|LBR7|Vj6;PN{kH|*YMHWlWpW${tB)XfEb-Qz^!X}7*enlT;L&Gf2yui>LBI59j_`7$6z!Z;noL*h+;nn8ruEu)`_2~)J*5cmmcZWi33TnrdWh_kazyEXz!JrBFwYU4(GcgPLpH>S7$u$)JH3UYmTq8$uMffRqVd-vZUg1ZL8-<A{Qfosf~=jD8Qo9^^Sd>B`+j;*}!4xF8|+im?IPi@pChrq3!KYi(-0^jo}6wuvh2!qcX2S@Wt^mAL!hA14%j_Stj}DrSZvHIa$-7qZ{N~3cu`TiJdZq1>b+*e&GhO#f1yZQof-rvKm9@Jaw*{ZE;qgwFE_^^{{nJ9~E0z7s}cSv;!cUbJ<=2)zAzUxG9XRTD#H5I$%-0I#88+hYH)i-9OVXlkRZT?oD+&w-mEQY6Fyxcf-WLn5#yhn5sLc#njBfnvo{8Am9#8F0ZWVE+^a>n@X1x^!bqQU^F>^jX6r1KMWznjtbj&JE|00UeheckJJkU47bZjY@5W1Eqo3ddz-x}_nz+U)V`eO{I<+Sw<k$JLK}Ok0GI|uE5efrC<e47p#Opur>xo?;mg}w6l{Pt(Q;N`&iS3UQ=$>_!aNI^9Q;3d%2EJ3UZYqaT4gxYT@)sui;LE@CA$1m=}x@LCrfk}#*LQ{5|D7^Ak9~x8_3SoXtHXxW#)##rwDq$r0J1F+AZH*Mg8paq>bxpB%hjD)5D={9zM5gpCQo6ZsB90HMa%s=u*GC0vaCz{<J>1->}(3TD4p=I3%dSPndK)wJb+BRA3Vl3(<fH4NlW+Up{9{chOdmCACwXS;!Xh0=#1#*++$3{$!3j(Dg|$B+x9tZ?Tf-WLbNt^6EAz!XQWN$x>zFU)~9%3(zF9hz2n_)SP-UDbkzn50XQo`Gw*;r5Mn)7=xn*QCVOVAtzcfg^S?x+4dN%jeZ3vUzmU|oRQjHLqC2-8NK{XSHh7xgu`~iDV~s=X%)vme?7M%DI$duImMH#HwP?Q_cby|ZFVb33wuqTQ*vMIC9jRSffps)a*G0$nCK46>p}C+Z}cje#$j;vkd`N9;tnR1Kz?C3e654_DZIfIXl+%_5QmsBq3j_edsr}~A-j309iyEguKD<g2fuSg78T9(cPD3sQ1_#SKS&o;EpjQ84EQ&AzgIKQVbZcTzAy*xTKQ`;T-;)zgjC7}gQxVp70<NFqC;Dj+)@Y=A5tIyb6>?Bm+xDgHF5!YM#k>If2L1LDbRP30^kzH!~>KJp3JTmb)eVJrxY@}i+55*bzSwbDou^dn}~~qjDhV5iwySI!W?cTBTh<NW1jPoC$+4En|8F^&Im)?>VvfHh<rwW3E;}LL1)cKv>v6Op7TBv&70LB6_PWSvl-fj^$@>3_dIm8gQ;}*nj2I~CH5POyov}7q|qh>-@ynwD%|WF2x*+cE=V-=I}1EUC`X^=%2+o-D?NDn^hAN%y*b?ptT&9LtW?XK?wF}lBLiU_b-gejGmrtRwA`YMky{?y$QW5PqxC*vR|PP4)TEhhLYm_ptBwJ>29_^;*p-t#7Iz6lN+$9)&<sLA323TQs|?!AtR=<)N7DZ`Op)MfYOVCG<?k{RSGDFfav^yAh3|kTUR$9f)}M@NsXa3p7$X|7-zji(@}!N}wI^Q;CTc)>am+y6<cllUih8w=*Z|J&?yZ5{ZpT<4hl1;qbDoSArBW3qAPLbgC#EQ6DRYsMtnG+dnA<q+1gC&Hf->8NjEq>+MjiO#LPSEd+HC#5&U?Wc_TyL}hRBGNy3fPTg`JQ`M!6jPiLW)26KYeT^rkX<`gOCA+EKt56i|$dz4Yzh@-tVEXUq#?+v=`9WF14Y6LWJvSyE2Iq1)i9K92~oXPGGG8D@uVK9#q-^#N=ogWu8QfQrrl*`1v?tYpC&>?pQuStM9)=`5k22BMlk4Q1~VczuZc^;7oTE-54M(vNCQc2g7Z42|v(LxQz~p;3k~K{1<({bYE;?Bkx5DsiCgyCtqpx45|%m#*36*^)n~g$2awJKK)`_^f?pn0ldEUuAWN5bPYeqGMltM>VUZUkpvJvnk#Lz(^z2ZJ7cxQaS4EW05&#Qa<7$YRii|<O9F<?wo{fljQsj9vowS5wt4{pP9~KdqZoe=+$YtgXNIW9ntIgfEZZX&-%gdH=)N(@F{OcRE9ut9^ISRQ@J>};f@9C$!om46BUOQS5iN)?J)>|Wx)M%kM#GxC}~!swUMFRA<vDgUE!1&Uf)bS$gN<lRF7X=UeHiKHCeTh><|9PuvUTL(Khj!!myXnrU5}G1HKopH6R^3C1$msfo-E(`3iN`_Wr>F6-0^H$*Iiv#C^G1@SIDH*ILu=A;U~Lw`EG8SU&y`$XfF1n!Dz1MSpmkt52Ty$E#v7F-LfPD?mvb<wz=epndyPZoTCk(3W0NU)cC?Aw&FoEy`f0XDfol=F-<yxKJO3TnFCJMqb#Ojp)lLlg}=LTFZ@!gd9;p+jaU$GrQd8{UofTPJYsf;wEhoOO#vE6*y&`MJy6zU1q!@bzTD+MkaC8sFx}7`9pu!nXEE~s?#cOxi;WwV%7(sh0>qbr?P3Oo*o32R6n3^6{-4|ZBu31RNBKi=bt~;NVQNxPAo7rL7TKEb>ae~z|fdnA469dW3Cfo$AkcQnruhy|I#mIG*N*^@t8MG+iH+_ClUT(v=C$*#_#5|HYGQXb-GqLx_1DeWQtcQd*la}d@5!vLbL8KFds@1X@~`J$Zb7kNH-aV>m{q9xivv3?B}-J&5_NdF#eOO@>!Q}VHmv7SoGAPqzxKqA3(2v$y^HO5qkeT8(x3H=^R8m3let20oqSHg8N@&ZYYEQxiO#*UCE0XQ9<{BqA>cy(^pLP${G^~_;jQf<I)&0XPO@KZg~-$gTy_G|6wmAE^{;Zq;0Fl2@c5+tIt~5>Iac5yAQVIe)zA!Kjou-**ot75qh2`XvK6z?3n_Oi<bBxTd2!gm%Ff0H($Wd4*9=UYbp%h4MQzZ=*8+otOp%1&_xlH2sQYUl-CAo_;n2&1*ywKF44&}@(t#OiH0?non6zvtPE<P8Pdkg0y_ZydG}hs-ql+`Ycre>j7&0CNyMNC`2(&uQ62djklnn`pl0X>*@>;qrzs+KKltZNN8kTa-OoBR)_{!~;KcMz3^dkI5sOvuII1D#nwVk<FHe?B=&S>Ao+O<_om1n!EDSbu#)?Zk*1<k;&&4}N+>c?3&=OsuJk})&&Rsb+eC6uzv8y*rrKg3mD9f6Q`_+`LF|u!{Z|VDl&Bx;lpUCV5f?BMhD&Q<R9R*lj1C4G}9C!aDM^(3k7(m@?F1x4T?8g!fC29#)m=ns+DhE?q)HK)6mWPZV&wU?8-}dc&v6HZY5}Wo|^b43JrV5IP;Kf0lieIM4bZag}Z*J5%HU1JTRk$5*)b%b4hS~&8jf)VBJ~ywea0XKvD4Ui!sUnQmdVRM71o8(?%L_x@05%@pD3_&pABcG%U>HvQf92*-MQ!sB0nMK>$7<Y_u%(jwPHunSdG6lX6^aYSGs9{X=3;FdR7JD__=rz|NgmYFgJe!Z7%qdh#ZE#8ZgAIRaR1bvk-8wJ6vQhV@ID<<5crd_5dBoQf0k8~{Ek~jXjFcq+?H;tA-2a>+ac|JKat}vCuJx%xmK_j#z`6Pa}XXH(ox5p&+K&4;f_2eqR`6^Sz}#f{O&k@RPB;DO-aG}bD!_Q_bSLcTI+LjqHihDR}`W_IAzQ+0v{^;lpo;7D`ohs1G+i!=nkit5Y4Frx=YscU1GzlUZCZ)>IjjOq(|_PtBGZq6Nt7EqeoZ2IZ`Rtv}01iE>-1Z72nZ-79+UYu3-PNP)J-<H9l7mj7oLHq+X{6O7#CUnesdV3`;QEeyP{wa!Rk)dA2=v#DY0j8A8S8O6aj1GJ-Lv1qyw<(&q<=X3>rAs}JUwpD15#=*bDk?1YJ@x})0nh<p4x8wqY@?+TZP#2@uC8cp9eog~uvlS4rs{{lY2cwciwWVk=07u9rYq0gwdXJg{WOAK_96x@eSn4{0jRk2gFy_Am&N0@3UY3q5{L8pF@6Fyij6U%0nT|t@XhPn6+=+@A?SPdN7<|9n16`mG3_hLkK>udBrD7n%|8*ijR6$P`!#VGKKg?rJ}refnCDyjH%@4U9ES$1UG_vOt0m_PT>IN!(a!uF#?ZF4IA(Pp3Q1!=Scm^`FJIwKP$RT|qF0<q#=h}WdK#C#t5y<k?Z@Q-?f9Pp!B=<B#8m0>!;{+7)swBBk-w6ZRF^97ysDgyBeR;08i5M1#F|BAyqpu9R)B-My(qvHSMqpl9@iA*Awj7eSD1x<RCd-};m2~<7sJtmw?Hmv#iSZi~RJCJO#2hsW!H6=~ePy||)Mw;g8EV3wL5kd<+`@O%R(5<+Moa)%tH$(o5Hi%1a2>WFs@@Q*FMIj)HkZkh5|Gg#}#;+wh(T29I@Uf=7;)SVmvx%ul*57Jh&k0&S?I)1FnB!&fTj0sLi`{^yb4?Q3w^rTwS4he0Jpa=4EIifiOpgb-w0@1o@%_FrbS8a4F7`c86=ASF#25V*;~#u+f{jtw4l`~4`hjx^DjuxP8wpIE<{yW2BxFADC=RQ~MgR7j;3;9G4@z_*<oZKnv2a^1^lY^apG5nAJK1qD`Z580W-JHBI<`KLkGQ{Klu%drqrfcyK(wR<a+%;n(a-x6;Xxw8wAlPJWa+DEM`E7AiaM0I&mX=P@E2Sly|2d>6;OOQKb_xSQ{~bhN;Oyc<z!h3SSO90zS<<{S^`CH=f@Mn?t=odke?QDf2SeH@yJd0n1P^YZ%^$1J^~p4v?(^oJyfs0mw0byn;HYQrRv@(6D{2HzTZZd??odkqo!NX)9<4A2y0I-SWNey1=o%f2&3w+yCeyAU`U?5qd9ZCHo$0BC%!{IlMJ#Z-Vox>$am%V%Dv*VjRo+cesp8vIRip7KXqh%XDu-G&l}-8)+&+&>wt;ltXW&@*&l}?P^dBsm6O(JV7O?&mYfL(NS{Rj$+Wx0nyzI}gvp*5XW1qUEc4ap9h)$10FrZ%6z1#$t#6ijK4v-%awABpEY*UAvGhggc+K7R6Ea}L*OKSV%yjgY@D&ns{)a_416#jj&or938Vk3ZdQ3Ra<CP4>y4>9+uRrPzV#~dM3mhjB)-RfXD{%-#N>UvQ{4z6Q{_~2!VvWNS`uBx^`wH>@Jh2$!_Q{I@C!l0vYjj4ibFYRo-zneX{}e2v?7op@f;Ptb!Nv`U9m1NbKzWCl^bjhq&O3=Fg-3P@-!m&MERii89WE900lHnDh%(Sjp2p42_8^zr&j@AF=aWmrwn6@YQ&-;7>!bE8$?SfaTN2Lwo6T*`dHYB9@!<30K8ud;D#zw*^<TpC-UXE6E(mf`S#bm*$8wg2p6#^rlhpr~H;{w-9B?MPBSU2fS=XbXRQ^yE^5e)+LC(o%cW2pvMB~c_P8wwhrJSJbJe$#Ak7CyAxvPv(e2Gn;semTGRY)aTq9b#5F~zlOoCf>q?_t6faZszkr`z*jk&#orXL&jNu#8dv?*q=gGS7_vv-P#!Injd{*Mec%JI8CKVr%bG*8A?V^_@(rJb8FXXk3J58|ibF;<xD6vQoi>IGzju)D3SiLlo9x!>AEyRV-DveWR2jyDYa+RT8ReL%-_>{?bCgE)O(oikqYsrtqAAk!YpILq#Sw&Ix3FkIvMby!Nh!z>Wv22g;*b+BSwGEK3mUg>EZy>uay@QN9yi_?BsodS_Ts?dJHCOuo9}YjIz&Uw#10DhHUGwN=$@?{v~L$Xp?2hqg9Bo=AJ2Sn00pbk7N(hj&V)^<lEXIwGeF?EXcB5F(f6yq%sqc!_r$q2!)IS>(>D<POsB>8Rjm{ChE#6jkx@odjzIJdu7Jh@YG0dMD&Ei=o&GJ*J)=yz)gDcPNS9Xl>+X;E_uBkgnf^x;LwpV-{&$yI<OCjT*|HQWb0{ckaFy$)RRFTdFw`jE8D~mL|CEH|dyr`{9g45%HbjySDH2n0e5g=@!v&4EZtz{QY67<!d3LzjZ7!uy=8!$S@d7qNL;7=Nk|o2DBlZ0tJ_-?5?IrlFQSBAY-cT+nF*k9$#f`0l*07P@#}4s-7NZKiZ5>oji$_dMhHf1U{n5<_9&>)i<6DxYgoY%8F#uG+eAlNdpTLtQ4o6yQ;FQ^LG@tI+c<gY+b*h>lmfv5evHrTGOxTlLax3ma=)YgCzVL51D;4X(^mJ#11VfBBTE2<yX_Z+2N=(Y6Nr%W=0gqC7P2g)hsw6Kq0D`9EkwPigkb#Hdzk>UvvqqS2u?$ISmQENX|s<gdt;Pf2jT8l4a6z9-dLCVPCt}sG$hKkt55oK~~}3%gr#deAS|Exs=N&&Oi-d13Ljs;n1;%Ud{DZ80iKb>)DT+#IQrvnaG6Zp$d}x)Ce^jQb3<Fpb7EsM)^9ldkWlxO+VwTBc^{Jv_Pf$FI0V+1pD#72|P<(UaH}gB_ioyN}yR2TFAcD4`e{v@`l%>f^sX-h|mYXp1pX980`^}9h^hYokZ*j(k&CCj?wn)-gCQ+bHYV}XzikpdR0s^Rsz(5^@w7F`sCTX69be<^klVacEW}rKZWB})J$=iepMv58;{3Q_HDzNDe|~@e<3i4TiuSQ>+HTjb$k|Lnl+xkW<LY%Ifr33K0V&N<}!LOH`U(I6+wA8A+yPb^4vc+Q$%oMdWYvs{uv)|^sCp;T1i#iW3~^+QL(>Gm;B$Qee~o@e;1s{AAx@Dd+T~Q($m%Rv^0&iSnkKeAfHb(JkflKF5<1jf9Ya~E9aaP(BI@gEb3j+wa+@Yw3!pT$cYCITpAeAjn1L<A2}>7w4nZ}J7YGJkyThOdlWgxxVry&dChNyO&{$yyFg%E_bg@kF%Vq46b);_07x++0eNR03ywXgAjEpC9mq1tVRUULljVfAz{x<d8bcKIl;`wQ5bjdf7S1AmaXHD^tkkBd2AFHU{0x3Q8HSHXXT@?mvaVmt_2jU?L@+l1Y7%hL$dqECSGb}uIRx2IaY#HD4t-o;$4@aSBD^WH>|AcGLaa2^gEj<a$n$Uc#qw;Jf0i{?<n|K!Z#Ua_RZ+Ws?QcfA&WtiIW7Q$!F<%%V?GFI-Ce8oo9QGH{>$g~*A^6Nucr9Y`tLSQozKbekbB{yQ{-NkU^)n4_tT#C}de8d(I`odo;p9545V3y7%-zuMJHa-%pkAJ&hoZxC-ce5UU7m1HLln#}-wmq%uD_D=T4bM%aAMdL!_nLlTe0+92ZQNhcAyr^YP0YU@y7OSVVh`_7m0@`1zEIOEN%f8G(?z>D5t|^9y@!ul?0mJA+LJ=k}}it^R!M4JK|K%=d=M=oUDCMr;)gx`pg7J0k!q9G4)Z?G82lX9KW~0OiOQF=Ez)la50oRhUX6)B<~#9hcxl3Vu_(#Bh?5y#ARRy*N1e)hV9Ib#%z;uHy=uYZ$?BLAF6IHr(SFv$RIov5ULc+6=Bp)X&S1hCg02^(VYx;+uPSNyX6`Cor&Z$#Hw6{c8lngz&@K&vp%nAPEkzwq`?P*fn!-NKGq}wCyi5W(jI?9gRbQ|zG9xMz~h8^auTC@7%>V1!%dNGEpJs4e-k@vDBC`{J5CdSEM52TyQF2_88=ip(&{9g*PeegiDt%IfQ^SRY##+}>CtSox>o5NcQFQMGy)_QE+8m+55u^1YVbxwWLh?)uf{x^hyNx13kA<Yul3=7vt&``X)So|_rGuL7(Wnh;4Gcv`$WMzSJ?1o$SXrb29_qt;VaZ5j->m>&2yv^G?PG&pnWP)Vj(mCZrN`bWy1VDkzANd(hgCAbAzUS9`^gB%>1VH=)M{Vwp4=8_^<AN@mNH)FR6^TnpnWCsgaSt+F)9kk@{fcgY4eIiP^W7RNyY5(K-rF4mx9k0V|Vv!lIWD&)dK(?3r9?rUplVs~*&SahrQ(EHCtOI2+<X-)K*@TJ~L9CUi4j>C*#wxO9dNqnXaM5<62o=M+hmQ1`A^7LhOCL?rbgMtYlC4|=ei45=x^ZM>4~n8jJvvs~&8xJXDSph6{qmQFI2>H<2{{{lfbGoV-n4vnNfnt;Fz$ExUy1$Ph<T)bd3H64^vneJpA_cD^Qgb-*mlM@{9z+gPQ>^W$4XZ?^ldn(uj>_)^Lort_mXq-3n1)2Nmp`}(?$$duXF@QC?CX?B%o}mrdtLGl5Ar`-6#Tvb6q!O^H+<Y~R<UlF~315~6^~{1-0zs{XU^@Cu>lLMdt5~~G91=U!QrLT<3XnoMS4*nn#l^p|t{Uj?JlBNMEzJ!KwNUI1<7CVgqxpzjfJ2lRIdliM&?E^B5G+)2xIUF(Ey<pn$?n)WgUotG;)Z7k4&oh-c#(dTl~ML@{>*n$_BDFapG8~ttmy0}oGfM%IarukKGU+)XAyO88;^jdfwC*}{|JP~#G9zgh@=-?T6v03IjDic3is@t(etO?>7YgoZsTwscFFKXPT(W6uPV-n^O~2e8K>-v_a0^%JA4*Qe#jhz%uyfV;R^ZKfFb=t63u=3<B#WqqQAi|5O}fB|7}gDT2W2**>~QY!JIVh%(5{e2S<o0W@rAX!kLxCDkK7rGFup`@^{BU*dU80F>iUdhdM=tl}$YK@_7#ez}}MPle1=!T@t#Zj%7k<dxW}5X3^QJ4FBWTeTT_B_4oUkjCZe-Fgc`iK^NtJM=^SIv96B@T*Kr#RAmaKnv2v(8P>W55ZYh@)=r`m+WGQC@KCq4@&sVyk4W6DvL$cozPi6zbo=<H&88;y`89D-LjI>7la9}t=ds2PbvsxWbi9W?L^sgVn8Vh}T69zQ(Ov`bqG@kgt7$bnV*XzvYi|s&plhS?4K=1i(0Ea7V9F5WJ=mLQ;kLwww?1+7ch61h%&zV!ob6~R$$y)RFm_{;uHCyAJL-(lBE^?zK^q+BuUg?;&Q!9C)V8L6LG7n&fT;_P^02Gydt%-OTv21sG1i2^vX*A~ZlaniSFnddU7>*9lo`n1{h*?S)_vqJRb%bo^Za=Fj6U_A%tX^Ga%nK}n2jE6k#h^dDlcUkt*d=wq}Kr7zr{4g?zfM@bGsf#MO%O+k}CuexRn2*8M~bB^Bm5kE{V6^7vTEl)8U0PrAOs)E$JHy#u%sMu(`A682h)X;$O!E=b-@$UHmrOhv4+XUaoQVWIipLN&R~8tk>o|tz~`IOOs;nkDQD^*@yBR*FOR<yj!gosyj62Rph{Heo}9sH+ivRvardem;G*j^c|ct!iWx`*)%LQh0)d}WKSL<AGNa9$io?|p2XsYJjQl|>hbA3vRs#sFZ70=S7ml}V)se%T*Ql$CMYS7V~Su2UmexW62$F95^ULrMA2}UE(WLb{4Z>a(GT(fDA+#<sN{X*bsaNqAqc~V^h07o_{#vI20j&A=kP7qa-f++5Yt!f<*TsSjdX>c2v;aBs%dJQq`$|_J-6jS4AYr-c>eNUcM>=i+mKSa{|fjK=Pa1D8XR1*-F&9>n*zr4tBQz9t8}&gs!zrww;?U#gj$QfB5^1yOxX+9c6)nUAwjL$ME=kGP36wE+Kd@1)r#AM^={TkmCXO+@KWJ5?^S5g>|xeoq&Ia*%Id8p3uHX978YysTJbRYz<G1`SUNtkZYS<RI0kW4s5*0L)Uon|01>LJMuE#sRH5*3vW25Y)wc)&*zLe-2T%v4R-={LVidKjK3vES?o!j=G=;$8mKxVK9azuS)27P;r#Ft+g0q>u&m%Zk+;dggNnKJwVLlOi5#?*Ez9)Gw*o0V&u^o9KqUYPnHe@&n#cGx$P}6{p)K4>}KQegy0v_$^U9v4>DI~uoLtmAC1Vo@;sQe+7HDSj)Jk#`Ntgi{Qv|j2`Ov}>25biutZq!swXks9D1avj&*1z{gMI7+uqab~-JY5`T=U<;gV@v=Mg{WkgPr(~Q0g8#)x4}`rR6$oZQHP*?f5li2q4AkpxGuHvgmt;d*Dw-XhXR42!4Q8aWk?>)_8!i3dK8q|ohyp<$wB&Xn6=6S%mFYPBV3X@2qKnWc#a1zZy;wf)$(!-hH!Gh;>K$=NVqg#rEr;0tY=7XelPc2Mo^vaFWGT2VuXOVhpic)L`1Rtq8XTJz-#ZMvH0GuK(8t$44p5FIeVZ>0u;!~hXxYGcZ;SJLH5>Gwfk%nB^sqFcUa)tX<9T&9HlzGk!k4S5&oVl&(XIIPW^M1UC$CMg}Qkf<)0<aXThD1uMwTR!Ut#<qfS$Ad{;nxClH?P!Z%8ZURrJ_48g*Vg#s`}8DC$QVy{<FUE>Rt&V@+@-)(>Z6>;2703TT65Ko=yJuC0XGD?DM#WHZA!Sq~Lyfj;nn%dfByO?upN|a1JqM~LbVrWQ8p>}PiVeD=ZE^HIXvLSKtOMeH@9KD0wD|rD~z%nIOfVz<2S0XfB1HM_BZ+fKKNOkTagBnLct}f*jgf2~FC03{)(g*(dO4Q(mUUF#(xKU4mc@mg>UMl>*UJl{B#aHh`q3jqJ7ZFGBkYEVZtbWTt!!p$Tozk7tQJ5j_gydwjrkG(vh)jdW_eQRr09EU#1~`i6^(YCcV<2!TJyd!B>I!;GhXQ3QtEWaC)+*)bI5W%HMS4uhZ)>NFONZ}2zX)`EB&qT<xDVL_A%`2VsO?IEl(5i{R%cPg=bkeV=*;dQ_hGLFukU&#vLQn!F9Xpx1A9Yk4Bj|Eqqt@$$LGX}LlmbhSH^&cfsKx3&6We1pzYY)f}EFWmHX=Kv8(H7;l$rG15$-n`M2UOjkXynCK))8wLc4<g1b+s{6QWof*Pin>6TF=7X4VQ-5=B4-+5xhc4_(KM_65i$EtD<&#2h4+vyN^kmP#`hLNA>)!1!M{Is9H+yS3LIz^*A_=@Hg<3@8heE{&HLLI+?{wjN<T>qj%Rk`{et!P~mS0g?5a_6+`A9OsM<flB-e5g04z=@;w_(|vatR4J7o#7`uR|4hIqAl*Fv!$a4-$3ZLblcSCZY!Ayv$Ph6tXy*lUl^Nf_tO1^`I3En`dN!|!WN3OG6mSQ#c<Q(8n2!t2q{hwHk7OFg*Fei1$y%96L$g;I0vYOESl3`o$G_}(<|b7OTOf$IlDUoubOM~+2Tson{l@ae5zw1@x;6rmGtRl`+&}BcgEC#Bo@3*?~bYM7*}NPnTYdlxJ9$O=XGrW{S?|I0P!qnSnQ@1HaPqSJ--kkr~joxf%-UoVt3GW7@)XQs4&m=TA}A7LF$+4!Z}3&h9jP(7cBM{h_)M<_7zn^u+J=q+u`BPQh~MI)Wh#sktJ0oBd7fLj3}7nt3r@gEt%6SSbN#DIDf4vXDx|yb=4g=94y6~Fg?+UcOdGF;c-&H5h()@|3_Y}G{6jb%$WCV=?l&)!8STKt82_YJh>F!&u+2;b}VG}AZ6uM7=$Gm`O}MRY)^kkHyLDt^VQ4QVb~p_atwh4I8F*;&U6-7N1cs2TOB<3o8`Lvo<bux-RSB@{SuZ8ynO9z{ht`|TBoG--TSI``vwH0DW0kMx?JU^+4%R!obsk$BI~I`F!sSgphR3GNa31<0fU5Fx;PZQks+$<FU$i?h61KGOV}U9HqYdRU6hM{h4?^1eOL}fQ=y0t&7m2iPEcZ|tGTy|2Z+ZGHDH#BA$IW&xp6DZG$!d*Ed7~q2B^GbJj9lt-ygX+hO<CS%O#iuB?j0k9gst#fUtM(UKelZs=37{3p=Q+C=UHkIs8euqq6dAxA<CV;pS#(wU;hNzoWHD#pjB?`o24%0I-zWzrc88Mo6~~Q|o>UK?|XGlVwt~e=4WArHD4D6UpvB$r69N)(7R8k;vSUe-em4o9Ts3u^mavKRv>nFkB4G1&yU%@u)Q29k^af)jxmA(NoBPkV@4W57RyUS+0l-H%y$S3z2y_V}Qie&G&ypMW;V6#-M*VVv)WI3p83qR8c2}1Zc`ffHowIA8TRs0UN9_yV`a`ru#vj>-wA4MPe@7Wy^dQ#E=7qPB3(r{VQ)AY|?*jC)||z2=C~ZP(%ZzB{_k(sC*$T2Ad{oLS74xcfI9a-Ts)VQuzTm^~h-Eiv7oP3`2t6ztrR02$jDLD9OcR9T#R%W0MA1Y?q7viS9-PQ-Yvqttf?gyCPC>^mNL&!*joDHr?ktii-b?%ixc21%rILZ=_)98<U~4FpR_lX}R<ApGDmCMNK&CTgNSMgLO#!_^yI5pC?BRZQ)E8O4Vt_o7|2_4Y4xo?cPNEHC1h^Fj?cJX#aqiAxc-tO}!2#;n1@yF(a~+#fwTdT!w#m3#8&r^(Bt7<<~A0d^s#T>@yK9yTzRNDeKFgydZ5Wap@|&7A~&%6P3`$I6&C3@(3A$JHk+<;ft}eU9*YBy*%Fr2CkpGJKLuUae)__tWewS@Lh`n<e7rXainQ1$1wT9V$K)JO2+#gFl&4AJ17ib!Z=b|0e=-1ZpkAELv>p@#gynNn?W>5V|(!vnh2@3vi<M(baXs5Ml*&aNzn+qb{%LHMebn*Ljh7t(OBm+sL0DPVLw;dH(==!V>Z?&pu+0c-pRj<@!Bp#ciyAKTD15?6!uv!t&cBsnR+=RM8U{^cVzaHm{KmE{k`U@&M1N;p~`G-ICC~|gV(l(7uZrb2$XlH7ND1E(eN2U?;}^*>ycdqt&n24bwFdPK|s@!uUamwtc4?1q1Dz>iSidkTZ#*cc<;y54{oF)*b*L%E?BSG-}fw#iQ|@}Q3HV%nC)fzXAJ|mKhBl1Tx{nk9{J(-eHW_9|4SRWB{8ZhO%MoCh!xn>8NNQcq0EwvH1SI@8+e;BEY!tQRu{WB5azY{yhbo8#{pL9!hVCdvQ}r*5mwdZJv`HB5lKETaOYp_d{^Vp9mX})Ju(FUE&27Ev?3D=Gu<kWOGsE<*5XVJV!%6Fp>3?51{ir|T<iCwIKv)JL{)7I6_LQ~oU-iSI2Jwk!~|pe?9%aYzXFTC{im*2_ESQAlq7=3I8n*%sFEV=x%U9~l0AYeE5A&-240G<7Qf`X`+-i!N@u(J4;_mCzR^NW+>=E9grcWQ*a6yDwz1=|`(j5wLwTN`+hE3s<C{QmF;Ul_yG`OJ?;(TgX-&yq*hyF0k@Qh2*kcX#7W?1G+8FA{-*Gvcq5IW5@5TyfVL1fhP&agarmN*DX&vya!1LW0B4~lEw(iy}aH-Cc^hes3W?rTA`?&&8=YarZa9%R9rrE;}N|EWZ!z=!iLn~oUb*p<ya`oB*00K&}GW-9w6jFt!?N;+?L=#niQ9j;(vsst~!j@_Mo{o;>$T~xop@(c~<4myZMX>o`0Vq6Ga#F%_n^_N2ZKP9x2KbDdIT3kRTr0bJhnM|$tb3x{vS1l}@zOa(G5KfFGSNS3$Qvg!6=+L5c}B&Ge7H@2scU;EdEc2|CP=w&RUW_hi*#(9-9E_J&SLm)6EHtlRL9bwCI&!CQk|#smo+autV4U^FO3#v8%TjXol+a4q%HD>^d+?HuQaX<%bcK$2(86HkEKflzL@`x+Fj4{Yj|jeDcNdBrhYB*Dd}>s0^u46=;-Mu#o+VVijPm?S}eQ?7LsFmD~`n^=kUMOf$?QjaopSj9vdv$3?+vWP&YBNE03pP-(sHt|6)>@EMeTmv)Hk<-#`!HamKnY;I-wh``uLF3OnQ~iN|O{Kqa_dn}_2x$@Jy!Gw=h-pceE<p6jc|x$LYN*KP32cdxv0raRHuS4irI9qhdGr!DM0V<nXeeba(EduCH#7xVM;xyD7wOpqe_73lHl|L_1MJaDnritS;2lREO+r2QLNAN%=4e6$J@*fsC9T5%**IIu@|Y&xjdWW(AWv2^VPt3kKp8Rw|T!MGP;SQ6~TqR4oNedsV>y^SAi1~3+B7X!lC1M_D^m`?33u`d|HK`lme?$n?NS&|?FbHGt3j_hrUrFV;;sZc^%>B9;$ZHZKlvsB-3h)&}LITVg}68gNBU+&<4i3$POq5vtK8cKBuEfc#$^FfBR<4rpTUPz(d=D+uD^b&SpPbz_<#}i%drhA7{cWo0J8uDupm86IeHZ^Q*XdJ!=XFK2XFnCL`at6s#OnD=JuDnoI1kV6-O6Y0~Pq<cclY;u{yi8*o!fGO;zD&B(LWzF~elk-+`!I5)fsTzu&BZi*d~SE)qx8s+{DK7aYgiR>*?Wt)OFak&Q<fG*kUj*ymC(ld4bY4lMKLB#hofe*q@B<T0Fyk2O0d(&tJdx05!*9nO}c9iM6mmGqg#nuALS<f($|SGY<&KhfHrFDib7_mO*(xH-DEshFD`Il{HpGd%ttopqjH;Ub9iC22eB=<g0ekuAC}YB`K!~S)qXP;VQ%^^M+4DSM#GT9sLJ<~OE7BkJ9JZeJ>#7ZO!XVqF=+;;QR_-9-djUm=l38(34Fs<^fL!f43!aHDc})Mp;-I&4P8(HSCdL(EYjex`Ffx-J-P%S;4aU!Q?<p&=yeyERokIhCto2$HR?T2PEa-~w}2w%H2#;rr?i<u1(z&o0ct>*Zm9E#6>nK0S`mnY?8t_!%wifW#(DS#<EUENby*rOU0pVh*v}(jsA)3fI5y_{w^O+f8kqjH2_5Ed$>^FW<W_35Wu#k>OI=l@C20t2ZiPX5z|yI=S`{{p2Vl)4*`r;#t7ZH>v|2>fIBHy<S{*YXhm0NAOK6zd7aTgU6rPkndAVndEGv1(;1rB#2gU<8RiA4hsE2EfxM>W(^GdAu<9?wK_ErxVat-~Z9C32G(WH)y;+hZC0Hbf*knnCB+)jBQ610wL1RyY93cSH~yC2)6(YCkf2yo{c{@G~0P}nivB0u`&<Df)(VE0|ObhXfzXjcbb;HOw2pYaRp^KaREP|32mO8V`dnmIpvtGW`NYkaO&PR$^Y6y>i0J-$TaHio$YR<qz%S`4)OpAEAYN%@L*(o)GVEA$qbvZo|*QW|(9u;u)qD@{GLe@V@BM|iJEU+3^~NJDH^klr8hyD++9-(My_6JQuZwd*otrn2!*!EPo8l3%v{&~e_n|BS#&{}_h4vfr>@SFoCPW|6M}3cCzN^)z_z$Fvx=pcS)hPYwq6drKj}+=WyQqXo^Vg6i#(jGXqAK;wCjxqsmgUPcQM3P1SdW%_?r5W8TVpFlhS|4krf@~SAFwqPKD!muJ|Dncj}o1|52Mll*++N7De+>5A4BfoZt);0bWOM_H2fn!bEb;Y@>f(BSG_TsP}pG_Z|`X@0G{gI&kf9i%%j8!GhIxaz8<R{@b&oN{>K~Wa8(>1l&eSXNgcD|5?o;{K_ct!G65W+zhS%<br-k;5g%R!j0kpML(NbY@l{|09Mp~8NOfyZn-V`Bt-(vIy?o>ajH4ezaSf2pVDo66M&5ki064Q9n<IQ{9kB+F~f@Q!UtEUY5Fu?~95KCaC!#&buhoCQ-H=ojdh=6HpH`IRc%ku1(3(*WxhgO{um27SIb;H!@RBcKuP2}cFR!%R3&#EyHmIskS&>BBh01Xr4fHy~;OfKi@KHeaFH%X>uspf_NWBq(Z-rf6w{`$5^4&GR^9{=?ERP<*a4vZDikx8(&Hgi_Kooqxd^nz+YZ6D~KX9~Ol3rN~b_J(0s4v3V4!j-#sylaE8@Qx#=Cg$hl7bZEeygW{+Z$IU)q=Hxs&@lwX&LY!`D4Nzj75_=q!f2#o_!~e*l4ETotJ$|$WUSZS<1mBnSY7y%4FK{`AuliGvc7Hj?D|0p|dV)=0AGkiT_m`ndZvk|ot*vS(10>!GcFkTe<f6ST*~$^b8g<rTdTV<tg;n*DxV=Tjm*&w`w$*M5H@+-NaDhT@pkyES7NBGB8S@W#;*_Zy+u8lzG>u(j9wxjQA?PU>JZlo$?s8qD__bzj0~~GrcS>StF0_@!J2u7h?oMm!oLDr<r8-fsQ#+#w>l-btGbY6_0Vr-3XW#l>AFSx#FbqlQDw=?mr!=Q{?HaBY=+hHaHI}aYOn{c0THA4QV4i*KwgmcK<{sgA4$1cu$j+rbF^6)FeG%x47*&Xg68`g?C#av5zZ(FrigeU}QM8o}rNgQqU`Me;VN@MyI7G=N;c-4v;O&ez_@U+V8#07Nvkk6!hf3712s|>;oyo>2JK-O%sExu-1QG%P7U7=WR!Ba*7nR?AL}sMn*qbHF<NjHC`xq+Q#{!Bp<6y-M)f-DhmQZN~o$MH_l={ght67w@_B3y~i9kCh<~5S`f`3RV(hhLL{}tRwtvxtzXl0CUK#8;X<Q+=I`0>Wk<VwXQ$hCh|xS`^>LAr_L@~(StQbz#55<in0Uy|sn-Ffm_n!L`-FyBX(;~BGzg}K|-p8fI0x1jM@6Oz-|3ffs;4C&@W;9D@_NH%$Z)87=7ytHT$EYVwUgfL>*OAi81W$>AXKxutU7lGUj^@-!8#{dFHYO38kk`3u3yvZy^fKU0&pj+5`D7_n|36o!W)OIwN?0~!>zR-|%uIk_+qbwmy3<iguX|70?uEIZK^};6g#L%y`xt~do0v2y-!-a{6%}OMHS;?NT$K#(r;V$({`_GCVtXB&lL{;~9qPL<YS2Gk@FY+hNsEQ|Qgv{nc9-6%Klkm$;AhLjT{CE^S*AT!!^mx&=v_#8%M-GrkRXXOdg%W{1cL8jSQ<b^0-1@&Em=XbyTKfcH*|PjMmszUpJ5X>$Es=<#LAf0)8ny|rT6VWg9ab$h^M{IruMrZP>m+)iDiU_I<_q4lu^=iGpV&uzz`SYU9tpUd{iz8+-tybE{B^bYTku<|t%L8mr{u2&8~KdbC9VohGwIUFcxAA;MDhk?Dl*<W^m6sZU54DlJw8NH*!+DkLfBltvteuN-J^(gPrDtRNeHj5WUddi!9W#(&AeT`wmw8j(;xO3;DqNb$j<L$$77Jm-{H73{XKkYB881>tYL_jP-dgoSg>K9fC1myN5Ax-1~TgQ0IsR?98<z+OsId87ek@OW1!t7uJDi-qG~H&qddBW2@PxpyJy^$)8<#B){r@4uXWSRP(+_3k*gU6IVq^uiQF>Yd2jST&ZQL^kn_Apu!$g12BM6qmx#{A8kb<;{VZlqK$38?d~VwvB6pkV6Yv3mdR6M9(UmL%U{LwDzc}#LdCK#t!XVxml}hfVjKZnkcA7bRBA&D^(4JN0PA=f$bNpSpq(cQy)XIqPsgs2}s@2NuVV=s^$<Sqd#~IB!Au3i-gh*A0-KFq+C-ER;xl7&nb-${EPnW66c)y4>0+^kc#gT`cdY~1^MvxDL{+tcEyV@7kUbhsq-i0ckECnG9w(4Tj$jVH-sY5>lGKGvHs(b1J#j|(GOzZc;iY_AT8=6EgFpsvtn+QRt5o<1is+vZ=@v>e=s#~YTr!6+Ip8=kIt^`kcebB>!nne{q#0hR^X9kXc?fI6k9~WLYYi-%v)&mC_l;99dq|l!>N)@}uZJ0da0|%82;&M$(NO^4gBm_(ma>pTo+@0vNv$MPxM>={C#T?_cN(NAz;hc@UYoxU#l#K<}WFex%>LoLGh?s|J(=%uL_qJG4DNaJbUYv2MqocMY#aFmta%gZ~^@>X#1q=vuuIe*GMng9a$BmPyflNHT*PntU0YGFt!_Oew2V372=xNqMe*Y_heCN6pNqjieoclYjS^?snY2fg?LhMi{u+Qa|GCXr5o}DpIOXMf5Ip}T@{=<a2$yv#(Mg8FgqvZsxHm*q6!RU1<E>JP<>GL}<#rE=R9_X#;Xx#=ezI7$;r_TBgt^qGgQnSSpZFLEwP4ww!;mc9d9>}Yrac3Nv)+H2yTFxX0_i)Dm{4vh-`#>eYuJ*V~Ow1i87U_U^JNCEkSy{1<)75-l<HWDOp^6U~&(jG8{{+7fyZbi(EfX{zH^85K5)gIL<^1oOcsyz!%y<@MIF~4L(UgvI@d0jSEjJimmlET_gTpQ*$}g8gD`|&($Hm@-6SG!+Bd<wuXP1cHAo(_^(+4_K$x@sDn$azzarh33aiz{?mGweqCY7tGj%i(P(|qS_gP&;+b})eSV{588DYEi)AySE0u<PkG$H<4p5z^DR1xlTzgtr>oc5+Wjw^05lg7F6nS`z(;x`#I0hFA~9kzIeq`yF49y`=`gEY5`@b!;76ju$_bgf`8LY}CR2_MvmXHd-&7(frbEm*@Hy#SBKJt65*%lJuK^zlX>|#zlCd+9rDKdLm0j(rS*~b5dG+brD<iuwn3coAzDk87G7dX<fiaoh{J5l(wqg80HUk3cCGg{U{$r<_?gSV1O)eXcC-a2jwb4Y~u>0u5HCus+2R+F@2u_sU8N!#UYh@*%=+P^9^HBtFa`?y943ds8eDul?5?dl1#kXTVmKxm(-Hu1jFOCt;xVptIhPlqR#vH6yE|d9RW1DR;m|6ykCp-%AYLHLa+$xRLE}1QW%hR)Ro^L+?+xRWO;0ARKEvYCLv4un>JkK*ge-L^$6~pt;p}n-G+hm2va_8L2A6{%b-7lpP}62`wMSGS(PlfZyuK{0~qo#H~VAy^S2EX3W{Jm3Dmy_*6zmmB&(MPeTLY0^GCR;1a5K2Cj9i3U63mI#l^|NkB)evPSHP8R^*LWlRaueFWCwnLC;(LXj>q?6td81V=efuP4}E)U`C}(adsjxn&y!l9>axeUEmd6Xq&9o9?l((AEI`~%d_xVbWp!YpVIWPF5(w48fH`8EY9t4BnlQMH&Yl#2wKRX=;Rd6r$e-BDUFm1!&7+z;yP>g(&aG65s;4~3VYQMoOka`dVJK}D+p$_rp|x2|N9E@(<jM=;EGEm9Lwo?G`S;PzaP1~!V5SHZ1pkYgo4bg=J0@-@X~p!yXaa<PA(<0hC;_VU(E}Db1KqtZEsHJsT4)~_KtyE(15LjGQI9VJTa-yr;d%<)d*eg6TK-8x-=1KE^N2$^8jvAv;E&x*(oz6IV~&!g-)Bui&J{n_NRm(ybC~ggm8Zv@wHl@s6?GB_1PYN|LV{`7-H8HJM0h&Wkl@w_ch$LeqBG$kZSzD!(?F<+l+aiyo9!un{sA#Z9|Ncq&Lr&q)h%i8-FlA1?j7^7xCAF^*E%4%TXPzWj9%U+z)D5d=o*f%C6UO&1wHMw5gck`Q$Aa`nrjjp*XV;D&Thpk-oN)l@=151$>KXTE3qzQT<svhphhyYVD4wp;cJG>%1IjJ1m>22J(w6%;R!d#_;21BJrgpfV5ifS*rNCIQh#Uz`$lfqtrGRbJA+vXY|t=3|pV0xKhuS#h4ePFhM??Cm9x;oq}CL4Fx$XeV6+LJkRkbLU-hMkJ4D#&J0-X+p_@i46@<9u|?b!{i`_jG^$WsdE+y~_2r<k8VOxs<JmE2!~j&U2jdkk@11V^@*07ip$L8@*eOZg#<3hC9t^}pG4=P&;2Hj>e4ug6c<hw!yU8<GB%f=Cl~VOqUdP{}32~5YaB99v?^A|VGS#@Szm}2}iEk<Jf;MbXm3{Ri*@&@?%MKC@zk+FW6tA1x<oEhyugNYx6*(cgHEKL?K^~VH^k#l4!~f8D)5UUmT3yb4W$fs>x`<zWDp!ISzLLjOe}?mx3qIJ9Af%1hIz|7BC%LPaiYwYR=DluI{r3A&6;xbI0+{K~w#Rh!Bj)pe#Tg-`54#emCLb!I{rs@gSw&TyEIL8JpNs*JhM@=>Jj4wT93<C<M$*<}Y3kI37L)bdb{}XR#s8#JVBWQ?;vFZpftOei+39CwD2jXM+w6gIgwG9>Wu^lf7}i`0h*dyPw)Vao#T#*%hU*tLvoQVb+kDvc=e+E=Kc3f4ufGgV*s{0d#I24})VaY?wn!!Lmn$v7C0_I>!Srb;qkus0hmz-o88|Og`U)y1&6YULC=aO50@gO%IFRQZ4HLL?2YvvM`eJfh8<x1(t1Xuaxs7m!-0*26+1ocPEi4lw!(Uf{@-!4IBJ`>OF=YvrEQCYNGc!B!?JISa8p2*~*BLu2Sa$PcB|bj?g68`#mL@nLe9kJpn^AEnua)qybP(k*$Eaw`Tm$0_UehAU_JMBnyYf9Nhtd-l{Vl}@A)%L@hds!c-GG6PhF;erMK&B{K5^31YExRA!}eoT8|7!Dz#^N<t5CFMg$PF16;Mk(lp9uMc&b&9&_t|B*6(!aggNBK39x>*p0&5a==06t7G2D8)rq0-rrupUva-FIa^B!8V7CM5{1mx&15q!{Om$CJYDqsJajA9R!0kYw8-8FDN~<zo%)UHmoblC@-2DX7Bp6#$fCZ<!DlIHwJ>PQ(aHG>>DuK}I`3eOy_ea3xRZ^Qs$}$WeGYelZQMK#)_B}v`6{ZCMO@|sbYr?1%Qf)U4>6r50v9@A6p$2`hC!Br~PVpDRjQ`vw5=px(@Og|j1)_4tvAMD<{j3)^UY7!B;qk-$wbj9gOAr0-6_Gd^U+37uMY`f9(oS6o&VsXHjzJqM)j8?gigYzyq>er5yZrR@0^RgNt~>7`W$}hO9knF+<PCXs`#PWiL)+NhK-`3qA?8ug!vlii>#Be|6RzXnJ(~db2$se5g9p?L6N0;uSnpQ}t!x=!LY6%HL-92fL_ClZu#&wY95#QM^tds$f!z7-TD0{E<cOx_2AY*Be$hya8+IwF{JoPYB@rXs(%@&<Hc5rOnvz~y3y6_a1@9M=Q06**=T!hppg_umKYmJhO^sTwIj95eW-hN3?~#i2N$Q85M!R#%079gk;y^Du&%{I9!6#F}_&i=>nL9c@;(j1b%xiKCi?xp%3vWy4=;&3c@t)2;=V(nD!?}PW8w788$jV1wsnhXjwVU1?Z<#TOSyEqDW+5!A7d{63ZS0bcb=d0-u^pTnZ(_^;Xq;}5r$u%OB)9C5@0a@pSi%@R_0(hU)I=lh1fLt~`4DcX;-esAoAx4K?*If<#x1!FiG%1~b0|aLe)+<^N6%)&EI3V7&PD~b<TIVPQKI)bfSxtlR9ArVF3DmM+CS+ivV%0^V6AzC(s);o+xzU=VTz`lz2sU#cYb#dQNS7%BM_5?rLbp{HH;lj{u!sYw$q;o_L*b*BSSl7@a)wT-gmps9dA0XiiIhdiln6fh{8@_wt1w-mfHFlK=qW?Yx$>Q+KrCo83|C8;qlyA3N-#~z6KvmttSoq%`i@1i(DX;?;-UqAXrfd2Nt^L)CP673ZcK$XT?udkwtop{jHyM?&uZD<9Xv*fVb&TZ2E8f`>WUGxT4D!F=%0cAMq9E$NqI*vs(+d4?}@1egP5P0;!-vZCAI5DYTWB;^BifiA3b*5x?p33u4diesMzJ-|51i#d26>7BOgHTC-{^htezXiW*6__)#w*hgz*hRycPa*{8DYGcW^e2tNNhI|Gn<rS)Z}G0@d$v9Sr%4JD$rkVz03S><ns=N%luu(tI#nkbd0NI^bMm=F$uAH`E{9U}gonMFrRM}CiIv)tGvleSh6I)PH+8vInf8}py2tb?-g(=8fKDMRYp<TH4*<7eXEDZ<zKifo0#V~g=M`D2O|O#(p$i0gNncY!4{qsmo9m>nWf_uwNsleo_sRd^zO9Tr@STOAshDMT5ovP0+U;8l@c%u?*hcU&C;tRp%JGoKR@J_Qt5uSkPU;rkNiSIefHf9?)AQw-{+vW}b`fn9q#V!kIn(#E0!H?Sc3D@4e>{0khf4+B`0z-*174`a;-aD_BXKJV&?&eNpi3+)~Y!y|@L9LFP7_Vg1*x6)pIwfU>I;nPcapGCX}dl!U74KEsj-p(SP<?ubx>-i;qbR;g{-gO9E1aaSdyNgi_2WHuK#}`;}ZUWweB(`F%Mz~tS(8I!t4dT~*G>-LCmgDWkvL2MG;xf*k*Qg=?-KI#(+IX|!(fij97N^wC(vwR*{lbx@nKMl?`|j#nFNUo+)8p95!M}<NJ2$w)eU`THuF5FT-I=bzhfnqc6WP8`5LTlxm#~7oL`S`uHv`9$IF;oh&YU<`ePXQ6t!Ei)yn}%Xpfh+vq-AFwP2TA3jM4k^NsOerKEsc;39Rr*G99qYtX%l-tgDrrJ_a5TYKRvkFHkW)x%jkb=tR};mu44e<X_e*<KgZIV9WtuyDTURlWS+$U??Pl=tz@F;;eRV(|AZwK!#D2NxVE$p+%K-N>r?3wURpT?IMCyiw$dZdy5(V@v&9%08)*g_1)<%yZ54PNkTHM*oKH6hRHSU%!>TbFcb>jhLsDR)c+2kYbE*C0wDL^<fh3bFN(rqHGzWeH;?#cg<ntaVA899Y9b4hL<tq;^3H!?3z>1~I$`p_*I!Fvy8BpKj+^VwI7E71v0<qy)OAfQvfkYdvm)ai>IS95SGf2ch`^dIsz_7to!U2KZocsQ&(FS-PdpGwNMp2Hq<1D70)HhRW)Kn<ZQG69AYXL-D~=j~(^VS?5Lu@Xmp52>0dfG%-!|0Dm;Fxr@)_W$n1!FiTF1S0es4YG9j$E=zoTU1J(;;K+!@yvI06aJCpZ0y2Tcb*79b&Uf*%uo%&S497;EU?PuC2u${g(`T^1fwi&WC=9Ot=vN4zdh(=Z0s0ns|QLAP@MiNCfe32r*oGH9>SNTV#mijYu4Si(|foYiznQKOOM8*%#^k-izj@io5HgZ`?%)&%r#!QbKEkh7XddMZu8iS=Y?YW%`JHgs;EF-V<`LXX~V06Ni2iR!yBQD?#1t^Y?{RweN@b|Ip{IRLoT7+`b)Kxa5_y3`JT6^<fwB)WJZNvZF~CwR~JgHP{7h6lRc;W~sc^p4ASZq~hhw~3KYf==zyC&5BNjOp&pl-`bztYjs~PqR2z9wb-KQQM;3r-RSiU?1zRw~Wav?+GfX!tDcffI?2!i<Qz{FN~H-MGbgse~jo>0S0)hz9ybf_!-v6f0o>aC*~C2;A@hFfrk8thjvTi`__<`X^Cc)Pv<)@wrdhhYEhLG)~u+z>R=`ow3U`9vwk|!LXf5n_%wQ+M-D%sPZWYK4C?;dbV{D6QBcX*aDRW2x}{D%-&QA84dHfKVr~DXeR$o>dYYij0*WBr3VH7%>>Ug~ENzV)QO6DM!^^GP4A;}V0z^YfYQefu+(V&Zz@3)HbR@d#>`Z;=d$aTv&8Ac<opi#@>Zp(&JHYXnnT3kKij${W6aH7Oz2&l8RLHcBva!a;=z(iP<Xq<g!+n;)kKd7@%`?F?gV3$8V!|bjRKv;D_mwuSeuP{5viW%LqPD*0w!qnZ^=)!)Z!K^q#?zTVg#B@YR~<X;P6WK<d_WQTAHBf*<Om5RrL6bd(&c5uZETXpi&P}fZ4snglJV9wlTf{vSegyu?AOlV7o(%}8xz_OOUD_COK<(nl_7tS+N3A7`2#vzjAi0%pQst?WCAy3ud6UUm!@ApyT@$w1Q9eIz`IgForn~Kuw~7q0mCOF<%4f}Jy;~y*7Q7CiQon)YJ<$@s|B_$c-jIfTapqW5}4gp=-?UmHlFnLsPzEcL~A9Le5wi6GsteOc&8Ea!wW3OO9&hG1o0zhW_7)u+d;ukpHIv<^M|kB42)*<z(!gL&-)gT)rUal<<x1h<FXQCVzjJ`!xY*RaN<fABAfByK0ufq8PxZ<0jL~Dd@t9c$igXOo<>its69u8xIxPjX4aQY?yne9_qh0E*E3TWbFMU|@w5aA;l!Ox)OqG^6(>Y^0hCs)$jLEF{Z_X@joYAwb2^TVV+!_i<}*uuMF@iH(m?0dV(rH0Ibj|5LtULWZmy{D8=2K@HT&jd(9-nr6{DJ-g>}9bH0UwbOxmS}5dXF!D+^eWOam{izb;tX85@@e2=x(Op&;CT{0S`whpk$aBSo8x{kINqe%{ah5WoDjDen^FlkonSSmiq?sEXir*VgM22&T-dsLkLq%-+Is55z#NMdtMrGX}y!ZLsD`PF1spo6DWcXn%nkp>2F6)z=owa7`!8gw6U~qPByN?DSVgTEpUI|I}v%$qgEuxq*pFz`*x3SnY<3;Pcbp8DID<#V4jShhWxz5YFP;n%Ma$)Q56CJ_JCfA|S44O8=5t9TA=&bN#H%JuCX4AXc1eM8l?H+a}(E0!+n4869Brw*E!NB&Lc^tx~(OWAQ7X!J{gLYuGOY`!2_lmZGbt6J7rDd;uysFpE$T{M(XT87d#=kgCbvNXJ8qkl*?((yxTG)exeQyKjfNh^DNs03}3@3W6*o?yc6gmg&9rDR8;Hh1$WwoQN(O5Yxuj9+&$mEK+`qn~C+@>2hXt8nqQyy`5EB0!S!!>j9)x`r>q6c|V}Lv#QrIja@3i&k}RK&Sd5r<v^(TnUVPQ@8L&fiIi+iXlkkBk-S$MA$Xq^YZ?whF%kw7!j_Wu5O?<R`$BwXgwIkMT!JnOlmbH~qI%k8Ig-;e__wN5N}WPuiVYMO?5odi=)}mgteR7S1VNi@%C)d$%t!UYQm+3#rt-@Q$zNoG-@_foSZ(@WRq*DVLM9aK?a8XjXT3g#ob1Dbj5J@caeA&mE3LrMet-|pt$D|}g&;P{r3&2)ut{$@f3!pYu_ZgCQ<JMND3i}oOJ<bJRzJ^YyzNmcP7{nzkwf!j{t-^r>ee!x_U)PqnZ5oWrQc(223AhuxRaooD#ZzGu<FY2sIk!bw-t)c&q%r3RuLj4Y0?S%0@Qz*9W0iJj{&=M-1khN)Nhe*OtQ5Ek(QC|FkY?;1bE207&96z&6h@c8j}U}upJ`4d;HZ;zpx7_41>%3n)lPcXKnf-v1yIsUEwJ)O$j}tAcop_2>UCu2*_ib=RnH7;^M2#49P364MfSuTszgp3?<cQC?LMMvUW*B8mXjjc_$kuIKY}C-;z9^DhL8`lCE4nF;lK?)5?s`)Pt~&no9VcrDvHm+93FpE;~?G_zYWhjc1%9#9lM9W9b20C$h|+!h&0Q1|b<s95-73xx4v{wO*%NMbXTds|wfllG807(49iv3=TN*;a?Ut!lW22)$lj9gemt#gRuC3R~Tnu_TrZ5;|^_U|0+6|MHET3rg|s^j;L3O<XjWIoy7QCMkrqk*?t05z+Z1>#HG^Mvy!08F$85o<(e~`uTq%<f%#iXBPI9~y|po=m7iIS$_p7Xx0zcIwK*QUs)Sgd%Z%l>np2h^Gz!C5Nsc;U5eHY52K8sy`!{*1%bTJKfIm)Yda>2I0~p7wJ=+oF<aAV@R^zNtZDknX^Uspiu+NLIs>{NE5H+CXQsuSQ>D^n+`*ildl4JiyeY_Bg()lDV$_5(cBs@H5Td{hK{L5aLc-75*&LQMX%r4CDw%l#SpXCZMlWy0}rdL2)lpG6nmlKI)ggCwX?Jaw^c>hVX*&c$J6yd3?o6~LGuJg&H7lZ1lhr%FMKzC7r!l~e+1n`Ww6DOkj0)s({kiB>Wv-`B*^01W!zB}jW4@sSS_$emlz0)I`$zjK*Ypu>j=u>EOCHIZnFWP9wP#~;ORzZQ3#QW!FgRaJn`R%le0O}q8?whqLHYY|^O|p-D2DAv(a9<Iav2#duJCDYN&{~bVBk5tVa8cbfxdUDtuET))8zU%ncs+%CwGY{lojOQHVjEQj?Q9=HTL4=%&Khj&p0b6Zp>Lgs->#XI25qzyF1(P-cbWrj^q6WA*4={4n2463@~ZG?wQByP1sE_N#m>0XPb_b=I3FkD@QR=N2xKpQ*K_S8h}ub9UO9%c;&%+H08N}2*8tz&BE&}?DRW>kiBerFaC0@O^CGR~<KLFDebM&C*sDL>)`i|h5R8KEgDid}P+`eqrbxU_%}qg6Mp0=S(Hkj+yA9L(Njx!$Reah2kg1nAa??;9Xf+2Gp9O;YKsqq6_zOHn;j<BRvoDp6A*KnVcd}=OuGeVcP?u2J&(&cvrI2N|b;<PF5a{ssGoqrRjXlEhOMbrW&t;;0^b;u#NBPjBl<M^%xJN=A+!?E6b^8l&-!#9u{!0g&ytD0=SHS2*_@|#^!f6~}k$<hN`lXH6x&Eq4wj)&@0UJ^3?XDhTCtNm4c(qz##d5KlEH0XhOBOer4#6KxV{Co+3hqU9m@YoPMflN>#+2N9^~?-oW!oH=g6Vj+PiS4J^rj6T+O1P%%)+$gC**BfR5D|;oEC7JBH}0YI=HA)UdedC8;&kcb<X^-5q-LD^uuArqf#6}+CvDbH+1RUq{{#fsa!VdbVQEI!yb;0h$v#CYslds1k8_6EWvU{rR4VsLy)e_8h4pa_}qoR0px8|V<@Z#EKKU}hc?2hy;`45Sfmu`-*0K(@E8@G>pnFb2|~<VB0|d)^_ix!e&S_RATft?;(5>7U37Y}q8p{Ht@ax$fi&W6!XgE0XHLoxk!-03(;;%l&az^V?jF6Z5S&IWDG2b$V33ZM!u0`-%2(Y#bl8(n!=mV8k>)Nm1PjfZT{p_pyRZg$Vg4Bmt%`o@z|uqv9{L?)v>d>2$95;X%EXu(xVEDy8F;O)%(=7aFkOy>`6J7rX#wPNGll*=v{;#kUUJx+320^5%FI2+zQU+jUUsi`;om<1bI4pA!+WRaE@FxErwEUC6jJT+;+H&uLiH`)j43|dU(>ry#33nLF|(p-ET9&kA#fQJ*8%XZpaoYNnW~=YLb;wy`BR00@?LQHj-B?lTDwK{6HH6F5s?14OSFDho$3Z}x-0;~ese8b^WNl#XI^meT9QFZ8~kXlEl2%Fm;cDQnjx;&e;WDOR`6J2?c_caj&q0^!5Jz3eZ9ZLSY}wVK6K@N%$kU$wMf)!1*M<b7dWHRD`ntv&BNzJGt5g;pv$$mm;)%Z?(p~2(-Hl^UT4k6fR>Ovs1XCWo!IJO%c}NsPRncIxBE5QJF-jVy`r3s4o8_Kr^sIxr;T;r@gW?x9Zck*OUb>sAVdsht>8i>+YA<ZhJL||ugZId`A`WN>7$4eMS8J%LAEPV%?%D68AHa#9&<-;SqV^IZ)<^VX8dp!r-i5H>4)!;%Q|$@WxQ0>xRSBCASeUv?!2XgK0>Be&<f9H9z}<>O1KEdgw;`z-lnTT5XnO`03_UFg{p$XBw1s!n>@1=C6mK}+ilRJa>TZUz_3@B>!|AOxMO!e)BRJbUcD*?-casd<boAG^z_vxM8&8N)YhHJX<xKay1hlLjZ5J-Za~n@YntV-9SYXuxrqI?8AJLmATa{++PrU{T@1_D#M8s>lNG781szNo8P&)5uewV23$m2!XQz+>>caYT3_iBx5f%Py!(x9TIUryyLGqF$SnSpr_D8EEDxuGoX|UJ>m!8#Q#)?9K!H7N`|3HDQ0GvWQMN`O2fkP(voeU;Jyg~#z&G6O|K8M7`w;&I^?fE9-k+3V+0!JhpAgk+E3@}UZUYN@M2>Gr1rEEL1F|>P6HYf_{WAOuO0$mCDk~Z`@gbd^NdeSBv!)r*L+6WaGNXEbEhZsH)Bdfh0pDyYFV7+>|Dg?LxDK_WCwvnS}LV-89j=dxN7@XtZ_@+-g^lPw6Jk`z!M<*-y&5g4vq2`1NM1=TM2D-td*2>eHFt$Gj{hL3q$g|j8Pb*1Zd!ARNZL|=w3jbH*p=M$<tg5#ZWVwO5{6y_cW-%e!npaC!!W@9~+dE5(;Ng<i>BN~*FXC1Ki<~p7dNFY)`Gv52c`#nkQu}+bZE!metD*rfth(6|focfI<m9>+xP)4@5-ey*QDd!{0(HyG;!0g;aX-$<wHCDCz58Gy&n`79B?cZRVjzwYlzm}E&$sL5Pu>|jFj@RI{V#4Hf3*9W1@zTVU{>azbjB;(54(m|wHCd_67^$6)%g5GTOY8%2D~RI-|wY$3h!izB<LV26d2Di;3n{Q(esE;=P+u|bkE*DfxZC&((6jlLo%9=KKAKoyW;gzpXDDStwz^%=$QJ7?Rz7^vpgD3?_;rk_zuE4%T=yEx%{yiqh}k*E8iOF^yuv69p~328*hA>-oP>~c#kH~B&qmJhxACzcp#e10Rq3>4NSn%TFMbSi;$HP^+S708{+A~xu0WmXDtNi5a)kxiVmViBu_Xqf>7eWGMGDK*BGt>|5`|05(&Xj2@^ZRNyru!DY1h$=3DbQ9mp<@j!%H_tsL(~o|Gz=px=?O(gID`)GeZY5A(xN8{X^}#8+lxQA?gGK6s@-Qpy)7NPjds&&`X6Af`vG<`lC}rEiZyUW+g++czNpyB5WK;TV%6?&EWJ>d<5u5O2|rsHqcsJwe|ZbKm`3pz(4h<-z=fO#sm+UBBAMFA{IDT1v-^o7)-`rLrrfgWDWn7VIR!U{;!q9O$0yrc;B-ALGG@Z27U8bt?HzoG4@AUgG)b`70|(HLDV`Q68I3p!zE?D#Q!CfgiH;dfsai|McMt<MLlIdD);ccBvX4BJzjXxQ-!=fE}G;r=@D)cGy1H<7wK{4|5&Z_S+H2>g`Ttg)04WNHfalBeRf-T~cP7E9C@MA>sN_M&1|_>C!S~lg4$O9Iwu96^@@c^-m%!FI!iHn0U-tgQ5x`-;w?hpl|Tulsx?rD{0%1<#8kosuVAE52D(d&8mjk&#!|ak;-bb4|8MlC%#x4Y`_7zESc;o5u2K!HXU!E3N(tKM7bpo*={^Dxe`V&XeEqwHu1+NMw*Yj2#+`2ZxaYJ75I)PIQaUNTcc#q_0|?66zKX)vS)Z(uhX>;!SlGy<Y;0D?5*_JtCM{)ZGK49vP5*c!}--G2yrz608iy%>fA!51(GF7<93q0#qahwyz(rX#6-Q>?Zk@7H_X4-(7!o-7Bo5(v2vi7UBH!4o_qr7?L^y;|JIs1N?`JTAsURP>}SRpB9j+3oqS&Yw=SN8<#xjsF<a%$O(HgExz_Kkzhr}rK@)fwjiK3u&KPIC<A6y$)7=Uz2u<4q8)uf}=cONxG{g%f)v;%=$(PO0#s^_klco~Y(D0$6-;>%DQ~K;SG(Yg%Dl#=rK<&d4d;34$nTJgJ56GPn4dzrvK8rVhojdeP2~OW#xxUSBG|Rh2Fq5h-uYmPfGziy5R~b{}-FR!OXtm>7_gsR~E~4|>sd^ziR*BNNs=g@|UBug>g;uo}hiRiZrBnBPqi^8g07*q#wr49tNxKxxGU}XibmqTUa78{HS^i?>(6W)4Y{^M6AMEXuN=n8kDBT~~TX?tYV=m^t;M)AvMXHL)f$+m&vf-*<pFqk?Q6UiZ*g?U)DcHT?=|AJBrEHJ0j|jgA+WntIg}WKEp)g-uPURK^7AR=7zWB;fT~+MHOR9vS3(edi-ZQL0k&jNYK!`pAKXGJ6o&oX7j`DbXO7g1H;nPZaOJ{S;8*-OTWWnH~Z$}8*u>~18_XWu*Y$wIbpoevjWBosRkGpK0-L<fsC^a*>hy%_kjDT+yR|2nnJ({BjGO=-Qfng%rX~hk&EExNT_;J$cKa+v*Sj=+}W7?!)i>1Rxnxe!B`7|RyFAJqqR}c<YmLRq41eopmCDj`&`^bbQz?Gf4(-Eql8FrKsaW+RV`R03VsGMCYc5mha!rcHut;6M)0xL90TbSqonj$z^_%L@R`aDlk-75=e3z=q`uU8-v-K91$jcL(eC2?&{`L1)WI5;Z;+oeVZ{2jt;Cocof&+_fUCH3@?RRyg}7&-8WVN3$}E~T$MqZz$t^UN|HsXCXksi)$M3_~YzQqmDQ8GO9+73{p>V3up6o%CN9g`A35_uDO3Ibm9$J*;H9QUJ_tz_j90v%!5YMRuYX&C`N&g3G3RAJ@~O-$pybZ;$FJSWfs86@-bCd9lRQ7e4oRtd={bW!pMOKDe5e1tx$GWy&!Glf$8uWJRN^r8VCEsw-Civ{t(gt0qzuf^}Cf|4fQI-Y~`Vy5KowSQAT*p`K|7SGX&C!gOHTJ4~CQQnuu*7(4NW__%Bpw8urHWjlJ_7Cy}pcq~plYWh6H^PObsGG_wj{F#WWjO9fswB8Q?U$@b^p>a8dD8TUxaR#|m?}_d=?%%mdbl&C~`h~M^)phODFRXxMN8qktAw;f&N9g9l_qLC>+7Jf88kyBp1$!2XqJqJY^=*SZh~#Osk}&9aL~z3-f{qr#@>XNuhh3t^WHi-q$(wLf2#^v=W5%`D)B1<Ei{4(IZ$!@iaxa9H*I&nML0-%J>xIJ$mMFhzcta%7khra#$ek}p)e}u*J;9Zz8EHE(DZoC0<ShO;y!;#pACMhRy1Af~-+=(bIwZ-<(0rjcOs`1PA)!4~@jZxKsVTQT{JA&OW}6z@(yIH-R=&HM3-;dk?i*8QWJMK7u1awIehy>YRn{RSvDYcVgmAOA-xSFvMeT{*y_J1`q?r%HarDI26>T3J)VWATL~8y;6ae_PhXewQ+*saU?{jGV;>yknS!8E#-W#je3UhBYgZukW=~`zLX5|_4J<!<hpjgW{!l#9tmrO0phlr9eLHMv+<}3xXw@N``bkfFyxldjtjCD2$Lq3jf2F~pJAAJ{J`8Ydwl3f4GI5-;??W>3%NB~Zygk!H3H>?)XBHzXRNTjx;4u_~^%q>A~K2`KSZwvP0=1koR-Vvo`ocIzi1=8*>G(}EZIrGXE((qML@p=O)_ZYDuAUn$oiT38o;RO_mW33gEuPqD&>|p-6tHyJ>Z&b~si<ASyLVWbxzRHQoH65`wsMH?%wfdj)!wHa012@BnZ(X4<B;{%*&bwXG&ZM`Ujrlf>E*INN`R}HfnClzz=>=D<90)dvYtrB7>?E<sl)TNE&A0(u6rghvD%h=fm5&a-i=YffK{3M{mY$Enz5wwDRcGZxBp??$D&vitcLr{R{fh2YhC#(S)h142(*nhA??~K!OR4{{Y?zEZ)ovoHKVu#@Jm9ySv!->{*Pr_ZoC>*t$3z!h98cwBr8<ODa7HSCStjWho{WbFQ(5v`Z*pFqvB^f=;YwV%<nmMP&`b&@XwuyX*xij8o18i49Ie$O4mef|vh*V0<+yKYQg-Ct*$u(aS)+%-v}tKaXsb<&D}JZ{|BvQ)oRjE=Aby03Edh8?TMN`dwEimW8o%gKys;_Kn+3D@3O`(*(kbf1jdaBp%Fb2}JQ>!$c`O8aO+1LlGtIN#*D**&G?iKjOSSSTDloZIq>IDYGZbNOXhaummO$?x6T5UH;7dRfgxY255@<o3F$>m%jQ>Gc8zy<EEl+fuqNbgtAfwuDFck8_a^jqPMB1@yVW=>O_xxyn3M?6Gx9ESYli+hvtxlikgO*^q!ZcX)k9<(5DcxLn`f5-XKJwe?Sj)9vdeC<x%T$xpG8m}!G0|>{a}yCQSkSO^_KTMRQrd6xr98E!E~wY_Q)*cx42h5_f9U&W4B*=_6D}WqHDJnR-a00;!P|8jwWtWgVHRk16zPQ!H-XngmFJV|Mr1f@Vv39$$V4Ht;^c8@(B8e}JyFje)+IpOA0fDfMJCa9Dq7l*bxk@xs>OIB)X`XnqN4s*gjzYo%ic{9DWr*jH5U%_hzE6m#wytDX+&FLuze-RT!bh(+hg09=QVvreKV#<d|RkE=!#juhU=3zq3&&xpwSo6^FNPrR!o|?bDsDt^hc<t>WZ-d-n>6Th3)(jDxmyXFd%3^`}s+>W<vRyz1t<Lj3WIyz)!Bj0gDdslf3#OYE2Tr^M5<UEgSxoswJHt+^=jGmns^*e1sqOUKqOXx#3@a1jMJK9#)Y79Q>2ZkCQ+UrSgeW`E5T;n8;T<a=ojpAEx4##gFz2vb$jpXWPs|+&8TLc=r_0-n1S|Jvkse;r|vx<uQDc4s$F^_LkHIwZeFsNF;(LfqV2uxZ)jrP1TJUiG0rgMS29e2G9fWYp~fg2F#y<)SV5~wHMj@m{c!sL9HWJ15BBA^eqn)9L+vp^QAezQqQl3!RT8ND*o44Rt1@5z$`Yc_2Zhi;cdEFj+3>Hux98*6=R>;ui2+XErY2x*#N#vACj5*`~z%bl@}<3)zw<_ksBuNTXS0zuv1i_7>{vjsxjFO8V>%bd;rI|Jw?B+1LU_Jf0U30oj*kSXv7{dtaQL+i{?~UXWQ;&%l@$ozZjb|k7oGhQ8X8(ycyRG3%4wtdPRo?u<8-StyvR!5SqoS6s4T>66mCx0$urTENWAAs}DDZQQ48?8;Aja(SijnhTn{SGteEKkdR20@~gnv5e3ToD5vpujAmR?pZS^dbL<y&=rnT7knvihvY(J8?)p5FiJ>xXzt!9mZ(Vu53BvCaf50ZYF_yC&!!@sZFO~gWMg9gP)VYlCo(6{bi}~^e)_yeWVVsI9G@irxH=P%Vkx2$WNoj)e+>t9W-oAdy|5l5UtL2eG&1y}T07yf1GWJZf%G@!AAAg#T%Q+&8TxMzvErayhI;JI<)NPjE%ghiueqr%0fgm_aG<MA{<;$7vj!v7gdZ!6?ofp%4g9U)eg<18|`F-W!lc|dAYc67lNG)n~hySf%c@JX7LTqOinCCP@kEI8w82M0=EFJ8Z?o;%MFTi9JO7S=`F7|3$RQoCVTE=*0?u=uL`1jZ<)VW<H{d0CekwC{w<KR#^UsKNKDKg2@N#=X{1w?}ug8%%&rv;$vF@y-KH@xC@dq{f0Jf6_0>&$aj)Z?$XG4VLdOdDNvXOoFEUcAdCrpa=cO+HVEzU^_HB(e`7$u#<tf_0Vhjp0nC#+EIVkqczN`F$G_FQI(C`^nR<>e)r&9;2<6f|bD2g>IBYS`$S$@HMdRFd=@>{B$1i<m`3yErNOeYRm_L7DY{NrII#5Z8PVpnM0ye9s{2;MXhJ*M2ff1b81Po4@1NQ&licWk^rfZc8|T=b>!KofbdZ(0ds#PSW(iYO-Nn2X=b2irm?HTNsAu*yhH0jF^Vy_Dm>}u3zD7qNCj&(kV^g<#C=~dc9~9Nqn5owC-}Q}<x4`fl<jU~x!0nfTRv-~MsZH_FWUQ%-{1Q0By_$}ljDJnH8g~nNoSI!4Qy*U0Wfv6KQ3!GY&wD}2>2C)pa&f`$@x+D{k}6ScqSuShjFN|eh}<xU!k^j5-(=Jce5cL%-lS|?7uR_b$^-6kD5ZwN^T_UUnb}HQ4ArAiERh!2Q0(%O^j(7Y|?@#K)Z&mOWfM_f!<8SLDX5s>I8Yv*^KEWdE%TyLz$-zX*#^}BPsm?ER~wQ;rUHwABxN>HgNFziQ2`>88lVYw7Bsmv#W=4!S5=hnh8ljl}A3}0FPHL0*oe@yy;f*x;4T@W=GbEh?=*$dwFe8wmT~;-D0ifo&tI~TUfl>@4`Qs2dTC{Pld5JWEptwwy)gqME_Cp$Y;1$pfj`ROKg7k{CG%yF*=O&sp5n>iWYiJNG%0@iZOZhQyq<`j!Y2^EQvvOHslHkKZgTX04qfTr%T0<=1bm&!j-+-J=;6SW2(53oEk!Kz7CfE8fL|et_5bv(CDZcw?fC>N1WeQD{28fGNIO6XAT#MwILC8k?B1`N9O=eh9$FRMyD@JWoPB;P~1oA2cq9HYNZKn#*?*b(?^yiJe0$5W<sIGT5J|4I6I8UPcOnru~LyQ^g!6Y_=^TAWiZ$X#<i<!PiJ7UIczTXDGi-+$6StbO`_SN<Y8)xFyN-ApWW3L!?)q<$fZ~qXU;s?b5kI;%Ha%KW4X7he4h9-5!&r!iC-u6t`eK#=tDaGF{_WRJ8o`LH4XIhB@JRwhV4+1JeRfrO7p=$pY(e!Y}?zmf(p-91ULnmpBDe@(Y5epOW9|I=xwgta@Bl-6t~ntERV>M=}LQ9hiZ@^I#q2|14iAEiLSxw$~cCp6h}WRY;5OY6_!3Z9+Pzx(I^}!r?RKlqFOzwUkMozB@GJ<mgstBo$CH0n`8r2uG0w>E`5>x<beDZ^-Rxh=zJyBhyMH>xL^g=L16OyRIEL5?6ZLI$xpgvArmKce|^Nw#wH&Q(bi1>UcEzGiWU4nqM54!dz%}5>lCRjd8cDD?peeN5-=6g6K1*H+;dQ~qs~*bD2?H8Un)&6W4jcv+^+49$lM^!#**2iE1I%RoYTCp8PA5H+j?S6lI)7nt2NV98G28*zp^M)l!aOK5E{8hP^Vyv?qu39+#g}Yqch&nt6jrAg+Fl;oqf$Sd8soOt2Dw-vNT2j_SRSkmINE4W_JHIHiVRBOS7YXk7a{%dr}Iu$Bn=nX45ii2AA)<_5U!JFj}Zmyk&87-9O?avfBgDI0KI<i)e09-j6xvm`1KB9I#f@VNAPdUS0!^G!51o`yFSl-bDb)2`Cf=YYcq4*41EbS*^kz`QF`(mwYgY2}qp#KFbhCn=L+gn#`Pj9fYq;Z1=e@iB<Yi1pC%rnI0V_*;_abR)~Zwc8i4nbu1vt8x#}~TM61bus?>DiRC<uUF5{yo9?^;CTm^EFC#zF@^0Oj^FQ9eX<7)uP&Ci$Rg!yXAZ^dz;U=<oWB}J&$yZ(RclH6dJu0y_9!Bl7apN`yLE+Z!QTvXK2u+C$dE5&NjX9-<6Y3?Y@uDS($EW9WjP-JGcoZvPz!0-w?UwL!nQtCF0{xC5sI=)^idhH}(eW_^>*3OS$Yf9<yA4_^L1(WQ;`=)A(KpWqESJ1cD{KFU&#`t9kDjX6q~M8xpIYJ(fkM3fuwi@OioTMui&+F$PQ-`-BCd@|Uj8?bzEi);7l7dn^KQueai9EL=B3?3^bfY~BR0^S#IwYGIvm&v{B@IHU1h^9U}MUU5$OgJoJl-Aj){vDk6xIT@6Uj68Tz3fv_v_L`Pt_Ps_%`eTL>f+xVAXEW3>*(gQRJjW)10zc_AL*)&at19j<DfEe{TKvVDac>f}7A!vC^|oqt40iT>E~L!#H{I)db62ScZLB0C&E0i^v0gJc3M(Km=Ds|_%=yvh}q%S6?YX3<gJXx?pklQva#;GvR>nWRaUpwbEjo@3wrH2JFO@$e7A_^xK}{oEfKTekQykREK=>Ca-=sQnUUO`)>ns<c|8!nTz&dUoscL8FK*E`vnYrtM3WGqu)Y4!I7(G0)=SCGKlO6!K|?Y>BOOh5%14f)=Mtx=e*6$AK&+2vhN#>@>e$Du3vGWeiA-P={=Q2Zf`q%lMScGH4HM_vW~60D2q@C+7!VfaseS5Sn1ozQe$xG|@xpfst}()F;cCQZy~o_sz}6c>gt5JZ-QgP+7=+7(p3vxEz3vo$tRnH}q^RrGiZ@#cAPCnY^yX9xXZG$c8@{W<5u!GyAGvea$0)TjfWo1E<-hiOMm=Uxk)+xIf)*emxDtSu~T%)ElRpU!!_dduB{c2!Vni;D|(0Wqg}x3KoMD#x=8P2R=6^&}z5wi|$O=99_8G;eTs@+(L;TZy3phIj~8k_V1n;uK25Bg%HJ2JVG+LMkzAkxq&FPHhq%vblZUH_q2po5lrO@lr01L(6|r$y)NUtea3IiXp6sBXFL2UgJ+d|xs7}L;9$^y`lBLqk2H1Sr`=v?3qcFEbs}r9ALRu6f14Jm;@zPMq>K@ga|7}>TmXv-b4%3`m>8BvZz4)7W++n83DSCbwo&-ad#kl~<pae5j+`!20c9VFOH1ChLCpc3F}sP?eFBE@Bqo|f|7X=-99ua-e3h(z>X2WKSW22BP}`6k$kpVy`RGCrn3>jEcJE+IxCQX<uyK&~+Z$Y1F{@=}9eab9i_cIfN_&BM2cME6S)U$37rmZldIfD2>vp==zq0=p7*!0VDxg1b8jjOGcQtY<antk7u`(ZY;`hS8Kt|H&rrVym@T+jha7F83QGYc>!9wRUktlz<#sn3$B-+H%OCvziC$x3<Al^Yt!2!Y4XE~|L!K3W7-coSe<3csYp#qRZY#sY_TW|aM<ozW8AtkCpI6N>7km&N2Y>fED%xRL~trUCnkIAO#&lg>~zPXG)EC4*4kXft_g*O;d;*I}-h<f&Z`=jToxrYc~9V;u$R$*aD!C1Mhrt#DhP<{fM5;7W>wNKYWUi8dkXA6?=?nK@PgSg~Pt3Y}SM*_Wk!ocX~qgBT?5Q{DMH*rD*y-|@*tKe0q33qvpgARmRvySNbCo!ODQ0Wo6VP`ixUCzd)a%^>`cI=Q)@;f@teM7?Z1j&%X^^)BeFU;UtUU2PVRcykC!-#@bHwGu#*`UttHc3LN=SlA3^)1LEG~EG0pjfz0w-bHdzjx-AUHWDO1gl)x!}xhUC%NRK#Ji}bc2jAlP>9W;77(HjMXg9}fzTHF7iGg+b2SQ|UYwrq8b666eZFD3$e$ZZq78w;k?a=nouW+U#pMUH1(VUo1L*#Ga28jS9|@(Qf0<LK1Z;Sb)r|t~By<+Eh0?>)?4;O#00_O?IMSVuf+MElZfta@m7MoRM|6$^VC{&6>S)Rf(4+r8TzV8Ntj_`_08}+USTj|W2PR(09WMB5r6^wJuC9F!isu4;NUM7s3FufNMrGPpPl$b7m7Iv4M3QMUzRJ@Lwf$7Fc*VwWDexsnlr41&kdUp;Ltak&+WlMZV^5~CR<C2#b;|8~3A06nGai-O8x3$xUh29F4w?;(^9Wid<FQLMQD-Zp(1izqS|_0|(x<4mF`O*y{t_SYa=N~!xE4*uvWO+M@$R_Al8Jo&<rq{_dLhpkk1Lbkl}@N45;CALL*w+J-=PFQ@*A;Q(V<-$A)>EbXzzTU@v<Em?FF{wj{<nbbrN~9+gCmBoU3i-x9ATgZ5E4@e%7bw^sWYWU~&7WY$(M$sKbq9Ke9425Wa1i?lWQ>PadfAqMo$O>9SCFa_!ivkI=IEK}}cn`LLti+cbQe4$V(Q4S9}csKRg-s|6#bTc=jM833t&vRV}{aI#9O3GZ(xvY{eD6q2vDzYK|FXY_)qG8io3zSvl)wPGH_lNA7xtB*0}8bu6L&=$|*62sdP)2CKr^^hJ*O<_agDY}?+_OXN#`?V8TE1$+1r&9drVy>`yOA`a|)wi^RkqWD+aWkN7jxge#fCk7+JgtGkK)${`FY$G;ukSevQ!bK!H*7g=t)1P>z4uLL`G+m!+;a_vF;JkgiRh6(5Caj{0QU0j;QX84sJcFpWRpn&+MqL?u$7W)NTUa>)Jsdez=2x-mGFrvhB(-RI4e)IrLJ)SNsJ4RSeHnf$%-*IY=?onPJfjGNp4I;;W<Zme3m^b{LqIZy<5N1qj4PB824UIs6LWk-}_qO-@(4(b{+Tc>$hJcrxbetckjrXHqq-ejACM{2&_yj%jcI~4<GSus#GeR!q<Fg1x;zbWjW-mhE03m$ATu#l(fOGm@GPi{+?_ol;l&ZUGUgi(G7#0%EMCL)xKJN{5@c7=U%e<Uwb|96s@iU)l0cM`qRp;G}Vso-3f@wJR$b8Hqu-&!WNa)#b9vm!?9#-K_QX$;wRoHB`Fg7XJUn6%7iIUImwI|R%Im$1w707&*p$*?7$*BxXqGPZqtrK?Vh$;u83ZPdF0jEq=wGvJ5B&@mXC4O?70A~EgXdnRL*u}>+m4iyUc`JiBR1}hUr8H&T+%!$?rEGGKi=@4_!nH5Vma%wg8=-d*p@K#|*m{+$|&a))1^EE~R{g_lzg2<TJx5FdzI_buQrYs7&&*@qwV{NgD`P1&jDfO0>0`&3PlCT~S#Xd<8oZEM}0p{v6#p-E~3Viw-N6yjd@oTM<pDE2%DAwXA~CuP~Ac{D&%fbi(#A72kjAOQKMFK5BpYT@JnXbLa1fBKn4iGj2|{qr=I@KJR@DJZs7a49WKZ%L4s}Eg1v_^{#}NJ%(Qs#of?71U*TlJ6}RB59c|#AA09UNgOjvjpVdIa3-MP`r82ay_$mjwt63eCKh6#z9jS4d-D2qKXId#o0@B4c9F!=KBoa3Yts)}Nm0xHW(44?F7O7^z>4_d#Ev(qlEZ66Z_Rz6SO|KOsg&;ZX65N&EdX@MN$#70VN#^&bzZtQ&Utf51a!YNKyD^KB?_1?acJfc0g27vjquxGacWI<mpu80%*8F7e~B*uUD|&W(d*tD-B6~}n?V~X#ELyHYNSeEyvHP88+aoh6%6Pyc@3k<7~5ueeU|*AVh&!N&iAm9$cTH+WFE)KxV`u}3q-LY9N}6&wE;x$C`GiL4-c|@=&X$W8^SIa&+kXuyu;f__O;}}=sxB&==)G3-f4q!H%r98wuAW*@nO@|whF1%*FM>3rts{!+%V<`EF3aGMyGhq@6ogmzJXU-3WXy+4g*JK9Mm&C%SzdVREqKfco@ck+!*vxQKvkdc;Wp|Ta203G@2@AW)0BK(daRF{rA=eg}=5-W*oB0*17g%GI%wA;5|B<Q@S5IqKvUoN+N*!#$c`YuqP3cS!)(=Na2ugn^YrugdREZtMR^;G=&bvrjNrmVOW)<qUU>PB3Br9XR1l4wTv4cHp$C$imM326gM2RbMXqm6{^EZsPL(0kk`U3##9;r5Vhv0WbXkoy;ItA!sQ{Bv+$ryEibmcJ~WW;(<~Wp4Cz?cLmt>wg_hqqUdb=^H}hd(i>$|-+%Z|7jU{iNn1E4IbfWb^biVTS;cS;+LOk~CP51(?NT4l4nXbJfy!|0>!S1HNYzED~&aBMTcVPg+im$tRWMD`kux%EA5TT-R(W)EE_^}L<0pqGRCh-P4w8n(L*KhOTA3xjK?Q4Equkn(u<}<NN0Mq>7X&rlQQ&$&1T7^W7b>($xSs|ZO+Q(PsIU*2^mgtPZ`k1ZIyAJf<9zVT*WkBY0H;~6CetQ!;L*?wJnRtG>#jCi7dZZRDWz}-14dm6rH<BDB!e4EL<zJcBSLq`?nsN3PaI1kSl|&uSn9RBlq|@udc&7209nN+dSwI6AVVSZoTx1g=-)-4+(xIzA3_=SZgMm%i<P?RQPv>-y$~kxf9d%XJ!=FCIhH_pI${G{;{!}*x4ODZ1Qn^kUBb6%)?`}Nkw)MiAR*_C7bmG>d9%%zSCUiV=ZC%Nwz&A3jE)3qELkYu=prVzvaV&N!Pqdr4{;YKIMZr2kzvXZtbp_tKCq@%-Wr@dvyq#fZVq0U<HhqXs_bAu~KA#)v__k`qU<C!Qdb=ZHJ8N38rfb&?X}nnMZP?m7BiL}AI=VJ<dt9CQzR#vScM-q*MAxiubu517+;RvqASoE#13s28$-XfOazbL37E^zv5M2cbG|S3Jcmc6>FGfxf0ULpRu;YgDtN_;L?aC5-fF7dp;8j5^{faUM#PQYM`c!QDNMi%_xbUy5T%;+{xEp9t9DlnrNU8Ted=9Z)tRwrg$CC}!UA&L^`b3%(u$8e(dk~?vj=K`eF=547{;SCMR?y@fLrX#@J`5-3IiaBXFAg5NMWX?^;YHbn5~ir#EVHgIBHMHDZJ$<xAK)tJ1dBa~5aCP=Nha7z_f{;SN;9>9suH3l@?l?X&J!B6L^_POcM@0zI%!7P3`VOcP;8OiCET^B$%$1SSQ0}jZcg506qGEFoi70e^C2CyJx>}P_7LcultX&P;EB!-`3uLUr{`a?P1O$B@M#%=JzELlPrHP^SJz-n^n@)*n4t2NEJwSls{pI_=}d$CremNzsn9cAZmmCHAYMaT=MBa@N@K*&9ObZpHd#Fv_^=+dP;cY*N4LEDB}&ire!%@oc3U)OTlL$aNF8@X{i!^dEME0I$pY)M5&2P<M-r7KZOq6R04mjMy79?l10wdi$yqBiJ`l~4{$7uC_bZ1*bC;^jFe!04)>o<60lp2LkFqOVwB8py0qD9^tKe@Vh8`Qic%-Fe2n*IMpVmhkE{wF$Th#gFBG$<;c5cevGx7HQ+=`7EMXWOYEizdbBha9-le(6y%F3!GI=e>zXf4ELbL9W~8?Y$q<5XrDE@%c(h#0Z;fC=H!u(A^G2=#IsWLs~uWY$V;Wcr1D5Yz=&XNgW8m@&E_qS5cly^}zUNVbn6VaY{jEy^tQsGp47A*f-s&s-x)MxY`=loRUT@z7>)NL$9EnqIrzl~1eNBG=AKW>?;4g0NJ}moI}~^^K(1-f2wCpQ>vuV(570Q@~@|wJ_*0PW8o&XRa$NUUd?V^@QwCHc!4a8z-rW<|FSvX<~G-y*aqG3c2VQaA+U&LqAHekoq{|j`$F9nT=~>7pL0*@c0v5K;a+OSUEom);7{u)x`}V=0eP^Hfj21mbhn6BzU7`!DJ#SxYA4J>%nFP7;SJDG#iz;rnnLPr{EK|>LxF8{A4V+VMRDu)Z_+c6%%WEWx*pSLA@!8)0$&neJcZdapg#c{*yIB7uj2#SEp1H8L_@tk&H=INCA}miW!tIvgOFnhbiY48d@YwG$s3!n4AV}=_a#qS1pre<5C{(43Pz6;z3n#P2`S1yR8}k)Qij?AFI?^b9!Sv&b!R5=yvjvSKrTdnF4t{X0q$O|2(K;63IY9`Pj-jK%u8Q50$)ffW>(~;WtoU`j|{`>41{vcX2jsZznGZwjD)EB0#{8Xedl-nE{d%w<up&0QPpnii8nHFDLQuxN$F0(!j)o5%2U9&H;&!IF)oBn@QkS&7(7FIg2glY$<u7GWv8XGx!Bm@Ll=mOvI-T)I~GlbkZSGX82{<%;PP5GDw=GhibuC`gIdF?~f0k7?q9NC%LaH<67A<&%JN;9q%IGExGm}W5V_+gi_gZtXHTebg9@h0r)k-_v(1A0i`CjpyRU((pK4FYpAe4fSW)!Zc({NG2BPIQxlXY(zICNqWhka4ZgkkS5v9#HU;Tx_g9Hmt#zssTi`IW-nQCxxEsAv<UsO8iXz1elIrXt$VSJf<<bZ-7$%DTI6W#N8xpD@YUvF$f+7X5^FA{q*iiGo&RUBlN*719h%i{CM4oZ3lGIL0fJc_iv<NU55E$Y<{@Vd<=j++tfr(s<ROBz^!%R*V-PGp_AYruUJ<UCYrMnd(E5FlOQI-zHCPzxcN(7TQb1k=^7&#lwXk8OM+gA>2Z{elerf}#6{Gn9|!pfr=#Ce$LQfdc|sCZ#1k%~YX4|)MjJ$gbJl=Xh>`=MM(H*9kwj)WloOcGQ)CsaKLP5b5($Z)Kg_Xep4Vh9l=oCzO?op@A}v`FFQ3E)K`*wgi9N+I)p)~>VqqfBc&(94;OZrX-VMo_pl=}GFshn!MZ%G{{?aO>A{*tGxeF19Dluzb1Q>>yVPkiQnIhj5%H@)*6<KoOxZGeV~$9!U|Tz5>2+0zo$0YG^|Z6`JS<)`qQvlaRDlhaf}0qI5=0;EcA_Al5|RFiEUfaS8Wkpfazr2$aY!xlMl1)+keq-|Wg1a%u^G;oaa}ePP?<n{4?$9yRWAo-rMq8-v~#<CASEg}llMbp35T-@2Z;c(v2|oY{sMYX(7J#1O0wi;VuoD;;$*q2uIiazwZJV6;P&Ck_Vgu57>DL6jn-gn}t+Z7L|hb?Tz<^4b#zRiaN?Q|U!=;bgkQFxU&&aV(IP?tW&g1zzCAd{m<PQ`a;{k7HQYiuf*NQEKz0nd;)rtQ>~(qb-cTR5LWuLNN50>`d_bsZ8Dm-x;x)m<aAK-s9De9h4jkUVhlz^Z;Pk@TijHUo#ln#pcy6>h^^QMRn)e)IJcfDgA})qr*j4FyAAvQoB96_Ne5G_=SE_LmeaWX-<pWsjA<m|M%6<G?ltir=QzhN4(+Ccuxc(+)AVNMxSmFV*no`ewi%c{;%p}`-z#x&d)DlmuUkvF@GXLkYpKPsotl7%%LOu>#xiWc784#R--=(<sfjiyPm;8)6l|S=+$)xCN9a*_Vg)bQ2O*knKMaG;6@6(2SfYfK>z3~W3>|mzo8Zlw!2VRwm*On87S__$Wd`UM%B)Ra>6{Dqhz5VG0(Xh5``AzwXWpt{>W|W2pUO|2sS<bR*K;UEFj0^<H~6)np6k`Y}l!<>E(Ri5cuT|3!_neN5+gebVbqS_c<-0>XxHeAVbl^SWwN+{q%HuOZoBQRonwGopClIAIvb75ZZ$Tp8GWIBHF};XT6T=skrFe9_@&HwXJ}!uEzJem~M+SY@9ok-lC(9ZEB&M+9?1PJ6XKZ3gFbNbi?ZyfYmD3an!3^AchRlaW1-;!5}gU-7%9klgR|)ilpz1rC?Yac=%6VvS7?l#L<xfInj#r7@CB5MBiq!A|-T0r8${c#|1xM)HT0X5%3VUqswQ2!KHvF>TL2!5}$9!ZWKt~STCT2(=t8djMC{xFP~GViuJ2&`WDH*o#?KPakuY<dl^8uTC;w|UxN6Y7khYG;l0kyd+`%RX<*&TasUCa)^f)H>HwyQB0KJ<lC)O`tRZ4{mH%M`*89x!m%oTZzI}gIsC}dkm2`u>9UusemGSW4%YK2C2+5^>(qDSx(V(E;F^Q+-jtMr)sH*`@;d~E}U<Yy+7MOC(msmUOWQ9kKrC$RJ*LTci)iQgiNpmD#_aj74oEluu5A#=ydo{Tx*MSPU|KzsTEr%@z-SB%AR4anK=CBEBuu%0xg-0WBeBCz!uBBC-+-wsop))Uu!+HTf>%>ICMWXClbpO<CQ8rgTwvZS#d(l2tWMS9GvpiWqML0x+(tXSTo&vjP)zu^pBAE~MF%oWvJQB(;SjI0&_<JFl5LY7pl~n3M=*=4D3-~+N>a-56*$0~hzd8C$YC!c=?R4HA{j1}{-Wy#RirgRvDsf@<Qk%&v-Dp3BIUonyd5)U(s}S&CfA~=PPz7aJt@4#?pX3G@vhaDh&+Z^>4oAC?CbbA{O|1?=7uaR;HB@g;6hcq20ee43M^5|9Jw*G09BL7FI7HnzxtY3ZK(r_z>KaJOXT0Gn&_I1-=38cpb+t0hQ+^7O?oSb?W(0h%B$G-IKYG0bTuwyB*xQ}YdC;rq;^+O+?J{;$Z_skMczIO_YpFxCtWwvc1$->K-X`=o8h9Er)KT^y5)(5`l8o1D8DJA(hZWhBE?ystqyJ;;Z0ad`gyz+@#3oLuDf_(V4+HwW1c~f2kb;(EZlhoCuHmcugZ;3`nhl_jz1T>;_Y2B71I4LXTTt)Cjpggjj9A{9l<aP&4Wp^3Wdn!lYpcm=x_e!NxDQxvA}7olIa<yHfU|tjaSE>k&x>d=qAGQZ4{mx*q{sc|gGe!ZLCAH?Y9-*gIL|X0YSkc?v&jFP^WJlTrMh_Ib@y1wRc92&3u7SFY6N-_Va)r)qHNA@4nnC<mJ>Z)``R+zz8E?>Wt6iZu$onO0uaS|3B?jBPG(<a|JW+{W*yYEz^#vVqdaPvgQ5UID!t?txl_voON1nD1iq9(pT2!hNPuW{1Dz%~cQ{eS73?m6rHiYqT}@-?Y&Ry_v0Q2p;d0<m<)>d=F&(U-gqQ$QRJj~2@RH(c*Ab@YKbznVRn)T{fWbJ`fOsw!x`z?`JjH<t9~4OtMpwF+hMOfa;`Z~_uYcLD3Sdh5(+>}X8ZDB2CtRM-ypyU2?T_YmaT*=d<*k3mcP%<43pi`(gf-1?bBIGYbDcun9GLPwC^qmk3GGKbLdz1eE;7#5tTi=nFoIb&YYXegwMZagrE*<G<8b-M$_IVC1gl~!B(zPSA#(9VgGF4bdK}%Q%B1A{J{t~%7bpp0^Y$n)kA;4E{u`^l8nRpV?+fvOERcNBsSf5ZKUMiAlj$L>ibPXdSH0y<*+I~t>YSFHp^>TzCHZl<CWirwP2A%*Dowd7GKw@aVDtpGYPU>sa?r{R*g1_y_s^A!RwV~nBRaEAS3H7^#}(nIk2#~prk|<enRzHzV+*VA^BJ^P;An_++ybY~D`(8Nc*YHG#8~|jy{wC)@h?l1xK%kNw7|ct2-f)F7pv!PeeTB(Fy>GxYE-(5E76U0F)tiR1Rj8!HI=Hz?Cf1)MnXZfN&V=Sr@wZ)!sFRZnYf0eYBO<2Q`H6TL9LXD+jQMG#e_04f$eSg<Ney31)DaC0;tW<17=uqSkYc^8qQ0B$w$u5PCDf>q^f$vkxe;fp+we!p=&UIs$3qvYPH~Ea_3S|d8PedN3eP2Yk1X&|9*_YM=Gu8r&nr}T^=p(Vr$&_z>@VHPJ9xh;$wkIEj}Hz6e$c`$y%YLV#xW$%l^xhTlJCW*~b1uSH^Q57N4zX@JL&gaNj=b)3ARkbKHDG_gRbN3LtxU?&VGUH`sFmcd=oaDMIS;k&e!y**GPm8h0WI*_M6v*$U8bzecs#ou(kbw3D!Jk(t^{Zh~bY5k75LYaO&JqCmPR9D7<t5`29I3=nRl>vZ-1#kfkPw93sI?Zw@c@6Ej^j#-jkb)9Ks95oev@X(t`B}$OX58`qGJ;_~I5N?~P9ja{|cjg6X8<mZ$WdV0;-AQQv%s@N~nno_Qh@*r)r`l0Ou8hrYaT@vC&|RC0T?1pdYA`VBHU<?aAV21FQ!z0#o44jl^#cvMx{-!rJ;PT_`d0tppW8Vhy|@xJtEgPap!)VZhR~S3Q%jci#`S7$iF`%T+E@2Ay|w2w8O@|2N>m!^@Ezs(^Eiw4Rw_?kza8_%qV$$Azl1kW>;*S4{k=2polQ*2_A!dxTrXF^HWhLZ>Uoo@(T(8sIPZSU$9u_uzT2^yVFO73(=t(Tz@|A9qA8kr9XdZ8(^)a1!OL!?IYa>PBU!X=Q}t9({taKZ$n>a%k#iCeW8Z{RCE_%E8y>hQWA%0rwWTjKMPfs48AhJ*zxRv5Z5&2>{y2ba+qfcch07Y+@d~9$Q)rWHCq-+6;&9oQ$7Ugvoqs(g8X6?5$1-PRmK$ojHX)lE5X{fXQmS*-d!kO@3F5UVmR%L_(fji9v<h%7f5-N6XHIQuXW=c~nc7UXs2tVuWV}#At8loY{er<CoEFe%tMm|EZGj};U6K@%Dh$=(kS?hU;pxP*XO9WZOn!iE!w)}-i4S9|JU9XQBO;Q^&}~Y)4nQB~nmo6R;$l>D!X<d)bD+RJQ>GV~pT+jbdo%WA2M66;PaQ`6>HssiguS{gwv3MGOVAy|k(!nXZzN}uXPe7A&jopd{jXaynW1_eVLbU8)d}m`xPGi;!+B4^iQMAsU*g~c%qnuGP5vBTNXw?h8;9TRc`%{@_;_$;GB7zDJU;JzqQQlm(0TSGQj{t0Jmh<Ufb{r(j`5Z_bTl#Y@<+64YOHaQ(diJH;0>3x=7iGsKzQ2TV9S)H+o2OTERE@6W3tX+$-Oo&?Y7-l@(S)r_`y)$<{jp;)(*Fc?*N^5f;K_%Rgmi3qr-A~F#e^PT4=Qv*e(*dY%(gY24kQjYTLq~kNxEhXog|!({Yahhgx{+T!>j?0^eUu;Ngi6H<5Ad%ytIFRqMv5gy+BZxM4&7^?)JZf9QeoxTCGva1bBoKqysRs!a5tmtMKX6>y*LHt``+4}|`=4=I`k{%j|A^aLIpnk5Oq0)N=`8VKq;CKsGGg9x^phnES$ay67}+UkW<0J|>8__wwT0YPACcBe=ko3T1XSqS!;Q>$~MnccRbqH{7b>-;%fsh^3j4hVuKk^MB#h~$l1+QlA??;q%+get&e?tnaIE9gxnb+S(0Tf52&;jD9X135nP>sZ_UZM;fb1z_@)cCqq;sDaujB216yW8p7$)mo|``TP$P&s&8+IzmXBAbse7+A-q2BG@c@NRS!Nd%rc&Wg$E~4XErvIvhxfb%~^@<rtv;kXaQ&#MS#APyoex^^2e~SE!47iM*cxn`@{&%<AWoRJ^9ES-`)ixZhI5C29)|F_#qumT&DnX&D%o*Q5Nj#-)n_>TkyatEP?lZFFCcLQXxbDQaCT$V&ccqZL2wO#B0$bNX^c!riR;Bpt(Ku)dq^5a6Ye-W0G4ti;T0TSpicS<4wF<z0A`DO9522egG0<0tbew^9!+%uKO6Ic{PlBZYgYpfOV2YZQw(`{#1t;Lgg+tR<yq*>*1RDs{*xFC3%pU9QsUe3p9e8LnT!0>9p&T*(O`Z6u#TFH6?B=!Xc{zh4*ik_qy2OfK5FqO=g!tXc8u-_q2UP;bDvFDJ$Duduz(#UN_8S7JKwNBQ*Jdi`+Ip#<c*BKv30E`jodt#viIGN1tAJc7`Dz_60Cpar)Oq)oySA{0cVxW_;&1ofkii$Qjr{9|goV2{jZ@x>sOe>ax_Cez7+Q`8Xz^@B($D2_9I&#&-YF(QJ@*8H^tOzE{h9zQ&3%llY!c6SiI!>$7@c~PB>KQeNa7$k4&_*^Reksn+0ex_g!^)noCC}P%0-{#5K*LLJEm#?flkAHbGTs83Y>car=T8#?upg~eX(EB>l2N4g!4aHwik5yT<@-}k0Bc7^s-NOjN`Ig=L*W5LAp*foq>5bTItOXKSzbi^w*h)Oi5q&7t=D_vXwf5Qb5@MwlQ~BW&)+yMfm+@Y#!|)T=n-*$V?fom$En%5Fv5qA?0jcp)9%+eyF=Vy$D)-%w4IY_oa|qMQY!4DKr|8)iJ8Fd5LevaP5AVgu<A5iJQPYPV6z1y5MsU%oG-moI<vm4c`IHmxvT~1@9$Z#8Z%AjXcr`80t2C*q`LBi+UY?012yCo9JxztxGXa2goTlzpd+=O|;r!p6WbMa2mp0YaXk<51Lz`tVBC26(YNM0cmLTfl<_Jr95RF<b{~E{^7OrOVF#If}<Zuvx9@p1jc;(c1yF)=M%Q}I@b1W1aX{@V)9!)X<*So4ABA#UKOBAZYntyfqJnLeRdA#f|PVZ?{Kt0=6Rl%Ot4NKVRo2H5^$Gd37SzD;C#mYKQ2}*j!os?%tLR=}xXZ~>1albqz!1qe4yFuM{OUn@WSWkx^mVD%w2kq5X4xPP7U*Do*wR0?=M!Sn0(>IMJewRBp1Hb!aO(CZhv#jN(z`(a$9>oWoJ`8J>iVIKNo1L#TqR4MG7_ipRVId0=5jgI{i;Wqa*#_thzbDgDgFCRfEPdiB^gF1ERW@_BN{eQncr{&ud36!)3?Pt~pLqlm+0~<xe`t*}uX&&v)N_W%w+&Y1%c|PIHBfu82>rY?M$EheQK<muH}d4NVBGMS{QwZioJC}++R5w2L2W87C0wP1h8h{Yka!Lq2#%8B7Sp~P2alwy_8UinIKBN`Q&zL0AV%-YLCosx)7@q37`vK`2WbNWi|#*&FtUec8eDUqD#}VkNKsk_dL^ilXs>$;^=h(QLCDgmb4zpSBRq=)1_LV6dDvi08f8IzjZp}DjJ0l~0PV4TqV|)49`HKK1z8_^sB0;?xz%`!%}ij%n>!dZ#^mYS0D_rogdG6LhN7SDBNe=-86@$IH5Wb%McEYX-3IQbm^SF;vqdlnDQQ2CfG{}L_LeCZqW<-0#kEcZ$dgF~G4hy{wG4QX1r&t)>!@mrBU^J_K10ADak_n;0mr>VW2WczV=G6EAY9_p-eSD-)yWm+)b%dSZjtP{39#EmfTyP@Z_$1I2+lWvFk3PmI7m{e*$Zw7X*%aB)5-x%1{|YimU6a~EI+z|?cBJ#bCjRia|3lDr74Tr0QG82Zn8BZr|Dl<e6^J@EpZja=FciD;KD*tfEO7-$Qr=-6@hSTSElzNlmsRSf^l9cnJln|b|e<Gb*;>fJ)+TC?M+52171>j;E@=H@3Ak=D31B;m>#$EqX%bdHqux5f6Ud+IQh-vrrWG|A}a+u??uP*dw`><8&E)VhRs12<3vr)-*&@}BJs+4IDalCvE~JeVVSn7DAoWZF1yNQ{^rHvTB;);0YYG-KHbup9^x%&0NwI#rARt@Lb0|hUXRHki!-WJ!&0!AI@(i?onpv%%vZHxXil9Njn1G$P(qxE&-XH?3gw5vl)>|4PUT3^B=KVY$<?-K_#md*2&jAIIHJ00Ta{l~pEW1SO*~zW8Lv{Y0Y{gGiwe4%x)=17ZFD_Xj&it($M7di+zizM^Zb41n7(aN1W6JeB&akO;~g;t)QWFRWwE_{+THhO$$*#5b6w0a?HxH9tv1+IYdi*uYUxnn|4;^4z(EEf$DNrK2O`}aDy|1HgM(UE>Q*(V=lhMZbm^Kt2q+uTLCucexWC*W$L+QOc7})M;H<V1!Y~)e_~+mR27Nzlx=)xE4-s8RMB^5JK=Z*5`nJ<?uK~PiG_7jVZiN{D3r@=0t=)@gEW{3g6~%kdpGlgTVYYf&F0g3;jUXX8YK?TYOp|aB$Oc<ZjL2XHIW7~zJmk>wB&h=@KZ?jMCh5{J7Bkd}`KbQH9($&Iy2pJTPa%o`1btx&qY)QGvhe8|lVmx&LZt~ppA2<?gO1F(G5sJe@k&$qR2k2&ZLQPL(*pjV9{fre0@Yc#yUhi(b8FRUg}nD9WK=tz;dS3w|4T95t!EeU3^;~uKVJ|*(FmIUFix?~yhJ$x9%4$&1KR-A)(=Y?83~r?qOZ{3FJ1+p%Xoxtr1~APrfN@|l<v@orxvpYmTw(D+H<buGlK*21+eHpOy=9-rFB<(jj!j|8YyoSOfo=dxSd=d7tqRMvZ-uyGY^r;Mn5ND*5WM-g42?Ina{p(td*V_4(sK-%vi*~S5P^i`T&yri1FD_nwvF|=XfMkG={h(N(X!{x;fsy@S4-=dgFaXLW-#k>4CDj`wJEs4I%qys-BqfPgF=(dU|;2bkN=jgojWOJ;x<aU&VrPx$4=ELQ@MPZQd%-_V;!!-nmYJd1_W?MReP6TBcKgR<CT+PQ8FYYYiti#=r@rKu(83LqN`$g|I{zMBqqxtO*Y@#>=>k{%3i=@D!nkowl$CM)iYgU5V#)Al<W6yET%=3g@jI$9qX})#}??6N<F~Iqde-Zv&iYf_z}u9f3Phv-|#<jXvA+nV&;Gh|aK#+~H9bZ#+JRA)=*MDVz2kt~eV7S^`sR;8ssFYifRli^OU2Oq^6h&ve({7fWlzmb~|3f{a(Js2v940u*QhfUd_v!G9-CSt2B8%M<s97!o^Bb+_{46ymm-2t{S7;^TH2MA98*@R{3wXd^)zjn7{iW0K$p*;K)U>my2r5=hJzKCf*5X_Dp6lcQYy%SW`YESlWum18ur;w}V`*Yla#(^2=o2Y4qcOZ1Fn^&J0yvv_N#P+HC{f^judOzqAV)Vm_;eVJv#YnPJr+hC{4QcmmCQ2T_h$XY2E(e<%I{<2^IyiWa4)juf=9v`cb(%d5!Nw(K{<$s8u4~;ORTOw&`3b525^2{|k9F&^aPGi`@RB+5w-Ipj$TA~270l|VP@0&nP$l*i<gck%IhJw?cY}L#6e`Wv(y&o-$529ipTt#-Y+Lb)=NDJ+CNB;kt6#bi?8-TB;b~sbB$0y;~OiaM1ZKN|M)DmYSLY(~9SpwAddH%D-x~Vanf!wwSrR!D~iP#v14Qvb!d05S2PvYH01aJQZFP1aYtKh~u!)cna<S6Gcr$YeMjkUyc9-$X15<Q3EO7%0)3FQU|d|r#!m^%gqwuZhbaouTyGxdq2o2Ec{QJMb)pS($SQTB0lkipqrSb5kM><wh0-NI&#m&pYk$xRf?glrs@BGXf8H7PMX+dKT^Wb5iX4^)NFx*>rb%8CfmqUyT#jt!SMph&EVhF@@DF1OZ4fjR?0y$?%ih))9i7)W>PFcLo7OweE@V(uxJM?{_HWm0_LDuW^)5c+f9Y!za$Z^P%Fxu0hmSrMue%yZ;-FUNyrYQWh_2q=3psKBa&+wWA#d4u{%(7HP4lA3J)KF^+CCBrLmetdeGL+3=d8$2zARIyb3cp?f5qzIZO?V;eyX`ctwokO&Ud#V62PyirFDr9noS%b<U9^UpE#9??uP@{(bS_6Bm!DHO>5f!Zl>ON2IOSi&@2{%@|{6#wo?yb;txohK_xi&)D!*9i#z`wtP-Z0KGh;J+1FmjEq#{WW?Hus~7IZMi4QSqzoZct#Nu0qp~+UQgT!@L)QHuvAGDlsU(%V!tJ2hDDLUF!~7@q4<5Hwd|QZH+MisPDC%?xg?RDfWDgVB~zx|2!(QHsi|}LTcFbrh|)P?;f`&85*EiE48Ip8bw22XPLs)ybgmD3_Izy7d@}>0a{DLW22Y+AfBFZC1}e8;@H!yvMUL1Iv4`q?(Js}e_4Z`ZHLMW<+DsJ-4@;hPYxZ#A&@eG&kFSO1+y5wA@hJw!S>DbOB%Vpzgq*uI56Sku@_0}xebz#@-%?w4UPE1)*2O}@Dmw1(sU{MYWe$_wq$G6<N(<iuwNE4#bs(WfluKA!tI;TER8czp#ITZB{MYtJF8CB@&1$FXmGY-YEno0?(xeiN=YnGG0Vyct&JCS7S;?zw;)kW_ZxXocv*1PF{4#FHu%=08R(rv$;i=(#4eRbQxNh!KbJpWL{tX1&8(o+;T3E`!3~j++6%dOnncKy`nsF{3+OS#i9!HX>t_hNyWPcQ730aj^mLL+=NBD*#zK!#Yl8QFnBc8<G1YbAk@Q6Fz1I8Y2w``$9xeiqfi=|)NAKxhbp?B%I1aA&q=jzhl?PuJVgGdoC6Ys}qCOblW;NB1rMbuDpNdN}s`vmj^N-MJO8gdNv#+i)#)xJn=9~SB8mslPT(a!<ThqKyYlgAt{yUpHpvL;9I3G1p=Z?&QRW%+ccW+2$r(&{nS`}_J@{$Gb??qWDe)Bpa<DA0~PNrW;AI$uEP|A6gX+I(Dm>y1}GaUwG|H^{SSNxeC;@TV^?pm{v_8IkZ?wx4xcFPv9qQ!FtTd`7r?E`<f?cnJ|n~HD-f{{0$l`4+2@&g!7r)zpUe(p1meW?lsywb{oxsu~z2vje~W-)>iw=Ep^y0&7ORyc);1k{qsU>pz2eh=gkGu4F6EP0e?cT6Zg);_!`{$fv(=sS%Sl95r6$M(q-*bFRGM#;XM<wE|DxbOs(3YYj1XMe_2j3tB<Uq8O$H8mOU?S5a1ko7+Nj2xG%HRd{>jvLKxQIt)>1{tMwv~;IR9Fko639YEBq(qj=Fsmq81!!Lut&6>hbfK_^APbz2taWJbVOCK(uwPl??~2TEa5^u#P|XLdbtgSG0mp3C-=D8@GrCqCFz><p02@w4C!rVFUChuVYyDp!bv{&8@YBX3v*0g77lo=faK-0!ZY%(3gq|&D0$#F^(I=~~DNTl@_~fHRX!&Aq5<bdg%3Umx16d%neCw8QI=dYrMna!q`bM}I`Ym43_(0L(&j}hBoGts2{e9(`*Y>`ee$BimaG>O$zVpmGivze1OwU}vBmSF|?ubvUXLr;$;Mv7fazG!~QN751#Yn5NkX|5Ix0XRHe30>m(aCa?$)+#2LnfD@<Naas(Zgjm37t=OU=M-?mdVkeDVqj-l3xm;@7v%2HOP<x19&O7DD#9233>>bor>$adOQRmO_DcieaX;LG}#i>3Pg6?jWhT7WMw%^IoMyBD0|M_u>h1Dba0UNrx(s@3xk`j>595ETuFVETVOOox`eOziUm}wLzUhc*vHtd8o{Qj+88BAwKX&{?RGIWa5`F=%H|z<o6XH2tTGNJ^?fp(HcjBsv&8ndCW@V<S!zg*QU^js8ux75%B9N2*$BYo_rI!2tWdH?Gwd@<h@xbs$XZKl1CMDj-IBBy(`9IerVzzcA{x57Y_@5s4LrZ@<y+pxta`(4-#Vbvh5Gcv^7thNo2TcsWv!f{HrsHb+CZAwBuwo#=8?SU-x<!hw1m9Sche!J7sK>BCYAAerd4RP(Z17j>|tF88$c5s?7GRiht0tp8pU`>&#)$;K&OI+E)cDSTdI?JpeRpyO!Ng|_%5S;_|~0_=LVag8|-*0{)XG^?Ybzmt%BE1EEyBxQSmSEUM)iNkeZS~uOeA;CEWxdoCBKBw|f;kbC96SFMlbiT~FHLLFC2Jh=cso)2w2tO-BU&q;8fg=xoBib4iR8UaG&9COyIgZY%a!bGp4@;ObBOx<i_lEBuPum7NtY?P+%aouA|9|6lO?jQjCkY2pM2>GwJJ^yAiAtj(X(B?f}yNK8$M1>J#dD0UF;&#8%!pp>pru?1v%#a`{oPmo8y#i7;Ww<JLO2TEu57UnurJU?JknRy3*L~KKx+-2s_?@`$iwv2l~da6k(&I3hIzxgUVo0R~|Th0Zh&>I5w9aV_^!;9niSxDyN>xs2Mwj|ZoLI8&q#LW<XcM7BsC|V}q=5_RYbQbj*DSeVB{i))1p>`UD_e{H#y_=>buD7}490>yS7`=ChVD1>ZYh?g-Uj9^-tEHOY$$H{KsZ8lA4sti0N!=|I1sTyGyVSv(D83N@QOYb==sOB39QKd_YIRm}XnHn5rLWR|+94e^^FFO{#BgaT0@hW*FF1Ih9>4~#c;ctMHO_!mNz!Ly`C4T0X*dg>g9XNoq3hgK#*g?7fC<g2s#gbYFW9|l&3C0YlTt606}%9HT^QK10|>_BhRC1}*BVyei^l4al{B5Cvcu1$&Fc!;h(_vglRw}<@NdFU$JaBKnaFJ($ll|)=uWM;*;%T@in9($+Kr=kaJT{av{;@pzOZJHZn1V^Ki=sxPHVQ@nV#OVQl(NqIldS#>jxosf<n4DgROXg3a=Y+_hf3ks--01bn#667KK750CIXsO;WQ?(B6}}FaDil%bu_zBh2$42YmkETK~ll?uDkWfdB60s6~19@xy>-Yw)e=H~C0!pG5TF)M-n0e&jDI)4tg!1dp54TqQP32oI#+a$iJkLab4g42YzNWH+0JuqqS5WMdQDhh(iSvkG(x##<=G6*0SI@4N)zynxh0KTW0`g@kp4bf^#RO*(*1%`oAOiHvS&Enj!bb7L2_#rF4Kp$wb5HQ?3&CwQ9@IO}X_gG^LmWZG7^ZFOxyLS!IDRUDhQdYXj;;z0tLa=2V>)nh5=0agT10>a@-#mGPyH8sRQ+BOM0OU*SQg?x_5TlMyGoo+rpVlh-~qLUzHLPqwN?=YH-vWLvkNDr*{%c*N1t76UWra*q>1&!c&C3l8qS;lj!OP1-uAmOmy>cop}QWKv2JxFEeX9?O@RGYuh_IXSS9Ob#e!a3*Od&^%9F^t)-UR3E3f^b=mzkz}{kIvj*@v}BbEHt~%=+$>m?F<R0s}&5l+v`>b!l^Y=>k#B6Y;eILtX|B4_X!A*HkYjB+twawv*yRB{_C@7#xs*4H~b!Iuv?;(g;dZJ>-!RI^hXo=+bZc&2w2WIJ*wvdV*0ZF+1?<g5v^qkIceH5>}SV2oyb`Vb>^HQm&+H*bfhqXZ}CaN%Dfu~dan8`-jU<9aj$)6j;yoGGlK*ml^#8fdZ#Ug7LU>V00fOBLiXzuV<53I9P|39T&Me};*%@T5q(mmHOD^IYz^(7l;1(QvrplChydvP<K=_`^{v7}zEQEX*FBv##EEc<j54U=YotnhBh7UgGX!IoDUaO0S<V$`e&F+qH-T##d>Scwd+h#TY?gIlJU);%H7)li#M>AG5Bf&;M~MpK94??Gc|eW0H3Bfg7oL`LMu~^x1$-4mI076nc%M~I7ki_=NK1T5#XAWaB)*aJTpV7Xb`8F1*m55s{cE1}&G^IIj6Fa=ft?C5=X3-?1YzCWRYizbpt4*2d3Bmwbj^3>1l`3QUX|p~i?Q0a#}m^Fx!6=QTwXZ-ACMd=z(h_;;F_g!vXZWv3<+~ut|$A)dX<Z@s~$xIOTT9;E!$vsp`vXQ5VXOePHE3@X8F?)k}mjQQB^3VvF`z|^Ln#*-%&v-hn~!g@xO5uP-e(EvomFO)uilB-M~5F#3iYQA{H23F04qlko9u1TsVx91`E*U$gn}V^=j`|%OBHI9QN$}3G=T_?>xSR*k1|GVKcXx^gF*aG;tn)xsTey`9P5=RcZR;8v*o_1~vx=SMAZJv!F^>x`nMu{%AC6a~XNO-Y+=&eAb`U0Q6Jgs-AQG(-}}kX&I#C;5<EFhd!6rTzF=g_r{m*AkHF3bw(S-4?RjX@jjXVBP@@~v<Jrc<_c4bGI-aW$G+ig8QSVe{TZUtChLDzg46!h`4GXRrnKd{gh!E!sL^=9WjUV7N=$kQq7lgXy++1CZOy9Hdk{8oVgW-KVUiO?x`{*n**-|JY5>FtuF{GY6ogpYkIu4mJu2*fs=FT%-B@XYS6DjCeVtmUR>mzp`(e#6hXZ`G5~`8`x#$}TlqA`q!1b$48mAVXT!aF*5@6y6G>p))p%dlN_mef0ZDq%1m#yle%<@O1rs)>@x~Og*=gkrfnoinFv01y#5<h_Tds9azQt;<LChA=)J0KnU+uR_WMn$z&)x&$7A4Tlwz(JUkOHP5V$x4%c0*zvM4UT6n+V+K7lL%QQ#(YGzfyA#6wfyAMD%u`$CSIXSHA-GQ&>j`Ns2kj!2oiZ7byxySAwbiXFN2}MaP*UyB6&FW2$l5g;!+d5p-XDmLib<LRIXW!K_{%4$nl&X&I$$~{~I*cbIi;|z4_!m!RB)rxAtn=z8TA^*sh1HC%znD4a%Pp98Y^+Oduld(f2LQ?D!f>n~iA}?p%xvmlX^T%TV>LTHo%%C5Lwk_At!9nExsH#aujm^u_&5NMR9x9~lq_?f<Vr$B99j?eqk2-HwD{gNCw0s+Lh_LaxMdsYCWknShG-0#ZCvx<aGms9eD6zd`s41<2w{HPNfL*tDDjK_sQR(*uYIqzSS#89c?bs?0x1Y#|6{Y*(5UVk|<*SV5+%Jf_^&=C147n6Ix!O|D)G`EM}&T4121)3%+jMHtSf7;Q&+APhLT?ms>(Yt`?{d4NR){q<bYjK;>J=Vfczz@^H%ZuFRw^jgT1%mj8cV?!m|tOjCEn!O=UN|ly2wKP!#RC7Ufl%MU@eCXn6o#Z&qVv2ZX0&jOq(Yx#dLnCs6W8JMPx@ddGjEjYrHuHRmDIf;eL@)+%NpIq3*O)VvvwyPTjV04Qw2wMJ$Wnpd)W4?_!vR1a<S;=jCaeC|QCD=Aj3yyA%2-2;q|CRT8KSyoj~^<Mv&`0qvB9X+?P`n*;$`>bYJz2oX~$ICPrX!1VbtlG9_?$@0@pL7rC991D_FHfPW?HPFX^Kvt?{KY1UZKRjl=5ZN|pGe;(ft9dlTRgR?^Fgue(8hdRT-njoP8G2GI(F{VFx&j2#0!lIjmr?RKGDT*5aB)w>t@H!AkmFFL{9Uuq=~(IyGkJS}5>{1brUmmryRA@7x8=rdO$2b<G8#!JHE@o`?du!Qu2NU~ESkYGG6Y*n{92b5RBfMWYfqjvbt!kQc{CYZ;#C<)NpZCJ9p+#3kWPF^dT@*}gY#NHbK7vT#f+F?@YZk3Kx!NQ>JeG<_cTeLs*KkV-JW&O%X<z`2Hu5LRFrRRI7)?tpq_X7kwj6;31iDT@~qleh(62QaKh~A_KoYF;E-Gy{jAAK+<4-q1^34R_K&Uih`<GA5r5jApZG`6l@#APe>UQ0;S)UFRwFgM#XCKiEVe5JHWsD0x6S5FCCg3WIIr54{Gc-Hp|HMZUTaC<|Uy{E+yZ=)6|Vf33ljh{&unw6aoABWyal?tHKJaO;yF>eGU(jl5%z=_gWl^UZAMVfPKHWMz}*$nJ^E6p*@OexySX6)c2GxMzxJSyJjil{fa>$5!ifD=z9p+b0l*(V+Mk`T6su0jiW8ZN-b$t{jZVKMV7a_RdN0tOsYN`hVa!5u2N)Uk{i1GnVi7_TFPndoVCYaiyjIOEL+--Ez)xDq0)P4z~&-ZPgrt_xniiXKc>c5FrQAHVTe4RL#CkO4x5rM}eWEsgBZ^*i>rD!~u=$?%>;_XzS{FPdAY3$CNsZye7O#=4e9s!sjsWI`iqrpl~L@$+%&H=0#x;@Lr}vJSLRVzr%~LPnmv?iZ$%iV=VHIMCg`4}W2^M`$bHj&te)0sA4*fdpYOkrH2aL+zMZz>Z0-V*oO@ZA|>98W7qU6J;gR;0ZDSz^H94Y3%@3+iAukfW4UY7+PzHv)W|q0ojlM)FpjjBNChaPJ7OMPvxsGkS<$HjRw>c%{A9^xtmsSh{sAY_J#UNolxq9Om3<7xyT{pOe30DTB2<wtyodT5!Pw=WD4?6GJ4pB#?QdikpJpJg+r`DuCvr1>jOmtM2KypKC-k;74s<SZuR<RydN~JRPTo9W(e}}H}_~-xx`u5RUA(S$(v&#?WZpXZHFZDD$H-Zs<gx*@)lVEb{D~=M?HW*!E;zzg~1`QS%afOsF%=A*8m=q)r%<>sh=ouIM2wenvfn2x9oV*NbZlO`YtfYq|m5f3)d0}Ou{g)xS!%jj!<697SC5*>U+1U09j+CJ83_kfbjvA!wnR=o(L<&7={5{iNnXUN)|F6L%CxbAyZ1af3sOehf@DbHp6o^@PmhPwt0#=*}um4D##(mER#}v0hJ{iHp>H$;w8r1^G^HT^SJV2W;wKu>P9-L4Rot9t%s0sYeSZKAgV5A_+}hf1@48yAyxC0i<6HYmX`D2g!MIv6+jT+ck33}c-`1r-OWUDA?l@>H{h@?v}uGqMhy&<G^LJ9usCaeVO>{_7mhCsh|&+_M|zOtVDWl@UVF*dz-yp(EnQ}m(HA6SeX=bAz3?k|dpf$>cY3G5nzOHc;iV0fe6{3SZ+S6QdDGt$@r%63d=fsuWBfR&rH1`u)@S-!*mH_a9{b?RLDeK0nEaxVpzCY7CPA~Gf~_x>cZ6C7Jbe7}{;Yth;$9*@xy~uDxBjzKA@o?Uuij$i;{Rg>wA_LfvFm|NtL{A-Vx_5wX{||*cu&&C47APdjhhtMQf6FoQR>zU2JXd&SGdv|7dtD<AnstKS@VTzDPH#zZcaR^yvxCj<Dyv6PWG{>sR=L-j?dOHS*zskuHl!fRX-Iiozj!WjPp9Paisi|0^eztaL3M=%!|H9#2o7sBN$^>RxX=7K@5vz)`P{_+tFl0B-pmUb&n=7O~2U(l9G$b6L>4T3EQiX{}1*ld81NhV&0)Y=r&frp<FN1xdU%0y<yNQrs3+J?DSS<24a2(faoTyv}4PTyaSkYkkQN>uq~1U<>x@Ut@zM;2lA47q672%{KrQWVk25gTgNr6b%BatfW&lzTli0Jk>)uIAqOGQsyS<8O3%C&dioegbDRA^2J1mczP7*1#JmnHO74BzFf>qc%JY-YnE6h|mq;zU;bYXouy2>A;C4MoQ*s%;P81dlA;f@qH;6-in=Y;7xe&>mU?Y$mQf-UeTp41(a`3B`XvLM>s}DS~J?IEz%%)>~rd&j5I_z~^G_p%$rMgy9Cd@$NT-1iiXo)5T<b}&mwZ06fP8Eje!Dm$f$VKA!*8ch^e@IQPXlzr~8549S#*Hg%zI5nq;Up}UfREuIB8k?hs!X=-b)n}=j4zG@qOUBpyl5|fd&4760?qcGluo}CX)4o$bh)i7Q*&XH=>E!;7oz26EV|~}$Hpw3Ydpzonm#0LB@#WHGANOw?5yK|htT*ZD8!3iMl{U3pnp-KOq;{|eTwjK));joM;JvcE;%Ia%)UL#Eg*lpC$@wiIr2C(;K3!H#E#@{Q^tJ?Qd#L0Xte)>tigUCCPDQ%Som|1uf&lG2bElO@Yp%kveB~hLE@A<Q0~g1xB+=;uK>LA<a5`QEy9;B|76AJHVEoy#5WA>O}yO8t83N@S4D{&HuK7ycDv*fn^+s4yly~s$ktdtEw|YR5(p<dA%`kP4y+V^yEJ~tsU>P8ITF-kDakn4B&zg>pmn`o`Gv1tBIm2Rwc2MTF;-t04Xrx7t=(rMC6f~`Q}+t0UmUp|bty3$VjGJUS^->2F=*g7g{p_!Ll0QYv)`|oCoe}smHA~>8ndRjdIa8%&Pyo$CZp((&z7J70j*)@@_p<M?GvKs7pM#Qto3n^l!f)m*hyB5e;9sT!&Q2yV@2?6y{P2^$1?vw*MD^_mI1cc8=2;Qz^I-@NZ4bK0q)H`_C5CK8BZp2@}+Po`L$LvhO%h;h%OXOfJfu6^gC{QWWt6Y1smx43&SZ56c3{M0tbC-8(=R@$1tn5={uMx9D$hYgi^a2KEnb)1N6Nj^mb*^Wh@$_j%o--AR)+~Y4F%JYnshnT01tIuoZeH$+dTg(xO5^%a^U6+Q2;U7>ifcL@R+|zOMGWx%ku|LNH#$C$mDl#iF8dWWP1W24V|UA{j;E_~7W?Vo6oNmCw5Ta_wKf6(a)fTDxSA9ZL&jj(k)Sm9v`DOW$q@#$@<)HW43}n>I5*%NhO@_h8?=A<WEcOP0sxpjY;azFbIg3-02kXmzSmoZsG5FSolIT`L@KU1GB~61#VDePA)r-Y03sQ6J#pgi_yySrGIO`6b>2u4Exf#;%~SU+0qwEm%GKs{^R)-?|zt&4;8BP|?$K$oB#_MeMawMYZe%@kS{6K738ZSmeepEBXTP%q0J|%;)AJb`ZZU#?htPT32ft3l)sKBpolpdLVDu`1A$Jdx_!Wq6+M6UG_*fIq|LYZ@7_L!@tl=H1(;X7E8TI38Fp{LhefM_noGH`wm&}F<tVEi?aMHVheD^ZrUMM=`#W-FQVL$elc%!yDA>KDNt?HsUR7ebFk*9(>7Ye%7hION4Pc)2p=C!Th2~<MSEJc$eh9-YG8v<d+z;^R47$oSTo^Pt&UR~r=RgF(BKsV0(-Em{FF(1Ir!NGxKd0opu`6Q(d^dSH!G51coK7Gfh;GnmCgaN-fC(6Rr1wQP_o&){J8Ej(u%!F8CoQ2GA2lKd~<1bp3eAFB>oI8hC<v<-Cz@(vIOaP*K+u;4@+N$Z`b+tSu?6ov7>`}FRxuOB|>q^@(NRbmvb#R?Z<7M-p^88*Byl@IQ9*qucHW>io-58L2_$In&V4rWoIrGLd6nhfFK|}WwWh~E9YuiHglWa)@J!@xltvS=V^yNi~K!qj+0)Z<Bg_??4Dx2`H{*;OStJXRCoJP`pM?-)QN63S#!>x3>N3t00M%@s0iTd{IQQ=43WXk3de?t&j`>-d%%MQ8KuQ>@>054(Z%^Vw8C(DT|poe{%Jsxd>|Z}v_!0ba`p<Y5<^dq>s9~r;d@S0188Xq*PFl^zw8x>4Cprwl;PxvVhsw61V00)#=!ARL+;<THuU5Nwq~~o9cOny8`j?VY<MNom+hy;;G37rq1eujAyfr-@5VX2{D}zpXfL9<i2kGR<;6?wFfF2ZF%wTz1==@I90sYRkJam>LUy&Zcyookgs_Y!!X2-&=dzYGM>yC3j2w`mt8qBt!B*G%?1hH%0bdV~nsP&;@FX@8<KJ>a1xJ|_jyJ;dFyK`QsZH5uXnKepv|+!{${^%CkQf^1=`lW92cq?0A*$0zh7YuZz%x$#L(bD+Wm-gQvp?mi(eKipu+d}DiPEHqLMw8;3>QExDy2LWp|ir<mkcWp?;sR6&90T~7X@aVQ^5g;)U34RWV|0jCj=zp++JyNI6nH4>Y|<b9ekp(_|;Dd>r2`FoHXuzwB)OSIX{cgrH-tQ8#8KDMc^{g0Gn^pmF#Q1YbHF$9WUZADwvZyIT)TpzTPZQX|zkn=mbjOiylD&Qz`EIMk)b8!Oy5%aSqC!cw4Fn%Ne0)xcV)NRA<&sXkHvw3~Yi>8;Mmz>d5yh1iMip&;G6}?l}6IKq(j?P;y_)nSki~&fl(0jlJgoeVUaEO@Hv-KO;=o+FC>7mF;`d81y16Vz^e~tZ&;Fyw$=kn87KD@La+p(_t2%+8P(^NFuzsE?KW~E2&If;C1B4xI?1$=&_-6>O0V1gRJM0I!VqL7>-{{oVl(PFZrgwylWFkj{dhWNMxF`!{Hfo%kjcQ2`r*34^2z%W!A(LH)Mm(ovQ(eY2y{0=d+PdvNRJXR>^?3E8u^5?+_-u;^66-b>ja#ka|=?*~_HP7?|?XwQGVH^RW?q_A|Y52isHLt$QHVA22+=TlWwAAe;Y=x)|$a%2&{2yG*xm4+B;p@*@7%F}}s>Mm+W}@QvdN-V~<l6fpKAAP}@O{eH3hhgW~4;M_a(Jy-ZUYTV8)N8?deu>CYPSckcZpoE9G-~k@yw^=3r2CZ%r>0LW-;~O?24ye*KDn!36CF>(Bc&T!stwt9dG)EG4A~&52^otITdkDnrLqLmX6<AgF6e|B(T}GQK8und|8i1$GKbOR&K|KguKu*ytbJf8_jG+X6bxla$xXUIdytuKwx2+?9t(56d2t!g;ad_Y#u3EEuj;2Wcb&RW;cV$7(ZUR<)oB$r$x8O+_uR%^z)Qr6@gr>81qlxat%Zvw+LWb$n@;bTJY>W!6j;Bj);D<$XOMFi|14^dbz(cP1>a&Nh!z!0<q<hFtj#WM#!o5=Nb}R~l3#!PD#+>r%hBh`3w*DnH1;@AEiXs55>ZP>O9s$j>B+*GCwNG5glRdn<k)Ay@0kadb0#pOrDLXw72cx+$9=-l+q)P7Zxiu(Pys@>d)^2)YzFpGlY=M&pG;uxYEg=$Wg8P5xMXxRLZICR>+cY;RuZnbeD+yA_XqizSQo}TJh%`SB9viXW4kQ|j)1HQrHLeF|tWqsY6YJ@k%?yF&p=*)GcX|Ycx$7_SdBjcGMEI_yi$Q~ZR|a52%q9@AZ1uziM2F!^m?{+ZeGODV`#xrL!bqT>u}*Xl?uo{TA-;z1x_*g-8t;f%Mq&oynQ;29|Hr`kqv%lNWOJQ;?c~;iK#4%9B<>NlllqXbPsIoIPtxMS22!Iy2B*k`@`EXAWE$Z7+ub!Ihk5?}fjIS3fX$zjX`v4rW}@q9Geu0?s2l-Wb)=dXh=gAo0tck}CH@ZWQD>UOQ$9$X1_%Uzgn$5(Pi;e+jYj6m^?o=lrkV|I*F;QCAXL3eSrc@!4cxDm%hSBKkFPrklRnN%ch{*~Z;Fr0JehzI7<1?S3Ml0;jWMjU&4J2AwOjy+JTrv2=gk!+OSFxdeK<TEQ<^f)=jR{xCAB^wRsmX&oO*uXbQbz7n*B7~0epLk!s-?gTj?l4q@|Nl;^S@=+p1qUW!`!gz*6fygN91|lh6|kMK~`1Sq;gd#CS6f!4cyO`kYw+<@YC;*yTW+Dig{<z$AicxhkKK16w)D;+UT+Y!I@fpb&P*T`klj{B1`FUk5+X8iqK9=0+gwscv`on%u*6&HZ&<YTni%QrNlO@!dM@@ac3)c%FKtKJkQYBbmE+@|av?w#bQq3k6*D;c%Zav|$FWZeI>k+3qFR6%x)Uy)k7k0fGUkd9#F@vFU9iEwZ;xbZTk?KK*Poxxhkrz&W|V<8fYe7OFKaS1R7qJ%13%A?|k&y=?UKw*p~iNMm)z{(9zyzy%fJOH=AZ3rS-gVrbRzUQKHWaklIrYPz#JW{H{e=j9O~2VTY^REC~$I84`57VrwpmTEnYEaPClE?GI@8Xc!gTYxbNn5G-3gg;eJ82iHr;;SQffCA!xKKv+|p1!@<MUo&$1RFQV?w?S?88|Ryp*|!oBaT2zXH)~bQ03PFf}lkkv}XD;-FtXg6oX5UAmDnO=2j$hP;y3I+xShIQgyqK@8GXfhC;F(#ibPC<Qx8u(#nwdWEhO=FBelKOmi&7f>7UwIw4m#c)7WGP?FNTWRx@7AI3aby+erroopaiaz^c4TtQB7x_Y(0iict744oL=ZJE2fVQ))P)pp^~WQz|tuxr_?m&tx45?b!-%Nt|^YPk~21!iG1rueIp*c|rcAux!+Q_YSyFc%Sv&%_Qvbqggrzp52wArLw)tYAGAKRgy%t6eVBg#BRKFCSi7?1SlZ(lqk$Q&LR8wRgyvu!-u<Pg3m?)e7EHRA<TpU2W3`+np;b6Fa4zU1p8IZa^zONgAWgwB0vc>pu@}JE|%qCLK>MK5JrAWai1@R%F0*{plmRvBLdw@ufF0FM4f(WRHi>{dZ^ur{v9=oh9y_WilZKCq%0=Vhod(jInC1#;#<3wR!_2EC`p?bL_!Ii{Bs-({>*X0R`&15j60kYgVLj``7L4jO{<tnf{?pSr-h&zb)>hdv)|s&2DQbMhX=)e$U``^-*6^4m5!#J5et)MMwiZGNWt?rL$Uq{v&K~>^@*7uC#ArV)oT`^nikM^U07CZAz2iLTB^2HAJ4UxtW?SZ8sJFebxx&YeNAO@@TIeOOst{@(y(NoSslWo_jtRijP*6?6l;1Ml|C04BqJ_rW6^4@kNjj>rGw@FP(?k6qSPBKVwOiwk7%y48qLUF2k2UOLl8@!#<beJ#GR-XyK&nsv2bIm9trrc;V!ukq^}g2!;&O13Ck7SnHH){od?G4;=wD_5a)5Mwvy;Ps_+s9CeJ7T=?#-NcD`$S-epA83=NfkpwlN`D)6QCJbX%FNDLx(??g84?b-5-gsep+aj+l*I3YDj@!ur4|@ECInXlYWx};v+@XB*1nS5pzDvG`!Px9*{(c^-&UqGVIl;*|ma^6Uq67~)(4^II3$wXnQw-<2P6DpnB#;S+pY6%04kfa7D#zv9k06V}7LaBz{z;VWAu1t00akm}n-%k|D&vDk?PV~1?X;+mVxG>7TCdi<J<(8{N3o4gvNjAXit}}2afhka_SpevZE-2h_Y>tMA8Df5zHrT-70K{T7U9BRA?F$c=lTY=qo+XomVHEAw0V{GY03eQz_@rxMOI|e?-cC0na3&&i}Q$NP5!~Gsisl9nX`d0BdJ+Zeku;qrnmp+#T~w%#50Jw_qL;!o4g%p3=ArIJ3{_ZFhRNOHjSrfkVzQcvltGAhC06jwh99SDS8Q%7h!}-9Lm=G`(BmK^IpBDVXqn#mt{@-AXY^VCBZG?*oyey)Bg7c+uLqSEMfr3gAH*Ul(D_9Z61Z4o{pY(c=@S;Wt14(BJpR~XK%+L<ZT^PC*^a402#A<s6vp9u=(yY{Iki!eCxgwtOPpOe07@OVNET~bafw8iz0(u`p4<YD>`u3YyH{^*I3YZ0|*_GD8D;Zjj2aZtr-e4{BXQ<RwLK`q15N1jM5yl>tA(9T!jitGUJ!T`=|gH)npUFn#!_So*I$_Lrb{w^CoR3A_2}EJnZ$Ojhnv03SobrZ&=7oRQYQ7k<?M)Ko~9POM_M%Jw9T2Xg4}~I1mqMo^C*j)f>iEMA{|>VA%^D($*8c-G}k+50lvn=}NYv?m>7K#btT!MKWCL1gi)m!3!-U{|2$aM(`xq)F-Ts==)~zdA8>)U%)Uc^r=wz@h}0LxCGkZ{kR4Rf`{OUm+Qfd6KC-{GKIui;DJk~p!$9xtc)x$B{jlWG#lmewxq%3fRMv^Ls9Ir0T6}e5ff+d1$?9lT*0zQCf$BJ12zCLv3sakZAt$Y;L<!nf*?b|TQ;@Pu1GKdqD9S_H=!27ZC2=uQ&X{2U#?WV-OAvWEwOUKjS*-)_A%9{wS1gr|HMbmoLBq?78uwVX7{SvLLtGmt!tbzlo43EgDL1D=jHVqKmbg-asO8F_F_m_OlX8R#Iw;gK-Y0f&UIp;G@OeCu$gR!Q1#~mmfjz;50e>5`HFb&^Mu(j0${B8PqUZS&jxU=Juh|3G&H?eA+AnKyS1=VSWox^;)qXe7yE@uk13eklDth?1Fl82`}fuRwmwd1@KH8`-Na!z!`y6T5>+G+m920KLefeJ#;v{v2mk7-`+#KV$+r2q)i8)Kz7mg@JE9)t6%ns>a`F(bX=&wxHYrCbmWdK3!-$9mY<NWkXrsL)rftOJTp0V30JCHbD0E*nbH*C^yS(iiDMu8w8GAk#W{5ks$-~7y$t#IIJ;7^}((Nj_5@w%o_kqb0ZN}Hx6yeRU7XQH{QCk*zTF9g^?#wqs!iyn)3NE81r1QD&Lv}xT%rFUHf(a3KEd(fnrw3J3gv8~|=DGM7+)m&*bFE&H&R5<X?Zak(1X@2$2HI$N^6LsGAIh@wUh+zI*6c=yku;(1q*TI2Fo$6TB%#yl5t7nB?|L?1;TljQdrn}US6RcoX$gslE*%`?BGw_#fByb(lA~>6O={1oxk%=}MOyh;9&<*sAwt$?3~FAI{eY>yw}GEXbhA-TcYS7^m-~{{B5O5I3k5bm9<p!4*!@KpLH2&EB)!|;)hD=7n~>O&vGoy+#V*o_+UpL3(C1>`V#0ixo$+AdW{wr8ba}@BF-}IK=HH(cppX;<K)ufU{QUjybD+w8(=MnGT5Iul>0Eoq%Wh)*!Y7^-9Hw8MMgYeMLJltg^~A<3kfMG_87N>M$=mCQoDGRF!MR|AVj+0%0rkPY3;C}V`YkxiC$sY2O8(1e)W!^A2dpp=>kKZH##dDBYH?FpQJt~cv;O$<22jv2a((1u5Wzs3U%%w^i`>H*Q^CbOsz`0~@{ylF_Z{_LM-(D7sJ62ckEY7+&y!&DFlVU@Z~?YK$%*a+d+Wj!uH{3oU@kU>4~o*%foh-iiznT*FHiYbR3THzA&X<Aw7E=7LRCa;25OnB(_G9xzMI%WeHco(FWR#g8BXNS&>37^FC}#(4w>V_L7Hi%0@e(JN!QutzXqxu;E5=n`s(`swc^2YLmgTOXD;{~<9f9<)tY0ZP@tvvzmXgdyK$q7w0j8k;QR`p<5CbKmD=M+{`IG=;MfTnTO~otK*b;pQ^_0l88A#l#JH;D1xBlR0C$@Ln6hB9qj*w`j!aYD?k@r@f%c2acPft9G=<i_sfSBGKcD)n!E%*rd25V<v#iu^Pqkzt;f~nNO?}}mOTTSFul^NmXP5kBzYR}G)CeNPH0De_#vw%lw7cNWjR%xL8A0XMPBFW1(+>m2DW}lg+2B8}GsMYKCVR)TMjmDym<ejtj+RS^stMIIP^HKS=93E)lrj}angjjLGo_DSjaC#`9fv}RGI|~xEhwum2P+F1<YI_Fhfc3H5QFk9;P&z=BX|%xO;oT)Bpy~bf<mLUZ*SZ!B$2iBUg|3YO3uGmA}eWlIGOTViauw;6W5B>Ef()7EqkC`s5L|#U7|^tBbHX%x8(-WRMXMj%4EdSa1hg>f1l%|Qf+(Hg8bO!;~++C$t9=&5#*s1v1-dstiWY;UZwa_gPGg4-eBU$k>BDVnS{e*lRF9zX;(eGyPR$w!{LOYzkD;_>B!U}Y`6u`sMNrIPGID>g*WrBeJrgBGzgIQ__d*35sxx{lo7)OwOttVNX)tocb0ET9lWhx$~4XuD>n~v*~7-ZEaU?Mjz+KuU*CB_?g=^LuW>&0?bE%6YA0FX%T3{sIXW~b4qI;;69sRhU6I$BCGf)BC?2AWDvOxzHH7)$wv=J*VQ;EvlODCAznYs%5%${rYTXf}ccUVN1vfZ+rtrn=NW6!erg^xY+uVo0y2u2c0QWrItF01I`)Z7&T(3R(JY^5jaY*LoN|@5w)k^mf`&@+xa2aULA{?Vv#&#DhIBn;8i7vxZW?@5?<67;V2YJczZLjk)HKx$V&1ATB@{j4u5Z2&m!qD6@sd&XjnuC-((#oSw=19I*X>oN(?yh#GC;cLR#*V|yNQ`K^RAT-^)FiR`$8!(PgUN*qs+SXfSxFtyHN{lgs1T*#?ux*v#j)h4_&LnW+^?mRo)@K#egZ^@UYNkd{N-S-2<sko4fZ(4&WG;l(7h_?aHEAfD@-<JB{@Bp4)VzrG;R0xHyS66my`uZP}327@Or2h;i5h`F@E&P`-x`!PL9($2-yBS?qCPHMO9K1ZrCPzcbURGN_dyhZyHZ>%XaBgV8sx*Q(^@aCzjFVbH}427@kC3yYb*7h3b8ZuPZ~m-wtBqAyMRDxZEOAZWx8%5K^_|W*Ur>CO(pBD()xb7rvBe*)BR?KW0->WvYhap7t5ERjwI`$VY5vmhb|B7g^E7p`b`qm7$zD(Kzuox>gTXvcLsL#oi}ivdL?<fv1v&xJr!BxP`Et%>slgU~|Wswg7oqpNjw_tca)m4|f{6g^|j1QJDrawI^TbKhPFvr0lfuK!&GeM0Qo4nDJXmBL5#_qmP8f<1g8utE*?*2ppm<#A$X`RZYvRB`GL*rXNwsSfddj-vH*66Uyc<Yn?Y5Zmr@Jn-*3L2?(!file6avBg#zqdk3W*SkRS1r7^s0vuauoI&Z7W2G$i)IwDKl-kKaWwY7AMir6A{E^eq9zzk*W&2I_NtLk`Bfo3P$;z}@1tj6)&sU*Woy&;%g*^QLhvTXy{{E#jyqR1grChDJ3M6td`<b2OBm>_+st&e)0ocQ-SF!tyO~C=)#;a!chP&*@o0r?Qq8IQb%KdzIpgI`u-man|1^ti@G(*<6Dyx$UZ67=kwft5)kF7x^Kn9BMfpvkEfB;(Q;i)B?t08z=Z%t<nPJXL>V*fp=5_PklYs2=Fl3Eiu_6+pNfQ!Zw8+T8-1zr2X2`XncEX%4E-?a`zWG6j@Of#gz-N|}Nk&)Kn0b^_&nF)^$)2}abN^HOkPmoI7!@S71>Q$7k$ZK~F6xo7YHPR|yGG+yMtF$6lF}s+`Q}=rH40God{TLA6v$d^c<J!qt_M_ug|JVmPOx73B>UM`#xUj~h@bibK<95BjJ-icE0K(Lq{r_lytDbfd23Fn*Wf!$$GD9*_=xYN`KLxKxP#?ndfqHXqH!bE^1?sX+Jj1|aDO6v#9#dMhk@i5i>)s0L1QgFZxWXD9aHmU<TbLdxZ{DM3|4~)D)dmua5EGv<ZW{GMx_O$k#?9dOoAsFmGEfQy&hGt)DYR`&jMnCgQUY+A8$|e%&#IHdx2YYJH5Q)4K3av5&w{(tNcP+0pRX#?8azFvQV{W;jRT5V({?BLBs|U0QA=4{z=sFJyF-&#5mMo#DHdja_y%jE*u_k$1|*&2DfjJ5y86M?02gulwLp-o;cUS1O2SWysq9u^m<|BZ;%COlnLO^DA^L`eFUkg2{j+~SA6bVlw9LJ~6Gcu9xjO=qaj+afl6^zF(2;7V+&<%k8?l<|I~P1-LyUmTNA&e7MNsBN3=;*e+huPkj|FMZO9oG)aDS(d>17ba@(5Fey44N(itf9C!6u94E3flsK#{#$l?~&j_66TrFRSloqm+1dw_~^=GEqnnc`}HYtz1&HFn{`5&maa&n?K5-e)cgiuuJZsi@jhzlBQ~0%xvj~CD1aUqpAK1sZ;W(tBylcx;}dR`?ZuvHJw)X$FtWFEr|+LABCUwWo0m1LO27=cZ3qT2uwxv48!`IZs<g!04I`d{p>2}xZyhdG7fbX<zZx7>VEhCssn^*)Z!QZHO7x|zZSpAfEGk2YFqDPb<TNK1z|d5P|mc7O%wK0I87hadLI#c2}AtttaPN0Q-Bmf$Ypu=bg@y9l9g7xq^4OzY|9$-YP$+nEZruTRhnqqX!@k)=2a=$;ut<J_8+X_4G_3^GkMv%ibEJ829`VUmhpN6tsgVq0O<i#OwepMyP&kyl{H(3Li*MEKqCw(Ax6s`W6Zw&nK`@;dMe)5x{xa@3wiEIOB4vDbHKx&w@l8UlP7ZTSJiG>Ly~}feCQ00m6L_{Q#eSMOr5-d2m$&(gbH~&ThZHHi9j$k!gaGuqt;|?GntOvu8vC9MW6eqG2a{%eKisJ40j+u?lHP&Fxfi2Gv9$qpwIYACd<oYS8`9*w$T4!`$W!hEwwamqQ|LxAKkGxEhSiGBe5cI?a>>gmi+`{)_0{=dShOWSvoFO?%O72=I^`wkyjeaO*W1{DPmPTkaBxOoZ35j)IV^h=;3bDjr#>3GVL?o*<`t)f_P0)t^s6lbm!w0886_Cpl2Wza8iDgw<NnV)EZdXXkVWG>|jDh;7?Wjpo~ihRpc7Dh}K?=qHV|uH439w6^+=dOv~jt(9_4`#aMAfRhfXyeX7ogSs~{uz5lVm!bs?Ap-}nZijJ9`7VVo8KV(Ncp4@)%8!Y9w^)iMNV%EG`FIcZkArvjj?5j+L5P1^9y|-Ad(kld_Ab08?B3s*w!@v3i-`4K?iWh*fqjh%p*F}2-sf56pn&DZxwL&wd%A!0=#(NMsPNU;a051k`l-5i6V-#x)CC?x}V#I&X$Go*o`UR>28NpspW)Pf>274=_cFC+MqD}+TqJ_PXFhsp-ZSysRzryaPAUURJZ;6yfLo!CcMS_{`XX%5rN2CY3IAV;3eYMi%Z(VA!(i8%67?41gug4CY+6aS7zfow*`lQZnLV+SFPg&1{9!}JsFDz-HyEWLhH+QVjFn>d4xJS&NqBPFx^H%u{0qbqW$rke0_GVAzG17W;08wNDt0TS!+fs48id<>vn7?(|szZe803&tpz|&=GPBNva$b0(1JAG_>ztJB}#-F&Cxm4)g?_~C&h3zCmPca5+<KSj~i><-TV@jN4g#OuutCGYFL}0F+(0g<ZgzVMX9&kb}5O;J%IY=*Lb=$MrH|48;1MQC*rRsf^;^<(l6wxVAymZd119HhK=`Lv%Ac{o>fO)?`ytKW`)*mwHtg6I77Cu<~lK1iZj}oip86?E!D=-*1(3V^Dq916eo!u2NrfEw@05HpZR}LlsaT8`n3j#$oH@yf<+7oeO=&NyVoJ}cfwAKVOq@)z0m3Q!|pqw`QluPiiy>=$_(sk&(+#FPoHvTgXA(+?Fw07ORQYuCvN-|9to2kq!1RC*LVS!okIJNib(o6TnB0QZFeJu;EfXs+uMgFd7y};r5i5%?(`9kMjc_}X0Od>7y3ns`qg`Ry}rarIDfOA}h-J5$|B#QES=!Nt=!}Uq|pGS{qq*q$a&#>G%Hhe)F`D>LgT;N?>OrM`JeTi1?dI2HFn0zL#0jZODAu38Ihi>14apme*ID^MLf-V=IdwKooDAsDXxM$<mNTcqB^MHF@1?$bKMTANsm(+Yh*3}ArH4#$T*Dxc#qg@mjaU6Ah5;rfOLF3vaP)qzS9^sBj7@P3zVfP5EjYa~J6T^Hq9?nE9eS#7$D2mkcZHjH-w)jyb3W;wD!a<BWj*yiom^NFPooQlKLSPp%yv|~Kqu<ngxl?d<{FVkdP-KfTI{}15ng_ndtMdzc*nZPoxxrq&84_YS!_DAr{)HG6_6P#gVVXO!#2Z?Q8Jkf~B)uEJdp1)z3#`DAahbvX%RQ(u<X~Nt{>{!rBIW<D4CCofGZvoFPw%L9v)C|cX4gHveC~&sH+FdWvb-sf!|uywLZ41n>B;xgSB=bp-n$XwP09KETX91;`rnU&9vcaGR(X)^6^l3kY|0<5T{X(w)W^zBg?lnGoe$N$%2^$^YE=^-GE_}C@Zi!lRG^V51}34Mal|A%p!leIJ%t~29Rr3H7>B523wpj&W4fd$-(VN^EM<{Xx7CQoRR%fRkHCjaMvGR4uC63;DJGiJg5%8UmiBrkhgV}+ib`;c9f9RpB}rK>reXp+7X6zo^o?2L`)P<VaEN&8O;d?Bd9j9e7lX#eZMXN2XPl+-*8UX15e-F0Hwc%NKJXwK6}C9zq85SDaK0_~9uTAK07Nqgtb*h<Lje4|=WLd0ly0dS0QHE?(AHFmcu1+wtiq*mAv^3a{5aXxnst#<y|yfdZEqTc+#$Mp=o7DRe=dOwlMAQB6qD;zn__8iwCt;R`+NjT*MnC^HLBJ~TqO(bf|qssTgnDqXP);PeeWjCZe05CyEO%&{hZ*vhQrzfJp-PLBHiXI%%wa^L{sVTrJn`3Qtj|?83aa*wTTAkF2ei^Y?vo8TzPH0wIS{8eOLke)Lw)jk^BbkuiEJjYK-no&P_HGn<KaUT1v_^4?RA58!c)|v1(Y`4f8Deo6cnM_uxXWyXnFm0}PKQuH5k|L>q=OENaxt0gh{I&W=EvT&e=o`^N7Z4^RSZbpQ{;wyOW-k@FRHO(u5A%81;~R=q25(TSJOXKS8UUQ;HnYBG#cV1xU4dL`37Na{Z9=>w(ZvwaToD%6V8yq_7q;b=FAc<wZR`p<-JM>PZryd-(NnfU;I^CZ7Oe}I^-y*sYbBv=<)kk<6AQtdvgJt%|olb{2t>S_VX^&E`pD~mDKIVg%U9U)d9X0+&F{E3?hNn`W?+0d-vh)QQh%MeX65A{n(3YFx(%T35d-PduT%J!9>Srm2Fqw4x~9aE167ws+YXj=#ckG@g`25x#GMs2w$4veW7eUOzo%P+)dAi&VEQybip0)@Y!Upvl{tv|ZrvNK<W?y=GUT3`_p0W|_x>c+**O^Gypgz+QuPSp^zQ%H&_D0C-6!pO`<M;o1#S?jp6L6!06yd)|Y@|66pP1zF_s2=J0N<BsXqKVgLP4V%EOjuVdUSb?P2z?xcV}Vxtj$4_nkcH?$D#RXnbv&Vkjtzf(Veou{@|9En>XZ6)=&p7=fqRM;i3UK8;aZ(|8G?L2|3GMu2j|8Xnm{n|;7=yC6dj&7$DSbmk-8}NqhRN_FPHpxjXo-P_cFB!w)2+}8Bx46=ncP?jY`PO9_xuYphs@U#vxXWtA$njX0-{@Tf36^+q6qBh+Q-B{WSn<I{-y1egO_;@TCP329!^G(zRasRdC>_r*&;P{c2(Cf>DSY$F?}>LJ>XDHidcww-#ZB4*`GNlif(Ajylgjd2Q%=0mH7&-tpU775+$~#GN{N0^b{7se243da^#e>f3?uG)Xy3ds7?wg(a?4AFaNs5HfH!%0(R|8?N_lGaf!&Kc~lVp1Lrk(@sX^#=~CdHCA*DlqKXY(F|3Ve6p%kYe)p^JK9qSMMk-KI^WI#)L6*2I+4Vf@T9+?Cdme4SP4?oXMBP%tUn2A`fQj!lkT)7*9JRU)yfxb!_NH?reYa#f!NSkiIIIp7T%t}q3|F7{>y&jsU6@|*Xf5bRh7l~bAEB21pkAlg&Y-5mKDu_O3;S+FMqwylARB5m3l|#y*=380-^-9-t-{HmBETUYH9CjnUx8<wXvIHs!hN@X+3BC9rS0rC-Use-XCZ9M>D)L*eFch$Uae^T5tL}(x;EVU-!w(ywdo+Ek>?5?VTcC+K~SNLgh~Q{a25|6<Ct&CQR*H*D_JU!pj;!RdEKCrJ{XDXS>f~!=J{-ICG$>nP*1`Wq&7dAsj~P*K3T8KL5Tr8*3@xdULbRy$t*p4ca6kG3dz(h+pCoKoBCfe_KILJ_U1N|K9y3$a)%-jVjyGy)@t*k7u!CNp?Jty>4ba@!h4WJq#o!7fiEK?zD;al-s^~m+N2EnMMs?u70nwvY4qa6O8$>E91O7&*E00;mBwHehMZCSOPSG*mW-5@z*;HjL(?3k(=>5*&z@5Z!8rVa1;ze;G$tVUb`hLVWl7kjkr?pFy*fe)a;9vtrs93asyDyXf7%cltwBWZ}Igt>WA(|9_a#k4g|0U`EjO-0FlrMkc^ka55*|*eE@6y4}93`b4wxzH>wwMWJ-crFIUtwGphEV=Xy8c9__0sKZej`o&;qaP(&LP&@f<!B`|h#&SO?Y+8R+K76@}56_IgA+93!8J-78WkhYpb-|MvwbDi8_y79)x7@FAHwtZHl6Y9oRHp>j(%K0^Nm4Du6-}k79a3p3LvRJO_welwNx1Im~59{XUc#RRHOS%d_+<BC>iQ)BKs01b#J8%0pP>lmA0#`?UlEuA>{bR6r;5tCFaVQ#UAwHBvJw=%`wR`10OI|0|D(&qDuU<p5<{H}JV!HUgjEsFN1QE$MOuKv8%vR0uH2cu;_hhY?jX<jJ694a$FQsEL1syY!r|BF+7qCBwEg`u5>8wm(_c!R2Gv_xY!zSpzcR+dyl~3B&f^m9U#PGf|gy@UL#qlyi>@_RnqLnQH{3ezYuQ}aC72|}dQVt>-R0fVP;x*QM7ZDC}(ZI*4G((y!Jpg8aMaEfpwE0lql-!d&)eFNLLz8TQ0O<l}ggJI<p1VK4bzdtl_-b<`oKS=46q(;s{?JSfpvHjJifWSQs>?+C157B$oxLA}v{b3HO#6zkqcjH<y|PKp>E(vVq<<~?MzEGGa{$tkFaJal9N@+;_P%aYpczMfh4$(fO_HggMq15kdk!7eM?K~AA1<iKYFn^YNaF*-urE1qH<3=3uCF-&1U)g<y}R)i&CJOm4N<68ifpi_BUj}(NQBKtPyjO#B9GIz1XN}CK<8h~&byGfvpX~o$6|$z<_RueOo}6`s2zC9*jkcXH@3say68>zv2Shl&QRao6LF>ev<)86VPAgQ=kYtlK~Nk>yCmsQ&3b;mxVziV&7p*+VkmA(e?)1{6`5g5>+&T3u2h=p0e*6P?n;93pM}Zs%mc4LQ3x_ky^@x2A)~q9VWopjU=9ePH&evN>0z!ri#fa)cP4Eo2e3LRFysaVb(yI)UNSIE4$$`-l+qbl_VXq|+VlE5=)Nfkf`MlRGo;@@>e*CYefWSn-G`St4S4Y^NqKyfU^DAuyqmlj`5=+sgSf#9$K8zJ*!cZ$_<6ncA$&@MkT0;x#eYas?U~1OMT(Hd4BnOyrOS$hM}Q5S=hm1VKt1-0#L13bINAaU;=EWB#Dd~M)p77P11DITFEf%ON_<FoxcjhL8Hs!jnw618zCb!1djvyx&XXh1S(~Sf&Vg4`>Q@X7;_9}|0{3sETwJz&D)utHa^K`3wEuygbCu~xXC)cfQ`kn`8C&_8$B+@<?8nPYi+q9DosQ(3R=lj1Jg11GX+V~sdr8-MfY*?`XdFU(hfuv`X5vl;KqT;xA!<{pHb&YTe8yMo=Nr45m7*H~j$m}jk2-w^&Cvu6{r&#^!o;{HHVY@*{b|cs(c<kT6B+=+jdP4-L^Cdg1P3}F>c^4VDQX;pc^HXlwnLx3wyZAT3}4hj;_Vs9FR2ho?G9*Pv#+RcZz-o0RzDa3xf?QZ4dXL2d%+WQ=SVceNazyT)t4ccq9s-);m4uMU^NOyVaK{yw@Z;DC&`&1$r`UI>vYYqi60^2>;dSn;yo38a6*#p^<@r8b{G%=nY5S!mB=;<S%${diXLYVT3L(aUdEf`CX%bDA@ttwus;8|O14?f#puEhRzM<kMp*rE;_$}tP^%?K0W<ceB2E}9KDfh1z}@zW7HiMAL?ej(WJUnOBV(07{++Pfy={aK(|g%97Oq+>j~O3Mc!37DovAN8tBjl!i6H4S!v(R{S)Y?U?5}=YOW`7ywVa5B2ueE&U5}<s3*>URYDPk39OieB+;|r!qPh|gXHFen3N48Ou3T>!aex`>5o4zAM9e3mnY?zEf|SV!?&`D;#$X6p)4vI<eq66|^&a{Qu9^{yTZ>gA2#55FTIyP4zVeKpzP+Lup9d<ZePODhbM2N<Uvc{X8Wmx05Pf=fVsH7r0ZutC2IB@cwHr`|ebx$jQX;v#Tz12~cngWv7}FW>w+k+Z74!Cibw7!TdR_fc(n+INo}D8Ei|86nMA7|@Z3rnOfEF5UTL3~a3@T6CV>uTZl1+K}p10fi+-(dlrd^Xh%hHIEQun@HQ!s~TO>H&_nV@>9o_|7>Es4)Q;O*Sj)v8kxQd3_BQ8S8(b@smocP#90@8x;VWe5oURi^}qa(3j}QvZP0Rrp|#*BLTTvL`o=O$u10$<9Dpo^_Izmjld$zon1xD01Z1h0@e@;m7Kd<g9H>K#pc;SDY}o{>JsvBKV3l78CxE^I>eeT(#-nSb59CNlrGxY#<f@(k_c%*`9DrH?>52MFSvISM5=M{hB4aI9IM?gocZ7m^U1L(v)Co$Qh(v15{dofPy}2M|P>$oxx;^<sc^gw?m{1;wtPEEM^SK0GVlwc^qU_4?r0+G03vijtFym|7b7iN4kjuxqT@mPGf?KwM)SoQd8$BGmBdqM8MQp1cR8VSIkXI_0hM^qi^2Iqy7y+=*SsEoxOEsr~0e8UOng6`l(x3^=8g&=czub(<i-!QrY8uFkh^TrzlzQzMAwfeb)RJ_}>*#bd!@}4aNoN=v%?`&QC~C!Qjk18nI3cmqm+$fVki_`)C1Hv3=p__7daEU1OV*`dZ(6>S8+aRBEo=O*SJTPD+56Ppm)bPO6IqLiGyu>)VGecfS_5QkWfORtS}B(lz2}$WADiL6iXN;snpS0;F&|XeCTP(0+lpSt~#oB9cecBK!o(6ppy2YCIa{{qV321AqzS?X>rXxR|P$v;X32(CxAad?mzL82IaenlR){vzd<4HRGF7d-M*Mn-K@DA1*=UoXokxTMAi+@vR?M!=L=edw#?j_taHReWMqPtKVZ08iwijx3zx%IF^Yg%%WvL?$F7&!Hfg6B!n<tRI8Wy3!|v~m!V8o%DsDoXN*z4>OPQ^lO?Md7zYav8_UbV1u?E`VE*Ye-~W|QJdPuz#WSE880ozFFS}2T?1Gu<0nVrvJpmi6MM_qVMAX4|rslk+ceS$UNd~s3f1K1%3>RKykJ>ycwZd_`a+#URv!h9=%Qc&bM3Ad%E|e{^jW7m3!aGIMQZTTEHgKf;g2IGmZ#77sjaks8)$<ecf6xlsEy3ongu*tXnRhGVG7oEPsdnrb2qTDc+ijnfOxR;ZZqUwrFW3%BTUph#m?bFm`X`#RdFu0i?(>TGl$tW6JqMf#0i%Bx7i7DnMdT?&Spsz`{u>fw+pi@T_aun1A^{tRzYNBf|2t<ZoU5^MOV&dK^poy+Wh3ad*P`Rf^Vzg#ER;u=Br<5AZc2~Hai(5KPOE0YK%ViI8o8!<oq!?Dj>nok?5mdv^bK;yO7)9L_S^*Ca*w^UODo*~$nqfj$Cg_Nuk-u9R4J#c0Z~XJd^`ldL`4O@JW|V*fqZ5F=O&<~lC#i+Ddp5X)}LKIiIKQd`Jx=uy5{9#)0cHs1zpcIvk6F^u4c4AqmydGhnh7pZdhu8i0~GvY3kQ{(AJ|n`OA<c_jD}MvhOE`>fb#whU{bDpojPVAKuh-+QuhH)GXNXtSZLC2f78lhJ$UPn-Bzh8Bjr>S#QY9(|9g5+K*Rz!>=Vtz~=7PU^mMPKA)LIwb+ve1S;eWi!7lFuGm-MdqQqbh@UJu$-I6Bi0&FfC{Xd1W{M=yVQL4I(6%&}?lY)cvOBjYBf)}qsHD>C*CfFdokKz!-J&1F72B*z&aM==HK2f|P^L(tvtg*D{?nR|WW4RebL9Yq%<$diE2S|)`L8{FPPLry;@d|n^(9vs;wi5~?$81?*(@aS7T(iFaOZ(F*_L+JpU1?7f~1?w@w6vAP0BBrKb!54RPBaY&Z`;y)e&Z^h3^g0I578e$O-fQIGYr$eFpn#l|(2aSj8(*)#Sc?%NoK-)jn8(Qb$I@y&%$IMN?Fb^=Kjq`<CEZqylA-6gTvZPc1yZhE~dnaaR}&n_T_sRH}?yHXcrDGGZoyQ#I1Qh4sMsV(xbHu>k+8VF9;6eRr!8dmomEPrL33Jq1&|<tEej?Q;mUz8HNi=*He`6Xl91D=N9@__EB37u2EjzGJ(<ddRr-@eeX`3dPj)a*lN^oQ6wK((?;<6(n1!p{8!9SAfc;2)9HrbIyGf$m;3hiV=%D34Ci%g0cTFd`=-TCHLE^<bD+vgNWS7#hA?@$=OVo$uYFL7qk+`jcHI6lKalYH<!mt4l%`f&~TShHlf++0_O4(f50TkWpJS~1$PbT1PK?gt44(x=N@*3bkIpb0#z9qY0)Zu{t;TOD;iDbO`-O)RM3(3oy`~k9K9$n9aBG|Tn_U8=C_+0Rrn3^H8Mq0jZfEJadOfD-|4m0zO2(k8D4%Hd>)eo6Dd|>$y29ep78D`BU#+r4bVM32c3<8T`e!WCy^K0N4hUmbQ^v)ei`X=o#)$1HchvTN$~9_y$<DyfVgYZPxAPmw?8#kSGEKpGDc^BqNzA;v87B~8FRi0va#hX_PKAia&SDCHP@#zne){$h2aVMqPgCBZM65w;r#A2Lib8&W#_pP08*3`9|(3SMfg+ah<{Zik!(|L&soW(uG`+L*^<<Tc&LjY<-#;40;lofW5R<KQH+LstyZTY#RrDPR=YZY@0SL<e{1fJ4S{S**Ag@$;ULw|xH#7(ja$(LIr(4TPCosv`{gCc-wOhZRuH(nJwRYJe3Y~1UncY#Yp3Zizo*ztbY_{?>G4jlGAE&f6#Gx4**+YJSyjEy!G$_#E>qL6bSC>a4}SW2X<eT8m!z&)LjB=fK+8jWvq3FDvG{+P*{tDH=ep_aO^yPE>-S8J7Fw4y{%m~T`qPIl>e9n87{f?if+}BpaxRRXUIpREFIfjcnQBr(jF{@o!~OrJK(wXPBj~8yb*_ztKGOD5O;uB=X(#ih<H)CHT>`Jp<CtqEBZX5`W?n}(;?E~zte+{0cQLHZ5&|Qf)mbLD-E)282Qc@W*=v9e`8pt3H1e$3sZ*_A0_0|Tt%cMr&1B-!T<vP#9wTfokf}0Q^^2C~G$toKhcg1Q_R`)mTVQI<ERhpNP5?#ZJVlPSQ3EnN-=7MqVDXBLz$MXNbwqn|;&{gzH_j|q(Y;FiVlB<UIhdyZAc_QBgpY{e>>^oI1sKWX{amCC*E>8lZN1#2b(4V8J{gLmz5CPjwJ$d(k~kyMy%&*vgR`{JylXDLWcKgatEEHPVn#v_ke`b}M)Aiz0oDi9Y(^fed5NG6ks%t<avovCTT<RHsNs<mds>O{V$WDQ7Xn<$1&N)HD&qTS`~&fP-pg`mUb#Hwxu)%#BD~9&-TsQk+wK<3KuJ$D=zQZd+D{)l&%I0AySrz+p#+7Af3WD<>f%_uOj3z#wNuL&>{npL4C~l-oxlL<C&KWcC-dOUh4`=~1pI#Cp5f@`!O!hlWo)%Q*J+f668P)kC|$$fRB+1>@s9^35bZ}lsOqA6njAzP&#T2LS?Sa}NgBh*-Q`~u<iE2=HX3VAmR56BGP%>Ml;zf*7d2LyA(1=8dlVdcsiDM14Rn*XK<kQNGwhNCB}W-hRl7Ko5~BlQ%85?|gdS%K(Rd{l+XV*Rlh7M53OZ#6H?G!(QxB6Oh~$~!Inge~Y}ho(?pdh&D=rUsxKN8bWHA)jQVSlvS7+9EI|aN<Ld1@$)JwvV`O)g;Ar`WzE9D+b+61dPHZ=9I3wSSAG?@~X*ga!-lQ&*4j^K!zqn}T`I7oT<Z+N<fS%2Vs{vlWXAkIYQzh=h*#64!oxh||0u72FpLbIK}@5kzRtI%Fu%Jlvgc9K~Z?zJTb9Op4t%9C%84KQrIIl&ag8Ge{4%Ru@^f>MRTl7`ODQ|W&5#u4MlqtGK$Ui%J()G%M$(ot~Q@uGpSx7PgQrQhrexFad}YL^Rhgz(k1U4rxwc9Cn6V_RM)BEb`lXfEDLTh-+WYUgA!OWq%}pKk9*E}lZ(?fG`QF6To7bhm?<To<H!gllO-@`CSD3`KP0IK0FelAbV$%|lgtKq(bBqMMYTw9@Q}nvS_>_U2e!g`dF6knO+8acTs<^Tt}2pCzsm7CUhcWO$<-?ljhpimW5&HU9#5CQU6AqrJFM-JA>o?Nzz?3<47@sI<P=Z0O>B9T;Bwo7iRmXh)UA9AGg?0Pg|~!r1XmlH7GYJPx%Rlk!Cq8l7wRN+h0@tvh%>5L#YYr{z4Dr)Fge;9gPL%zXp&Fp<Z?ku#l=^ZS&h{ihZ}X$6l)Dt7V8m-gz{uR&hRKfwE&Lg?ikWj#)0NI{m(Y}fnH46IjX1I`eq8Iv1!G4RCO9MN&F7;q#i?O!S&)TWMmZ|qV<4TI09SPt+xJ4Hf*LG$ibZ40MgoZ#z(XOHr3Ojsl}J=5D&v(p;C-;8ZBbgRQn!?I<!06qLoYGMVhee%vr?n}QYGO&N#vNu3bBrC^mzhrI_W_W&_Sv+~1V<Xy7ZK{H6Rj2dT;yaKAX5QKT3`{eJP@%{|I>pK`)7_^+2Oft2haWF`^5$KqZ-p(&HKUL4ZABEwu!F7!Ev&d@tznWN?nk07HU($Y$oqI!Mj;c5>W!{;;Z4Nobm?1)K|`-)tUVgdPa|I=+b(fd*opo#RmS&-w+l;((V3cl2X7$;7;aS%%FS81k3VlZO<VZ;{x^U~YD=%_fcq}rzRux8htw0M02jA|pf;ky=X)(*&8YlZ0V^NlFu^u$LTD1H+_EP`yHhMARsW?XmCXzU`(L+W(jfcQOX#U5pM`-^2GZGsQz07PJ1A@4g|!14(>Cn_%H%N6%%EM#v^$x3_H|qo26B!TalIU#y?qz+4YKJbdpB*+VvtKZlvs^EGxTU{dSROq8|(<r|NYb!Z?V|B5MI*sszmb+!zY)7YhAYNd|<vsuEk{<d~r12r_YW=r<BGGxP7@Rj~V177tZ+>#z$9(KUUD$r|(rBLL^|Eoi19WJ?E_1NTZHYQ`ANj^bfTOA@UnpLpGdLu|K@v0T1p&H-(~XOd+~s`g&WGd4*%W^K<)lw}bl>Hca8h)G>?{EW;|J1;v4$8pt3uXb9w&Bcue3XJDQpS|)C>$A8!ZnH$?bw~z0|cxT4mvg)&&gvQ}OLEu$Nj(V!oVt&N=0GuH$bGV(&J^sV@OaUw5L~JRIC~2s6bnpwP5~pBosL(h1`daau!I|m^8Mo^tMQu$9zDOb2deoJDw=39*zbHC$y}Eu4Tx1H9QB{mIqBB>CE1YwULcv1VTn4^@F|oV;sOQC*Hsp689u>9i*3|FB$!0JIE!95gskwbOTznB$=6fuQeN15nS_OXm7F5&3St6{@qBE#;dyDGXsdtY^yB@Ks))S2oqabfHHZ>A3-B!RUrlZQo1HwJ2|3bH63%(0~%p6Nln%maxfjZC4-^I!_RKy4zkHIoKZQI#PsIFJWo;)$d?zU^Z6~Y+z53aCuXU!LUDc>89miWntQNQO~W~COqp{QovVes}DY^7+VwT4E@sa>uz<YfnZfUcGN9<*lt(i3x2w%6f)z5zbMn$HX!^XtZgz(xU!QYdM(I2Y`d6%{V^!8&e?G666IH)rAV9jl55Ra5RaWm!;y^Hlf=6P~L$H#9zs;S8sHR8j~3@}Z@T+#Icj8b_~a8=EVD?vH40o8!oaWY$pxxYw?8cc4G!v2nZ#yHto$ICW+)bfh~DmYN^g@gg3mB|Vi%U&dt4ndk?m&!tGpgqCDSNLy<~X8v6f{3W;*ICxAlU4i;I3>RR+(B3wL!!n!m3uG2A?%Yg`Ms+Mp6e(<}jYao_JMszgX^k}V0x>K$domSt-l~$HOxZa_`rc#59lR}*<QuV8QWhg9aEL%^?1#{1M>@@6Rc)1pOvoW7Z@@)iEb_pJ?K8)UP(`mW1}a2qF>fm~V~U+&M3P!sOyt@_*iD^IG{edZ3x36Dl+sWa1X|x}GlZEA*R+zi;+Kar(w0Lt0yfGpYs2=~7ISMWQyA90T*mML?G#kmg?YJ5TH-q;YYa$sqEn5qBB6@9o69Fxp(xF)Ln|i%%co0RmVn6=-&zDI2FYvr<8mhC*VeOJ)eDVa=w4zuB!9*x<evN8)R5O3IndHKl9CheVxUoDi$y^%p!F9J%v+cqhn9ejQWax=U!OjIVQfXLS{fN5fev<;S#+|_P%HVNo`g4{4IUVaFbT7@E8vM3g!Aas-^bc_Tbv{g?iA$?fkyIB6NUA;4gtA{@E%YD9xUxT6&eix_|f^J<p@7@N4$HTF!ITqqFpgIBA&K}_d#%V%FZnmd|2g%^Thmwe{552>Nj&5F&`(J7irlo(dI!5#mh#T_G|r^wlPs+&Wp=z_j5wLXT>w&7*!|yH@#4hU{ztvohXor9R7&Wn8W1x)I|^|Qp08B19fvYxyMaToLs#UgnInF^$jyp2zks)$FvVY8=$Xq;D!z2K8ar7ddp5d6Y?jo2=8X{Kv#Rp3gl)`4;F;NRjSQSR1_p4Nv6!moBv~^WWD_W81C3$BGHa1SXuTLJy>0kYj0&p*9ak<BiA`}-DPL^Zh?zj{giY@shZh=1ng7GHOxEu%3Cs0#JC36XgfF800``+!-iHUJ~|AsKhKqB`eJ?Mck2-zLN$($N)saTInr}kw5dVVyI<p+!BtyXc66Gt<KW|HDg>-=lfU(!Xr8~zW(d#2r-_1z6qH>{K_ya9WI<_=TI3A4XzmhmC@1k*E~($r+xC5er5%HMSfV?WZ1UEe1c;MdZQg~LZWEBA-}%i;$0jQkSwv@p=$8!)jGbqBJ&MatE>M@jde<eFi4|pN>K>aZP`1UgYlroVKV?GI7M_XKRFL5*fYOO5_=Bfq9cc!dn|58F#^i+)3Dca>>jY4kvFRn@z>*i}#u~CeJbyAAG?Et;$3PUI9Cx$R&&b@o@*96|n;Ce1k9z-JxL>?Z9b7rDiA6K_QDXv<AMgz7R#@@F`r`yhKm8FbvNBzEBXQqCztu4PN^SRi_r=#nrh>gH%q?!p40Li>0H~6L@D1rcKV+q~DSBU0`LCQ1&Hl_AwRI3`IXwJmF*M;kd=nHw&*TCGaidj|;LpiIAgbdLj|M#V_si$?=le<aGy4W%z*)4J<2(MDV{juxsp7)6g*EaP+#dF+Q<V}<BYpB`nCc3$tq4Zp9#YjcZ|`qwA)V~GzhY9Fv_+SYlfaoHum;v}o^Rt>0w3s%)N^2pyk0h1Z{xKwx`pW@1)Ryra#&Fl*lA4H3#HbwU%v{LR4<G<Hu3mW5Kf$qdYm$ADWAC@HyUc<l0GqK;FGZspD0#8S+E?unu;vKrYk(;C>nR<y$Ah`l^fB9A!nYGe}Ue~H59BdSLyqmXDEp9+xF}KYH{T%xP%jt&vW)N<DS}!r~!%m>Psm3AvaHPNF#VkQm0v4L%ctsAg|))XoTf?XlZhXF2^xhg7^Vx<WJr3f1_XiA&Ab2rx-e9$z*2@X=LCdsM&%uY##-^leu!RWadDphXnfVK9k7FB<)*-)ld!2!^7Zsi3B1ND?)Ii;ZB0ySJ7=PihTjZ4PL461Gi<z_lt`sK=|Z}?PdVI4Q#2<zEGpRK&a@TRpnB*Bg5=-$m{$Y>^(d<6&1J>Hzl1T!APeT<=Rw1Sy*U4`U)hWI3%)+*jpsuI8uPGs=7hgdK9C}SEGWPc|wI=4E7-!GCl{GNuDX&vs9}EFonHEBn?RAygJeG8kpkd0P!GXN(!8~w4j|k!h*i|G~&(T1$D<`S56o_Z&0&eHej3APR<ItbUEVZO7cby=gw{wP<PFvlAM)Ax1!zpdCb0U_6vfr=MHQ%ni>NBeSDCw)_K8$GqQ2jZ{DJY9pR!%N`!4*vN|far@%~-?fip4_Ok30O{I!_#5k2(xwGKnVE5af5pjtAULFe^h>Q==AZlRKpM0|d|KIGZ#3nvL>G{x&&m1>xdZb^+fz^9mhQ_|D7hZUq7s(iUzKum^=gN*FI;;hzu}yDzZP#8Ekx}Ued-sJc^z?r(@er)w(9*oDdKd;H8_!0KFznW1U~Tn{zb=kIa_viMOd)5&GpDC6t)k5x5&z%6syWC7T!d^+twQloHFql9D0R6$A)DF?wr_|P;|)!}l@O~5@C}R@G+{EcmvY;s9Uh7R7Vtwug1?$&-q$mSJ1Cd&6jGB_0r)uWs=MIDV(WLH-BTnE#rvfJTX3Rrd;ETQ!?;<0cuv2%C-LR`3S2wySXXoZxKI~szz}}##;Vl7i?d2rky>Zi&EK6T-o9l`Nr;N4#_9}L)k0>YYM#AERi-oZhz0cDzPvGAlXXq;VNu%#8N62~(cAgm(-l(%0*)55eq<44Tt{<)IyPN*Fy7c`im2$W0{I{xpcQcBt4}+-SVJ(Jvex1Pr$#8rSjAh^J3#f|KxzbZ<|iHayXtH#Suw7Z=dhou<e`Cy0hcw`ABKL*8gMTqj2%hkfh3Yx4PdM@B$Hm$($_Y_ZT*ddpZ&NM^vOd$7e6+bVVWTZN%n5M4MY)q+%vC{ZlWa^M`wcwb%a6TKBG2>aqh}UXy=kZpbC8^^hMw|0(PETr<;2`Z+*(NY87nA(C6NR?)@OWiy*(LuqIl^&4qNFF+|uF6p{o~`et$_AypLcQlfa755x%rg8T~QUp=D~^*SU^*~gEE)=pUb6ndEur~RtGn-dFAWI#*$u)zV&0N0471s!>I8tme{VoKIc@%|Thor}Bm@n!+<)zH(tsyX+}7-Jx+!@?YJ+0?(n$wVZvvk&*g4XfFNbkX82WI+ML<SXiESp5S5De1f|{*FP`@S|S_c-T~axNPsR5K#3L-|;sMYLz=)_<sTI!Gt8w08<neJL=FK4T%B#KjHzr?S;d!Cj{pAMKABoGs0_U9$fNhgSc%npG5>xt+I)8%?=kOM7OB_QqbxUE&2ZK{@BS=S<mmZZrGTQ6%2~u64D5*>(w?$0=@1X6gDUxD3&^(XNNWo2trw2`XxHnuB(PT+D%&ibeRKx^o{u*5RgOhAAHvQIAb$$=bAGGxN>`i$KfQEGZl%A-&M{rD-NY3!Q}I{fdjsCjbNYA4$!SCW3*UEa1gqL)rC8*WKSg$t%;9j4CAq?;M~WccDTrJa{zW{rLX8(Pq%t~H3Lz77df0r$YKP!Whe(6LPh<Zg~kh-E`aJk1W<tCjmvr2HDPCgJ9Bt!X*zx?oC4O&d72+!irVO-9yhcSb%nl?PPA9|${<tiRuYeezf1=J2=)|9i_?(3@rZ8{c`QXJvL+3(^ve&X!hpsq^Aa@Wy}KTwo|92dxT)#+tHbN3jmg()B^5z+W~1sdBjs}z5dbqKDsrfOW=1!43wOgV3?yH7<<f)dXdT_Aelc>ky)hE9>&(2W-d-dK611rzS1Et?kURMwQIs#hz3KT`JxtD$aexi{2{RMJxs6|UPoX4RecoaToqYK=j45tLgN@)0M0_hf;KqW9^+oOW`_cr=g6)F9B9bnIHBcruu17yerrN=>?mcLv|L1U6!fvj~(3mgNd{jQYvd^WH?9EH5Q>pb1{t^>IDs|8*w7jFIPOBb|-rCkJS1=#aPS9?8(dM2F!aIc-0qJGsyIRr%2!F<4b<ivzR!dL3^<9@Ojt3+iZp8TsXO~H2R?DlO?wj=*ptgP9cEw7cmhp6$@9wEmis1VnJtuZ@g2O}Pefn;n$9(>MoD7@r<dJPu&lIs5Paq1$y{8DSq2h*s`F?m7EEyc*db@6T-hk4mQ^*y;1Hp0S`=<Zga-#ON$*oY}w0t&Y?U6(u-jgJpM?zjc;QUWs=x;e{co}H_z7r!WKRn5L*P-+#>F8brm%AboP`NOVxKh7jO&*iPg3J2jM0KrAPQxa;Cz_4_GYXgRd@Zvtu?HHniN%Z45XgvHQS(n7G(G7d^G-hKNIA#YFC50`#5OEy`2(YfifaJgt@t@9p<caj4|`ZvJt+!s=j7;S(7>r&og=|8*<k>i<-L<KEIbXG1-c<3K+1UdDxv17bzD-Pd~?)SC!+*5C|#(*wKfmwR7YYAgqp@z*OT~`RBkS|#%KJz!3WvW_8$1ROlwrLDB<L8+Wb^9^N#3o?m#9NJL=~!#rChM!l<OTj0I)KMJEO5Ab~jA;1!h#XfR3sI1PJG1~SJ335Xk1TJGgy&OJ}+AtRmG$TNKqRV=is$^vZYPJQEg@rU<;)f#`MDw<iJZ1~UbIB(Kq2`%s}KVNDt83z=;j3J460AA&fB2S~lz^d(oEjI_{_iy}tX43*w4H-Wj<z1Ov$ji(0N0O{i`hVdDem~3T8c@EI>NgTPR?;dmmI&oxj`S+eH9>9>-bbEO*fA^KMBdxh&Wg6EeGc*pE4jgZt4|dQ)B%tbn`i}z=l#ZX#ScKpZ{;(_+<epa1e6drnq^c7$jtNesoR)e9bGE)l|(wQcV(ZH9R>3Wah)^=6sHYDEwH{>aoKK*{t5P&<r?N04&UW>E+{ZCo0(c`nXvKMj{~&7HtIcXsqOeX<9>h?xJTkPjXx|nf(XTv$ls_1vOL&(!I?#3zoJcVpA)o9{z!DaN4`$_CpG6>L>NG=SCsWXZ}~l;Mtv!VLAkk-`06*YNeiM`wbk7BWO*YOl$OLAdh|P$=}lS|PD^fu?lZ4DI{fi?5}??Rk}t&gC5WsuWSX&UtG>R0)41GE2@?rXI_G38tZ5id$al^CElwPPWt9fm3ih?Hr?DLYEk1C7q<10318BRwX!?CAsdwufJ*SF?v777O+pvI9dywftQ^qawHJ44D+lt9XVyZfQTOQB|p72#>w5iT)cS8^5ozqWe626VfT_CYrcnd3+At*6+C;c0IATx7ks(jODN_M;EW{F453v|&B+go`!KT3KSeV$=EL_&+Tf9!hW`@3Xb+^c(MI^nT1ie#-Wz8_#X%ioV)E8eR?9&Po!mq4HoX*5mTMn=X_+0gH_rLY)~P<E|pcgIT?io$ihnu<OB<BQZa1?xqV@xC!l%|vf#h9Yx}z@Y(8cK&pu`$oU+G1gu!L{<Nv6xV*^8$xJrh2-B#{P#ZR8Mg45F#MRw8#8#N3jMvHsEZLo?SbY0!f}P@^y**?ma<SqLYmMW3cF4-GKGh{4a-TR#<EWAC_*acRFbDW6Gt{9FlfSUxsVH7nshcb!DRw~XGK0J?$Dslv#8A$iL|@+BoD$q(d9PwI1I_^&^u}li-ek6^EsrwMr9En<8MYX+f)OFaK5l+oc)LF(04E~WX~Ok&8XB9!|==&r#N-4H>TN36^Y-iT4;5ztx}V5{L@|XhRk?4l*89D(^qB);B(l2t#^u&-c{$a_0>AiR+XoQ|I=E#;QU7R?aluXC7VqWLcM!>jw_W@_XO*czef2>GHS*^ScAI$Qavi_LOF;HpnvXW-7P75dV?dAPqKQrf3SJRkuPgGg;eHVaOf1!MS)xU0sfw_Og-4gfDMTV(B0-eBhR=20)60tV;4#QUQB>o(b}8M{JsmyWv%}`@)d#1*<#B6#g;vM-JSzW_uUh?vR1?;1sBoBu85BT4+h(u)0GK~W5Bqf(I6mSMmlx*5E4Cvw>#>jmzR-hSps^L%`^!9-%Qy9c44oBVGPNg0Mu(%{13i@k(ne3P%oF-Fy#PN0w@QigJ~@K3vRe=MP2keydVs8pRL;JCSL_r>r(9BGb7sADpIPMa1b*F?0;;?5KajP)l9LfiOJp^oA4z3y&H0Hb7wl!bl>JW2wmeZqEp#%UBeCZLbc8SYyFybprkJ}joF~++S>1VbN=(+#a$_T^(I!{6XUL-fFdFJfUzBgVz(*RaIE(0okr#3hX3*=KkbUFY7B4A>=v<f446R_Z;hv|l<I7tB8C3pEAP1^_oZNpjnq6=)C1~Cu2&sqye%Ph`Hy%*GS#swv-YDKySP7VwvxE-CUFWIMrJ>(5}G3+=tKm%nTYX4u?gGoBepSB0s!Fipun%&+2)^-PGLW2xu570ANgF3a@oQSF@&RC1tJG#9?jJkR@?6|GYt_+>WsD+8$5uP6jCSYj-hO{(BCzQ0iI&;B1Z?ZFJk`@0jE(8;yZcbWCpEVn*eVv_SX5nxLTsZDIM;UnLUwFgg~(%I3J3?WlFfnB=TJyBR?hY=OMcVSdyRQ6;(_J!sM7taMC$pMOD%Vsoeh>*4(a(n4x+$%lu6`5C{`_Bj7IdLtqvYl%Mfm$-#OPzx7*?rG_zmt1{8NpE;K;M9xNx>xFv!d64yV3(!CfQFKKO!+kE_24<XQ3&=s7<l55}Kk+6@#LX)p>qibduODBzc;(c7kcL77)kHd)glgE~NjIi*0H7?`d>hu~s87{?AcTGc@BVUyXlbx^TN?^oBzGfGufUNVahPI3tAtq&j9A-c1_)7q1z4$>G@seAps7<U){&9izQG>gwGK{}ItmcA<S$87akWeO6ib3=W~xT}!(yRD+YP)1w^1q=3HY+{+bf&S%F*=PPDjnyz$w9q+io_k#!+`@@0{Z_6<y=`gNfY~lr-kdhF94x;Ml7`GkO#C@^8+ixd|$OQxiBf=QGch?lZOrK>fY$7_8StJ|xlXj7en8$?bCCNFNBNyGB0}E+74%XYmtYoMR-B%iC2SGHbSmsUB_#wfqMd`KpP#UdlMBY;Umhtyue$Np-|e$#Mf3KLB~)ndz!o<DfC>dXbdtQHLtdeEU7NUFQO29#*0f#i$cuPBXUGEM?Kn7uA@5MH2nYfkU~o%I-1IrW|sqQX#-&#*#It@F@d6dGZnpGYQrE%`-n*9t{rA#arvdk-0sdidfl3>}@MPv_}TQNA1G^uU^1Jjv;m_^R`~%2;1d_|5Nf*jPqt$BLbU^^*bSWpz|H?sY};%omkq8l8-(L`Q1W1o43TJW`)E*rm2}nV64{_%XEoCKH1b?tc)5Wm^>4%Gg(jcKN*yze^<ta#DHEbs#Y$nDNHxO$F$Sxu$di_i86E*d5iv1`&(wd+=iiUyw+D?P24z94|*D}L;c~xd=6xuB5(?pgsVKz^0Zm+6St|$gToKw9pz$y*5u;6W<5cp7z$VNelO^)T}3F@ZHpih-`)PDTu_;nGikkTvSOvgS}8_^z^D-!Jjq(gc`<O9cUeN3K!<yI;cw{ir=aJhMr&MZfV2+<{;Z1A&P_3~a=CH1bk6;?U;(Q`fSqI6N(${Gy9tMggeF2dYdiI*r1nm(qt5MWp?lS%_Hw#@RazN~g~(je0G+k8K3c|6^OSZaG$xh)WbG$vR%ms#Qj|PfG<RRgUeSF5h$z&MFt|D}B{394Mu?kxkSI1EBpUci%Ymy4Z;CS6p`iR%EsHiC^RvUc+g&FC#rTC5Te}jK4cM~w0o)Txx5e_px52Yi9OsuZYEi~JOB`HSa+wd<Ad?}R5o7^bN{e=O0JJW{^N4N4m;Z~=%6VjgG-!lKaB*s{0Egk|)5DIZFM=Q|?l);>rwqfBQ*NJZ;Sk2yi+wpK<7ob>+39B3=lk`~O=9z~!<pIK{2(?>Y(~J9>$_lqpyu|{xhd5`SY(DQJa~`a6F7je?y<f$s~<Aon^0s`B$LtF{s;6i(dl07I#TKcIUsJ<>s71FuV%#N!irG(DS3`%`Qp$K22p@PBSC!GmZ{Qewh(9sXZu8nqNQ7Ns@m1_F*K_ETzt;N;!H>AWB5y`MT+GE<eqkT(L<(zsxmxr{!9%DlC#)a-Q=7Efbm;$Da8Bj;9F}CadY3L1X=(QfZ{nD@2SB+y5bUy00r05RBIXBU$b5$#`~$V@&m8oU5XrHo3+%{B<rrO9Z9uri_9r_8!gLj8qE!MZ)Jb9OW%^&&Esyn0HjOe2k#a8guaCS@dJ=!LZSHX9g*$Kg1!PD1$Yv+iA18iLuQ4@j+A<{Jr`5hl@M$#7q>?6p9FJ2H%5^dU(2L?<!~0Xx}?KdYW>sfR?VF%2dyTTn4AfgWSKiFedsDRbnvam0ONS1e?783<UZa%;R~xFt}R@!9yn~z!fe!Sk1lngg5Q|%#P^%a^jA={kVWxST#yvk_S34${ofE3cT3WiBiGD1xWt53a{IR;)bB5*0AGR?!1#9g<5Bi|lgI?AFuRWhz_#JpFz9X*D3n{SfAjq>=Ft@MkHHTS`|`9Io_G1T3DNH6(TuieOq)YykM&YPp9#U=$y0g;;ba-S<-#pOH$_*L0o_z6xpc9QRCfUCs5Tf*d_uv9iYXYi*l}s5ucd)IB@<3bw6|!(t6>T2ccHxrL(uFD46&(YyfH~RJGhIJEKJdZ`lx{Y-i^=(3AcP~O4x_L!7<!k%fY4)J9bFIPZv1niP{6PqcGwt*WDFYMcNFj@3;(bz!)TxIiUj2zbiAO<vFy@Wp&FJlJO2+q{-g4@Hct6)jwmzK<?_-7um)Jn#a7qSvd$dIS6E$c&E=oX;BRTc_<fNLzT+I{8tWp_{Y0YfLcSxpZw|{d$uE5v_MP+<qJ=roj0$A6~UPka&Cnk_&np^{c((s)E*vm?z???va8xJa*2HO`ibv!^Y}pPpu_0z(qGS8H!`0I@V_q$DgPExa)_=C&$<7Uybex+HIMj3?I*m(9g49y0y2GBB-tbWk-XGHQRAbb-Kx=2ccPA}8VM#l6KW+28mOVE-Yr(h<Q7m-!sA%K!8rYulR#F{4h<#tYC;!^0C8=V%od>uV>teFk|K|9FRc8lJTjF?qGQHCetVf;!syc07hQ(fz|$yI51<1dHyHSReL9BzV<~o|xRbgEAAx|wlbi1|&%@{9E)t}ZbZH^V(vizv>IdkUCx*uRyIJ~rgaS^Y6;0<n(r+RNFOC8D+*EfJ6u_I&80a8k`d$WtE^dnc$yq2%NR-lf07Tf)heaplqgcChnNZN=95MpZeCp@ImZQ8{lvfHn-<a5nDUqx)Dt+kR0VM*qdT@pP6|WBP&BpOB3f0|Yq%N6UWj{Z>c2AE|$*|vo0N3^PEE6&J)@iLJt9BNI|C$7Ag~^QhO$TCdZ{9+?#5<Ba$c?T9Y-?&Fa8qh%no}q{_o9-2aJ-SD^jDL^fjN#*OEu3%4xz&4vS2KvBZVpUD|r3gY63*Z`bzG^|11TV2x<Oy<G<-vqurs-zlG{?Fvl35v25tethlZH8J_I0TQ(*3O?=}ZxjA$oC%;6rQ(0`wSa}K%RqJU3XJp8~aWO23COzaKoo2e=$3b$OZm@4Gl@gd)hw8g+P?CqSoV&73<A_NfPG`o9?W^w&6388T_!ze7&7Hc77%|MAx?Tp4dx7uOJRp3$SDs$GcQFp7ggm|JQ|ToU47I84xYH$whwf)2=Bm)XRi^PK?5a#&8qUb4U?*~;W#=|kTaBO+Bjec2DE(5aLGmHT>ZwrqBrX|#Y{5g7>vlwKtXbJ`WzMl3ECC+-D`2UGtRRbIF{))t>1WrLL+%#h92CkyL7em<nPa5Bg`)~R&wPzd$@Vy;{Eg~c>4q2C1~lm7o_Sb@hy+Q79Oyavl+DoI`ue2twzV#wy0xW_yfZRw4E~-3F^{A4HuskCT~e;~yp${*O!xBDBZDawrs&E#EqsgX#BMu3q^Eb7L641%jKz~XVzh8yq_x#p{HC!z#Y-v`CO})rel^zX;U#wNF9Yir1&99F?aa_HnPtSv^*nlSI>>Icvx1C2GKq>tL=b26qQ*eyoQ;@#=gD`mCGjd-yg@5#c*!qI#r!D_uja`$Rr$h{1pz0I!hq5RE&L~Cf$^45M0{oWMi)159~d(HCiE)WsIKmnvUe|rrskC9o?{MgbI-zT3c%0bBJlMtNSM|OKH=1uc`e}75olQ)Uk1o47CR@wd>8Vj!0>}+Q<BraLqLt4#y(_~?Hu}orji<YQjb=|HZ_F1#k0Z$utnsv<||%_A_4EmCLz)6^`%U<aExWOjKcy8VBPVLzpMP1Go3}04`r4OMr`vJDaW2_uL#Kvt-Tw@XX5Ejj3)|+C~XQ|>}82hh6i+;>Vy1OwdfS}@|C^LGIfsxNew|+R)eP5Dou|&%@?M7WFrg9mXfB4#*QwdGWb?vnh7uARf@R#cyZ-6kE=<S+b>L3b+!-VHU)KwfOFs>#p07Fj}DHLC_!p_SHrwO1Pd-S7q<Ce2~#9vBev@Nto{P?{B@b5{Q^&YtzSIL`cNe$kw^fGMl8?`+E+GU3wJ+?@Sk$03HDUIWddnV3(2nciVUH>$n@_%#nN#NOK>X$xi{hsDWAms+XO#a3om})tz4ZOK~cmEM!?1#c7pC(-1%SbPn*0Paw)CJ>9I$0J&npbjE{g<ChjzTknZJH`ve^4h6Z*q)nVnDW*=s`f+Sg9`NJk8MIegHuNfm!jX46m%S2u)vI_FogU*{!K@c4A4v};n3A*nF4J(>Zk-bb{EIM*|1z)^m>B1VD(O)ljqXozvlJ|hNV~zE2`elC?SGm|qPLS-qnDiU?oG|8*R?C8NjPA&}Q=yOr?a3yJ7rZUudo2gN%LP_x^q1v)-xHSOX;CnQY9cAO`u>CRe)5MG`#F?a2~HuIX(wc3BeM6QCC!P`ey=XR;ntcSY5b|)fT$vzyw*8}BH|`GA=h0}-3o4Q1PNRn7BH9gPY10aH)!Z10QV#UvEJ;gNXgwLHx+*oG`#PV#p(Kw)wA+>L6|ua8(+>&7;uh-dZE`Ft|Uv28v2imqn}a{C1kxM-A?VB_s6t{YG%vXbDq81u2KNmxN-`y9<4=0DjHaU9RLOqfyD0uACZ`6dzwASHkFxa+|{t@cGEc9_^Y6jOBM$YedzSP|6F2usJuqXS$Xca43dKp4)NM4XILFKFh<@!^piSf1|iqv16ShQMeIFv$DvvjCFI$Or5pF0m_lUhA`N?!&_VBfYKNi)W_fAI1B~Aw^RcNtMb}P`W^{W_)?YViO%Zl#NOkK_cty|3kU&_^>kJaR;OO$0knR4LDLYO?%_h;<S)QIk*%{~>1%~1lhEEO;icXFYC*zOPAS`ASAQ`=QBNXClW<X<K6tx8Xl;(+s4n()J?6b@QZjbn_C|mWOjay<sXlJ3;v=JfA`!C#e{KR!PA@fQIP#jOvFVT7KP+Fl8$TbcqZZ1}=<Fop6T7#b(#8czt{|m@d5A0=u%v*{qGcUW`yS%bY#zOTADcvCrnXm0?G5uiXrfF9P#K8AE1;Fl~=Fa0qJrE^3tWT30*6uw&erW<fevMvrk=2g)a^c$q6D+qp8q_I$^Exy_oSwn{>nPge`^xYyn2gE(H!{!fwM+ec>4lqGn>~Oy{lvVE&X`q|8|LJd?++124O%6_g+wb_=4>ptlQAg6LmY1AU@zSvmB;u#cF)^RTQ&HHi-9b+laQJys{CFp3<3mwhR(e{+**|=3^Sq<7PMlKda^*wK^XFVk&Es-xz(>D41&!1kO<{PP7)_DLN_ESRh_W6e#5+LiRq>!3_`!*0rVvk!F%iXJWReCIOyJI{!=P?rPbF9<p8R@BjG>w#F5v>j@$4Pg+W8rDX7wp)WQpJEmzT>EZ*b`-g(A74@U8%1X+X`RS1Y(|4CE+*H`maC|t*LwL*Y*>_fz(AE)=tKtTRKwEZayROpyH=&X-I-koyPOwRqA{p70FwfPW^=b5RXEN4ciIb|Z_rl;2`%z*C>w>t%jIMvU(OWSyXTfH6Z3NlE8VV2RB$p179JlDfnuhFo+APZRfSFra9X1k!l+B1!F?0O+=?zIXCmDnPE=Eb&Z^R5ZYq|_Ybi-;N$5>kXFG!oW5a)QRvqesHksgHq^K|>X32mJmT!+<Gj;gL+)wf>f^x76Mf>v+Bjh#-(Q4eu>BX|Nb~ghX#5u=kWk{QdDzaMn|8z6r**F^LR*q2Fd+X9FRQjT1)h&J)_qw4QgbeYv=0-;nc++tw`%M4HY1k~?WulLuqU$6t`zZwNWsPSa8IRZqQ?bR^M}0?dDZ;7J>-=-lzd)6(|2a{Tadf<vvTte(9!FM~QUtyk+{Vn!FeuM;Y)V`Go=HPl7B00000h=Q=3!_28300F(|1%SXCc&*XuvBYQl0ssI200dcD"

C_SOLVER_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

#define NLIMBS 39
#define CLIMBS 2
#define FLIMBS 4
#define MAX_NF 256
#define MAX_P 128

typedef struct {
    uint64_t x[NLIMBS];
    uint64_t c[CLIMBS];
    uint64_t b[FLIMBS];
} Rec;

static inline int ctz_nz(const uint64_t *arr, int nlimbs) {
    for (int l = 0; l < nlimbs; l++) {
        if (arr[l]) return (l << 6) + __builtin_ctzll(arr[l]);
    }
    return -1;
}

static inline void xor_arr(uint64_t *dst, const uint64_t *src, int nlimbs) {
    for (int l = 0; l < nlimbs; l++) dst[l] ^= src[l];
}

static inline int is_zero(const uint64_t *arr, int nlimbs) {
    for (int l = 0; l < nlimbs; l++) if (arr[l]) return 0;
    return 1;
}

static inline int popcnt_and2(const uint64_t *a, const uint64_t *b, int nlimbs) {
    int s = 0;
    for (int l = 0; l < nlimbs; l++) s += __builtin_popcountll(a[l] & b[l]);
    return s;
}

typedef struct {
    int a_idx;
    int r_u;          // rank of U_A
    uint64_t *c;      // r_u * CLIMBS
    uint64_t *b;      // r_u * FLIMBS
} UFamily;

/* Insert vector into coordinate-only basis (length r) */
static int insert_coord_basis(uint64_t *piv_c, int *piv_bit, int r, const uint64_t *vec) {
    uint64_t v[CLIMBS];
    for (int l = 0; l < CLIMBS; l++) v[l] = vec[l];
    for (int k = 0; k < r; k++) {
        int bit = piv_bit[k];
        if ((v[bit >> 6] >> (bit & 63)) & 1ULL) {
            xor_arr(v, piv_c + k * CLIMBS, CLIMBS);
        }
    }
    int p = ctz_nz(v, CLIMBS);
    if (p < 0) return 0;
    for (int l = 0; l < CLIMBS; l++) piv_c[r * CLIMBS + l] = v[l];
    piv_bit[r] = p;
    return 1;
}

/* Batch Step A + Step B + Step C hyperplane search */
int run_hmr144_search(
    int nrows,
    int nf,
    int np,
    const uint64_t *F_cols,   // nf * NLIMBS
    const uint64_t *G_cols,   // np * NLIMBS
    const uint64_t *Y_cols,   // 35 * NLIMBS
    int n_candA,
    const uint64_t *A_cols,   // n_candA * NLIMBS
    int max_threads,
    double time_budget_s,
    int *out_r,
    int *out_sel_orig,        // len np (0/1)
    uint64_t *out_D_coords,   // 35 * CLIMBS
    uint64_t *out_sigs,       // np (35-bit each)
    int *out_hit_found,       // 0/1
    int *out_hit_type,        // 1=redundancy, 2=drop_1, 3=pair_ua, 4=tri_ua, 5=quad_ua, 6=ker_ua
    uint64_t *out_lambda,     // CLIMBS
    int *out_n_witness,
    int *out_wit_aidx,        // max 64
    uint64_t *out_wit_bmask   // max 64 * FLIMBS
) {
    double t0 = omp_get_wtime();
    if (max_threads < 1) max_threads = 4;
    omp_set_num_threads(max_threads);

    // Step A: Build base pivot table on F + G (at most nrows pivots, allocate 2500)
    int max_piv = 2500;
    Rec *base_piv = (Rec *)calloc(max_piv, sizeof(Rec));
    int *base_pos = (int *)malloc(nrows * sizeof(int));
    for (int i = 0; i < nrows; i++) base_pos[i] = -1;
    int n_base = 0;

    // Insert F
    int rank_F = 0;
    for (int j = 0; j < nf; j++) {
        Rec z;
        memset(&z, 0, sizeof(Rec));
        memcpy(z.x, F_cols + (size_t)j * NLIMBS, NLIMBS * sizeof(uint64_t));
        while (1) {
            int p = ctz_nz(z.x, NLIMBS);
            if (p < 0) break;
            if (base_pos[p] < 0) {
                base_pos[p] = n_base;
                base_piv[n_base++] = z;
                rank_F++;
                break;
            }
            xor_arr(z.x, base_piv[base_pos[p]].x, NLIMBS);
        }
    }

    // Insert G modulo F
    int r = 0;
    memset(out_sel_orig, 0, (size_t)np * sizeof(int));
    for (int i = 0; i < np; i++) {
        Rec z;
        memset(&z, 0, sizeof(Rec));
        memcpy(z.x, G_cols + (size_t)i * NLIMBS, NLIMBS * sizeof(uint64_t));
        z.c[r >> 6] |= (1ULL << (r & 63));
        while (1) {
            int p = ctz_nz(z.x, NLIMBS);
            if (p < 0) break;
            if (base_pos[p] < 0) {
                base_pos[p] = n_base;
                base_piv[n_base++] = z;
                out_sel_orig[i] = 1;
                r++;
                break;
            }
            int idx = base_pos[p];
            xor_arr(z.x, base_piv[idx].x, NLIMBS);
            xor_arr(z.c, base_piv[idx].c, CLIMBS);
        }
    }
    *out_r = r;

    // Reduce all 35 Y_j through base_piv -> must give x==0 and coord d_j!
    memset(out_D_coords, 0, 35 * CLIMBS * sizeof(uint64_t));
    for (int j = 0; j < 35; j++) {
        Rec z;
        memset(&z, 0, sizeof(Rec));
        memcpy(z.x, Y_cols + (size_t)j * NLIMBS, NLIMBS * sizeof(uint64_t));
        while (1) {
            int p = ctz_nz(z.x, NLIMBS);
            if (p < 0) break;
            if (base_pos[p] < 0) {
                // Y_j NOT spanned by F + G!
                free(base_piv);
                free(base_pos);
                return -2;
            }
            int idx = base_pos[p];
            xor_arr(z.x, base_piv[idx].x, NLIMBS);
            xor_arr(z.c, base_piv[idx].c, CLIMBS);
        }
        memcpy(out_D_coords + j * CLIMBS, z.c, CLIMBS * sizeof(uint64_t));
    }

    // Signatures m_i (35-bit) for 0 <= i < r
    memset(out_sigs, 0, (size_t)np * sizeof(uint64_t));
    for (int i = 0; i < r; i++) {
        uint64_t sig = 0;
        for (int j = 0; j < 35; j++) {
            if ((out_D_coords[j * CLIMBS + (i >> 6)] >> (i & 63)) & 1ULL) {
                sig |= (1ULL << j);
            }
        }
        out_sigs[i] = sig;
    }

    *out_hit_found = 0;
    *out_n_witness = 0;

    // Immediate win #1: r < np (incumbent product dependency mod F!)
    if (r < np) {
        *out_hit_found = 1;
        *out_hit_type = 1;
        free(base_piv);
        free(base_pos);
        return 0;
    }

    // Immediate win #2: zero signature m_i == 0
    for (int i = 0; i < r; i++) {
        if (out_sigs[i] == 0) {
            *out_hit_found = 1;
            *out_hit_type = 2;
            memset(out_lambda, 0, CLIMBS * sizeof(uint64_t));
            out_lambda[i >> 6] |= (1ULL << (i & 63));
            free(base_piv);
            free(base_pos);
            return 0;
        }
    }

    // Step B: Parallel computation of U_A for all candidate A
    UFamily *fams = (UFamily *)calloc((size_t)n_candA, sizeof(UFamily));
    double b_deadline = t0 + time_budget_s * 0.60;

    #pragma omp parallel
    {
        Rec *priv_piv = (Rec *)malloc(max_piv * sizeof(Rec));
        int *priv_pos = (int *)malloc(nrows * sizeof(int));
        uint64_t u_c[MAX_P * CLIMBS];
        int u_bit[MAX_P];
        uint64_t u_b[MAX_P * FLIMBS];

        #pragma omp for schedule(dynamic, 4)
        for (int ai = 0; ai < n_candA; ai++) {
            if (omp_get_wtime() > b_deadline) continue;
            memcpy(priv_piv, base_piv, (size_t)n_base * sizeof(Rec));
            memcpy(priv_pos, base_pos, (size_t)nrows * sizeof(int));
            int n_p = n_base;
            int r_u = 0;
            const uint64_t *A = A_cols + (size_t)ai * NLIMBS;

            for (int j = 0; j < nf; j++) {
                Rec z;
                memset(&z, 0, sizeof(Rec));
                const uint64_t *fj = F_cols + (size_t)j * NLIMBS;
                for (int l = 0; l < NLIMBS; l++) z.x[l] = A[l] & fj[l];
                z.b[j >> 6] |= (1ULL << (j & 63));

                while (1) {
                    int p = ctz_nz(z.x, NLIMBS);
                    if (p < 0) break;
                    if (priv_pos[p] < 0) {
                        priv_pos[p] = n_p;
                        priv_piv[n_p++] = z;
                        goto next_fj;
                    }
                    int idx = priv_pos[p];
                    xor_arr(z.x, priv_piv[idx].x, NLIMBS);
                    xor_arr(z.c, priv_piv[idx].c, CLIMBS);
                    xor_arr(z.b, priv_piv[idx].b, FLIMBS);
                }
                // z.x == 0! Check z.c mod existing U_A
                if (!is_zero(z.c, CLIMBS)) {
                    for (int k = 0; k < r_u; k++) {
                        int pb = u_bit[k];
                        if ((z.c[pb >> 6] >> (pb & 63)) & 1ULL) {
                            xor_arr(z.c, u_c + k * CLIMBS, CLIMBS);
                            xor_arr(z.b, u_b + k * FLIMBS, FLIMBS);
                        }
                    }
                    int pc = ctz_nz(z.c, CLIMBS);
                    if (pc >= 0 && r_u < MAX_P) {
                        memcpy(u_c + r_u * CLIMBS, z.c, CLIMBS * sizeof(uint64_t));
                        memcpy(u_b + r_u * FLIMBS, z.b, FLIMBS * sizeof(uint64_t));
                        u_bit[r_u] = pc;
                        r_u++;
                    }
                }
                next_fj:;
            }
            if (r_u > 0) {
                fams[ai].a_idx = ai;
                fams[ai].r_u = r_u;
                fams[ai].c = (uint64_t *)malloc((size_t)r_u * CLIMBS * sizeof(uint64_t));
                fams[ai].b = (uint64_t *)malloc((size_t)r_u * FLIMBS * sizeof(uint64_t));
                memcpy(fams[ai].c, u_c, (size_t)r_u * CLIMBS * sizeof(uint64_t));
                memcpy(fams[ai].b, u_b, (size_t)r_u * FLIMBS * sizeof(uint64_t));
            }
        }
        free(priv_piv);
        free(priv_pos);
    }

    // Build compact list of active families
    int n_act = 0;
    for (int ai = 0; ai < n_candA; ai++) if (fams[ai].r_u > 0) n_act++;
    int *act_ids = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
    n_act = 0;
    for (int ai = 0; ai < n_candA; ai++) if (fams[ai].r_u > 0) act_ids[n_act++] = ai;

    // Reduce D (35 cols) to independent rows D_ind (dim <= 35)
    uint64_t D_ind[35 * CLIMBS];
    int D_piv_bit[35];
    int rank_D = 0;
    for (int j = 0; j < 35; j++) {
        rank_D += insert_coord_basis(D_ind, D_piv_bit, rank_D, out_D_coords + j * CLIMBS);
    }

    // Fast path for ALL equal pairs (wt=2: m_i == m_j): check (c & lam) == lam via H_lam intersection!
    // Actually enumerate hyperplanes in ker(D^T): wt=2, wt=3, wt=4, plus basis of ker(D^T) + random combos!
    typedef struct { uint64_t lam[CLIMBS]; int wt; int htype; } Hyp;
    int cap_hyps = 120000;
    Hyp *hyps = (Hyp *)malloc((size_t)cap_hyps * sizeof(Hyp));
    int n_hyps = 0;

    // wt=2 pairs
    for (int i = 0; i < r; i++) {
        for (int j = i + 1; j < r; j++) {
            if (out_sigs[i] == out_sigs[j] && n_hyps < cap_hyps) {
                memset(&hyps[n_hyps], 0, sizeof(Hyp));
                hyps[n_hyps].lam[i >> 6] |= (1ULL << (i & 63));
                hyps[n_hyps].lam[j >> 6] |= (1ULL << (j & 63));
                hyps[n_hyps].wt = 2;
                hyps[n_hyps].htype = 3;
                n_hyps++;
            }
        }
    }

    // Build sorted pair table for wt=3 & wt=4 (up to r*(r-1)/2 <= 4560 entries)
    typedef struct { uint64_t xs; uint16_t i, j; } PairEnt;
    int max_pairs = r * (r - 1) / 2;
    PairEnt *pairs = (PairEnt *)malloc((size_t)(max_pairs + 1) * sizeof(PairEnt));
    int npairs = 0;
    for (int i = 0; i < r; i++) {
        for (int j = i + 1; j < r; j++) {
            pairs[npairs].xs = out_sigs[i] ^ out_sigs[j];
            pairs[npairs].i = (uint16_t)i;
            pairs[npairs].j = (uint16_t)j;
            npairs++;
        }
    }
    // Simple insertion/qsort
    for (int a = 1; a < npairs; a++) {
        PairEnt key = pairs[a];
        int b = a - 1;
        while (b >= 0 && pairs[b].xs > key.xs) { pairs[b + 1] = pairs[b]; b--; }
        pairs[b + 1] = key;
    }

    // wt=3 triples: m_i ^ m_j == m_k with k > j
    for (int k = 0; k < r && n_hyps < cap_hyps; k++) {
        uint64_t target = out_sigs[k];
        int lo = 0, hi = npairs - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            if (pairs[mid].xs < target) lo = mid + 1;
            else hi = mid - 1;
        }
        while (lo < npairs && pairs[lo].xs == target) {
            if (pairs[lo].j < k && n_hyps < cap_hyps) {
                memset(&hyps[n_hyps], 0, sizeof(Hyp));
                int i = pairs[lo].i, j = pairs[lo].j;
                hyps[n_hyps].lam[i >> 6] |= (1ULL << (i & 63));
                hyps[n_hyps].lam[j >> 6] |= (1ULL << (j & 63));
                hyps[n_hyps].lam[k >> 6] |= (1ULL << (k & 63));
                hyps[n_hyps].wt = 3;
                hyps[n_hyps].htype = 4;
                n_hyps++;
            }
            lo++;
        }
    }

    // wt=4 quads: disjoint equal pair-XORs (capped cleanly)
    for (int a = 0; a < npairs && n_hyps < 40000; ) {
        int b = a + 1;
        while (b < npairs && pairs[b].xs == pairs[a].xs) b++;
        for (int p1 = a; p1 < b && n_hyps < 40000; p1++) {
            for (int p2 = p1 + 1; p2 < b && n_hyps < 40000; p2++) {
                int i1 = pairs[p1].i, j1 = pairs[p1].j;
                int i2 = pairs[p2].i, j2 = pairs[p2].j;
                if (i1 != i2 && i1 != j2 && j1 != i2 && j1 != j2) {
                    memset(&hyps[n_hyps], 0, sizeof(Hyp));
                    hyps[n_hyps].lam[i1 >> 6] |= (1ULL << (i1 & 63));
                    hyps[n_hyps].lam[j1 >> 6] |= (1ULL << (j1 & 63));
                    hyps[n_hyps].lam[i2 >> 6] |= (1ULL << (i2 & 63));
                    hyps[n_hyps].lam[j2 >> 6] |= (1ULL << (j2 & 63));
                    hyps[n_hyps].wt = 4;
                    hyps[n_hyps].htype = 5;
                    n_hyps++;
                }
            }
        }
        a = b;
    }
    free(pairs);

    // Gaussian basis of ker(D^T) over r bits (sigs[0..r-1] have 35 bits each)
    uint64_t ker_basis[MAX_P][CLIMBS];
    int n_ker = 0;
    {
        uint64_t piv_sig[35];
        uint64_t piv_lam[35 * CLIMBS];
        int sig_bit[35];
        int n_spiv = 0;
        for (int i = 0; i < r; i++) {
            uint64_t s = out_sigs[i];
            uint64_t lm[CLIMBS] = {0, 0};
            lm[i >> 6] |= (1ULL << (i & 63));
            for (int k = 0; k < n_spiv; k++) {
                if ((s >> sig_bit[k]) & 1ULL) {
                    s ^= piv_sig[k];
                    xor_arr(lm, piv_lam + k * CLIMBS, CLIMBS);
                }
            }
            if (s) {
                piv_sig[n_spiv] = s;
                sig_bit[n_spiv] = __builtin_ctzll(s);
                memcpy(piv_lam + n_spiv * CLIMBS, lm, CLIMBS * sizeof(uint64_t));
                n_spiv++;
            } else {
                memcpy(ker_basis[n_ker], lm, CLIMBS * sizeof(uint64_t));
                n_ker++;
            }
        }
    }
    for (int k = 0; k < n_ker && n_hyps < cap_hyps; k++) {
        memcpy(hyps[n_hyps].lam, ker_basis[k], CLIMBS * sizeof(uint64_t));
        hyps[n_hyps].wt = __builtin_popcountll(hyps[n_hyps].lam[0]) + __builtin_popcountll(hyps[n_hyps].lam[1]);
        hyps[n_hyps].htype = 6;
        n_hyps++;
    }
    // Seeded combinations of ker_basis
    uint64_t rng_st = 0x9e3779b97f4a7c15ULL;
    while (n_hyps < cap_hyps && n_ker > 0) {
        uint64_t comb[CLIMBS] = {0, 0};
        int cnt = 2 + (int)(rng_st % 5);
        for (int s = 0; s < cnt; s++) {
            rng_st ^= rng_st << 13; rng_st ^= rng_st >> 7; rng_st ^= rng_st << 17;
            int idx = (int)(rng_st % (uint64_t)n_ker);
            xor_arr(comb, ker_basis[idx], CLIMBS);
        }
        if (!is_zero(comb, CLIMBS)) {
            memcpy(hyps[n_hyps].lam, comb, CLIMBS * sizeof(uint64_t));
            hyps[n_hyps].wt = __builtin_popcountll(comb[0]) + __builtin_popcountll(comb[1]);
            hyps[n_hyps].htype = 6;
            n_hyps++;
        }
    }

    // Search hyperplanes in parallel! First worker to hit sets found=1
    volatile int found_flag = 0;
    #pragma omp parallel
    {
        uint64_t s0_piv[MAX_P * CLIMBS];
        int s0_bit[MAX_P];
        int w_aidx[MAX_P];
        uint64_t w_bmask[MAX_P * FLIMBS];

        #pragma omp for schedule(dynamic, 16)
        for (int hi = 0; hi < n_hyps; hi++) {
            if (found_flag || omp_get_wtime() > t0 + time_budget_s) continue;
            const uint64_t *lam = hyps[hi].lam;
            int wt = hyps[hi].wt;

            // Initialize basis with survivors (lambda_i == 0)
            int rk = 0;
            for (int i = 0; i < r; i++) {
                if (!((lam[i >> 6] >> (i & 63)) & 1ULL)) {
                    uint64_t ei[CLIMBS] = {0, 0};
                    ei[i >> 6] |= (1ULL << (i & 63));
                    rk += insert_coord_basis(s0_piv, s0_bit, rk, ei);
                }
            }
            int base_surv = rk; // r - wt
            // Insert U_A cap H_lam witnesses! Need total rank == r - 1 with total_products = base_surv + nw <= np - 1 (so nw <= wt - 1)
            int max_nw = np - 1 - base_surv;
            if (max_nw < 0) continue;
            if (max_nw > 63) max_nw = 63;
            int nw = 0;

            for (int ai_i = 0; ai_i < n_act && rk < r - 1 && nw <= max_nw; ai_i++) {
                UFamily *uf = &fams[act_ids[ai_i]];
                int odd_idx = -1;
                for (int k = 0; k < uf->r_u; k++) {
                    const uint64_t *vc = uf->c + k * CLIMBS;
                    const uint64_t *vb = uf->b + k * FLIMBS;
                    int par_l = popcnt_and2(vc, lam, CLIMBS) & 1;
                    uint64_t cand_c[CLIMBS];
                    uint64_t cand_b[FLIMBS];
                    if (par_l) {
                        if (odd_idx < 0) {
                            odd_idx = k;
                            continue;
                        }
                        for (int l = 0; l < CLIMBS; l++) cand_c[l] = vc[l] ^ uf->c[odd_idx * CLIMBS + l];
                        for (int l = 0; l < FLIMBS; l++) cand_b[l] = vb[l] ^ uf->b[odd_idx * FLIMBS + l];
                    } else {
                        for (int l = 0; l < CLIMBS; l++) cand_c[l] = vc[l];
                        for (int l = 0; l < FLIMBS; l++) cand_b[l] = vb[l];
                    }
                    // Check if cand_c increases rk!
                    if (insert_coord_basis(s0_piv, s0_bit, rk, cand_c)) {
                        w_aidx[nw] = uf->a_idx;
                        memcpy(w_bmask + nw * FLIMBS, cand_b, FLIMBS * sizeof(uint64_t));
                        rk++;
                        nw++;
                        if (nw > max_nw) break;
                        // Quick check: do all rank_D vectors already reduce to 0 in s0_piv[0..rk)?
                        if (rk == r - 1) break;
                        int ok_d = 1;
                        for (int dj = 0; dj < rank_D; dj++) {
                            uint64_t dv[CLIMBS];
                            for (int l = 0; l < CLIMBS; l++) dv[l] = D_ind[dj * CLIMBS + l];
                            for (int m = 0; m < rk; m++) {
                                int bit = s0_bit[m];
                                if ((dv[bit >> 6] >> (bit & 63)) & 1ULL) {
                                    xor_arr(dv, s0_piv + m * CLIMBS, CLIMBS);
                                }
                            }
                            if (!is_zero(dv, CLIMBS)) { ok_d = 0; break; }
                        }
                        if (ok_d) goto win_label;
                    }
                }
            }
            if (nw <= max_nw) {
                int ok_d = 1;
                for (int dj = 0; dj < rank_D; dj++) {
                    uint64_t dv[CLIMBS];
                    for (int l = 0; l < CLIMBS; l++) dv[l] = D_ind[dj * CLIMBS + l];
                    for (int m = 0; m < rk; m++) {
                        int bit = s0_bit[m];
                        if ((dv[bit >> 6] >> (bit & 63)) & 1ULL) {
                            xor_arr(dv, s0_piv + m * CLIMBS, CLIMBS);
                        }
                    }
                    if (!is_zero(dv, CLIMBS)) { ok_d = 0; break; }
                }
                if (ok_d) {
                    win_label:
                    #pragma omp critical
                    {
                        if (!found_flag) {
                            found_flag = 1;
                            *out_hit_found = 1;
                            *out_hit_type = hyps[hi].htype;
                            memcpy(out_lambda, lam, CLIMBS * sizeof(uint64_t));
                            *out_n_witness = nw;
                            for (int w = 0; w < nw; w++) {
                                out_wit_aidx[w] = w_aidx[w];
                                memcpy(out_wit_bmask + w * FLIMBS, w_bmask + w * FLIMBS, FLIMBS * sizeof(uint64_t));
                            }
                        }
                    }
                }
            }
        }
    }

    for (int ai = 0; ai < n_candA; ai++) {
        free(fams[ai].c);
        free(fams[ai].b);
    }
    free(fams);
    free(act_ids);
    free(hyps);
    free(base_piv);
    free(base_pos);
    return 0;
}
"""


def find_comp_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent.parent
    raise FileNotFoundError("competition dir not found")


def find_aaron_bundle() -> Path:
    import hashlib
    for h in sorted(glob.glob("/kaggle/input/**/submission_zip.bin", recursive=True)):
        p = Path(h)
        if p.stat().st_size == 78043054:
            if hashlib.sha256(p.read_bytes()).hexdigest() == BUNDLE_SHA:
                return p
    raise FileNotFoundError("aaronflouro/vqcc-33-62172-bundle submission_zip.bin not found")


def extract_tools(tools_dir: Path):
    raw = lzma.decompress(base64.b85decode(TOOLS_B85))
    tools_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
        tf.extractall(tools_dir)


def pack_rows_to_u64(bool_mat: np.ndarray, nlimbs: int) -> np.ndarray:
    """bool_mat: (ncol, nrows) uint8 -> (ncol, nlimbs) uint64."""
    ncol, nrows = bool_mat.shape
    out = np.zeros((ncol, nlimbs), dtype=np.uint64)
    padded = np.zeros((ncol, nlimbs * 64), dtype=np.uint8)
    padded[:, :nrows] = bool_mat
    bytes_mat = np.packbits(padded.reshape(ncol, nlimbs * 8, 8)[:, :, ::-1], axis=2).reshape(ncol, nlimbs * 8)
    out[:] = bytes_mat.view(np.uint64)
    return np.ascontiguousarray(out)


def planes_to_rows(planes: list[int], n_addr: int = 1219) -> np.ndarray:
    """Convert 35 integer truth bitsets -> (35, n_addr) uint8."""
    arr = np.zeros((len(planes), n_addr), dtype=np.uint8)
    for j, v in enumerate(planes):
        if v:
            bs = v.to_bytes((n_addr + 7) // 8, "little")
            bits = np.unpackbits(np.frombuffer(bs, dtype=np.uint8), bitorder="little")[:n_addr]
            arr[j] = bits
    return arr


def gf2_rank_int(rows: list[int]) -> int:
    piv = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = v
                break
            v ^= piv[h]
    return len(piv)


def gf2_solve_int(cols: list[int], target: int):
    piv = {}
    for idx, v in enumerate(cols):
        tag = 1 << idx
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = (v, tag)
                break
            pv, pt = piv[h]
            v ^= pv
            tag ^= pt
    tag = 0
    v = target
    while v:
        h = v.bit_length() - 1
        if h not in piv:
            return None
        pv, pt = piv[h]
        v ^= pv
        tag ^= pt
    return tag


def evaluate_ir_features(atoms, defs, x_vecs, o_vecs, n_addr=1219):
    """Return int bitsets (length len(atoms), n_addr bits) for atoms evaluated on x_vecs, o_vecs."""
    vals = [(1 << n_addr) - 1]
    vals.extend(x_vecs)
    vals.extend(o_vecs)
    for k_idx in sorted(defs):
        assert k_idx == len(vals), f"atom order gap {k_idx} vs {len(vals)}"
        _, a, b = defs[k_idx]
        va = 0
        for i in range(a.bit_length()):
            if (a >> i) & 1:
                va ^= vals[i]
        vb = 0
        for i in range(b.bit_length()):
            if (b >> i) & 1:
                vb ^= vals[i]
        vals.append(va & vb)
    return vals


def solve_batch(k: int, fam_dir: Path, tools_dir: Path, lib, strict_mask: np.ndarray, deadline: float):
    import kickmix as km
    import evidence as EV
    import h9_drop as H9
    import loader_lift as LL

    t_start = time.time()
    print(f"\n==================== HMR=144 SEARCH k={k} (Aaron={AARON_COSTS[k]}T) ====================", flush=True)

    with np.load(fam_dir / "submission.npz", allow_pickle=False) as z:
        words = z["angle_words"].copy()

    kmx_path = fam_dir / f"angle_k_{k}.kmx"
    c0 = km.Circuit.from_file(str(fam_dir / f"angle_k_{k}.kmb"), format="kmb")
    kmx_path.write_text(str(c0), encoding="utf8")

    named, ops, atoms, defs, out_masks = LL.lift(kmx_path, old_words=True, record=True)
    events = list(LL.lift.events)

    # Check truth-table exactness fwd + rev in pure Python!
    old_p = H9.planes(words, k - 1)
    want_p = H9.planes(words, k)
    x_p = [sum(1 << a for a in range(1219) if (a >> i) & 1) for i in range(11)]

    vals_fwd = evaluate_ir_features(atoms, defs, x_p, old_p)
    vals_rev = evaluate_ir_features(atoms, defs, x_p, want_p)

    # Check forward readout & reverse readout match target Delta = old ^ want
    delta_p = [old_p[j] ^ want_p[j] for j in range(35)]
    for j in range(35):
        m = out_masks[j // 7][j % 7]
        gf = 0
        gr = 0
        for i in range(m.bit_length()):
            if (m >> i) & 1:
                gf ^= vals_fwd[i]
                gr ^= vals_rev[i]
        # Note out_masks computes target NEW bits (so gf == want_p[j] and gr == old_p[j])!
        assert gf == want_p[j], f"k={k} fwd out_masks bit {j} mismatch"
        assert gr == old_p[j], f"k={k} rev out_masks bit {j} mismatch"
    print(f"[CHECK k={k}] fwd+rev IR out_masks exact (0 diffs)! defs={len(defs)} (caches={sum(1 for _,d in defs.items() if d[0]=='cache')}, prods={sum(1 for _,d in defs.items() if d[0]=='product')})", flush=True)

    # Build stacked 2438-row truth tables for F (1, x0..x10, o0..o4, caches) and G (products)
    cache_idxs = [idx for idx in sorted(defs) if defs[idx][0] == "cache"]
    prod_idxs = [idx for idx in sorted(defs) if defs[idx][0] != "cache"]
    f_idxs = list(range(47)) + cache_idxs  # <= 191
    assert len(f_idxs) <= 256, len(f_idxs)
    P = len(prod_idxs)

    def stack2438(idx_val_fn):
        cols = np.zeros((len(idx_val_fn), 2438), dtype=np.uint8)
        for row_i, (vf, vr) in enumerate(idx_val_fn):
            cols[row_i, :1219] = planes_to_rows([vf], 1219)[0]
            cols[row_i, 1219:] = planes_to_rows([vr], 1219)[0]
        return cols

    F_bool = stack2438([(vals_fwd[i], vals_rev[i]) for i in f_idxs])
    G_bool = stack2438([(vals_fwd[i], vals_rev[i]) for i in prod_idxs])
    Y_bool = stack2438([(delta_p[j], delta_p[j]) for j in range(35)])

    # Check high-bank H rank separately
    # Build candA operands from incumbent products' left and right operands!
    f_pos = {idx: pos for pos, idx in enumerate(f_idxs)}

    def linear_mask_to_fcol(m: int):
        v = np.zeros(2438, dtype=np.uint8)
        fmask = 0
        for i in range(m.bit_length()):
            if (m >> i) & 1:
                if i in f_pos:
                    pos = f_pos[i]
                    v ^= F_bool[pos]
                    fmask |= (1 << pos)
        return v, fmask

    base_ops = []
    seen_ops = set()
    for p_idx in prod_idxs:
        _, a_m, b_m = defs[p_idx]
        va, fa = linear_mask_to_fcol(a_m)
        vb, fb = linear_mask_to_fcol(b_m)
        for v_arr, fm in ((va, fa), (vb, fb), (va ^ vb, fa ^ fb)):
            key = v_arr.tobytes()
            if key not in seen_ops and v_arr.any():
                seen_ops.add(key)
                base_ops.append((v_arr, fm))
    # Also add single atoms x0..x2, o0_5^o0_6, o1_5^o1_6, o2_5^o2_6, c0!
    extra_f = [1, 2, 3]
    for name in ("o0_5", "o0_6", "o1_5", "o1_6", "o2_5", "o2_6", "c0"):
        if name in atoms:
            extra_f.append(atoms.index(name))
    # Pairwise XORs of base_ops (capped cleanly at ~5,500)
    cand_list = list(base_ops)
    for i in range(len(base_ops)):
        vi, fi = base_ops[i]
        for j in range(i + 1, len(base_ops)):
            vx = vi ^ base_ops[j][0]
            key = vx.tobytes()
            if key not in seen_ops and vx.any():
                seen_ops.add(key)
                cand_list.append((vx, fi ^ base_ops[j][1]))
                if len(cand_list) >= 5000:
                    break
        if len(cand_list) >= 5000:
            break

    A_bool = np.stack([x[0] for x in cand_list], axis=0)
    A_fmasks = [x[1] for x in cand_list]
    print(f"[k={k}] NF={len(f_idxs)}, P={P}, candA={len(A_bool)} (base={len(base_ops)})", flush=True)

    F_u64 = pack_rows_to_u64(F_bool, 39)
    G_u64 = pack_rows_to_u64(G_bool, 39)
    Y_u64 = pack_rows_to_u64(Y_bool, 39)
    A_u64 = pack_rows_to_u64(A_bool, 39)

    rem = max(30.0, deadline - time.time())
    out_r = ctypes.c_int(0)
    out_sel = np.zeros(P, dtype=np.int32)
    out_D = np.zeros((35, 2), dtype=np.uint64)
    out_sigs = np.zeros(P, dtype=np.uint64)
    out_hit = ctypes.c_int(0)
    out_htype = ctypes.c_int(0)
    out_lam = np.zeros(2, dtype=np.uint64)
    out_nw = ctypes.c_int(0)
    out_wa = np.zeros(64, dtype=np.int32)
    out_wb = np.zeros((64, 4), dtype=np.uint64)

    rc = lib.run_hmr144_search(
        2438, len(f_idxs), P,
        F_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        G_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        Y_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        len(A_bool),
        A_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        4, ctypes.c_double(min(rem, 480.0)),
        ctypes.byref(out_r),
        out_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_D.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_sigs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(out_hit),
        ctypes.byref(out_htype),
        out_lam.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(out_nw),
        out_wa.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_wb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    sigs = out_sigs[:out_r.value].tolist()
    n_eq_pairs = sum(1 for i in range(len(sigs)) for j in range(i + 1, len(sigs)) if sigs[i] == sigs[j])
    dim_D = gf2_rank_int([int(out_D[j, 0]) | (int(out_D[j, 1]) << 64) for j in range(35)])
    res_dict = dict(
        k=k, rc=rc, r=int(out_r.value), dim_D=dim_D, n_eq_pairs=n_eq_pairs,
        hit_found=int(out_hit.value), hit_type=int(out_htype.value),
        n_witness=int(out_nw.value), elapsed_s=round(time.time() - t_start, 1),
    )
    print(f"[EXACT FWD+REV k={k}] r={out_r.value}/{P} dim_D={dim_D} eq_pairs={n_eq_pairs} hit={out_hit.value} (type={out_htype.value}, nw={out_nw.value}) in {res_dict['elapsed_s']}s", flush=True)

    # Also test FORWARD-ONLY (1219 rows) on exact AND on common strict_dead care mask!
    if out_hit.value == 0 and time.time() < deadline - 20.0:
        dead_k = strict_mask[:, 5 * k : 5 * k + 5]
        care_rows = np.array([a for a in range(1219) if not np.any(dead_k[a])], dtype=np.int64)
        for tag_m, row_sel in [("fwd_exact_1219", np.arange(1219)), ("fwd_care_masked", care_rows)]:
            if time.time() >= deadline - 15.0:
                break
            nr = len(row_sel)
            F_m = np.ascontiguousarray(F_bool[:, row_sel])
            G_m = np.ascontiguousarray(G_bool[:, row_sel])
            Y_m = np.ascontiguousarray(Y_bool[:, row_sel])
            A_m = np.ascontiguousarray(A_bool[:, row_sel])
            Fu = pack_rows_to_u64(F_m, 39)
            Gu = pack_rows_to_u64(G_m, 39)
            Yu = pack_rows_to_u64(Y_m, 39)
            Au = pack_rows_to_u64(A_m, 39)
            out_r2 = ctypes.c_int(0)
            out_hit2 = ctypes.c_int(0)
            out_ht2 = ctypes.c_int(0)
            out_nw2 = ctypes.c_int(0)
            rc2 = lib.run_hmr144_search(
                nr, len(f_idxs), P,
                Fu.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                Gu.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                Yu.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                len(A_bool),
                Au.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                4, ctypes.c_double(min(max(20.0, deadline - time.time()), 220.0)),
                ctypes.byref(out_r2),
                out_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                out_D.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_sigs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(out_hit2),
                ctypes.byref(out_ht2),
                out_lam.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(out_nw2),
                out_wa.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                out_wb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
            sigs2 = out_sigs[:out_r2.value].tolist()
            eq2 = sum(1 for i in range(len(sigs2)) for j in range(i + 1, len(sigs2)) if sigs2[i] == sigs2[j])
            dim2 = gf2_rank_int([int(out_D[j, 0]) | (int(out_D[j, 1]) << 64) for j in range(35)])
            print(f"  [{tag_m} k={k} rows={nr}] r={out_r2.value}/{P} dim_D={dim2} eq_pairs={eq2} hit={out_hit2.value} (type={out_ht2.value}, nw={out_nw2.value})", flush=True)
            res_dict[tag_m] = dict(rows=nr, r=int(out_r2.value), dim_D=dim2, eq_pairs=eq2, hit=int(out_hit2.value), htype=int(out_ht2.value), nw=int(out_nw2.value))
            if out_hit2.value:
                res_dict["hit_mode"] = tag_m
                res_dict["hit_found"] = 1
                res_dict["hit_details"] = dict(
                    htype=int(out_ht2.value),
                    nw=int(out_nw2.value),
                    lam=(int(out_lam[0]), int(out_lam[1])),
                    w_aidx=out_wa[:out_nw2.value].tolist(),
                    w_bmask=[[int(x) for x in out_wb[w]] for w in range(out_nw2.value)],
                )
                break
    else:
        if out_hit.value:
            res_dict["hit_mode"] = "fwd_rev_exact"
            res_dict["hit_details"] = dict(
                htype=int(out_htype.value),
                nw=int(out_nw.value),
                lam=(int(out_lam[0]), int(out_lam[1])),
                w_aidx=out_wa[:out_nw.value].tolist(),
                w_bmask=[[int(x) for x in out_wb[w]] for w in range(out_nw.value)],
            )

    # Save JSON trace of hit if found so even if schedule takes extra work we have exact formula!
    if res_dict.get("hit_found"):
        (OUT / f"hit_k{k}.json").write_text(json.dumps(res_dict, indent=2, default=str))
        print(f"SAVED hit_k{k}.json!", flush=True)
        # Try fast direct IR + verify check!
        try_emit_and_verify(k, res_dict, fam_dir, atoms, defs, f_idxs, prod_idxs, A_fmasks, delta_p, want_p, old_p, vals_fwd, vals_rev, x_p)

    return res_dict


def try_emit_and_verify(k, res_dict, fam_dir, atoms, defs, f_idxs, prod_idxs, A_fmasks, delta_p, want_p, old_p, vals_fwd, vals_rev, x_p):
    """Attempt physical emission via LE.emit_auto & LE.emit_scheduled_auto + verify forward/involution."""
    import loader_emit as LE
    import kickmix as km
    import evidence as EV
    import h9_drop as H9

    det = res_dict["hit_details"]
    lam = det["lam"][0] | (det["lam"][1] << 64)
    # Build kept product indices and witness product defs (expressed over f_idxs!)
    kept_prod_idxs = [prod_idxs[i] for i in range(len(prod_idxs)) if not ((lam >> i) & 1)] if det["htype"] != 1 else list(prod_idxs[:-1])
    new_prods = []
    for w_i in range(det["nw"]):
        a_fmask = A_fmasks[det["w_aidx"][w_i]]
        bm = det["w_bmask"][w_i]
        b_fmask = bm[0] | (bm[1] << 64) | (bm[2] << 128) | (bm[3] << 192)
        new_prods.append((a_fmask, b_fmask))

    print(f"  [EMIT k={k}] kept_prods={len(kept_prod_idxs)} + witnesses={len(new_prods)} (total P={len(kept_prod_idxs)+len(new_prods)})", flush=True)
    # Build truth columns for kept features + new products on BOTH fwd + rev and fit 35 readout bits!
    def fmask_to_atom_mask(fm):
        am = 0
        for pos in range(fm.bit_length()):
            if (fm >> pos) & 1:
                am ^= (1 << f_idxs[pos])
        return am

    # Evaluate new_prods on fwd and rev
    def eval_atom_mask(am, val_list):
        v = 0
        for i in range(am.bit_length()):
            if (am >> i) & 1:
                v ^= val_list[i]
        return v

    # Solve GF(2) readout for each bit j in 0..34 over (F + kept_prods + new_prods)
    cols_names = ["1"] + [f"x{i}" for i in range(11)] + [f"o{w}_{b}" for w in range(5) for b in range(7)]
    cache_idxs = [idx for idx in sorted(defs) if defs[idx][0] == "cache"]
    for idx in cache_idxs:
        cols_names.append(atoms[idx])
    for idx in kept_prod_idxs:
        cols_names.append(atoms[idx])
    for w_i in range(len(new_prods)):
        cols_names.append(f"pn{w_i}")

    ALL1219 = (1 << 1219) - 1
    tt_cols = []
    for idx in range(47) + cache_idxs + kept_prod_idxs:
        tt_cols.append((vals_fwd[idx] & ALL1219) | ((vals_rev[idx] & ALL1219) << 1219))
    for a_fm, b_fm in new_prods:
        am, bm = fmask_to_atom_mask(a_fm), fmask_to_atom_mask(b_fm)
        vf = eval_atom_mask(am, vals_fwd) & eval_atom_mask(bm, vals_fwd)
        vr = eval_atom_mask(am, vals_rev) & eval_atom_mask(bm, vals_rev)
        tt_cols.append((vf & ALL1219) | ((vr & ALL1219) << 1219))

    #Note outputs on fwd are want_p[j], on rev are old_p[j]! Wait: in IR readout rows are OUTPUT wires directly!
    ro_rows = []
    for j in range(35):
        tgt = (want_p[j] & ALL1219) | ((old_p[j] & ALL1219) << 1219)
        sol = gf2_solve_int(tt_cols, tgt)
        if sol is None and res_dict.get("hit_mode") == "fwd_exact_1219":
            tgt = want_p[j] & ALL1219
            sol = gf2_solve_int([c & ALL1219 for c in tt_cols], tgt)
        if sol is None:
            print(f"  [EMIT k={k}] Readout bit {j} unsolvable on full mask!", flush=True)
            return
        ro_rows.append(dict(word=j // 7, bit=j % 7, terms=[t for t in range(sol.bit_length()) if (sol >> t) & 1]))

    # Construct IR features placing new_prods into dropped product lift_atom slots
    dropped_slots = [idx for idx in prod_idxs if idx not in set(kept_prod_idxs)]
    feats = []
    for idx in cache_idxs:
        _, a, b = defs[idx]
        sa = " ^ ".join(atoms[i] if atoms[i] != "one" else "1" for i in range(a.bit_length()) if (a >> i) & 1) or "0"
        sb = " ^ ".join(atoms[i] if atoms[i] != "one" else "1" for i in range(b.bit_length()) if (b >> i) & 1) or "0"
        feats.append(dict(name=atoms[idx], kind="cache", role="cache", lift_atom=idx, inputs=[sa, sb]))
    for idx in kept_prod_idxs:
        _, a, b = defs[idx]
        sa = " ^ ".join(atoms[i] if atoms[i] != "one" else "1" for i in range(a.bit_length()) if (a >> i) & 1) or "0"
        sb = " ^ ".join(atoms[i] if atoms[i] != "one" else "1" for i in range(b.bit_length()) if (b >> i) & 1) or "0"
        feats.append(dict(name=atoms[idx], kind="product", role="product", lift_atom=idx, inputs=[sa, sb]))
    for w_i, (a_fm, b_fm) in enumerate(new_prods):
        am, bm = fmask_to_atom_mask(a_fm), fmask_to_atom_mask(b_fm)
        sa = " ^ ".join(atoms[i] if atoms[i] != "one" else "1" for i in range(am.bit_length()) if (am >> i) & 1) or "0"
        sb = " ^ ".join(atoms[i] if atoms[i] != "one" else "1" for i in range(bm.bit_length()) if (bm >> i) & 1) or "0"
        slot = dropped_slots[w_i]
        feats.append(dict(name=f"pn{w_i}", kind="product", role="product", lift_atom=slot, inputs=[sa, sb]))

    ir = dict(schema="vqcc.loader_ir/0.2", linear_forms=[], word_bits=[7,7,7,7,7], features=feats, carriers=[], readout=dict(columns=cols_names, rows=ro_rows))
    try:
        pairs = [((vals_fwd[idx] & ALL1219) | ((vals_rev[idx] & ALL1219) << 1219)) for idx in (list(range(47)) + cache_idxs + kept_prod_idxs)]
        for a_fm, b_fm in new_prods:
            am, bm = fmask_to_atom_mask(a_fm), fmask_to_atom_mask(b_fm)
            vf = eval_atom_mask(am, vals_fwd) & eval_atom_mask(bm, vals_fwd)
            vr = eval_atom_mask(am, vals_rev) & eval_atom_mask(bm, vals_rev)
            pairs.append((vf & ALL1219) | ((vr & ALL1219) << 1219))
        txt, st = LE.emit_scheduled_auto(ir, fam_dir / f"angle_k_{k}.kmx", pairs=pairs)
        c_new = km.Circuit(txt)
        (OUT / f"cand_angle_k_{k}.kmx").write_text(txt, encoding="utf8")
        c_new.to_file(str(OUT / f"cand_angle_k_{k}.kmb"), format="kmb")
        print(f"  [EMIT k={k}] stats={st}, actual Q={c_new.num_qubits}, CCX={c_new.operation_statistics()['CCX']}", flush=True)
        if c_new.num_qubits <= 128 and c_new.operation_statistics()["CCX"] < AARON_COSTS[k]:
            import shutil
            import dfthcsos.verify as V
            vdir = OUT / f"verify_k{k}"
            shutil.rmtree(vdir, ignore_errors=True)
            shutil.copytree(fam_dir, vdir)
            (vdir / f"angle_k_{k}.kmb").write_bytes((OUT / f"cand_angle_k_{k}.kmb").read_bytes())
            for stale in vdir.glob("*.kmx"):
                stale.unlink()
            vrep = V.verify(str(vdir))
            (OUT / f"verify_k{k}.json").write_text(json.dumps(vrep, indent=2, default=str))
            print(f"  [OFFICIAL VERIFY k={k}] status={vrep['status']} score={vrep['score']:.2f} T={vrep['toffoli_count']} Q={vrep['num_qubits']}", flush=True)
    except Exception as exc:
        print(f"  [EMIT k={k}] note (scheduled): {exc}", flush=True)


def main():
    t0 = time.time()
    comp = find_comp_dir()
    bundle = find_aaron_bundle()
    tools_dir = OUT / "tools"
    extract_tools(tools_dir)
    sys.path[:0] = [str(comp / "kickmix"), str(comp / "verifiers"), str(tools_dir)]

    # Compile C99+OpenMP solver
    c_path = OUT / "hmr144_solver.c"
    so_path = OUT / "hmr144_solver.so"
    c_path.write_text(C_SOLVER_SRC, encoding="utf8")
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-std=c99", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.run_hmr144_search.restype = ctypes.c_int
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i32_p = ctypes.POINTER(ctypes.c_int)
    lib.run_hmr144_search.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u64_p, u64_p, u64_p,
        ctypes.c_int, u64_p,
        ctypes.c_int, ctypes.c_double,
        i32_p, i32_p, u64_p, u64_p,
        i32_p, i32_p, u64_p, i32_p, i32_p, u64_p,
    ]

    # We bundled evidence.py, h9_drop.py, k14_deadplant.py, loader_emit.py, loader_lift.py!
    import evidence as EV
    import h9_drop as H9
    import k14_deadplant as KD
    import kickmix as km

    KD.worker_init(str(tools_dir))
    fam_dir = OUT / "c45_family" / "dfthcsos"
    fam_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle, "r") as zf:
        for kk in range(15):
            (fam_dir / f"angle_k_{kk}.kmb").write_bytes(zf.read(f"dfthcsos/angle_k_{kk}.kmb"))
        (fam_dir / "submission.npz").write_bytes(zf.read("dfthcsos/submission.npz"))

    with np.load(fam_dir / "submission.npz", allow_pickle=False) as z:
        arrays = {k_: z[k_].copy() for k_ in z.files}
    w_npz = arrays["angle_words"]
    edges = arrays["tree_edges"]
    geom0, u0 = EV._geometry(w_npz, edges)
    addrs = tuple(EV._bits((np.arange(1219) >> i) & 1) for i in range(11))
    cur = (0,) * 35
    actual_w = np.zeros_like(w_npz)
    for kk in range(15):
        c = km.Circuit.from_file(str(fam_dir / f"angle_k_{kk}.kmb"), format="kmb")
        prog = EV._program(c)
        nxt = EV._run(prog, cur, addrs, H9.DOMAIN)
        actual_w[:, 5 * kk : 5 * kk + 5] = EV._unpack(nxt, 1219)
        cur = nxt
    assert int(((actual_w != w_npz) & ~geom0).sum()) == 0
    arrays["angle_words"] = actual_w
    np.savez(fam_dir / "submission.npz", **arrays)
    geom_act, _ = EV._geometry(actual_w, edges)
    strict = geom_act & KD.numeric_mask(actual_w, edges)
    print(f"[PREP] Compilation + c2b92683 unpack done in {time.time()-t0:.1f}s (strict_dead={int(strict.sum())})", flush=True)

    results = []
    # Sanity k=11 (150s max), then k=7, k=1, k=5 (up to 700s each, 2300s total cap!)
    for k, budget in [(11, 180.0), (7, 750.0), (1, 650.0), (5, 650.0)]:
        dl = min(t0 + 2400.0, time.time() + budget)
        if time.time() >= dl - 10.0:
            break
        r_k = solve_batch(k, fam_dir, tools_dir, lib, strict, dl)
        results.append(r_k)

    (OUT / "hmr144_summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\nALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
