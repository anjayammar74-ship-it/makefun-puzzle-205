"""Sliding 15-Puzzle Blitz: fastest exact solver.

Method
------
A* search (priority: f = g + h, ties broken by larger g) guided by the
maximum of four additive (disjoint) pattern-database readings:

* division A: tiles {1,2,3,4,5} / {6,7,8,9,10} / {11,12,13,14,15}
* division B: tiles {1,2,5,6,7} / {3,4,8,12,15} / {9,10,11,13,14}
* the mirror image (board transpose) of each division, which reuses the
  same stored tables: transposing the board maps each group to the
  mirrored group, so no extra table bytes are needed.

Each stored table is a disjoint pattern database for one group of five
tiles plus the blank: for every arrangement of those five tiles and the
blank it holds the fewest moves of group tiles needed to bring the group
home (moves of other tiles cost 0 in that group's abstract space, which
is what makes the three group values of a division additive).  The
tables were computed beforehand by 0-1 BFS over the abstract space
(16P6 = 5,765,760 states per group) and are stored in table.txt as
base64 text: each entry is stored as (value - Manhattan sum of the
group), which is always an even number between 0 and 10, then
LZMA-compressed.  At run time the Manhattan sum of each group is
maintained incrementally and added back, so the heuristic value is
exact pattern-database value, never an approximation.  The heuristic
is admissible (each reading is a sum of disjoint-group lower bounds),
so the first time A* removes a solved board from the priority queue,
its g is proven to be the fewest possible moves.

The per-tile branches in the child-generation loop are unrolled by tile
number (each tile belongs to one known group in each of the four
readings) purely for speed; they all compute the same update: the new
pattern-database component of the moved tile's group in each reading,
using a partial-rank table P for the first three tiles of a group.

I/O: reads the single file in /input and writes answers (one optimal
move count per board, in order) to /output with the same stem.  When
/input does not exist (local use), reads boards from stdin and writes
answers to stdout.
"""

import base64
import heapq
import lzma
import os
import sys

TRANS=(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15)
NB=((4, 1), (5, 0, 2), (6, 1, 3), (7, 2), (0, 8, 5), (1, 9, 4, 6), (2, 10, 5, 7), (3, 11, 6), (4, 12, 9), (5, 13, 8, 10), (6, 14, 9, 11), (7, 15, 10), (8, 13), (9, 12, 14), (10, 13, 15), (11, 14))
MT=((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), (0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6), (1, 0, 1, 2, 2, 1, 2, 3, 3, 2, 3, 4, 4, 3, 4, 5), (2, 1, 0, 1, 3, 2, 1, 2, 4, 3, 2, 3, 5, 4, 3, 4), (3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3), (1, 2, 3, 4, 0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5), (2, 1, 2, 3, 1, 0, 1, 2, 2, 1, 2, 3, 3, 2, 3, 4), (3, 2, 1, 2, 2, 1, 0, 1, 3, 2, 1, 2, 4, 3, 2, 3), (4, 3, 2, 1, 3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2), (2, 3, 4, 5, 1, 2, 3, 4, 0, 1, 2, 3, 1, 2, 3, 4), (3, 2, 3, 4, 2, 1, 2, 3, 1, 0, 1, 2, 2, 1, 2, 3), (4, 3, 2, 3, 3, 2, 1, 2, 2, 1, 0, 1, 3, 2, 1, 2), (5, 4, 3, 2, 4, 3, 2, 1, 3, 2, 1, 0, 4, 3, 2, 1), (3, 4, 5, 6, 2, 3, 4, 5, 1, 2, 3, 4, 0, 1, 2, 3), (4, 3, 4, 5, 3, 2, 3, 4, 2, 1, 2, 3, 1, 0, 1, 2), (5, 4, 3, 4, 4, 3, 2, 3, 3, 2, 1, 2, 2, 1, 0, 1))
P=[0]*4096
for _a0 in range(16):
    for _a1 in range(16):
        _p=(_a0*15+_a1-(_a0<_a1))*14
        for _a2 in range(16):
            P[_a0<<8|_a1<<4|_a2]=(_p+_a2-(_a0<_a2)-(_a1<_a2))*1716
def make_solve(tabs):
    T0,T1,T2,T3,T4,T5=tabs
    heappop=heapq.heappop; heappush=heapq.heappush
    def solve(board):
        bd=0; pos=0
        for i,t in enumerate(board): bd|=t<<(4*i); pos|=i<<(4*t)
        READINGS=[([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]], [0, 1, 2], False), ([[1, 5, 9, 13, 2], [6, 10, 14, 3, 7], [11, 15, 4, 8, 12]], [0, 1, 2], True), ([[1, 2, 5, 6, 7], [3, 4, 8, 12, 15], [9, 10, 11, 13, 14]], [3, 4, 5], False), ([[1, 5, 2, 6, 10], [9, 13, 14, 15, 12], [3, 7, 11, 4, 8]], [3, 4, 5], True)]
        vals=[0]*24; phs=[]
        for ri,(groups,tidx,tr) in enumerate(READINGS):
            ph=0
            for gi,g in enumerate(groups):
                manh=0; ps=[]
                for t in g:
                    p=(pos>>(4*t))&15; manh+=MT[t][p]; ps.append(TRANS[p] if tr else p)
                a0,a1,a2,a3,a4=ps; bv=TRANS[pos&15] if tr else pos&15
                comp=tabs[tidx[gi]][P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(bv-(a0<bv)-(a1<bv)-(a2<bv)-(a3<bv)-(a4<bv))]+manh
                vals[ri*3+gi]=comp; vals[12+ri*3+gi]=manh; ph+=comp
            phs.append(ph)
        h0=max(phs); tpos=0
        for t in range(16): tpos|=TRANS[(pos>>(4*t))&15]<<(4*t)
        heap=[(h0<<71)|(127<<64)|bd]; best={bd:[0,pos,tpos,vals,16]}; nodes=0
        while heap:
            key=heappop(heap); f=key>>71; g=127-((key>>64)&127); bd=key&18446744073709551615; info=best[bd]
            if info[0]!=g: continue
            nodes+=1; h=f-g
            if h==0: return g,nodes,h0
            pos=info[1]; tpos=info[2]; vals=info[3]; prev=info[4]; blank=pos&15; ng=g+1
            ph0=vals[0]+vals[1]+vals[2]; ph1=vals[3]+vals[4]+vals[5]; ph2=vals[6]+vals[7]+vals[8]; ph3=vals[9]+vals[10]+vals[11]
            for cell in NB[blank]:
                if cell==prev: continue
                t=(bd>>(4*cell))&15
                nbd=bd ^ (t<<(4*blank)) ^ (t<<(4*cell))
                old=best.get(nbd)
                if old is not None and old[0]<=ng: continue
                d=blank^cell; npos=pos ^ d ^ (d<<(4*t))
                td=TRANS[blank]^TRANS[cell]; ntpos=tpos ^ td ^ (td<<(4*t))
                nvals=vals[:]
                if t==1:
                    md=MT[1][blank]-MT[1][cell]
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>12)&15
                    a3=(npos>>16)&15
                    a4=(npos>>20)&15
                    mh=vals[12]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[0]+nv; nvals[0]=nv; nvals[12]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>36)&15
                    a3=(ntpos>>52)&15
                    a4=(ntpos>>8)&15
                    tc=TRANS[cell]
                    mh=vals[15]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[3]+nv; nvals[3]=nv; nvals[15]=mh
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>20)&15
                    a3=(npos>>24)&15
                    a4=(npos>>28)&15
                    mh=vals[18]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[6]+nv; nvals[6]=nv; nvals[18]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>8)&15
                    a3=(ntpos>>24)&15
                    a4=(ntpos>>40)&15
                    tc=TRANS[cell]
                    mh=vals[21]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[9]+nv; nvals[9]=nv; nvals[21]=mh
                elif t==2:
                    md=MT[2][blank]-MT[2][cell]
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>12)&15
                    a3=(npos>>16)&15
                    a4=(npos>>20)&15
                    mh=vals[12]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[0]+nv; nvals[0]=nv; nvals[12]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>36)&15
                    a3=(ntpos>>52)&15
                    a4=(ntpos>>8)&15
                    tc=TRANS[cell]
                    mh=vals[15]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[3]+nv; nvals[3]=nv; nvals[15]=mh
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>20)&15
                    a3=(npos>>24)&15
                    a4=(npos>>28)&15
                    mh=vals[18]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[6]+nv; nvals[6]=nv; nvals[18]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>8)&15
                    a3=(ntpos>>24)&15
                    a4=(ntpos>>40)&15
                    tc=TRANS[cell]
                    mh=vals[21]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[9]+nv; nvals[9]=nv; nvals[21]=mh
                elif t==3:
                    md=MT[3][blank]-MT[3][cell]
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>12)&15
                    a3=(npos>>16)&15
                    a4=(npos>>20)&15
                    mh=vals[12]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[0]+nv; nvals[0]=nv; nvals[12]=mh
                    a0=(ntpos>>24)&15
                    a1=(ntpos>>40)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>12)&15
                    a4=(ntpos>>28)&15
                    tc=TRANS[cell]
                    mh=vals[16]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[4]+nv; nvals[4]=nv; nvals[16]=mh
                    a0=(npos>>12)&15
                    a1=(npos>>16)&15
                    a2=(npos>>32)&15
                    a3=(npos>>48)&15
                    a4=(npos>>60)&15
                    mh=vals[19]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[7]+nv; nvals[7]=nv; nvals[19]=mh
                    a0=(ntpos>>12)&15
                    a1=(ntpos>>28)&15
                    a2=(ntpos>>44)&15
                    a3=(ntpos>>16)&15
                    a4=(ntpos>>32)&15
                    tc=TRANS[cell]
                    mh=vals[23]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[11]+nv; nvals[11]=nv; nvals[23]=mh
                elif t==4:
                    md=MT[4][blank]-MT[4][cell]
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>12)&15
                    a3=(npos>>16)&15
                    a4=(npos>>20)&15
                    mh=vals[12]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[0]+nv; nvals[0]=nv; nvals[12]=mh
                    a0=(ntpos>>44)&15
                    a1=(ntpos>>60)&15
                    a2=(ntpos>>16)&15
                    a3=(ntpos>>32)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[17]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[5]+nv; nvals[5]=nv; nvals[17]=mh
                    a0=(npos>>12)&15
                    a1=(npos>>16)&15
                    a2=(npos>>32)&15
                    a3=(npos>>48)&15
                    a4=(npos>>60)&15
                    mh=vals[19]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[7]+nv; nvals[7]=nv; nvals[19]=mh
                    a0=(ntpos>>12)&15
                    a1=(ntpos>>28)&15
                    a2=(ntpos>>44)&15
                    a3=(ntpos>>16)&15
                    a4=(ntpos>>32)&15
                    tc=TRANS[cell]
                    mh=vals[23]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[11]+nv; nvals[11]=nv; nvals[23]=mh
                elif t==5:
                    md=MT[5][blank]-MT[5][cell]
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>12)&15
                    a3=(npos>>16)&15
                    a4=(npos>>20)&15
                    mh=vals[12]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[0]+nv; nvals[0]=nv; nvals[12]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>36)&15
                    a3=(ntpos>>52)&15
                    a4=(ntpos>>8)&15
                    tc=TRANS[cell]
                    mh=vals[15]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[3]+nv; nvals[3]=nv; nvals[15]=mh
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>20)&15
                    a3=(npos>>24)&15
                    a4=(npos>>28)&15
                    mh=vals[18]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[6]+nv; nvals[6]=nv; nvals[18]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>8)&15
                    a3=(ntpos>>24)&15
                    a4=(ntpos>>40)&15
                    tc=TRANS[cell]
                    mh=vals[21]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[9]+nv; nvals[9]=nv; nvals[21]=mh
                elif t==6:
                    md=MT[6][blank]-MT[6][cell]
                    a0=(npos>>24)&15
                    a1=(npos>>28)&15
                    a2=(npos>>32)&15
                    a3=(npos>>36)&15
                    a4=(npos>>40)&15
                    mh=vals[13]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[1]+nv; nvals[1]=nv; nvals[13]=mh
                    a0=(ntpos>>24)&15
                    a1=(ntpos>>40)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>12)&15
                    a4=(ntpos>>28)&15
                    tc=TRANS[cell]
                    mh=vals[16]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[4]+nv; nvals[4]=nv; nvals[16]=mh
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>20)&15
                    a3=(npos>>24)&15
                    a4=(npos>>28)&15
                    mh=vals[18]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[6]+nv; nvals[6]=nv; nvals[18]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>8)&15
                    a3=(ntpos>>24)&15
                    a4=(ntpos>>40)&15
                    tc=TRANS[cell]
                    mh=vals[21]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[9]+nv; nvals[9]=nv; nvals[21]=mh
                elif t==7:
                    md=MT[7][blank]-MT[7][cell]
                    a0=(npos>>24)&15
                    a1=(npos>>28)&15
                    a2=(npos>>32)&15
                    a3=(npos>>36)&15
                    a4=(npos>>40)&15
                    mh=vals[13]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[1]+nv; nvals[1]=nv; nvals[13]=mh
                    a0=(ntpos>>24)&15
                    a1=(ntpos>>40)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>12)&15
                    a4=(ntpos>>28)&15
                    tc=TRANS[cell]
                    mh=vals[16]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[4]+nv; nvals[4]=nv; nvals[16]=mh
                    a0=(npos>>4)&15
                    a1=(npos>>8)&15
                    a2=(npos>>20)&15
                    a3=(npos>>24)&15
                    a4=(npos>>28)&15
                    mh=vals[18]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[6]+nv; nvals[6]=nv; nvals[18]=mh
                    a0=(ntpos>>12)&15
                    a1=(ntpos>>28)&15
                    a2=(ntpos>>44)&15
                    a3=(ntpos>>16)&15
                    a4=(ntpos>>32)&15
                    tc=TRANS[cell]
                    mh=vals[23]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[11]+nv; nvals[11]=nv; nvals[23]=mh
                elif t==8:
                    md=MT[8][blank]-MT[8][cell]
                    a0=(npos>>24)&15
                    a1=(npos>>28)&15
                    a2=(npos>>32)&15
                    a3=(npos>>36)&15
                    a4=(npos>>40)&15
                    mh=vals[13]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[1]+nv; nvals[1]=nv; nvals[13]=mh
                    a0=(ntpos>>44)&15
                    a1=(ntpos>>60)&15
                    a2=(ntpos>>16)&15
                    a3=(ntpos>>32)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[17]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[5]+nv; nvals[5]=nv; nvals[17]=mh
                    a0=(npos>>12)&15
                    a1=(npos>>16)&15
                    a2=(npos>>32)&15
                    a3=(npos>>48)&15
                    a4=(npos>>60)&15
                    mh=vals[19]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[7]+nv; nvals[7]=nv; nvals[19]=mh
                    a0=(ntpos>>12)&15
                    a1=(ntpos>>28)&15
                    a2=(ntpos>>44)&15
                    a3=(ntpos>>16)&15
                    a4=(ntpos>>32)&15
                    tc=TRANS[cell]
                    mh=vals[23]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[11]+nv; nvals[11]=nv; nvals[23]=mh
                elif t==9:
                    md=MT[9][blank]-MT[9][cell]
                    a0=(npos>>24)&15
                    a1=(npos>>28)&15
                    a2=(npos>>32)&15
                    a3=(npos>>36)&15
                    a4=(npos>>40)&15
                    mh=vals[13]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[1]+nv; nvals[1]=nv; nvals[13]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>36)&15
                    a3=(ntpos>>52)&15
                    a4=(ntpos>>8)&15
                    tc=TRANS[cell]
                    mh=vals[15]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[3]+nv; nvals[3]=nv; nvals[15]=mh
                    a0=(npos>>36)&15
                    a1=(npos>>40)&15
                    a2=(npos>>44)&15
                    a3=(npos>>52)&15
                    a4=(npos>>56)&15
                    mh=vals[20]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[8]+nv; nvals[8]=nv; nvals[20]=mh
                    a0=(ntpos>>36)&15
                    a1=(ntpos>>52)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>60)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[22]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[10]+nv; nvals[10]=nv; nvals[22]=mh
                elif t==10:
                    md=MT[10][blank]-MT[10][cell]
                    a0=(npos>>24)&15
                    a1=(npos>>28)&15
                    a2=(npos>>32)&15
                    a3=(npos>>36)&15
                    a4=(npos>>40)&15
                    mh=vals[13]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[1]+nv; nvals[1]=nv; nvals[13]=mh
                    a0=(ntpos>>24)&15
                    a1=(ntpos>>40)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>12)&15
                    a4=(ntpos>>28)&15
                    tc=TRANS[cell]
                    mh=vals[16]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[4]+nv; nvals[4]=nv; nvals[16]=mh
                    a0=(npos>>36)&15
                    a1=(npos>>40)&15
                    a2=(npos>>44)&15
                    a3=(npos>>52)&15
                    a4=(npos>>56)&15
                    mh=vals[20]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[8]+nv; nvals[8]=nv; nvals[20]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>8)&15
                    a3=(ntpos>>24)&15
                    a4=(ntpos>>40)&15
                    tc=TRANS[cell]
                    mh=vals[21]+md; nv=T3[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[9]+nv; nvals[9]=nv; nvals[21]=mh
                elif t==11:
                    md=MT[11][blank]-MT[11][cell]
                    a0=(npos>>44)&15
                    a1=(npos>>48)&15
                    a2=(npos>>52)&15
                    a3=(npos>>56)&15
                    a4=(npos>>60)&15
                    mh=vals[14]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[2]+nv; nvals[2]=nv; nvals[14]=mh
                    a0=(ntpos>>44)&15
                    a1=(ntpos>>60)&15
                    a2=(ntpos>>16)&15
                    a3=(ntpos>>32)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[17]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[5]+nv; nvals[5]=nv; nvals[17]=mh
                    a0=(npos>>36)&15
                    a1=(npos>>40)&15
                    a2=(npos>>44)&15
                    a3=(npos>>52)&15
                    a4=(npos>>56)&15
                    mh=vals[20]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[8]+nv; nvals[8]=nv; nvals[20]=mh
                    a0=(ntpos>>12)&15
                    a1=(ntpos>>28)&15
                    a2=(ntpos>>44)&15
                    a3=(ntpos>>16)&15
                    a4=(ntpos>>32)&15
                    tc=TRANS[cell]
                    mh=vals[23]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[11]+nv; nvals[11]=nv; nvals[23]=mh
                elif t==12:
                    md=MT[12][blank]-MT[12][cell]
                    a0=(npos>>44)&15
                    a1=(npos>>48)&15
                    a2=(npos>>52)&15
                    a3=(npos>>56)&15
                    a4=(npos>>60)&15
                    mh=vals[14]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[2]+nv; nvals[2]=nv; nvals[14]=mh
                    a0=(ntpos>>44)&15
                    a1=(ntpos>>60)&15
                    a2=(ntpos>>16)&15
                    a3=(ntpos>>32)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[17]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[5]+nv; nvals[5]=nv; nvals[17]=mh
                    a0=(npos>>12)&15
                    a1=(npos>>16)&15
                    a2=(npos>>32)&15
                    a3=(npos>>48)&15
                    a4=(npos>>60)&15
                    mh=vals[19]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[7]+nv; nvals[7]=nv; nvals[19]=mh
                    a0=(ntpos>>36)&15
                    a1=(ntpos>>52)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>60)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[22]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[10]+nv; nvals[10]=nv; nvals[22]=mh
                elif t==13:
                    md=MT[13][blank]-MT[13][cell]
                    a0=(npos>>44)&15
                    a1=(npos>>48)&15
                    a2=(npos>>52)&15
                    a3=(npos>>56)&15
                    a4=(npos>>60)&15
                    mh=vals[14]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[2]+nv; nvals[2]=nv; nvals[14]=mh
                    a0=(ntpos>>4)&15
                    a1=(ntpos>>20)&15
                    a2=(ntpos>>36)&15
                    a3=(ntpos>>52)&15
                    a4=(ntpos>>8)&15
                    tc=TRANS[cell]
                    mh=vals[15]+md; nv=T0[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[3]+nv; nvals[3]=nv; nvals[15]=mh
                    a0=(npos>>36)&15
                    a1=(npos>>40)&15
                    a2=(npos>>44)&15
                    a3=(npos>>52)&15
                    a4=(npos>>56)&15
                    mh=vals[20]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[8]+nv; nvals[8]=nv; nvals[20]=mh
                    a0=(ntpos>>36)&15
                    a1=(ntpos>>52)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>60)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[22]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[10]+nv; nvals[10]=nv; nvals[22]=mh
                elif t==14:
                    md=MT[14][blank]-MT[14][cell]
                    a0=(npos>>44)&15
                    a1=(npos>>48)&15
                    a2=(npos>>52)&15
                    a3=(npos>>56)&15
                    a4=(npos>>60)&15
                    mh=vals[14]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[2]+nv; nvals[2]=nv; nvals[14]=mh
                    a0=(ntpos>>24)&15
                    a1=(ntpos>>40)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>12)&15
                    a4=(ntpos>>28)&15
                    tc=TRANS[cell]
                    mh=vals[16]+md; nv=T1[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[4]+nv; nvals[4]=nv; nvals[16]=mh
                    a0=(npos>>36)&15
                    a1=(npos>>40)&15
                    a2=(npos>>44)&15
                    a3=(npos>>52)&15
                    a4=(npos>>56)&15
                    mh=vals[20]+md; nv=T5[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[8]+nv; nvals[8]=nv; nvals[20]=mh
                    a0=(ntpos>>36)&15
                    a1=(ntpos>>52)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>60)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[22]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[10]+nv; nvals[10]=nv; nvals[22]=mh
                elif t==15:
                    md=MT[15][blank]-MT[15][cell]
                    a0=(npos>>44)&15
                    a1=(npos>>48)&15
                    a2=(npos>>52)&15
                    a3=(npos>>56)&15
                    a4=(npos>>60)&15
                    mh=vals[14]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph0=ph0-vals[2]+nv; nvals[2]=nv; nvals[14]=mh
                    a0=(ntpos>>44)&15
                    a1=(ntpos>>60)&15
                    a2=(ntpos>>16)&15
                    a3=(ntpos>>32)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[17]+md; nv=T2[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph1=ph1-vals[5]+nv; nvals[5]=nv; nvals[17]=mh
                    a0=(npos>>12)&15
                    a1=(npos>>16)&15
                    a2=(npos>>32)&15
                    a3=(npos>>48)&15
                    a4=(npos>>60)&15
                    mh=vals[19]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(cell-(a0<cell)-(a1<cell)-(a2<cell)-(a3<cell)-(a4<cell))]+mh
                    nph2=ph2-vals[7]+nv; nvals[7]=nv; nvals[19]=mh
                    a0=(ntpos>>36)&15
                    a1=(ntpos>>52)&15
                    a2=(ntpos>>56)&15
                    a3=(ntpos>>60)&15
                    a4=(ntpos>>48)&15
                    tc=TRANS[cell]
                    mh=vals[22]+md; nv=T4[P[a0<<8|a1<<4|a2]+(a3-(a0<a3)-(a1<a3)-(a2<a3))*132+(a4-(a0<a4)-(a1<a4)-(a2<a4)-(a3<a4))*11+(tc-(a0<tc)-(a1<tc)-(a2<tc)-(a3<tc)-(a4<tc))]+mh
                    nph3=ph3-vals[10]+nv; nvals[10]=nv; nvals[22]=mh
                nh=nph0
                if nph1>nh: nh=nph1
                if nph2>nh: nh=nph2
                if nph3>nh: nh=nph3
                best[nbd]=[ng,npos,ntpos,nvals,blank]
                heappush(heap,((ng+nh)<<71)|((127-ng)<<64)|nbd)
        raise RuntimeError
    return solve


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.txt")
    with open(path, "rb") as fh:
        lines = fh.read().split()
    return [lzma.decompress(base64.b64decode(line)) for line in lines]


def main():
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        name = names[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        out_path = os.path.join("/output", name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None
    nums = list(map(int, data.split()))
    solve = make_solve(load_tables())
    answers = []
    # Each board is 4x4: 15 tiles plus the blank, read row-major.
    BOARD_CELLS = 16
    for i in range(0, len(nums) - (BOARD_CELLS - 1), BOARD_CELLS):
        answers.append(str(solve(nums[i:i + BOARD_CELLS])[0]))
    text = "\n".join(answers) + ("\n" if answers else "")
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
