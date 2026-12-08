"""Static four-window reader for the pinned DQI KMB. No circuit simulation."""
from collections import Counter
from pathlib import Path
import struct
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "../../submissions/20261201_public_elias_3340/notebook_output/submission.zip"
BLOCKS = [(18,115980236,115993319), (23,117323920,117336691), (30,122458098,122510109), (32,123233359,123245975)]
KMX_HEADER = 54_145
COLS = ((), (7,), (5,6), (2,3,4))
NAMES = {0:"NEG",1:"POP",16:"Z",17:"X",18:"R",32:"CZ",33:"CX",34:"SWAP",48:"CCZ",49:"CCX",50:"CSWAP",64:"STORE",65:"STORE1",66:"INVERT",80:"HMR",129:"PUSH"}

def skip(f,n):
    while n:
        chunk=f.read(min(n,2**20))
        if not chunk: raise EOFError()
        n-=len(chunk)

def extract():
    starts = [a-100000 for _,a,_ in BLOCKS]
    ends = [b+1000 for _,_,b in BLOCKS]
    arity = (np.arange(256) & 48) >> 4
    match = {c:arity==a for a,cs in enumerate(COLS) for c in cs}
    match[8] = np.arange(256)&64 != 0
    match[9] = np.arange(256)&128 != 0
    with zipfile.ZipFile(ARCHIVE) as archive, archive.open("dqi.kmb") as f:
        assert archive.getinfo("dqi.kmb").file_size == 1014609960
        f.read(104)
        data=[{} for _ in starts]
        while p:=f.read(16):
            kind,size=struct.unpack("<QQ",p)
            if kind==1:
                assert size==132046043
                pos=0
                codes=[]
                before=[]
                counts=[]
                hist=np.zeros(256,dtype=np.int64)
                for start,end in zip(starts,ends):
                    gap=start-KMX_HEADER-pos
                    while gap:
                        take=min(gap,1<<20)
                        hist += np.bincount(np.frombuffer(f.read(take),dtype=np.uint8),minlength=256)
                        gap-=take
                    before.append(hist.copy())
                    raw=f.read(end-start)
                    codes.append(raw)
                    cnt=np.bincount(np.frombuffer(raw,dtype=np.uint8),minlength=256)
                    counts.append(cnt)
                    hist+=cnt
                    pos=end-KMX_HEADER
                skip(f,size-pos)
            elif kind in match:
                pos=0
                for d,bc,ct in zip(data,before,counts):
                    start=4*int(bc[match[kind]].sum())
                    take=4*int(ct[match[kind]].sum())
                    skip(f,start-pos)
                    d[kind]=iter(struct.unpack(f"<{take//4}I",f.read(take)))
                    pos=start+take
                skip(f,size-pos)
                if kind==9:break
            else:skip(f,size)
        for (block,entry,_),start,raw,d in zip(BLOCKS,starts,codes,data):
            ops=[]
            for i,o in enumerate(raw,start):
                qs=tuple(next(d[c]) for c in COLS[(o&48)>>4])
                bit=next(d[8]) if o&64 else None
                cond=next(d[9]) if o&128 else None
                op=NAMES.get(o if o==129 else o&127,str(o))
                ops.append((i,op,qs,bit,cond))
            assert ops[entry-start][1]=="PUSH"
            yield block,ops
