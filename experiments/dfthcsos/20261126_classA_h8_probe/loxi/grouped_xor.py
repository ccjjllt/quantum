

def kernel(columns):
    basis={}
    out=[]
    for i,v in enumerate(columns):
        mask=1<<i
        while v and v.bit_length() in basis:
            r,m=basis[v.bit_length()]
            v^=r
            mask^=m
        if v:
            basis[v.bit_length()]=v,mask
        else:
            out.append(mask)
    return out