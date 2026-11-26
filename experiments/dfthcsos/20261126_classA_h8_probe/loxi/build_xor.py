from recover_products import bits

def outer_products(columns):
    """Factor the mixed truth matrix, returning (high truth, low truth) pairs."""
    basis={}
    low=[]
    high=[]
    for col,vec in enumerate(columns):
        mask=0
        while vec:
            p=vec.bit_length()
            if p not in basis:
                j=len(high)
                basis[p]=(vec,1<<j)
                high.append(vec)
                low.append(0)
            row,tag=basis[p]
            vec ^= row
            mask ^= tag
        for j in bits(mask):
            low[j] |= 1<<col
    return list(zip(high,low,strict=True))