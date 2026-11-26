import numpy as np

def delta_at(words,batch,k):
    data=np.pad(words,((0,0),(0,(-words.shape[1])%batch)))
    start=k*batch
    cur=data[:,start:start+batch]
    return cur if not k else cur^data[:,start-batch:start]