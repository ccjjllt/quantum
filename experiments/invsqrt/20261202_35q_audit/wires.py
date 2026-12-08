"""Inspect the last write, last reset and next use of every wire at representative peak cuts."""
from bisect import bisect_left
from audit import NAMES, rebase, run

WITNESS = [342,1707,6139,6556,9212,10097,10560,11759,12233,23917,33093,33889]

def main():
    from contextlib import redirect_stdout
    import sys
    with redirect_stdout(sys.stderr):
        _,rows,pcs=rebase()
    # With a fixed outcome tape all classical enables are input-independent.
    # Visiting on any one basis vector suffices for instruction provenance.
    writes=[[] for _ in range(36)]
    resets=[[] for _ in range(36)]
    uses=[[] for _ in range(36)]
    def visit(i,op,args,on,q,bits):
        if not on or op not in {"X","CX","CCX","SWAP","CSWAP","Z","CZ","CCZ","Z_POW","HMR"}:
            return
        operands=args[:1] if op in {"HMR","Z_POW"} else args
        for w in operands:
            uses[w].append(i)
        dst=(args[-2:] if op in {"SWAP","CSWAP"} else args[-1:] if op in {"X","CX","CCX"}
             else args[:1] if op=="HMR" else [])
        for w in dst:
            writes[w].append(i)
        if op=="HMR":
            resets[args[0]].append(i)
    run(rows,[1],lambda h,i:0,visit)
    def label(i):
        return f"{pcs[i]}@{i} {rows[i]}"
    print("section\tparent_PC\tported_PC\twire\tlast_enabled_value_write\tlast_enabled_HMR\tnext_enabled_use")
    for section,p in zip(NAMES,WITNESS):
        i=pcs.index(p)
        for w in range(36):
            initial="input" if w<22 else "initial zero"
            k=bisect_left(writes[w],i)
            m=bisect_left(resets[w],i)
            n=bisect_left(uses[w],i)
            print(section,p,i,f"q{w}",label(writes[w][k-1]) if k else initial,
                  label(resets[w][m-1]) if m else initial,
                  label(uses[w][n]) if n<len(uses[w]) else "end",sep="\t")

if __name__=="__main__":
    main()
