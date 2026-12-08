# Whole-root arithmetic and the forward thermometer

The pinned parent is `artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx`, SHA-256 `9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d`. The forward thermometer prefix has a tight **18-product** bound. The complete four-digit radix-4 trial circuit and two direct inverse squarers give the following counts. AND means an independent nonlinear product in an XOR/AND straight-line circuit with free affine operations and unbounded storage. These counts precede physical allocation and phase cleanup.

| Arithmetic value map | Ordinary words | Including exceptional word | Pinned cost per shot |
| --- | ---: | ---: | ---: |
| Forward, four radix-4 digits with parallel trials | 173 | 174 | 44 |
| Inverse, symmetric square with singleton bit groups | 64 | 67 | 43.5 |
| Inverse, one 3-input lookup and four singleton groups | 59 | 62 | 43.5 |

## Forward thermometer

At the entrance fix x0=1, x1=x21=0 and allow x2 through x20 to vary independently. All 524,288 assignments are legal competition inputs. At the cut before physical line 227, q31 equals one at the single assignment x2=…=x20=0. On this cube its positive-polarity polynomial is ∏(1+xj), j=2…20, of degree 19. The nine pairs of guarded CX/X toggles surrounding diagonal phase corrections cancel on every transcript. The original prefix uses 18 unconditional CCXs and reaches this predicate.

To bound an alternative on a fixed transcript, treat each AND result as a temporary symbol. Start with the affine output polynomial, of degree at most one in all current inputs and AND symbols. Substitute gates backwards. Because Boolean monomials are square-free, replacing the newest symbol by the product of two affine forms can increase degree by at most one. Consequently 17 products give degree at most 18. This proves the 18-gate minimum at the pinned output interface. Computing only a compressed exponent code at a different interface is a separate problem.

## Complete inverse as a symmetric square

Let t be the upper eight result bits, m the lower ten, b=t mod 2 and h=floor(t/2). The ordinary integer radicand is

```text
N = m + (511 − 2h)² − 1024b .
```

Compute modulo 2¹⁸, then XOR output bit 16 into bit 17 to recover the encoded input u. Split h into groups. For group G form the integer uG=Σ 2^(i+1) h_i, so 511−2h = 511−Σ uG. The contribution unique to G is uG²−1022uG. For fixed integer offset zG, implement the bits of that contribution plus zG as Boolean lookup tables and subtract zG from the global constant. Every cross-group bit pair i,j contributes h_i h_j to column i+j+3. Together with the m bits, (1+b) in column 10 and a constant offset of −1024, this gives one column heap for all 18 output bits.

The 59-product case groups the bits [0,1,3], [2], [4], [5], [6] with respective offsets −2048, 8192, 32768, 65536, 0. The lookup uses four products, and 18 more generate cross-group pairs. Each three-bit full compressor uses the identity majority(a,b,c)=b XOR ((a XOR b) AND (b XOR c)). The suffix uses 33 such products and four half-compressor products. Constant folding, reuse of affine-equivalent ANDs, and an output-dependency pass are part of the generator. The singleton version uses all 21 pairs, 34 full and nine half compressors. The 59 count is a construction; lower counts for different square architectures remain open.

The unique physical exception is x=2. Its stage-entry word is u=0x08000 and its canonical forward result is (t,m)=(181,7). Ordinary b=1 implies m≥1+2t. The Boolean predicate b·t7·(1+m8)·(1+m9) therefore separates this exceptional word on the supplied care set. Three ANDs compute it and its affine fanout XORs 0x32800 into the encoded answer.

## Complete forward radix-4 trial circuit

Undo the high-bit input encoding. The ordinary leading two bits determine initial root 1 and the initial remainder. Consume the remaining 16 input bits four at a time. For trial argument U=16r+next_nibble and previous root R, the three thresholds for the next base-four digit are 8R+1, 16R+4 and 24R+9. Subtract each of the three, use their monotone comparison bits to select the remainder, and append the two digit bits to R. This construction computes both digits without exposing the incumbent's binary intermediate root cut.

Across the four iterations there are 9 live products forming third thresholds, 76 in trial subtractors, and 72 selecting the remainders. Converting the final nonnegative remainder to m costs another 16. The ordinary forward total is 173. On the exceptional input, the ordinary initialization yields 0x087bf. One AND identifies its otherwise absent zero high pair and an affine fanout corrects this output to 0x2d407. Alternative redundant representations and serial two-digit selection remain open.

## Verification

`../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/root_arithmetic.py` exited 0. The script bit-slices the pinned forward section at zero-based [898,1819), asserting every basis-value operation is unconditionally enabled. It checks the exact canonical 18-bit outputs for all 196,608 ordinary entry words plus the exceptional input, and checks both full inverse networks return the original word on the same set. It separately counts 43 unconditional CCXs and one CCZ guarded by the fresh unconditioned HMR coin b2334 in the pinned inverse. The work produced no lower-cost KMX, official verification run, or leaderboard result.
