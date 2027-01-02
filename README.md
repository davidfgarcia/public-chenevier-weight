# Coefficient asymptotics for Chenevier's weight and related Jacobi-type weights

David Figueiras-Garcia. Preprint of 30 December 2026.

## The paper

For the weight ((arcsin x)/x)^q on (-1, 1), which for q = 1 arises in work of Chenevier, let Q_n be the monic orthogonal polynomials and d_n(q) = 1 - 2 Q_{n+1}(1)/Q_n(1). The paper proves that

```
d_n(q) = -1/(2n+1) + (q/n^2) (log n / pi^2 + C_lin) + O(n^-3 log^2 n)
```

uniformly for bounded real q, with an explicit constant C_lin = 0.0822525... At q = 1 the d_n are Verblunsky coefficients studied by Xu (arXiv:2609.10328), and this is the asymptotic formula that he conjectured.

The proof rests on a bound that holds for every Jacobi weight with exponents at least -1/2 multiplied by a positive factor that is analytic in the angle theta = arccos x. For all such weights the recurrence coefficients differ from those of the Jacobi weight by O(n^-3 log n). For the weights (1 - x)((arcsin x)/x)^q with q different from 0, the off-diagonal coefficients attain this order.

How the paper was produced, including the use of AI systems, is stated in the declaration at its end.

Lean 4 formalizations of Theorem 1, Theorem A, Lemmas 2 and 3, Propositions 8 and 10 and the expansion for general even factors are in [lean-chenevier-weight](https://github.com/davidfgarcia/lean-chenevier-weight).

## Files

| Path | What it is |
|---|---|
| `paper/chenevier-weight.pdf` | The paper, 17 pages |
| `paper/chenevier-weight.tex` | Its source |
| `numerics/endpoint_tests.py` | The script that regenerates Table 1 and every number quoted in Section 7 |
| `numerics/endpoint_tests_output.txt` | Output of the full run |
| `numerics/endpoint_tests_output_quick.txt` | Output of the quick run |

## Reproducing the numbers

The script needs Python 3 and numpy, nothing else.

```
cd numerics
python3 endpoint_tests.py            # full sizes, under a minute
python3 endpoint_tests.py --quick    # small sizes, a few seconds
```

The two output files were produced on x86-64 Linux, where numpy's long double has a 64-bit significand. The header of the script says which lines vary between machines. The script tests the statements of the paper numerically. It does not prove them.

## Building the paper

```
cd paper
pdflatex chenevier-weight
pdflatex chenevier-weight
pdflatex chenevier-weight
```

The bibliography is inside the TeX file, so no BibTeX run is needed.

## How to cite

D. Figueiras-Garcia, *Coefficient asymptotics for Chenevier's weight and related Jacobi-type weights*, preprint, Zenodo, 2027. https://doi.org/10.5281/zenodo.25826928

## Licence

- The paper, in `paper/`, is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
- The script and its output, in `numerics/`, are under the MIT licence. See `numerics/LICENSE`.
