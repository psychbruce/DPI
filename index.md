# DPI

🛸 The Directed Prediction Index (DPI).

The *Directed Prediction Index* (DPI) is a causal discovery method for
observational data designed to quantify the *relative endogeneity* of
outcome (*Y*) versus predictor (*X*) variables in regression models.

⚠️ *Please use version ≥ 2025.11 for correct functionality* (see
[Changelog](https://psychbruce.github.io/DPI/news/index.html#dpi-202511)).

![](https://psychbruce.github.io/img/CC-BY-NC-SA.jpg)

## Author

Bruce H. W. S. Bao 包寒吴霜

📬 <baohws@foxmail.com>

📋 [psychbruce.github.io](https://psychbruce.github.io)

## Citation

- Bao, H. W. S. (2025). *DPI: The Directed Prediction Index for causal
  direction inference from observational data*.
  <https://doi.org/10.32614/CRAN.package.DPI>
- Bao, H. W. S. (in preparation). *The Directed Prediction Index (DPI):
  Causal direction inference from relative endogeneity for multivariate
  data*. (Manuscript in preparation)

## Installation

``` r

## Method 1: Install from CRAN
install.packages("DPI")

## Method 2: Install from GitHub
install.packages("devtools")
devtools::install_github("psychbruce/DPI", force=TRUE)
```

## Algorithm Details

Define $`\text{DPI} \in (-1, 1)`$ as
$`\text{RelativeEndogeneity} \in (-1, 1)`$ restricted by
$`\text{NormalizedPenalty} \in (0, 1)`$ of the $`X \rightarrow Y`$
relationship:

``` math
\begin{aligned}
\text{DPI}_{X \rightarrow Y}
& = \text{RelativeEndogeneity}_{X \rightarrow Y} \cdot \text{NormalizedPenalty}_{X \rightarrow Y} \\
& = \text{Delta}(R^2) \cdot \text{Sigmoid}(\frac{p}{\alpha}) \\
& = \left( R_{Y \sim X + Covs}^2 - R_{X \sim Y + Covs}^2 \right) \cdot \left( 1 - \tanh \frac{p_{XY|Covs}}{2\alpha} \right) \\
& \in (-1, 1)
\end{aligned}
```

In econometrics and broader social sciences, an *exogenous* variable is
assumed to have a directed (causal or quasi-causal) influence on an
*endogenous* variable ($`ExoVar \rightarrow EndoVar`$). By quantifying
the *relative endogeneity* of outcome versus predictor variables in
multiple linear regression models, the DPI can suggest a plausible
(admissible) causal ($`\text{DPI}_{X \rightarrow Y} > 0`$ is a
*necessary but insufficient* condition of $`X \rightarrow Y`$) after
controlling for possible confounders and simulated random covariates.

### Conceptualization and Computation

All steps have been compiled into
[`DPI()`](https://psychbruce.github.io/DPI/reference/DPI.md) and
[`DPI_curve()`](https://psychbruce.github.io/DPI/reference/DPI_curve.md).
See their help pages for usage and illustrative examples. Below are
conceptual rationales and mathematical explanations.

#### Step 1: Relative Endogeneity for Plausible Causal Direction

Define $`\text{Direction}_{X \rightarrow Y}`$ as ***relative
endogeneity*** of $`Y`$ vs. $`X`$ in a given variable set involving all
possible confounders $`Covs`$:

``` math
\begin{aligned}
\text{Direction}_{X \rightarrow Y} & = \text{Endogeneity}(Y) - \text{Endogeneity}(X) \\
& = R_{Y \sim X + Covs}^2 - R_{X \sim Y + Covs}^2 \\
& = \text{Delta}(R^2) \\
& \in (-1, 1)
\end{aligned}
```

The $`\text{Delta}(R^2)`$*endogeneity score* aims to test whether $`Y`$
(outcome), compared to $`X`$ (predictor), can be *more strongly
predicted* by all $`m`$ observable control variables (included in a
given sample) and $`k`$ unobservable random covariates (randomly
generated in simulation samples, as specified by `k.cov` in the
[`DPI()`](https://psychbruce.github.io/DPI/reference/DPI.md) function).
A higher $`R^2`$ indicates *higher endogeneity* in a set of variables.

As an ideal property, the $`\text{Delta}(R^2)`$ can also ensure the
resulting Directed Acyclic Graph (DAG) structure to be both *directed*
and *acyclic*, since each direction (edge) has been constrained to go
from a lower-*R*² variable (node) to a higher-*R*² variable (node)
within a specific set of variables. Therefore, it would be impossible to
observe any cyclic relationship in the DPI framework.

#### Step 2: Normalized Penalty for Insignificant Partial Correlation

Define $`\text{Sigmoid}(\frac{p}{\alpha})`$ as ***normalized penalty***
for insignificant partial relationship between $`X`$ and $`Y`$ when
controlling for all confounders $`Covs`$:

``` math
\begin{aligned}
\text{Sigmoid}(\frac{p}{\alpha}) & = 2 \left[ 1 - \text{sigmoid}(\frac{p_{XY|Covs}}{\alpha}) \right] \\
& = 1 - \tanh \frac{p_{XY|Covs}}{2\alpha} \\
& \in (0, 1)
\end{aligned}
```

The $`\text{Sigmoid}(\frac{p}{\alpha})`$*penalty score* aims to penalize
insignificant ($`p > \alpha`$) partial relationship between $`X`$ and
$`Y`$. Partial correlation $`r_{partial}`$ always has the equivalent
$`t`$ test and the same $`p`$ value as partial regression coefficient
$`\beta_{partial}`$ between $`Y`$ and $`X`$. A higher
$`\text{Sigmoid}(\frac{p}{\alpha})`$ indicates a more likely (less
spurious) partial relationship when controlling for all possible
confounders. Be careful that it does not suggest the strength or effect
size of relationships. It is used mainly for penalizing insignificant
partial relationships.

To control for false positive rates, users can set a lower $`\alpha`$
level (see `alpha` in
[`DPI()`](https://psychbruce.github.io/DPI/reference/DPI.md) and related
functions) and/or use Bonferroni correction for multiple pairwise tests
(see `bonf` in
[`DPI()`](https://psychbruce.github.io/DPI/reference/DPI.md) and related
functions).

Notes on transformation among $`\tanh(x)`$, $`\text{sigmoid}(x)`$, and
$`\text{Sigmoid}(\frac{p}{\alpha})`$:

``` math
\begin{aligned}
\tanh(x) & = \frac{e^x - e^{-x}}{e^x + e^{-x}} \\
& = 1 - \frac{2}{1 + e^{2x}} \\
& = \frac{2}{1 + e^{-2x}} - 1 \\
& = 2 \cdot \text{sigmoid}(2x) - 1, & \in (-1, 1) \\
\text{sigmoid}(x) & = \frac{1}{1 + e^{-x}} \\
& = \frac{1}{2} \left[ \tanh(\frac{x}{2}) + 1 \right], & \in (0, 1) \\
\text{Sigmoid}(\frac{p}{\alpha}) & = 2 \left[ 1 - \text{sigmoid}(\frac{p}{\alpha}) \right] \\
& = 1 - \tanh \frac{p}{2\alpha}. & \in (0, 1)
\end{aligned}
```

[Wagenmakers (2022)](https://doi.org/10.31234/osf.io/egydq) also
proposed a simple and useful algorithm to compute *approximate (pseudo)
Bayes Factors* from *p* values and sample sizes (see transformation
rules below).

``` math
\text{PseudoBF}_{10}(p, n) =
\left\{
\begin{aligned}
& \frac{1}{3 p \sqrt n} && \text{if} && 0 < p \le 0.10 \\
& \frac{1}{\tfrac{4}{3} p^{2/3} \sqrt n} && \text{if} && 0.10 < p \le 0.50 \\
& \frac{1}{p^{1/4} \sqrt{n}} && \text{if} && 0.50 < p \le 1
\end{aligned}
\right.
```

Below we show that normalized penalty scores
$`\text{Sigmoid}(\frac{p}{\alpha})`$ and normalized log pseudo Bayes
Factors $`\text{sigmoid}(\log(\text{PseudoBF}_{10}))`$ have comparable
effects in penalizing insignificant *p* values. However,
$`\text{Sigmoid}(\frac{p}{\alpha})`$ indeed makes stronger penalties for
*p* values when $`p > \alpha`$ by restricting the penalty scores closer
to 0, and it also makes straightforward both the specification of a more
conservative α level and the Bonferroni correction of *p* values for
multiple pairwise DPI tests.

##### Table. Transformation from *p* values to normalized penalty scores and pseudo Bayes Factors.

[TABLE]

#### Step 3: Data Simulation

**(1) Main analysis using
[`DPI()`](https://psychbruce.github.io/DPI/reference/DPI.md)**: Simulate
`n.sim` random samples, with `k.cov` (unobservable) random covariate(s)
in each simulated sample, to test the statistical significance of DPI.

**(2) Robustness check using
[`DPI_curve()`](https://psychbruce.github.io/DPI/reference/DPI_curve.md)**:
Run a series of DPI simulation analyses respectively with `1`~`k.covs`
(usually 1~10) random covariates, producing a curve of DPIs (estimates
and 95% CI; usually getting closer to 0 as `k.covs` increases) that can
indicate its sensitivity in identifying the directed prediction (i.e.,
*How many random covariates can DPIs survive to remain significant?*).

**(3) Causal discovery using
[`DPI_dag()`](https://psychbruce.github.io/DPI/reference/DPI_dag.md)**:
Directed acyclic graphs (DAGs) via the DPI exploratory analysis for all
significant partial correlations.

## Other Functions

This package also includes other functions helpful for exploring
variable relationships and performing simulation studies.

- Network analysis functions

  - [`cor_net()`](https://psychbruce.github.io/DPI/reference/cor_net.md):
    Correlation and partial correlation networks.

  - [`BNs_dag()`](https://psychbruce.github.io/DPI/reference/BNs_dag.md):
    Directed acyclic graphs (DAGs) via Bayesian networks (BNs).

- Data simulation functions

  - [`sim_data()`](https://psychbruce.github.io/DPI/reference/sim_data.md):
    Simulate data from a multivariate normal distribution.

  - [`sim_data_exp()`](https://psychbruce.github.io/DPI/reference/sim_data_exp.md):
    Simulate experiment-like data with *independent* binary Xs.

- Miscellaneous functions

  - [`cor_matrix()`](https://psychbruce.github.io/DPI/reference/cor_matrix.md):
    Produce a symmetric correlation matrix from values.

  - [`p_to_bf()`](https://psychbruce.github.io/DPI/reference/p_to_bf.md):
    Convert *p* values to pseudo Bayes Factors
    ($`\text{PseudoBF}_{10}`$).
