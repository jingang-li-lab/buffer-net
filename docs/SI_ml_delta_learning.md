# Supplementary Notes: machine learning and delta learning of buffer performance

Code: `buffer_ml/ml.py` and `buffer_ml/equilibrium.py` (Note A); `buffer_ml/candidates.py`, `buffer_ml/simulation.py` and
`buffer_ml/delta_learning.py` (Note B). Run everything with `uv run main.py`.
Software: Python with RDKit 2026.03.3, XGBoost 3.2.0, scikit-learn 1.9.0, SciPy 1.17.1, SHAP 0.52.0.
Equations are labelled (SA·) and (SB·) so that they do not collide with the numbering of the existing Notes.

---

## Supplementary Note A: Structure-based prediction of buffer thermodynamics with XGBoost and the equilibrium CO2 capacity.

The machine-learning step maps the molecular structure of a buffer to the two thermodynamic quantities
that control its behaviour in a K2CO3 solution: the acid dissociation constant at 25 °C (pKa) and the
standard enthalpy of dissociation (ΔH°). The CO2 capacity is not learned directly. It follows from the
predicted (pKa, ΔH°) through the chemical-equilibrium model below, so every prediction obeys the same
mass balances and the same charge balance.

**Dataset.** The database contains 145 buffers (data/buffer_database_source.pptx, transcribed to
data/buffer_database.csv). Each buffer has a SMILES string checked against PubChem, a pKa at 25 °C
(range 1.02–12.35), a ΔH° (−22.4 to 60.1 kJ mol⁻¹) and a ΔCp° (missing for 5 buffers).

**Molecular representation.** Each molecule is encoded as an unfolded Morgan count fingerprint (RDKit
`GetSparseCountFingerprint`, radius 2). Every column counts one atom-centred substructure of radius 0, 1
or 2. Substructures found in fewer than 5 of the 145 molecules are discarded, which leaves 107 features.
Each feature is min–max scaled over the 145 buffers:

$$x'_{ij}=\frac{x_{ij}-\min_i x_{ij}}{\max_i x_{ij}-\min_i x_{ij}} \tag{SA1}$$

where $x_{ij}$ is the count of substructure $j$ in buffer $i$. No feature has zero range after the
frequency filter; if one did, the code would set that column to 0. Thermodynamic descriptors are not
used as inputs.

**Data split.** The buffers are randomly split 80:20 (scikit-learn `train_test_split`, `random_state = 11`)
into 116 training buffers and 29 test buffers. All metrics below are reported on the 29 test buffers.

**Model.** A single `XGBRegressor` is fitted to the two-column target $\mathbf{y}_i=(\mathrm{p}K_{a,i},\,\Delta H^\circ_i)$.
XGBoost builds a separate tree ensemble for each output. For each output it minimises the regularised
squared error

$$\mathcal{L}=\sum_{i\in\text{train}}\big(y_i-\hat y_i\big)^2+\sum_{k=1}^{K}\Big(\gamma T_k+\tfrac12\lambda\lVert w_k\rVert^2\Big),\qquad \hat y_i=\sum_{k=1}^{K}f_k(\mathbf{x}'_i) \tag{SA2}$$

where $f_k$ is the $k$-th regression tree, $T_k$ is its number of leaves and $w_k$ holds its leaf weights.
The hyperparameters, taken from the model comparison of the previous ML version, are:

| Hyperparameter | Value |
|---|---|
| n_estimators ($K$) | 100 |
| max_depth | 7 |
| learning_rate (shrinkage η) | 0.1 |
| reg_lambda (λ) | 10.0 |
| random_state | 42 |
| objective | squared error (`reg:squarederror`) |
| all others (γ = 0, reg_alpha = 0, min_child_weight = 1, subsample = 1, colsample_* = 1, tree_method = hist) | XGBoost 3.2.0 defaults |

**Buffer charge type.** Let $z_a$ be the charge of the acid form HA; the base A then carries $z_a-1$.
$z_a$ follows from the structure and is not predicted:

$$z_a=\mathbb{1}[\text{ionising atom is N}]-n_{\text{other acidic OH}} \tag{SA3}$$

Here the ionising atom is the atom whose deprotonation corresponds to the tabulated pKa (`data.ionization_site`).
$n_{\text{other acidic OH}}$ counts the other acidic O–H groups (SMARTS `[C,S,P](=O)[OX2H1]`). This gives
amines BH⁺/B ($z_a=+1$), amino acids and Good's buffers ±/− ($z_a=0$), carboxylic acids HA/A⁻ ($z_a=0$),
and so on. Among the 145 buffers, 57 have $z_a=+1$, 75 have 0, 11 have −1, 2 have −2 and 1 has −3.

**Temperature dependence of equilibrium constants.** Every constant is extrapolated from 25 °C by the
Clarke–Glew form with a constant ΔCp° (same form as Eq. S1):

$$\ln K(T)=-\mathrm{p}K\ln10-\frac{\Delta H^\circ}{R}\Big(\frac1T-\frac1{T_r}\Big)+\frac{\Delta C_p^\circ}{R}\Big(\frac{T_r}{T}-1+\ln\frac{T}{T_r}\Big) \tag{SA4}$$

where $R=8.314$ J mol⁻¹ K⁻¹ and $T_r=298.15$ K. The constants are:

| Equilibrium | pK (25 °C) | ΔH° (J mol⁻¹) | ΔCp° (J mol⁻¹ K⁻¹) |
|---|---|---|---|
| $K_1$: CO2(aq) + H2O ⇌ H⁺ + HCO3⁻ | 6.35 | 9 150 | −371 |
| $K_2$: HCO3⁻ ⇌ H⁺ + CO3²⁻ | 10.33 | 14 700 | −249 |
| $K_w$: H2O ⇌ H⁺ + OH⁻ | 14.0 | 55 840 | −224 |
| $K_b$: BH ⇌ H⁺ + B (buffer) | pKa | ΔH° | ΔCp° (database mean −54.8 when used for all buffers) |

The buffer ΔCp° is not predicted. In the capacity calculation every buffer uses the database mean,
$\overline{\Delta C_p^\circ}=-54.8$ J mol⁻¹ K⁻¹, which has a negligible effect between 25 and 60 °C.

**CO2 solubility.** The CO2 solubility follows a Henry's law of the Versteeg type:

$$[\mathrm{CO_2}]=K_H(T)\,P_{\mathrm{CO_2}},\qquad K_H(T)=\frac{101.325}{2.82\times10^{6}\,e^{-2044/T}}\ \ \mathrm{mol\,L^{-1}\,atm^{-1}} \tag{SA5}$$

**Speciation.** The solution contains 0.2 M K2CO3 and 0.6 M buffer ($C_K=0.2$ M, $C_B=0.6$ M) and is
treated as ideal, with concentrations in place of activities. At a given $h=[\mathrm{H^+}]$:

$$[\mathrm{HCO_3^-}]=\frac{K_1[\mathrm{CO_2}]}{h},\qquad [\mathrm{CO_3^{2-}}]=\frac{K_2[\mathrm{HCO_3^-}]}{h} \tag{SA6}$$

$$[\mathrm B]=\frac{C_B}{1+h/K_b+[\mathrm{HCO_3^-}]/K_{R2}},\qquad [\mathrm{BH}]=\frac{[\mathrm B]\,h}{K_b},\qquad [\mathrm{RC}]=\frac{[\mathrm B][\mathrm{HCO_3^-}]}{K_{R2}} \tag{SA7}$$

where RC is the carbamate, formed by B + HCO3⁻ ⇌ RC + H2O. The constant is $K_{R2}=10^{-\mathrm pK_{R2}}$ with
$\mathrm pK_{R2}=-1.02$ (fitted on K2CO3–AMPD) and is independent of temperature. The same carbamate term is
applied to every buffer. Charges are BH: $z_a$, B: $z_a-1$, RC: $z_a-2$. The pH comes from the charge
balance

$$2C_K+h+z_a[\mathrm{BH}]+(z_a-1)[\mathrm B]+(z_a-2)[\mathrm{RC}]-\Big(\frac{K_w}{h}+[\mathrm{HCO_3^-}]+2[\mathrm{CO_3^{2-}}]\Big)=0 \tag{SA8}$$

which is solved for $\log_{10}h\in[-14,1]$ by Brent's method. The total dissolved carbon is

$$C_T(T,P)=[\mathrm{CO_2}]+[\mathrm{HCO_3^-}]+[\mathrm{CO_3^{2-}}]+[\mathrm{RC}] \tag{SA9}$$

**CO2 per cycle (ML output).** The CO2 per cycle is the difference between the rich solution
(absorption at 25 °C, 5 % CO2) and the lean solution (desorption at 60 °C, effective $P_{des}=0.010$ atm
fitted on K2CO3–AMPD):

$$Q_{cyc}=C_T(298.15\,\mathrm K,\,0.05\,\mathrm{atm})-C_T(333.15\,\mathrm K,\,0.010\,\mathrm{atm}) \tag{SA10}$$

$Q_{cyc}$ is computed both from the literature and from the predicted (pKa, ΔH°). As a check, AMPD gives
0.289 mol L⁻¹.

**Error metric.** The model predicts the vector $\mathbf y=(\mathrm pK_a,\Delta H^\circ)$, whose two
components have different units. Each component is therefore expressed in units of its standard deviation
over the 145 buffers ($s_{\mathrm pK_a}=2.57$, $s_{\Delta H}=16.8$ kJ mol⁻¹), and the RMSE is taken over
buffers and components together:

$$\mathrm{RMSE}=\sqrt{\frac{1}{2n}\sum_{i=1}^{n}\sum_{c\in\{\mathrm pK_a,\Delta H\}}\Big(\frac{\hat y_{i,c}-y_{i,c}}{s_c}\Big)^2} \tag{SA11}$$

The XGBoost model gives RMSE = 0.123 on the 116 training buffers and 0.344 on the 29 test buffers
(dimensionless; in units of the dataset SD).

**Interpretation.** SHAP values for pKa and ΔH° come from TreeSHAP (`shap.TreeExplainer`) on all 145 buffers.
The 32 substructures with the largest mean |SHAP| are drawn for each target (results/ml/xgboost/substructures/).

---

## Supplementary Note B: Delta learning of absorption and regeneration from the experimental data.

The equilibrium models give physically consistent predictions for all 145 buffers, but they are
idealised. Note A's model uses ideal solutions and a single carbamate constant. The regeneration model
below ignores carbamate and CO2 loss. The few measured buffers are therefore used to learn the
systematic discrepancy between model and experiment (Δ-learning; Kennedy–O'Hagan model discrepancy). They
are not used to retrain the structure model. Two objectives are corrected independently; for both,
larger is better:

- **Q**: equilibrium CO2 uptake (mol L⁻¹) of 0.2 M K2CO3 + 0.6 M buffer at 25 °C and 5 % CO2 (absorption);
- **D**: |dpH/dT| (K⁻¹) of the same solution, which drives the temperature-swing regeneration.

**Experimental data.** Eight buffers were measured. Q is the plateau of the measured absorption curve
$q(t)$ (sheet "Capture capacity" of the supplementary xlsx). It is obtained from a Weibull fit, so that
slowly absorbing buffers whose curves have not levelled off (AMP, BTP) are not under-counted:

$$q(t)=q_\infty\Big[1-\exp\!\big(-(t/\tau_w)^{n}\big)\Big],\qquad Q_{meas}=q_\infty \tag{SB1}$$

$t$ is in min. The fit is bounded least squares (SciPy `curve_fit`, maxfev = 20 000) with start values
$(\max q,\ t_{1/2},\ 1.5)$, where $t_{1/2}$ is the first time with $q\ge\max q/2$, and bounds
$q_\infty\in[0.9\max q,\ 3\max q+0.05]$, $\tau_w\in[1,10^4]$ min, $n\in[0.5,4]$.

D is taken from sheet "|dpHdT|". The solution is titrated to pH 7.7 with HCl at 25 °C, the pH is
measured at 25 and 60 °C, and D = (pH₂₅ − pH₆₀)/35 K.

| Buffer | $Q_{meas}$ (mol L⁻¹) | $D_{meas}$ (10⁻² K⁻¹) |
|---|---|---|
| Gly-Gly | 0.045 | 1.491 |
| Tris | 0.413 | 2.154 |
| AMPSO | 0.164 | 1.614 |
| AMPD | 0.520 | 2.240 |
| AMP | 0.558 | 1.591 |
| BTP | 0.462 | 2.023 |
| Glycine | 0.131 | 1.532 |
| AEPD | 0.494 | 1.957 |

**Candidates.** The candidates are exactly the 145 buffers of Note A, with literature pKa, ΔH° and ΔCp°.
Seven of the measured buffers are among them, which leaves 138 untested candidates. BTP is not in the
database. It enters as a data point only and is never ranked. Its literature pKa is 9.10. Its ΔH° is
predicted by XGBoost: the hyperparameters of Note A, trained on all 145 buffers, as the mean of 20
bootstrap refits (resampled with replacement, NumPy `default_rng(0)`, `random_state` = replicate index),
which gives 37.6 kJ mol⁻¹. Its ΔCp° is the database mean in the Q model and 0 in the D model.

**Model for Q.** The absorption-end uptake uses the equilibrium model of Note A with ΔCp° = literature value
(database mean if missing). The 0.2 M of carbon already present as K2CO3 is subtracted:

$$m_Q=C_T(298.15\,\mathrm K,\,0.05\,\mathrm{atm})-0.2\ \mathrm{mol\,L^{-1}} \tag{SB2}$$

**Model for D.** The model follows the measurement protocol and includes activity corrections. The solution
(0.2 M K2CO3 + 0.6 M buffer) is first brought to pH 7.7 at 25 °C by adding HCl, which mimics the
CO2-loaded state. It is then heated in a closed vessel to 60 °C:

$$m_D=\frac{7.7-\mathrm{pH}(333.15\,\mathrm K)}{35\ \mathrm K} \tag{SB3}$$

Activity coefficients follow the B-dot (Truesdell–Jones/Helgeson) equation:

$$\log_{10}\gamma_i=-\frac{A z_i^2\sqrt I}{1+B\,\mathring a_i\sqrt I}+\dot B\,I\quad (z_i\neq0),\qquad \gamma_i=1\quad (z_i=0) \tag{SB4}$$

$\dot B=0.041$. The ion sizes $\mathring a$ (Å) are H⁺ 9.0, OH⁻ 3.5, HCO3⁻/CO3²⁻ 4.5 and buffer species 5.0.
$A$ and $B$ are computed from the dielectric constant (Malmberg–Maryott) and density (Thiesen) of water at
$t=T-273.15$ °C:

$$\varepsilon=87.740-0.40008t+9.398\times10^{-4}t^2-1.410\times10^{-6}t^3 \tag{SB5}$$

$$\rho=1-\frac{(t+288.9414)(t-3.9863)^2}{508929.2\,(t+68.12963)} \tag{SB6}$$

$$A=\frac{1.82483\times10^{6}\sqrt\rho}{(\varepsilon T)^{3/2}},\qquad B=\frac{50.2916\sqrt\rho}{(\varepsilon T)^{1/2}} \tag{SB7}$$

The carbonate and water constants use the PHREEQC analytic form
$\log_{10}K=a_1+a_2T+a_3/T+a_4\log_{10}T+a_5/T^2$:

| | $a_1$ | $a_2$ | $a_3$ | $a_4$ | $a_5$ |
|---|---|---|---|---|---|
| $K_w$ | −283.971 | −0.05069842 | 13323.0 | 102.24447 | −1119669.0 |
| $K_1$ | −356.3094 | −0.06091964 | 21834.37 | 126.8339 | −1684915.0 |
| $K_2$ | −107.8871 | −0.03252849 | 5151.79 | 38.92561 | −563713.9 |

The buffer constant uses Eq. SA4 with literature pKa, ΔH° and ΔCp° (missing ΔCp° set to 0). At given pH
($a_{H}=10^{-\mathrm{pH}}$), temperature and amount of added HCl $s$ (mol L⁻¹; negative $s$ = KOH):

$$[\mathrm{H^+}]=\frac{a_H}{\gamma_H},\quad [\mathrm{OH^-}]=\frac{K_w}{a_H\gamma_{OH}},\quad r_1=\frac{K_1}{a_H\gamma_{HCO_3}},\quad r_2=\frac{K_2\gamma_{HCO_3}}{a_H\gamma_{CO_3}} \tag{SB8}$$

$$[\mathrm{HCO_3^-}]=\frac{C_{carb}\,r_1}{1+r_1+r_1r_2},\quad [\mathrm{CO_3^{2-}}]=r_2[\mathrm{HCO_3^-}],\quad [\mathrm{HA}]=\frac{C_B}{1+K_b\gamma_{z_a}/(a_H\gamma_{z_a-1})},\quad [\mathrm A]=C_B-[\mathrm{HA}] \tag{SB9}$$

with $C_{carb}=0.2$ M, $[\mathrm{K^+}]=2C_{carb}+\max(-s,0)$ and $[\mathrm{Cl^-}]=\max(s,0)$. The ionic strength
$I=\tfrac12\sum_i c_iz_i^2$ over all ions is iterated to a self-consistent value (|ΔI| < 10⁻¹², starting from
$I=1$, at most 100 iterations). The net charge is

$$[\mathrm{K^+}]+[\mathrm{H^+}]-[\mathrm{OH^-}]-[\mathrm{Cl^-}]-[\mathrm{HCO_3^-}]-2[\mathrm{CO_3^{2-}}]+z_a[\mathrm{HA}]+(z_a-1)[\mathrm A]=0 \tag{SB10}$$

The calculation runs in two steps:

1. At 25 °C, Eq. SB10 is solved for $s$ with pH = 7.7 ($s\in[-10,10]$).
2. With $s$ and the total carbonate held fixed (closed system), Eq. SB10 is solved for the pH at 60 °C ($\mathrm{pH}\in[-1,15]$).

Both steps use Brent's method. Carbamate formation, CO2 loss to the headspace, second ionisable groups and
volume change are neglected.

**Statistical model.** For each objective $k\in\{Q,D\}$ and buffer $i$:

$$y_{k,i}=m_{k,i}+\delta_k(\mathbf x_i)+\varepsilon_{k,i},\qquad \varepsilon_{k,i}\sim\mathcal N(0,\sigma_{n,k}^2) \tag{SB11}$$

$$\delta_k(\mathbf x_i)=a_k+b_k\,(m_{k,i}-\bar m_k)+g_k(\mathbf z_i),\qquad a_k\sim\mathcal N(0,\sigma_{a,k}^2),\ b_k\sim\mathcal N(0,0.5^2),\ g_k\sim\mathcal{GP}(0,\kappa_k) \tag{SB12}$$

The discrepancy has three parts. $a_k$ is a constant offset of the model. $b_k$ rescales the model (a 50 %
prior SD on the slope). $g_k$ is a smooth nonlinear correction. $\bar m_k$ is the mean model value over the
146 rows. Integrating out $a_k$ and $b_k$ gives a Gaussian process with covariance

$$K_k(i,j)=\sigma_{a,k}^2+0.5^2\,(m_{k,i}-\bar m_k)(m_{k,j}-\bar m_k)+\tau_k^2\exp\!\Big(-\frac{\lVert\mathbf z_i-\mathbf z_j\rVert^2}{2(\ell\sqrt d)^2}\Big) \tag{SB13}$$

The GP input $\mathbf z_i$ has $d=4$ physical features, each standardised to zero mean and unit (population)
SD over the 146 rows:

| Feature | Definition |
|---|---|
| model value | $m_{k,i}$ (the objective's own equilibrium-model value) |
| charge type | $z_a$ (Eq. SA3) |
| hindered amine | $h_i=\mathbb 1[\beta_i\ge2]$, where $\beta_i$ = largest number of heavy-atom neighbours (other than N) of a carbon bonded to an aliphatic amine N |
| carbamate-forming amine | $(n_{1^\circ}+n_{2^\circ}>0)\cdot(1-h_i)$ |

Amines are counted with these SMARTS:

- primary `[NX3;H2;!$(NC=[O,N,S]);!$(N-a)][CX4]`;
- secondary `[NX3;H1;!$(NC=[O,N,S]);!$(N-a)]([CX4])[CX4]`;
- tertiary `[NX3;H0;!$(NC=[O,N,S]);!$(N-a)]([CX4])([CX4])[CX4]`.

Amides, amidines, thioamides and aromatic amines are excluded.

| Setting | Q | D |
|---|---|---|
| noise SD $\sigma_n$ = improvement threshold ε | 0.03 mol L⁻¹ | 0.001 K⁻¹ |
| offset prior SD $\sigma_a$ | 0.1 mol L⁻¹ | 0.005 K⁻¹ |
| slope prior SD | 0.5 | 0.5 |
| GP amplitude grid τ | 0.03, 0.06, 0.12, 0.24 | 0.001, 0.002, 0.004, 0.008 |
| length-scale grid ℓ (× √d) | 0.5, 1, 2 | 0.5, 1, 2 |

**Posterior.** Let $\mathbf r=\mathbf y_n-\mathbf m_n$ be the residuals of the $n=8$ measured buffers. For each
grid point θ = (τ, ℓ):

$$\log p(\mathbf r\mid\theta)=-\tfrac12\mathbf r^\top(K_{nn}+\sigma_n^2I)^{-1}\mathbf r-\tfrac12\log\lvert K_{nn}+\sigma_n^2I\rvert+\text{const} \tag{SB14}$$

$$\boldsymbol\mu_\theta=K_{*n}(K_{nn}+\sigma_n^2I)^{-1}\mathbf r,\qquad \Sigma_\theta=K_{**}-K_{*n}(K_{nn}+\sigma_n^2I)^{-1}K_{n*} \tag{SB15}$$

Here $*$ runs over all 146 rows. The grid points are averaged with a uniform prior:
$w_\theta\propto p(\mathbf r\mid\theta)$ (Bayesian model averaging over 12 points). The largest weights were:

- Q: (0.06, 0.5) 0.24, (0.12, 1) 0.21, (0.12, 0.5) 0.21, (0.24, 2) 0.11;
- D: (0.004, 1) 0.25, (0.004, 0.5) 0.18, (0.008, 2) 0.16, (0.002, 0.5) 0.16.

**Joint samples.** $N=4000$ joint samples of the true values of all candidates ("possible worlds") are
drawn from the mixture:

$$\theta^{(s)}\sim w,\qquad \boldsymbol\delta^{(s)}\sim\mathcal N(\boldsymbol\mu_{\theta^{(s)}},\Sigma_{\theta^{(s)}}+10^{-12}I),\qquad \mathbf f_k^{(s)}=\mathbf m_k+\boldsymbol\delta^{(s)} \tag{SB16}$$

NumPy `default_rng(0)` is used, Q is sampled before D, and the multivariate normal uses the Cholesky
method. The corrected prediction is the sample mean. The 90 % interval runs from the 5th to the 95th
percentile.

**Pareto analysis.** Among the measured buffers, the front $F$ is the set not dominated in both objectives
by another measured buffer. Here $F$ = {AMPD, AMP}. For an untested candidate $u$ (138 buffers) and a
front member $f$, in world $s$:

$$\mathrm{better}_Q^{(s)}(u,f)=\big[f_{Q,u}^{(s)}>Q_f+\varepsilon_Q\big],\qquad \mathrm{better}_D^{(s)}(u,f)=\big[f_{D,u}^{(s)}>D_f+\varepsilon_D\big] \tag{SB17}$$

$$P_{miss}=\frac1N\sum_s\mathbb 1\Big[\exists u\ \forall f\in F:\ \mathrm{better}_Q^{(s)}\lor\mathrm{better}_D^{(s)}\Big],\qquad P_{dom}=\frac1N\sum_s\mathbb 1\Big[\exists u\ \exists f\in F:\ \mathrm{better}_Q^{(s)}\land\mathrm{better}_D^{(s)}\Big] \tag{SB18}$$

$Q_f$ and $D_f$ are the measured values. $P_{miss}$ is the probability that some untested buffer would
extend the front, including trade-offs (more uptake but less regeneration). $P_{dom}$ counts only clear
improvements in both objectives. The same indicators averaged over the worlds for each single $u$ give
the per-candidate probabilities in predictions.csv.

**Results.**

| | RMSE, equilibrium model | RMSE, + delta learning (fit on all 8) |
|---|---|---|
| Q (mol L⁻¹) | 0.087 | 0.024 |
| D (K⁻¹) | 0.0036 | 0.0013 |

The RMSE after correction is an in-sample fit, not a prediction error.

- $P_{miss}$ = 0.82 and $P_{dom}$ = 0.27.
- P(some untested buffer beats AMPD in both objectives) = 0.03.
- P(some untested buffer beats AMP in both objectives) = 0.27.
- The highest per-candidate $P_{dom}$ are ammonia 0.077, DEEA 0.070, TMA 0.067, EDA 0.061, AEEA 0.061 and TBA 0.061.

**Outputs** (results/delta_learning/):

- parity.png: measured vs. predicted, model alone and corrected;
- pareto.png: corrected Q vs. D of the 145 candidates, coloured by $P_{dom}$, with the measured front;
- predictions.csv: model value, corrected mean, 90 % interval, $P_{extends}$ and $P_{dom}$ for each buffer.
