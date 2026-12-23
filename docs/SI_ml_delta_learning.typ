// Compile:  typst compile SI_ml_delta_learning.typ
// 字体: 默认使用 Typst 内置字体; 如需 Times 风格可取消下一行注释
// #set text(font: ("Times New Roman", "New Computer Modern"))

#set page(paper: "a4", margin: 2.5cm, numbering: "1")
#set text(size: 11pt, lang: "en")
#set par(justify: true, leading: 0.65em, spacing: 1em)
#show raw: set text(font: ("Menlo", "DejaVu Sans Mono"), size: 0.88em)
#show heading.where(level: 1): set text(size: 16pt)
#show heading.where(level: 2): set text(size: 12.5pt)
#show heading: set block(above: 1.4em, below: 0.9em)
#set list(indent: 0.6em, body-indent: 0.6em)
#set enum(indent: 0.6em, body-indent: 0.6em)

// 带 (SA1)/(SB1) 样式编号的块公式: 公式居中, 编号靠右
#let eqn(tag, body) = block(
  width: 100%,
  breakable: false,
  above: 1em,
  below: 1em,
  grid(
    columns: (1fr, auto),
    align: (center + horizon, right + horizon),
    column-gutter: 8pt,
    body,
    [(#tag)],
  ),
)

// 三线表: 第一行为表头
#let tbl(cols, ..c) = {
  let n = if type(cols) == int { cols } else { cols.len() }
  let cells = c.pos()
  block(
    breakable: false,
    above: 1em,
    below: 1em,
    width: 100%,
    text(size: 9.5pt, table(
      columns: cols,
      stroke: none,
      align: left + horizon,
      inset: (x: 6pt, y: 4pt),
      table.hline(stroke: 1pt),
      ..cells.slice(0, n),
      table.hline(stroke: 0.5pt),
      ..cells.slice(n),
      table.hline(stroke: 1pt),
    )),
  )
}

= Supplementary Notes: machine learning and delta learning of buffer performance

Code: `buffer_ml/data.py`, `buffer_ml/ml.py`, `buffer_ml/equilibrium.py`, `buffer_ml/compare.py` and
`buffer_ml/ablation.py` (Note A); `buffer_ml/candidates.py`, `buffer_ml/simulation.py` and
`buffer_ml/delta_learning.py` (Note B). Shared settings are in `buffer_ml/config.py`, shared figure helpers in
`buffer_ml/plots.py`. Run everything with `uv run main.py`. The delta-learning stage caches its results
(results/delta\_learning/cache.pkl); it recomputes them when a file in data/ is newer than the cache, and after
a change of the code it has to be told to with `uv run main.py delta --recompute`.
Software: Python with RDKit 2026.03.3, XGBoost 3.2.0, scikit-learn 1.9.0, SciPy 1.17.1, SHAP 0.52.0.
Equations are labelled (SA·) and (SB·) so that they do not collide with the numbering of the existing Notes.

#line(length: 100%, stroke: 0.5pt)

== Supplementary Note A: Structure-based prediction of buffer thermodynamics with XGBoost and the equilibrium CO2 capacity.

The machine-learning step maps the molecular structure of a buffer to the two thermodynamic quantities
that control its behaviour in a K2CO3 solution: the acid dissociation constant at 25 °C (pKa) and the
standard enthalpy of dissociation (ΔH°). The CO2 capacity is not learned directly. It follows from the
predicted (pKa, ΔH°) through the chemical-equilibrium model below, so every prediction obeys the same
mass balances and the same charge balance.

*Dataset.* The database contains 145 buffers (data/buffer\_database\_source.pptx, transcribed to
data/buffer\_database.csv). Each buffer has a SMILES string checked against PubChem, a pKa at 25 °C
(range 1.02–12.35), a ΔH° (−22.4 to 60.1 kJ mol⁻¹) and a ΔCp°. All three are literature values. ΔCp° is
missing for 5 buffers (AEPD, MMEA, DIPA, DMMEA, HEPZ; all amines, $z_a = +1$); their ΔCp° is assigned as
described under *Buffer ΔCp°* below.

*Inputs, outputs and the role of each model.*

#tbl((auto, 1fr),
  [Quantity], [Source],
  [Input $bold(x)'_i in [0, 1]^(107)$], [min–max scaled Morgan count fingerprint of the SMILES (Eq. SA1)],
  [Output $hat(bold(y))_i = ("p"K_a, Delta H^degree)$], [XGBoost (learned; pKa dimensionless, ΔH° in kJ mol⁻¹)],
  [Charge type $z_a$], [rule on the structure (Eq. SA3); not learned],
  [ΔCp° of the buffer], [literature value, otherwise class mean by $z_a$ (Eq. SA5); not learned],
  [CO2 per cycle $Q_"cyc"$], [equilibrium model (Eqs. SA4–SA11) from (pKa, ΔH°, ΔCp°, $z_a$); not learned],
)

*Molecular representation.* Each molecule is encoded as an unfolded Morgan count fingerprint (RDKit
`GetMorganGenerator(radius = 2)`, `GetSparseCountFingerprint`; default atom invariants, no chirality).
Every column counts one atom-centred substructure of radius 0, 1 or 2. Substructures found in fewer than
5 of the 145 molecules are discarded, which leaves 107 features. Each feature is min–max scaled over the
145 buffers:

#eqn("SA1", $ x'_(i j) = (x_(i j) - min_i x_(i j)) / (max_i x_(i j) - min_i x_(i j)) $)

where $x_(i j)$ is the count of substructure $j$ in buffer $i$. No feature has zero range after the
frequency filter; if one did, the code would set that column to 0. Thermodynamic descriptors are not
used as inputs.

*Data split.* The buffers are randomly split 80:20 (scikit-learn `train_test_split`, `random_state = 11`)
into 116 training buffers and 29 test buffers. All metrics below are reported on the 29 test buffers
unless stated otherwise.

*Model.* A single `XGBRegressor` is fitted to the two-column target $bold(y)_i = ("p"K_(a,i), Delta H_i^degree)$
in its native units (no target scaling). XGBoost builds a separate tree ensemble for each output
(`multi_strategy = one_output_per_tree`, the default). For each output it minimises the regularised
squared error

#eqn("SA2", $
  cal(L) = sum_(i in "train") (y_i - hat(y)_i)^2 + sum_(k=1)^K (gamma T_k + 1/2 lambda norm(w_k)^2),
  quad hat(y)_i = b_0 + sum_(k=1)^K eta f_k (bold(x)'_i)
$)

where $f_k$ is the $k$-th regression tree, $T_k$ is its number of leaves, $w_k$ holds its leaf weights,
$eta$ is the learning rate and $b_0$ is the base score (XGBoost default: estimated from the training targets).
The trees are grown by boosting: tree $k$ is fitted to the gradient of the loss of the first $k - 1$ trees.
The hyperparameters, taken from the model comparison of the previous ML version and checked by the
ablation below, are:

#tbl((3fr, 2fr),
  [Hyperparameter], [Value],
  [n\_estimators ($K$, trees per output)], [100],
  [max\_depth], [7],
  [learning\_rate (shrinkage η)], [0.1],
  [reg\_lambda (λ)], [10.0],
  [random\_state], [42],
  [objective], [squared error (`reg:squarederror`)],
  [all others (γ = 0, reg\_alpha = 0, min\_child\_weight = 1, subsample = 1, colsample\_\* = 1, tree\_method = hist, max\_bin = 256)], [XGBoost 3.2.0 defaults],
)

*Comparison models.* Four other regressors are trained on the same input and split (`buffer_ml/ml.py`,
`fit_single`). Unlike XGBoost, each fits one model per target, on targets standardised with the mean and
SD of the training set; the predictions are transformed back.

#tbl((auto, 1fr),
  [Model], [Settings (scikit-learn 1.9.0; unlisted parameters at their defaults)],
  [Random forest], [`RandomForestRegressor`: 200 trees, max\_depth 10, random\_state 42],
  [SVR], [`SVR`: RBF kernel, C = 10, ε = 10⁻⁴, γ = 0.03],
  [GPR], [`GaussianProcessRegressor`: kernel ConstantKernel × Matérn(ν = 2.5) + WhiteKernel, alpha = 10⁻², normalize\_y, no optimiser restarts],
  [Elastic net], [`ElasticNet`: α = 5 × 10⁻³, l1\_ratio = 0.1, max\_iter 10⁵, random\_state 42],
)

*Ablation.* The two or three most influential hyperparameters of each model are varied over three values
each, in all combinations (full factorial; `buffer_ml/ablation.py`). All other parameters stay at the values
above. In the ablation every model, XGBoost included, is fitted per target on standardised targets. For each
combination the train and test RMSE (Eq. SA12) on the same split, the corresponding $R^2$, the gap between
test and train RMSE and the 5-fold CV RMSE on the training set (shuffled, seed 11) are written to
results/ml/ablation/\<model\>.csv. The hyperparameters are judged by the CV RMSE, which does not use the test set.

#tbl((auto, 1fr, auto, auto, auto),
  [Model], [Grid (values used above in bold)], [Combinations], [CV RMSE, used], [CV RMSE, lowest],
  [XGBoost], [max\_depth {3, 5, *7*}; learning\_rate {0.03, *0.1*, 0.3}; reg\_lambda {0.1, 1, *10*}], [27], [0.530], [0.525],
  [Random forest], [n\_estimators {50, 100, *200*}; max\_depth {3, 5, *10*}; min\_samples\_leaf {*1*, 3, 5}], [27], [0.558], [0.558],
  [SVR], [C {1, *10*, 100}; γ {*0.03*, 0.1, 0.3}], [9], [0.526], [0.526],
  [GPR], [kernel {*Matérn 2.5*, RBF, Matérn 0.5}; optimiser restarts {*0*, 5, 10}], [9], [0.512], [0.512],
  [Elastic net], [α {5 × 10⁻⁴, 10⁻³, *5 × 10⁻³*}; l1\_ratio {0.01, 0.05, *0.1*}], [9], [0.502], [0.502],
)

The settings used have the lowest CV RMSE of their grid for four models, and are within 0.005 of it for XGBoost.
In every grid they also have the lowest test RMSE.

*Buffer charge type.* Let $z_a$ be the charge of the acid form HA; the base A then carries $z_a - 1$.
$z_a$ follows from the structure and is not predicted:

#eqn("SA3", $ z_a = bb(1)["ionising atom is N"] - n_"other acidic OH" $)

Here the ionising atom is the atom whose deprotonation corresponds to the tabulated pKa (`data.ionization_site`;
first matching rule of: aliphatic amine N > imidazole-type aromatic N > aromatic amine N > phenol O > acidic
O–H on C(=O), P, B or S; data/ionization\_sites.csv lists the assignment). $n_"other acidic OH"$ counts the
other acidic O–H groups (SMARTS `[C,S,P](=O)[OX2H1]`). This gives amines BH⁺/B ($z_a = +1$), amino acids
and Good's buffers ±/− ($z_a = 0$), carboxylic acids HA/A⁻ ($z_a = 0$), and so on. Among the 145 buffers,
56 have $z_a = +1$, 75 have 0, 11 have −1, 2 have −2 and 1 has −3.

*Temperature dependence of equilibrium constants.* Every constant is extrapolated from 25 °C by the
Clarke–Glew form with a constant ΔCp° (same form as Eq. S1):

#eqn("SA4", $
  ln K(T) = -"p"K ln 10 - (Delta H^degree)/R (1/T - 1/T_r) + (Delta C_p^degree)/R (T_r/T - 1 + ln (T/T_r))
$)

where $R = 8.314$ J mol⁻¹ K⁻¹ and $T_r = 298.15$ K. The constants are:

#tbl((auto, auto, auto, 1fr),
  [Equilibrium], [pK (25 °C)], [ΔH° (J mol⁻¹)], [ΔCp° (J mol⁻¹ K⁻¹)],
  [$K_1$: CO2(aq) + H2O ⇌ H⁺ + HCO3⁻], [6.35], [9 150], [−371],
  [$K_2$: HCO3⁻ ⇌ H⁺ + CO3²⁻], [10.33], [14 700], [−249],
  [$K_w$: H2O ⇌ H⁺ + OH⁻], [14.0], [55 840], [−224],
  [$K_b$: BH ⇌ H⁺ + B (buffer)], [pKa], [ΔH°], [Eq. SA5],
)

*Buffer ΔCp°.* ΔCp° is not predicted. A buffer uses its literature ΔCp° where one exists; otherwise the mean
literature ΔCp° of the database buffers of the same charge class:

#eqn("SA5", $
  Delta C_(p,i)^degree = cases(
    Delta C_(p,i)^"lit" & "if reported",
    "mean"{Delta C_(p,j)^"lit" : j in cal(T), c(z_(a,j)) = c(z_(a,i))} quad & "otherwise",
  )
$)

where $c(z_a) = max(-1, min(1, z_a))$ is the charge class. $cal(T)$ is the set of buffers the value may be taken from: all 145 for a literature-based calculation, and
only the training buffers when (pKa, ΔH°) are themselves predicted from structure (the 116 training buffers
here, the training folds in Note B), so that no literature value of a buffer enters its own structure-only
prediction. Classes with fewer than two members ($z_a = -2, -3$) are pooled with $z_a = -1$. Over all 145
buffers the class means are:

#tbl((auto, auto, auto, auto),
  [Class], [Buffers (with ΔCp°)], [Mean ΔCp° (J mol⁻¹ K⁻¹)], [SD],
  [$z_a = +1$ (cationic acid, BH⁺ ⇌ H⁺ + B)], [56 (51)], [+28.9], [59.2],
  [$z_a = 0$ (neutral acid, HA ⇌ H⁺ + A⁻)], [75 (75)], [−82.4], [96.8],
  [$z_a <= -1$ (anionic acid)], [14 (14)], [−211.7], [65.1],
)

The classes follow the expected solvation pattern: isoelectric dissociation (no change in the number of
charges) gives ΔCp° near zero, dissociation that creates a pair of ions gives a large negative ΔCp°. The
choice matters little. At 25 °C the ΔCp° term of Eq. SA4 vanishes, so the absorption uptake $m_Q$ of Note B
does not depend on ΔCp° at all. For the 140 buffers with a literature ΔCp°, replacing it by the class mean
changes the modelled −dpH/dT of Note B by 0.00029 K⁻¹ on average (maximum 0.0023 K⁻¹), against 0.00034 K⁻¹
for the overall mean (−54.8) and 0.00037 K⁻¹ for ΔCp° = 0; the SD of the modelled −dpH/dT over the
database is 0.0054 K⁻¹. A ΔH° error of 1 kJ mol⁻¹ shifts it by about 0.0004 K⁻¹ for buffers with pKa 7–10
(0.0002 K⁻¹ on average over all 140), so the ML error in ΔH° (test MAE 3.3 kJ mol⁻¹) matters more than the
choice of ΔCp°.

*CO2 solubility.* The CO2 solubility follows a Henry's law of the Versteeg type:

#eqn("SA6", $
  ["CO"_2] = K_H (T) P_("CO"_2), quad
  K_H (T) = 101.325 / (2.82 times 10^6 e^(-2044\/T)) quad "mol L"^(-1) "atm"^(-1)
$)

*Speciation.* The solution contains 0.2 M K2CO3 and 0.6 M buffer ($C_K = 0.2$ M, $C_B = 0.6$ M) and is
treated as ideal, with concentrations in place of activities. At a given $h = ["H"^+]$:

#eqn("SA7", $
  ["HCO"_3^-] = (K_1 ["CO"_2]) / h, quad ["CO"_3^(2-)] = (K_2 ["HCO"_3^-]) / h
$)

#eqn("SA8", $
  ["B"] = C_B / (1 + h\/K_b + ["HCO"_3^-]\/K_("R2")), quad
  ["BH"] = (["B"] h) / K_b, quad
  ["RC"] = (["B"] ["HCO"_3^-]) / K_("R2")
$)

where RC is the carbamate, formed by B + HCO3⁻ ⇌ RC + H2O. The constant is $K_("R2") = 10^(-"p"K_("R2"))$ with
$"p"K_("R2") = -1.02$ (fitted on K2CO3–AMPD) and is independent of temperature. The same carbamate term is
applied to every buffer. Charges are BH: $z_a$, B: $z_a - 1$, RC: $z_a - 2$. The pH comes from the charge
balance

#eqn("SA9", $
  2 C_K + h + z_a ["BH"] + (z_a - 1) ["B"] + (z_a - 2) ["RC"]
  - (K_w / h + ["HCO"_3^-] + 2 ["CO"_3^(2-)]) = 0
$)

which is solved for $log_10 h in [-14, 1]$ by Brent's method. The total dissolved carbon is

#eqn("SA10", $ C_T (T, P) = ["CO"_2] + ["HCO"_3^-] + ["CO"_3^(2-)] + ["RC"] $)

*CO2 per cycle (derived output).* The CO2 per cycle is the difference between the rich solution
(absorption at 25 °C, 5 % CO2) and the lean solution (desorption at 60 °C, effective $P_"des" = 0.010$ atm
fitted on K2CO3–AMPD):

#eqn("SA11", $
  Q_"cyc" = C_T (298.15 "K", 0.05 "atm") - C_T (333.15 "K", 0.010 "atm")
$)

$Q_"cyc"$ is computed twice for every buffer (results/ml/\<model\>/predictions.csv): from the literature
(pKa, ΔH°, ΔCp°), and from the predicted (pKa, ΔH°) with the class-mean ΔCp° of the 116 training buffers.
As a check, AMPD gives 0.290 mol L⁻¹ from its literature values (0.286 from the XGBoost prediction).

*Error metric.* The model predicts the vector $bold(y) = ("p"K_a, Delta H^degree)$, whose two
components have different units. Each component is therefore expressed in units of its (population) standard
deviation over the 145 buffers ($s_("p"K_a) = 2.57$, $s_(Delta H) = 16.8$ kJ mol⁻¹), and the RMSE is taken over
buffers and components together:

#eqn("SA12", $
  "RMSE" = sqrt(1/(2n) sum_(i=1)^n sum_(c in \{"p"K_a, Delta H\}) ((hat(y)_(i,c) - y_(i,c)) / s_c)^2)
$)

#tbl((auto, auto, auto),
  [Model], [RMSE, 116 training buffers], [RMSE, 29 test buffers],
  [XGBoost], [0.123], [0.344],
  [Random forest], [0.191], [0.366],
  [SVR], [0.318], [0.393],
  [GPR], [0.235], [0.446],
  [Elastic net], [0.307], [0.461],
)

The RMSE is dimensionless (in units of the dataset SD). On the 29 test buffers XGBoost has a mean absolute
error of 0.60 in pKa and 3.3 kJ mol⁻¹ in ΔH°.

*Figures.* results/ml/comparison/ compares the five models (train and test RMSE, violin plot of the residuals,
relative error against pKa, Taylor diagram of the test set). For each model, results/ml/\<model\>/plots/ holds
parity plots of pKa and ΔH° and t-SNE maps of the train and test buffers. The maps embed the presence or absence
of all substructures (no frequency filter; Jaccard distance, perplexity 20, seed 11; ammonia omitted); the marker
gives the buffer type and the colour the per-buffer error of the (pKa, ΔH°) vector.

*Interpretation.* SHAP values for pKa and ΔH° come from TreeSHAP (`shap.TreeExplainer`) on all 145 buffers.
The 32 substructures with the largest mean |SHAP| are drawn for each target (results/ml/xgboost/substructures/).

SHAP values are also computed for the two performance quantities of Note B, evaluated on the predicted
thermodynamics: $Q(hat("p"K_a), hat(Delta H)^degree)$ (Eq. SB2) and $D(hat("p"K_a), hat(Delta H)^degree)$ (Eq. SB3).
The explained function is the structure model followed by the chemical model, so the attributions refer to the
same substructure features. It uses permutation SHAP (`shap.PermutationExplainer`, seed 11) with 10 k-means centres
of the training buffers as background. $z_a$ and ΔCp° (class mean of the training buffers, Eq. SA5) are fixed per
buffer, so one explainer is built for each charge type. $Q$ at 25 °C does not depend on ΔH°, hence its
attributions reflect the pKa model alone. The plots (shap\_Q.png, shap\_dpHdT.png) show the ten features with the
largest mean |SHAP|.

#line(length: 100%, stroke: 0.5pt)

== Supplementary Note B: Delta learning of absorption and regeneration from the experimental data.

The equilibrium models give physically consistent predictions for all 145 buffers, but they are
idealised. Note A's model uses ideal solutions and a single carbamate constant. The regeneration model
below ignores carbamate and CO2 loss. The few measured buffers are therefore used to learn the
systematic discrepancy between model and experiment (Δ-learning; Kennedy–O'Hagan model discrepancy). They
are not used to retrain the structure model. Two objectives are corrected independently; for both,
larger is better:

- *Q*: equilibrium CO2 uptake (mol L⁻¹) of 0.2 M K2CO3 + 0.6 M buffer at 25 °C and 5 % CO2 (absorption);
- *D*: −dpH/dT (K⁻¹) of the same solution, signed (positive when the pH falls on heating), which drives the
  temperature-swing regeneration.

*Experimental data.* Ten buffers were measured. Q is the plateau of the measured absorption curve
$q(t)$ (sheet "Capture capacity" of the supplementary xlsx). It is obtained from a Weibull fit, so that
slowly absorbing buffers whose curves have not levelled off (AMP, BTP) are not under-counted:

#eqn("SB1", $
  q(t) = q_infinity [1 - exp(-(t \/ tau_w)^n)], quad Q_"meas" = q_infinity
$)

$t$ is in min. The fit is bounded least squares (SciPy `curve_fit`, maxfev = 20 000) with start values
$(max q, t_(1\/2), 1.5)$, where $t_(1\/2)$ is the first time with $q >= max q \/ 2$, and bounds
$q_infinity in [0.9 max q, 3 max q + 0.05]$, $tau_w in [1, 10^4]$ min, $n in [0.5, 4]$.

D is taken from sheet "|dpHdT|". The solution is titrated to pH 7.7 with HCl at 25 °C, the pH is
measured at 25 and 60 °C, and D = (pH₂₅ − pH₆₀)/35 K = −dpH/dT, computed from the two pH values with its sign.

#tbl((auto, auto, auto, auto),
  [Buffer], [$Q_"meas"$ (mol L⁻¹)], [$D_"meas"$ (10⁻² K⁻¹)], [In the database],
  [Gly-Gly], [0.045], [1.491], [yes],
  [Tris], [0.413], [2.154], [yes],
  [AMPSO], [0.164], [1.614], [yes],
  [AMPD], [0.520], [2.240], [yes],
  [AMP], [0.558], [1.591], [yes],
  [BTP], [0.462], [2.023], [no],
  [Glycine], [0.131], [1.531], [yes],
  [AEPD], [0.494], [1.957], [yes],
  [Meglumine], [0.488], [0.934], [no],
  [MDEA], [0.451], [1.751], [yes],
)

*Candidates.* The candidates are exactly the 145 buffers of Note A. Eight of the measured buffers are among
them, which leaves 137 untested candidates. BTP and Meglumine are not in the database. They enter as data
points only and are never ranked. Every analysis therefore runs on 147 rows (the 145, then BTP and
Meglumine). Each row needs pKa, ΔH°, ΔCp° and $z_a$ (Eq. SA3); these come from one of two sources, and
the whole analysis is run once for each (`candidates.load_candidates`):

#tbl((auto, 1fr, 1fr),
  [], [*literature* (predictions.csv)], [*structure* (predictions\_structure.csv)],
  [The 145], [literature pKa, ΔH°, ΔCp° (Eq. SA5 with all 145 if ΔCp° is missing)],
  [XGBoost out of fold: 10-fold `KFold` (shuffled, `random_state` = 11); each fold predicted by a model trained on the other nine; ΔCp° from Eq. SA5 with $cal(T)$ = those nine folds],
  [BTP], [pKa 9.10 (Goldberg 2002); ΔH° 37.6 kJ mol⁻¹ (XGBoost, bootstrap mean); ΔCp° +28.9 (class mean)],
  [pKa 7.77, ΔH° 34.1 kJ mol⁻¹ (XGBoost trained on all 145); ΔCp° +28.9],
  [Meglumine], [pKa 9.52 (literature); ΔH° 34.3 kJ mol⁻¹ (XGBoost, bootstrap mean); ΔCp° +28.9],
  [pKa 8.22, ΔH° 32.6 kJ mol⁻¹ (XGBoost trained on all 145); ΔCp° +28.9],
)

All XGBoost models here use the fingerprint features and hyperparameters of Note A and are trained on
literature (pKa, ΔH°) only; the fingerprint enters as raw counts, which is equivalent to the min–max scaled
input for tree models, whose splits do not change under a monotone rescaling of a feature. The structure source is
the case of a buffer with no thermodynamic data: no literature value of a buffer enters its own row. Over
the 145 its out-of-fold error is RMSE (Eq. SA12) = 0.445, MAE 0.71 in pKa and 4.3 kJ mol⁻¹ in ΔH°. In the
literature source the missing ΔH° of BTP and Meglumine is the mean of 20 bootstrap refits (training set
resampled with replacement, NumPy `default_rng(0)`, `random_state` = replicate index), each fitted per target.

*Model for Q.* The absorption-end uptake uses the equilibrium model of Note A (Eqs. SA4–SA10). The 0.2 M of
carbon already present as K2CO3 is subtracted:

#eqn("SB2", $ m_Q = C_T (298.15 "K", 0.05 "atm") - 0.2 "mol L"^(-1) $)

At $T = T_r$ the ΔCp° term of Eq. SA4 is zero, so $m_Q$ depends only on pKa and $z_a$ ($Delta H^degree$
also drops out at $T_r$).

*Model for D.* The model follows the measurement protocol and includes activity corrections. The solution
(0.2 M K2CO3 + 0.6 M buffer) is first brought to pH 7.7 at 25 °C by adding HCl, which mimics the
CO2-loaded state. It is then heated in a closed vessel to 60 °C:

#eqn("SB3", $ m_D = (7.7 - "pH"(333.15 "K")) / (35 "K") $)

Activity coefficients follow the B-dot (Truesdell–Jones/Helgeson) equation:

#eqn("SB4", $
  log_10 gamma_i = -(A z_i^2 sqrt(I)) / (1 + B accent(a, circle)_i sqrt(I)) + dot(B) I quad (z_i != 0),
  quad gamma_i = 1 quad (z_i = 0)
$)

$dot(B) = 0.041$. The ion sizes $accent(a, circle)$ (Å) are H⁺ 9.0, OH⁻ 3.5, HCO3⁻/CO3²⁻ 4.5 and buffer species 5.0.
$A$ and $B$ are computed from the dielectric constant (Malmberg–Maryott) and density (Thiesen) of water at
$t = T - 273.15$ °C:

#eqn("SB5", $
  epsilon = 87.740 - 0.40008 t + 9.398 times 10^(-4) t^2 - 1.410 times 10^(-6) t^3
$)

#eqn("SB6", $ rho = 1 - ((t + 288.9414)(t - 3.9863)^2) / (508929.2 (t + 68.12963)) $)

#eqn("SB7", $
  A = (1.82483 times 10^6 sqrt(rho)) / ((epsilon T)^(3\/2)), quad
  B = (50.2916 sqrt(rho)) / ((epsilon T)^(1\/2))
$)

The carbonate and water constants use the PHREEQC analytic form
$log_10 K = a_1 + a_2 T + a_3 \/ T + a_4 log_10 T + a_5 \/ T^2$:

#tbl((auto, auto, auto, auto, auto, auto),
  [], [$a_1$], [$a_2$], [$a_3$], [$a_4$], [$a_5$],
  [$K_w$], [−283.971], [−0.05069842], [13323.0], [102.24447], [−1119669.0],
  [$K_1$], [−356.3094], [−0.06091964], [21834.37], [126.8339], [−1684915.0],
  [$K_2$], [−107.8871], [−0.03252849], [5151.79], [38.92561], [−563713.9],
)

The buffer constant uses Eq. SA4 (with $R = 8.314462618$ J mol⁻¹ K⁻¹) and the pKa, ΔH° and ΔCp° of the row's
source. At given pH ($a_H = 10^(-"pH")$), temperature and amount of added HCl $s$ (mol L⁻¹; negative $s$ = KOH):

#eqn("SB8", $
  ["H"^+] = a_H / gamma_H, quad
  ["OH"^-] = K_w / (a_H gamma_"OH"), quad
  r_1 = K_1 / (a_H gamma_("HCO"_3)), quad
  r_2 = (K_2 gamma_("HCO"_3)) / (a_H gamma_("CO"_3))
$)

#eqn("SB9", $
  & ["HCO"_3^-] = (C_"carb" r_1) / (1 + r_1 + r_1 r_2), quad
  ["CO"_3^(2-)] = r_2 ["HCO"_3^-], \
  & ["HA"] = C_B / (1 + (K_b gamma_(z_a)) / (a_H gamma_(z_a - 1))), quad
  ["A"] = C_B - ["HA"]
$)

with $C_"carb" = 0.2$ M, $["K"^+] = 2 C_"carb" + max(-s, 0)$ and $["Cl"^-] = max(s, 0)$. The ionic strength
$I = 1/2 sum_i c_i z_i^2$ over all ions is iterated to a self-consistent value (|ΔI| < 10⁻¹², starting from
$I = 1$, at most 100 iterations). The net charge is

#eqn("SB10", $
  ["K"^+] + ["H"^+] - ["OH"^-] - ["Cl"^-] - ["HCO"_3^-] - 2 ["CO"_3^(2-)]
  + z_a ["HA"] + (z_a - 1) ["A"] = 0
$)

The calculation runs in two steps:

+ At 25 °C, Eq. SB10 is solved for $s$ with pH = 7.7 ($s in [-10, 10]$).
+ With $s$ and the total carbonate held fixed (closed system), Eq. SB10 is solved for the pH at 60 °C ($"pH" in [-1, 15]$).

Both steps use Brent's method. Carbamate formation, CO2 loss to the headspace, second ionisable groups and
volume change are neglected.

*Check of the chemical models.* Before any correction, both models are compared with the measurements using
literature parameters (`buffer_ml/simulation.py`; results/simulation/). Over the eight measured database buffers:

#tbl((auto, auto, auto, auto),
  [Quantity], [Spearman ρ], [RMSE], [Mean (model − measured)],
  [$Q$ (mol L⁻¹)], [0.95], [0.088], [−0.054],
  [$D$ (10⁻² K⁻¹)], [0.43], [0.28], [−0.04],
)

The regeneration model is also compared with the pH values recorded at 25 and 60 °C in Tables 1 and 2 of the
Supplementary Information. Here the calculation starts from the recorded 25 °C pH instead of 7.7, with no
fitted parameter, and the quantity is ΔpH = pH₂₅ − pH₆₀. For Table 1 (K2CO3 + 0.6 M buffer) 0.3 M K2CO3 is
used, the level that best reproduces the recorded initial pH; 0.2 M is given as a sensitivity.

#tbl((auto, auto, auto, auto, auto),
  [Data], [Solutions], [Spearman ρ], [RMSE (pH units)], [Mean (model − measured)],
  [Table 1, 0.3 M K2CO3], [8], [0.83], [0.16], [+0.14],
  [Table 1, 0.2 M K2CO3], [8], [0.71], [0.19], [+0.18],
  [Table 2 (K2CO3 + AMPD)], [9], [0.92], [0.16], [+0.15],
)

The model follows the trends in $Q$ well and those in $D$ only partly, which is why the discrepancy is learned
from the data.

*Statistical model.* For each objective $k in \{Q, D\}$ and buffer $i$:

#eqn("SB11", $
  y_(k,i) = m_(k,i) + delta_k (bold(x)_i) + epsilon_(k,i), quad
  epsilon_(k,i) tilde.op cal(N)(0, sigma_(n,k)^2)
$)

#eqn("SB12", $
  & delta_k (bold(x)_i) = a_k + b_k (m_(k,i) - overline(m)_k) + g_k (bold(z)_i), \
  & a_k tilde.op cal(N)(0, sigma_(a,k)^2), quad
  b_k tilde.op cal(N)(0, 0.5^2), quad
  g_k tilde.op cal("GP")(0, kappa_k)
$)

The discrepancy has three parts. $a_k$ is a constant offset of the model. $b_k$ rescales the model (a 50 %
prior SD on the slope). $g_k$ is a smooth nonlinear correction. $overline(m)_k$ is the mean model value over the
147 rows. Integrating out $a_k$ and $b_k$ gives a Gaussian process with covariance

#eqn("SB13", $
  K_k (i, j) = sigma_(a,k)^2 + 0.5^2 (m_(k,i) - overline(m)_k)(m_(k,j) - overline(m)_k)
  + tau_k^2 exp(-norm(bold(z)_i - bold(z)_j)^2 / (2 (ell sqrt(d))^2))
$)

The GP input $bold(z)_i$ has $d = 4$ physical features, each standardised to zero mean and unit (population)
SD over the 147 rows:

#tbl((auto, 1fr),
  [Feature], [Definition],
  [model value], [$m_(k,i)$ (the objective's own equilibrium-model value)],
  [charge type], [$z_a$ (Eq. SA3)],
  [hindered amine], [$h_i = bb(1)[beta_i >= 2]$, where $beta_i$ = largest number of heavy-atom neighbours (other than N) of a carbon bonded to an aliphatic amine N],
  [carbamate-forming amine], [$(n_(1^degree) + n_(2^degree) > 0) dot (1 - h_i)$],
)

Amines are counted with these SMARTS:

- primary `[NX3;H2;!$(NC=[O,N,S]);!$(N-a)][CX4]`;
- secondary `[NX3;H1;!$(NC=[O,N,S]);!$(N-a)]([CX4])[CX4]`;
- tertiary `[NX3;H0;!$(NC=[O,N,S]);!$(N-a)]([CX4])([CX4])[CX4]`.

Amides, amidines, thioamides and aromatic amines are excluded.

#tbl((auto, auto, auto),
  [Setting], [Q], [D],
  [noise SD $sigma_n$ = improvement threshold ε], [0.03 mol L⁻¹], [0.001 K⁻¹],
  [offset prior SD $sigma_a$], [0.1 mol L⁻¹], [0.005 K⁻¹],
  [slope prior SD], [0.5], [0.5],
  [GP amplitude grid τ], [0.03, 0.06, 0.12, 0.24], [0.001, 0.002, 0.004, 0.008],
  [length-scale grid ℓ (× √d)], [0.5, 1, 2], [0.5, 1, 2],
)

The noise SD is a placeholder until replicate measurements exist; it is also the smallest difference counted
as an improvement in the Pareto analysis.

*Posterior.* Let $bold(r) = bold(y)_n - bold(m)_n$ be the residuals of the $n = 10$ measured buffers. For each
grid point θ = (τ, ℓ):

#eqn("SB14", $
  log p(bold(r) mid(|) theta) = -1/2 bold(r)^top (K_(n n) + sigma_n^2 I)^(-1) bold(r)
  - 1/2 log abs(K_(n n) + sigma_n^2 I) + "const"
$)

#eqn("SB15", $
  bold(mu)_theta = K_(ast.op n) (K_(n n) + sigma_n^2 I)^(-1) bold(r), quad
  Sigma_theta = K_(ast.op ast.op) - K_(ast.op n) (K_(n n) + sigma_n^2 I)^(-1) K_(n ast.op)
$)

Here $ast.op$ runs over all 147 rows; the inverse is computed through the Cholesky factor of
$K_(n n) + sigma_n^2 I$. The grid points are averaged with a uniform prior: $w_theta prop p(bold(r) mid(|) theta)$
(Bayesian model averaging over 12 points). The largest weights (τ, ℓ) were:

#tbl((auto, 1fr, 1fr),
  [], [literature], [structure],
  [Q], [(0.06, 0.5) 0.27, (0.12, 1) 0.19, (0.24, 2) 0.13, (0.12, 0.5) 0.13],
  [(0.12, 0.5) 0.41, (0.24, 1) 0.22, (0.24, 2) 0.13, (0.12, 1) 0.12],
  [D], [(0.004, 0.5) 0.38, (0.004, 1) 0.23, (0.002, 0.5) 0.22, (0.008, 1) 0.10],
  [(0.004, 0.5) 0.50, (0.008, 1) 0.24, (0.004, 1) 0.14, (0.008, 0.5) 0.07],
)

*Joint samples.* $N = 4000$ joint samples of the true values of all rows ("possible worlds") are
drawn from the mixture:

#eqn("SB16", $
  theta^((s)) tilde.op w, quad
  bold(delta)^((s)) tilde.op cal(N)(bold(mu)_(theta^((s))), Sigma_(theta^((s))) + 10^(-12) I), quad
  bold(f)_k^((s)) = bold(m)_k + bold(delta)^((s))
$)

One NumPy `default_rng(0)` stream is used for everything: the literature source before the structure source,
Q before D, and the multivariate normal uses the Cholesky method. The corrected prediction is the sample
mean. The 90 % interval runs from the 5th to the 95th percentile.

*Pareto analysis.* Among the measured buffers, the front $F$ is the set not dominated in both objectives
by another measured buffer. Here $F$ = {AMPD, AMP}. For an untested candidate $u$ (137 buffers) and a
front member $f$, in world $s$:

#eqn("SB17", $
  "better"_Q^((s)) (u, f) = [f_(Q,u)^((s)) > Q_f + epsilon_Q], quad
  "better"_D^((s)) (u, f) = [f_(D,u)^((s)) > D_f + epsilon_D]
$)

#eqn("SB18", $
  & P_"miss" = 1/N sum_s bb(1) lr([exists u space forall f in F: "better"_Q^((s)) or "better"_D^((s))]), \
  & P_"dom" = 1/N sum_s bb(1) lr([exists u space exists f in F: "better"_Q^((s)) and "better"_D^((s))])
$)

$Q_f$ and $D_f$ are the measured values. $P_"miss"$ is the probability that some untested buffer would
extend the front, including trade-offs (more uptake but less regeneration). $P_"dom"$ counts only clear
improvements in both objectives. The same indicators averaged over the worlds for each single $u$ give
the per-candidate probabilities in predictions.csv.

*Out-of-sample checks (structure source).* The correction is a posterior mean, so its fit to the ten
measured buffers is not a prediction error. Two checks predict buffers that are not used in the fit. Both use
the grid-weighted posterior mean $sum_theta w_theta bold(mu)_theta$ (Eqs. SB14, SB15), with weights
recomputed from the training residuals only, and the kernels of the full 147-row table.

- *Parity plots.* The correction is fitted on nine buffers without AMPD, and AMPD is predicted.
- *Learning curve.* Each measured buffer $i$ is held out in turn and predicted from every subset $S$ of size
  $n$ of the other nine (all $binom(9, n)$ subsets, no sampling). For each $n$,
  $"RMSE"(n) = sqrt("mean"_(i, S) (hat(y)_i^((S)) - y_i)^2)$; $n = 0$ is the equilibrium model alone.

*Results.*

#tbl((auto, auto, auto, auto, auto),
  [], [Q, model (mol L⁻¹)], [Q, corrected], [D, model (K⁻¹)], [D, corrected],
  [literature], [0.091], [0.023], [0.0032], [0.0011],
  [structure], [0.156], [0.020], [0.0049], [0.0007],
)

These are RMSEs over the ten measured buffers with the correction fitted on all ten (in-sample). Out of
sample (structure source):

#tbl((auto, 1fr, 1fr),
  [$n$ training buffers], [LOO RMSE, Q (mol L⁻¹)], [LOO RMSE, D (10⁻² K⁻¹)],
  [0 (model alone)], [0.156], [0.493],
  [1], [0.166], [0.566],
  [3], [0.133], [0.471],
  [5], [0.113], [0.422],
  [7], [0.107], [0.384],
  [9], [0.102], [0.333],
)

With AMPD held out it is predicted at Q = 0.488 mol L⁻¹ (model 0.449, measured 0.520) and
D = 2.04 × 10⁻² K⁻¹ (model 1.92, measured 2.24).

#tbl((auto, 1fr, 1fr),
  [], [literature], [structure],
  [$P_"miss"$], [0.91], [0.92],
  [$P_"dom"$], [0.21], [0.32],
  [P(some untested buffer beats AMPD in both)], [0.00], [0.02],
  [P(some untested buffer beats AMP in both)], [0.21], [0.31],
  [Highest per-candidate $P_"dom"$], [ammonia 0.102, DEEA 0.045, 2-aminobutan-1-ol 0.041, TMA 0.039, TEA 0.026],
  [TEA 0.108, DMMEA 0.105, TMA 0.091, DEEA 0.071, 2-aminobutan-1-ol 0.071],
)

*Outputs* of the check of the chemical models (results/simulation/): chemical\_model.csv (model $Q$, initial pH,
added HCl, pH at 60 °C and $D$ of all 145 buffers, with the measured values), si\_tables.csv and
chemical\_model\_vs\_measured.png.

*Outputs* of the delta learning (results/delta\_learning/):

- parity\_Q.png, parity\_D.png: measured vs. predicted from structure (ML), alone and corrected; the correction is
  fitted without AMPD, which is predicted out of sample;
- learning\_curve\_Q.png, learning\_curve\_D.png: LOO RMSE vs. the number of training buffers (all subsets),
  structure source;
- pareto\_lit\_before.png, pareto\_lit\_after.png: model and corrected Q vs. D of the 145 candidates (literature
  source); the corrected plot is coloured by $P_"dom"$ and labels the three candidates of highest $P_"dom"$;
- pareto\_ml\_before.png, pareto\_ml\_after.png: the same for the structure source, with all 147 rows;
- pareto\_ml\_before\_after.png, pareto\_ml\_vs\_lit.png: structure before vs. after correction, and structure
  vs. literature (both corrected);
- predictions.csv (literature), predictions\_structure.csv (structure), one row per buffer, sorted by
  $P_"dom"$: $z_a$, the pKa, ΔH° and ΔCp° used, then for Q and D the model value, corrected mean, 90 % interval
  and measured value, then $P_"extends"$ (per-candidate $P_"miss"$), $P_"dom"$, front membership and whether the
  buffer is a candidate (one of the 145).
