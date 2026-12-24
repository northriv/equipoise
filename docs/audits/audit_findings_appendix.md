# Appendix: all audit findings (base commit 6c83ea9)

Generated from the audit records. *Claim* is the wording after an independent agent tried to refute the finding; *Evidence* quotes that agent's own runs. Script names refer to the audit container and are not included. Findings marked **not independently verified** were reported by one agent only. Line numbers are for 6c83ea9, except in sections H and I (e4946f7, v0.12.0).

## A. Commit 6c83ea9: vapor growth, synthesis and PXRD modules

### XRD-1: About 40 elements silently use a crude Thomas-Fermi-like form factor, 10-20% too high, which biases intensities by 25-59% and wt% by 5-8 points

- Status: **confirmed**, wrong_result
- Location: src/equipoise/powder_xrd.py:119-122 (fallback), reached from simulate_powder_xrd (docstring at line 173 says 'with Cromer-Mann form factors') and unmix_multiphase_xrd_weights
- Claim: powder_xrd.py:119-122. 43 of the 81 supported elements have no Cromer-Mann row and silently use Z/(1+s^2/s_z^2)^2. Heavy elements are 4-20% too high for s=0.1-0.6. P swings from +19% to -32%, Be from +24% to -69%. simulate_powder_xrd (docstring lines 172-175) promises Cromer-Mann factors and gives no flag. Absolute intensities are 4-59% too high in the CeO2, PbTe and Mo cases tested. A 50/50 mix of one fallback phase with one table phase is off by 4-8 wt% points. The error is under 2 points when both phases use the fallback.
- Evidence: Own scripts ff.py and x1.py in . References: ITC 1992 coefficients (cctbx it1992.cpp, downloaded again) and the independent Waasmaier-Kirfel 1995 fit (DABAX f0_WaasKirf.dat). The two agree within about 0.3% on these elements.
Output: 'n table 38 n fallback 43 [He, Be, Ne, P, Ar, Sc, V, Se, Br, Kr, Rb, Nb, Mo, Rh, ... Pb, Bi]'.
code/ITC at s=0.1..0.6: 'P [1.084 1.189 1.141 0.984 0.818 0.679]', 'Mo [1.057 1.142 1.18 1.162 1.089 0.983]', 'Ce [1.071 1.153 1.204 1.204 1.159 1.089]', 'Bi [1.04 1.107 1.149 1.16 1.142 1.094]', 'Be [1.154 1.235 0.957 0.647 0.439 0.31]'.
Absolute intensity ratio code/reference from my own hkl loop: CeO2 111..222 = 1.2633, 1.4162, 1.3351, 1.4536, 1.5861; PbTe 1.04-1.35; Mo 1.28-1.39; MgO 1.0000 (control).
Mixtures made with my own code (true 50/50): CeO2/Si 42.3/57.7; Mo/Si 42.7/57.3 with r_wp 0.0082; PbTe/Si 44.7/55.3; Bi2Se3/Si 45.2/54.8; AlP/Si 45.8/54.2. 5 wt% CeO2 in MgO -> 3.9. Control MgO/NaCl 70/30 -> 70.0/30.0. When both phases use the fallback the error partly cancels: CeO2/PbTe 48.5/51.5, and Bi2Se3/PbSe true 95/5 -> 94.9/5.1.
- Impact: High. Tellurides, selenides, bismuthides, molybdates, tungstates, phosphates and most lanthanides are affected. Peak positions are right, relative intensities within one phase move by a few percent, and wt% against a table-element phase is 10-22% low (relative). r_wp may give no hint.

### XRD-2: Anomalous dispersion f'+if'' is ignored and not disclosed; with the default Cu K-alpha this biases Fe/Co/Ni phase fractions by 4-8 points

- Status: **confirmed**, wrong_result
- Location: src/equipoise/powder_xrd.py:231 (f_hkl uses f0 only); docstring line 173 'Simulate an exact ... pattern'
- Claim: powder_xrd.py:221-231. f' and f'' are omitted and this is not disclosed. With the default Cu K-alpha1, a 50/50 mix of a Ni, Co, Cu or Fe phase with a light-element phase is returned 4-9 points too low in the metal phase. Mn is about 2 points low. The effect cancels when both phases contain the same metal (FeO/Fe 50.2/49.8).
- Evidence: Own script x1.py with f'/f'' from the Cromer-Liberman table (DABAX f1f2_CromerLiberman.dat, not the Henke set the auditor used) at 8047.78 eV: Ni -3.002/0.509, Co -2.364/3.614, Fe -1.131/3.197, Cu -1.962/0.589, Mn -0.529/2.805. Brennan-Cowan gives the same values within 0.06.
True 50/50, code result without -> with dispersion in the data: NiO/MgO 50.0 -> 41.4 (r_wp 0.070); CoO/Si 50.0 -> 43.6; Cu/Si 50.0 -> 43.8; Fe/Si 50.0 -> 46.3 (r_wp 0.0052); MnO/Si 50.0 -> 47.9; MgO/Si 50.0 -> 49.6; FeO/Fe 50.0 -> 50.2.
Line 231 uses f0 only, there is no f'/f'' argument, and the docstring calls the pattern 'exact'.
- Impact: Medium. It matters for Ni, Co, Cu and Fe phases mixed with light phases on a Cu tube, which is a common case. Leaving out f' is a normal simplification for a stick pattern, but not for a function described as quantitative wt%.

### PBX-1: A target element with no dissolved species in the pool is reported as fully stable at every pH, so a soluble crystal is declared safe to wash

- Status: **confirmed**, wrong_result
- Location: src/equipoise/pourbaix_leaching.py:172-225 and 242-314; BUILTIN_AQUEOUS_IONS at line 80
- Claim: pourbaix_leaching.py:172-225 and 242-314. If the pool has no aqueous species for a non-(O,H) element of the target, the target gets 0 meV/atom at every pH and passes as stable, with no error or warning. BUILTIN_AQUEOUS_IONS (lines 80-103) covers only K, Na, Li, Ba, Sr, Ca, Mg, La, Fe, Ni, Cu, Zn, Al, Cl, F, C, N and S. An acid-soluble Nd2O3, Y2O3 or MnO crystal therefore gets 'optimal pH 1'.
- Evidence: Own script p1.py, pool = all built-in ions + K2CO3 + target:
'Nd2O3 builtin only safe [1..13] opt 1.0 E(pH1)=0'; with Nd3+ (-671.6 kJ/mol) 'safe [12, 13] opt 12.0 E(pH1)=1907'.
'Y2O3 builtin only safe [1..13] opt 1.0'; with Y3+ 'safe [10..13] opt 11.0 E(pH1)=1641'.
'MnO builtin only safe [1..13] opt 1.0'; with Mn2+ 'safe [12, 13] E(pH1)=1297'.
'warnings 0'. decomposition_products is {} in the faulty case, which is the only trace.
The opposite failure is conservative: a flux with no ion (PbF2 without Pb2+) gives window False.
- Impact: High. The output is a recommendation to wash the crystal in acid. The user can avoid it by adding the ion, but nothing tells them it is missing.

### PBX-2: Default activity of 1e-6 M declares practically insoluble salts (BaSO4, CaF2) washable

- Status: **partly confirmed**, robustness
- Location: src/equipoise/pourbaix_leaching.py:250-252 and 293-296
- Claim: pourbaix_leaching.py:250-252. One aqueous_activity_M (default 1e-6 M, the corrosion convention) is applied to both target and flux. With the default 50 meV/atom threshold, sparingly soluble BaSO4, CaF2 and SrSO4 pass as washable. The numbers are correct for a 1e-6 M solution. What is missing is a separate flux activity, or a statement that 'dissolves spontaneously' means only 'above about 1e-6 M'.
- Evidence: Own script p1.py, target TiO2, pH 1-13. BaSO4 (ideal solubility 1.0e-05 M) at 1e-6: window True, 60 meV/atom; my hand value is 60.09. CaF2 (3.3e-04 M): True, 161 meV/atom. SrSO4 (5.9e-04 M): True, 164 meV/atom. All three are False at 1e-4 and above. NaCl (6.1 M from the same energies) is True up to 0.1 M but False at 1.0 M.
The thermodynamics is right. The activity and both thresholds are ordinary keyword arguments in the signature.
- Impact: Medium to low. Common soluble fluxes are unaffected. Sulfate and fluoride residues get an over-optimistic answer at default settings. This is a poorly chosen shared default rather than a wrong formula.

### VER-1: The PXRD and Pourbaix checks cannot detect most physics errors, and the check names claim coverage that is not there

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:5102-5163 and 5238-5243; tests/test_synthesis_suite.py:229-326
- Claim: cross_check.py:5102-5163 and 5238-5243, tests/test_synthesis_suite.py:229-326. No PXRD or Pourbaix check compares with a known pattern, a form factor at s>0, an LP value, a wavelength, a tabulated ion energy or an Eh-dependent boundary. The record names claim 'unmixing' and 'selective_wash', which are not in the measured errors. Nine single physics errors and six combined errors pass everything.
- Evidence: Own mutation harness mut.py on my own copy, running the real _suite_dfpt_tensors_elasticity_and_distributions and both unit-test classes for every mutant.
Survive both ('unit: OK suite: passed True'): LP without 1/cos; LP = 1; f0(2s); doubled Debye-Waller; Mg coefficients replaced by Ca; Cu Ka1 changed to 1.550598; Eh sign flipped; CO3^2- off by 20 kJ/mol; Fe2+ sign error.
Six errors at once: 'unit: OK suite: passed True ... powder_xrd 5.25e-16, pourbaix 4.44e-16'.
Caught: 1/V (suite 1.0, but the unit tests stay OK); pH sign (suite 1.22, unit tests OK); w = s/rho (unit test fails, suite passes).
The unit test named test_xrd_supercell_invariance_unmixing_... contains no supercell comparison. docs/verification_policy.md:30 defines self_consistency as an internal relation of one code path; the MgO vs 2x-cell check is that, but it is declared 'analytic' at cross_check.py:5238.
- Impact: High for confidence in the '85/85 verified' statement for these modules, and none for today's numbers: LP, |F|^2/V^2 and the Pourbaix potential are correct. XRD-1 and XRD-7 are real defects that these checks let through.

### XRD-3: include_ka2_doublet=True with a Mo or Co wavelength silently uses the Cu K-alpha2 line and creates ghost peaks

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/powder_xrd.py:163
- Claim: powder_xrd.py:163. ka2_wavelength_angstrom defaults to the Cu line whatever wavelength_angstrom is, and only the Cu Ka2 constant is exported. With Mo or Co plus include_ka2_doublet=True, the pattern contains Cu Ka2 ghost peaks at 10% (Mo) or 70% (Co) of the maximum, with no message. Fitted wt% in my tests moved by only 0.3-2.3 points, because the ghost pattern scales with the same structure factors.
- Evidence: Own scripts x2.py and x5.py, Si, 5-90 deg, with python warnings turned into errors (none raised):
'Mo ... extra peak at 28.52: 10.0% of max (right Ka2: 0.00%)', r_wp 0.349.
'Co ... extra peak at 28.52: 70.1% of max (right Ka2: 0.00%)', r_wp 0.635.
The wt% effect is small, contrary to the report: Mo MgO/Si 50/50 -> 48.4/51.6, Co MgO/Si -> 47.7/52.3, NaCl/Si -> 50.4 (Mo) and 49.7 (Co), 5% NaCl -> 6.4 (Mo) and 5.5 (Co).
- Impact: Medium. The simulated pattern is plainly wrong and could be read as impurity lines. The claim that wt% fits are 'badly wrong' is not supported. r_wp of 0.35-0.64 would alert the user.

### XRD-4: Mixed and partially occupied sites cannot be represented; a CIF with a mixed site gives the pattern and density of only the first element

- Status: **confirmed**, robustness
- Location: src/equipoise/powder_xrd.py:217-231 (CrystalSite has no occupancy; the CIF parser at src/equipoise/abinitio.py:1789-1815 drops the second atom)
- Claim: CrystalSite has no occupancy. parse_cif_structure (abinitio.py:1789-1815) keeps the first atom of a mixed site at full weight, drops the second as a duplicate, and records the issue only in its 'warnings' list. simulate_powder_xrd neither sees nor documents this, so intensity ratios and density depend on CIF row order. Vacancies are also ignored.
- Evidence: Own script x3.py, rock-salt Ni0.5Mg0.5O CIF with FCC operations:
Ni row first -> 'NiO 8 rho 6.725 [(1,1,1) 76.4, (2,0,0) 100.0, (2,0,2) 54.5]'
Mg row first -> 'MgO 8 rho 3.629 [(1,1,1) 10.6, (2,0,0) 100.0, (2,0,2) 52.4]'
'true rho 5.177 py warnings 0'.
A vacancy fails too: Ni0.8O gives rho 6.725 against the true 5.668.
parse_cif_structure does return two strings in result['warnings'].
- Impact: Medium. Doped and solid-solution crystals are common. The parser warning reduces the silence only if the user reads that list. The root limitation is in abinitio.py, outside this commit's new modules.

### PBX-3: temperature_K changes only the kT factors; 298 K formation energies are used at any temperature without a flag

- Status: **confirmed**, wrong_result
- Location: src/equipoise/pourbaix_leaching.py:106-155 (docstring line 137 writes mu_S(T, a_S))
- Claim: pourbaix_leaching.py:106-155. temperature_K changes only the kT factors, while all formation energies stay at 298.15 K (stated on PourbaixSpeciesSpec, not on the functions). At 80 C pKa1 is 1.0 and pKa2 1.4 units too low, and the O2/H2O potential is 46 mV too high. The direction is not wrong at 80 C, as the auditor wrote: the true shifts are about 0 and -0.2, and the code gives -1.0 and -1.6. Leaving temperature_K at 298.15 gives a better carbonate answer than setting the real temperature.
- Evidence: Own script p1.py: code at 353.15 K gives pKa1 5.37, pKa2 8.72 and OER 1.2289 V.
References: Plummer-Busenberg 1982, recomputed: 25/60/80/100 C pKa1 6.35/6.29/6.34/6.43, pKa2 10.33/10.14/10.13/10.16. A van 't Hoff estimate from NBS enthalpies with dCp=0 gives 6.16 and 9.92 at 80 C. dG(H2O,l,353.15 K) from dH, S and Cp is -228.31 kJ/mol, i.e. 1.1831 V.
No warning is raised.
- Impact: Medium for hot-water washing at 60-100 C, none at room temperature. I raised it from documentation because using the parameter as intended makes the result worse.

### XRD-5: Lattice refinement reports sigma = 0 when the number of peaks equals the number of parameters, and its error bars ignore zero shift and sample displacement

- Status: **confirmed**, robustness
- Location: src/equipoise/powder_xrd.py:501-504
- Claim: powder_xrd.py:501-504. When the number of peaks equals the number of parameters, dof is forced to 1 and sigma is returned as exactly 0 instead of undefined. There is no zero-shift or displacement term, and the docstring does not say so. Typical instrument offsets give errors 5-8 times the reported sigma. The sigma is fair for random peak errors.
- Evidence: Own script x2.py: '1 peak a 5.40162889848122 sig 0.0' (true 5.43102); two hexagonal peaks: sigma 0.0 and 0.0; three orthorhombic peaks: 0.0, 0.0, 0.0.
Si, 7 peaks: zero shift 0.05 deg -> a error -0.00280, sigma 0.00036 (7.8 times). Displacement 0.1 mm at R=240 mm -> +0.00205, sigma 0.00037 (5.6 times).
Random 0.01 deg noise, 3000 trials: std(a) 2.46e-4, rms sigma 2.18e-4 (fair). The docstrings contain none of 'zero', 'displace' or 'systematic'.
- Impact: Medium to low. Sigma = 0 is misleading only for minimal peak lists. The missing systematic term matters for small a(x) trends. max_two_theta_residual_deg (0.035 deg in these cases) is a partial clue.

### XRD-6: The origin convention of the Hendricks-Teller block form factors is not documented; natural centre-based values give very different (00l) intensities

- Status: **confirmed**, documentation
- Location: src/equipoise/powder_xrd.py:606 and 629 (docstring of simulate_hendricks_teller_stacking_diffraction)
- Claim: powder_xrd.py:588-606 and 629. The formula is exact, but each f_a must be referred to the block boundary, and the docstring does not say so. Real centre-based values give correct peak positions but wrong (00l) intensity ratios, by 3.5 times for l=1 in this example. The callable form allows the exp(i q d_a/2) factor.
- Evidence: Own Monte Carlo in x3.py, 20000 explicit 60-layer stacks, d = 5.0 and 9.5 A. The code with real f matches scatterers at the lower face: z between -1.2 and 1.5. For scatterers at the block centre z reaches 3822. Multiplying f by exp(i q d/2) restores agreement with the centre case: z between -1.3 and 1.7.
Perfect alternation, l=1..6: code [111. 145.4 387.8 81.3 182.9 375.4], centre origin [32. 392. 32. 392. 32. 392.].
- Impact: Medium to low. It matters only to users who compare (00l) intensities, where the natural input for a centrosymmetric block gives a wrong ratio.

### PBX-4: A number passed as eh_V_for_pH_fn is silently ignored

- Status: **confirmed**, robustness
- Location: src/equipoise/pourbaix_leaching.py:248 and 271-275
- Claim: pourbaix_leaching.py:248 and 271-275. Any non-callable eh_V_for_pH_fn, such as the float -0.5, is silently replaced by the default E_OER - 0.35 V.
- Evidence: Own script p1.py: 'eh None 3.0 0.7014', 'eh -0.5 3.0 0.7014', 'eh lambda 3.0 -0.5'. Line 272 tests callable() and everything else falls through to the default. The type hint is Optional[object].
- Impact: Low. The name ends in _fn, so a number is a misuse, and optimal_eh_V shows the potential actually used. A TypeError would be enough.

### PBX-5: A stable phase still lists decomposition and dissolved products

- Status: **confirmed**, documentation
- Location: src/equipoise/pourbaix_leaching.py:210-223
- Claim: pourbaix_leaching.py:210-223. For a stable phase, decomposition_products and dissolved_aqueous_products list the nearest competing set (from the hull without the query phase) rather than products that form. The report class does not explain this.
- Evidence: Own script p1.py: PourbaixPointReport(phase_name='CaCO3', pH=10.0, energy_above_pourbaix_hull_meV_per_atom=0.0, is_thermodynamically_stable=True, decomposition_products={'Ca2+': 1.0, 'HCO3-': 1.0}, dissolved_aqueous_products=('Ca2+', 'HCO3-')).
- Impact: Low. It misleads only code that tests dissolved_aqueous_products without checking is_thermodynamically_stable.

### XRD-7: The Yb Cromer-Mann coefficients are not the International Tables values

- Status: **confirmed**, wrong_result
- Location: src/equipoise/powder_xrd.py:79
- Claim: powder_xrd.py:79. The Yb row, labelled ITC Table 6.1.1.4, is not the ITC entry for Yb, Yb2+ or Yb3+. f0 is within 3% up to s=0.6, 8% high at s=0.8 and 10% high at s=1.0. f0(0) is still 69.99, so a check on Z cannot see it.
- Evidence: Own script ff.py against ITC and, independently, Waasmaier-Kirfel, at s = 0, .2, .4, .6, .8, 1.0, 1.3:
Yb code [69.99 58.77 45.63 37.03 30.95 25.85 20.18]
Yb ITC [69.96 59.36 46.01 35.97 28.7 23.42 18.56]
Yb WK [69.98 59.38 46. 36. 28.69 23.4 18.57]
Maximum deviation 2.47 e. ITC Yb is a = 28.6641, 15.4345, 15.3087, 2.98963. The code's a1 = 28.1209 equals the Yb2+ a1, but the other values match neither Yb2+ nor Yb3+. All other 37 rows agree with ITC within 0.023 e.
- Impact: Low with Cu radiation (at most about 6% in intensity), moderate at high angle with Mo. Only Yb compounds are affected. The fix is one line.

### XRD-8: wt% is always normalised to 100% over the listed phases; missing or amorphous material is not mentioned, and an empty fit returns all zeros

- Status: **confirmed**, documentation
- Location: src/equipoise/powder_xrd.py:426-430
- Claim: powder_xrd.py:426-430. Fractions are always normalised over the supplied crystalline phases, which is normal without an internal standard but is not stated. An empty fit returns all zeros with a near-zero residual. r_wp is an unweighted residual that includes the background, not the standard weighted-profile R.
- Evidence: Own script x2.py: MgO/NaCl/Si 40/30/30 fitted without Si -> MgO 57.1, NaCl 42.9, r_wp 0.600. Flat data -> both 0.0, r_wp 1.4e-15. With a broad amorphous halo added to a 40:30 mix -> 57.0/43.0, r_wp 0.080. Neither docstring mentions normalisation to the supplied phases, a missing phase or an amorphous part.
- Impact: Low to medium. This is a standard property of the method. The missing sentence matters most for glassy residues and unlisted impurities.

### SAT-01: Container audit returns "safe" with no warning when the pool holds no reaction-product phase for the container/sample pair

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/container_compatibility.py:131-199 (status logic 186-191)
- Claim: container_compatibility.py:160-193: if phase_pool has no product phase for the container/sample pair, attack = 0.00, warnings is empty and status is 'safe'. No field distinguishes 'evaluated and inert' from 'no product data'. K2CO3 on quartz changes from 'safe' to 'incompatible' (-86 meV/atom) once K2SiO3 and CO2 are supplied.
- Evidence: Own run a_cont.py, pool = sample only, SiO2_quartz: K2CO3 @1200 K, LiF @1200 K, Na @900 K, Bi2O3 @1150 K all print 'SiO2_quartz safe attack 0.00 () ()' (no products, no warnings). Adding K2SiO3 + CO2 to the same K2CO3 pool (298 K dHf and S, from memory) gives 'incompatible attack -86.45 (CO2, K2SiO3)'. The docstring (line 120) does say products are searched in phase_pool, so the hull result is right for its input. The word 'safe' is not.
- Impact: High in practice, because the output is a safety verdict and the default failure mode is a silent pass. It is a missing-data problem, not a formula error.

### SAT-02: p_o2_bar is not coupled to the corrosion hull, so oxidative attack of the container is missed in air

- Status: **confirmed**, wrong_result
- Location: src/equipoise/container_compatibility.py:146-172
- Claim: container_compatibility.py:117 promises an audit 'at (T, p_O2)', but p_o2_bar only picks the air or inert service limit (lines 135-145). The hull at lines 160-166 is closed unless open_chemical_potentials_eV is passed separately. O2-consuming corrosion is missed even when both the product and O2 gas are in phase_pool, and no warning is given.
- Evidence: a_cont.py, Pt + Li2O with Li2PtO3 in the pool, set 0.5 eV/fu below Li2O + Pt + O2(1 bar) at 1200 K. air: 'Pt safe attack 0.00'; air with an O2 gas phase also in the pool: 'Pt safe attack 0.00'; mu_O(0.21 bar) passed by hand: 'Pt incompatible attack -112.87 (Li2PtO3)'. Hand value per conserved atom: -112.872 meV. Reading the code: p_o2_bar is used only at lines 135-145.
- Impact: High for Pt/Ag/Au with alkali or alkaline-earth fluxes in air. Mitigation: the keyword open_chemical_potentials_eV exists and gives the right answer. Automatic coupling would need the pool's O reference, so at least a warning is due. The Li2PtO3 stability used here is an assumed value.

### SAT-03: Getter/solid-buffer branch gives p_O2 wrong by about 11 decades when given ordinary (Ellingham) reaction dH, dS per O

- Status: **confirmed**, wrong_result
- Location: src/equipoise/post_growth_annealing.py:111-125
- Claim: post_growth_annealing.py:105-118: delta_mu_O = dH - T*dS is right only if (dH, dS) are referred to O2 at 0 K with the O2 entropy left out. The docstring says only '(dH, dS) per O atom', while the two other buffer branches use standard Ellingham dG0(T). Standard M + 1/2 O2 = MO values omit the +0.5*mu_O2(T, 1 bar) term, so log10 pO2 is 11.0 decades too high at 1000 K and 11.4 at 1300 K, and delta_mu_O is 1.1 to 1.5 eV too high. No test or cross-check covers this branch.
- Evidence: b_redox.py. Reference: O'Neill & Pownceby (1993) muO2(NNO) = -478967 + 248.514T - 9.7961 T lnT (from memory; it agrees with Huebner-Sato -24930/T + 9.36 within 0.11). Tangent at 1100 K gives dH = -234.1 kJ and dS = -85.06 J/K per O. Getter branch: 1000 K pub -15.57 code -4.53; 1300 K pub -9.93 code +1.52; delta_mu_O at 1000 K true -2.640, code -1.545 eV. The function's own reactions fed through the getter branch: H2/H2O -8.97 vs -20.02, CO/CO2 -9.39 vs -20.43 (1000 K). With dH, dS that exclude the O2 gas term: -15.56, -13.35, -9.91, which is correct. A web search did not confirm the buffer coefficients, but the internal H2/H2O and CO/CO2 comparison does not depend on them.
- Impact: High for solid-getter or buffer anneals, since tabulated Ellingham data is the natural input. The other three branches are correct.

### SAT-04: Crank-Nicolson oscillates after an atmosphere switch: surface stays at 0.72-0.90 when it should be 0

- Status: **confirmed**, wrong_result
- Location: src/equipoise/post_growth_annealing.py:452-519 (step_counter < 4 at line 484)
- Claim: post_growth_annealing.py:467: backward-Euler damping is used only for the first 4 substeps of the whole schedule. Any later jump, either in c_eq or a fast T rise after a cold first segment that used up the 4 damped steps, is integrated by undamped Crank-Nicolson at mesh Fourier numbers of order 100. With default settings the surface can read 0.72 where 0 is correct, or 0.28 where 1 is correct, with negative or >1 concentrations. The average is off by 0.013 to 0.04.
- Evidence: c_fick.py. a = 250 um, D = 1e-8, 24 h at c_eq = 1 then 24 h at c_eq = 0, defaults: slab avg 0.0386 vs exact 0.0259, surf 0.719, min -0.050 (mesh Fourier number 369). Sphere avg 0.0389 vs 0.0000, surf 0.724. With 400 substeps: 0.0259 and 0.000. Surface exchange k = 1e-4 cm/s does not cure it (surf 0.597, fine 0.001). The auditor's statement that single-atmosphere runs are not affected is wrong: 60 s at 300 K, plunge to 1000 K, 24 h, c_eq = 1 throughout: avg 0.9604 vs exact 0.9732, surf 0.281 (should be 1.000), max 1.050. For a 240 h hold: avg 0.9566 vs 1.0000, surf 0.091. A 60 s ramp after a 60 s cold hold still gives surf 0.730. Slow ramps (1 h or 5 h from 300 K, no cold hold) are fine.
- Impact: High for two-stage anneals and for hot-insertion or fast-ramp schedules with default substeps. More severe and broader than the auditor stated. Single-segment isothermal runs and slow ramps are fine.

### SAT-05: Kinetic-trap flag is False when the target is well above the hull (uphill final step)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/solid_state_synthesis.py:368-369
- Claim: solid_state_synthesis.py:354 (not 368-369): the trap condition uses abs(final_dg) < threshold, so a final step that is uphill by more than the threshold is treated as well driven. A target 16.7 or 50 meV/atom above its intermediates gets has_kinetic_trap_risk = False, while one at +10 gets True. The test should be final_dg > -threshold.
- Evidence: e_ss.py, A+B+C with AB = -0.40 eV/fu, threshold 15: E(ABC) = -0.43 final -10.000 trap True; -0.37 final +10.000 trap True; -0.35 final +16.667 trap False; -0.25 final +50.000 trap False. First step -200 (AB) in every case. Hand value (E(ABC)-E(AB))/3 matches.
- Impact: Medium. The flag is inverted for metastable targets, but the positive final_step_driving_force is still returned, so a careful user can see it. All indirect routes to one target share the value, so ranking among them does not change.

### SAT-06: With open elements, final_step_driving_force is per total atom while the other driving forces and the threshold are per conserved atom

- Status: **confirmed**, wrong_result
- Location: src/equipoise/solid_state_synthesis.py:307-312, 368-369 (normalisation from phase_stability.py:835)
- Claim: solid_state_synthesis.py:304 and 353-354: in open-element mode the inverse hull distance is per total atom, while total and first-step driving forces are per conserved atom. The final step is under-reported by n_closed/n_total (3/7 for ACBO4). Sets with |final| between 15 and 35 meV per conserved atom are wrongly flagged as traps.
- Evidence: e_ss.py, ACBO4 with open O, mu_O = 0: 75 meV/fu below ABO3 + CO gives 'tot -158.333 first -200.000 final -10.714 trap True'. Per conserved atom -25.00, per total atom -10.71. At 105 meV/fu (-35.00 per conserved atom) final = -15.000. So the 15 meV threshold acts as 35 meV in the units of the other fields. Source: phase_stability.py norm_to_atom = n_closed/n_atoms.
- Impact: Medium to high for oxide synthesis with open O. It affects the reported value, the trap flag and the first sort key. When the target forms at the first interface the final value is dg_total and the units are consistent.

### SAT-07: Ampoule "is_safe" accepts stresses above the maker's recommended silica design stress and ignores viscous creep up to 1473 K

- Status: **confirmed**, robustness
- Location: src/equipoise/container_compatibility.py:315-318, 353-366
- Claim: container_compatibility.py:292-294, 331-342: the Lame stresses are right, but is_safe with defaults accepts hoop stress up to 12 MPa, against the maker's 6.8 MPa design stress. softening_point_K = 1473 K is really about 15 K below the annealing point (the datasheet softening point is 1956 K). No time-dependent creep or external-pressure collapse is considered, and the docstring does not say so.
- Evidence: Web search of Momentive pages: tensile strength 4.8e7 Pa, recommended design stress 0.68e7 Pa; strain 1120 C, annealing 1215 C, softening 1683 C. Code defaults: 48 MPa, SF 4, i.e. up to 12 MPa. a_cont.py 10/13 mm: 1300 K 20 bar hoop 7.31 MPa SF 6.57 safe True; 23 bar 8.48 MPa SF 5.66 safe True. Creep (f_extra.py, viscous thick cylinder, viscosity interpolated between strain and annealing points), 10/12 mm for 7 d: 1373 K 12 bar 2 %; 1423 K 12 bar safe True 11 %; 1470 K 10 bar safe True 48 %. Evacuated 0.2 mm wall tube at 1472 K: SF inf, safe True.
- Impact: Medium. strength, safety factor and limit temperature are all adjustable arguments, but the default verdict 'safe' for a week at 1420-1470 K and about 10 bar corresponds to tens of percent wall strain in my order-of-magnitude estimate.

### SAT-08: Several charge states of one site are filled independently, so vacancies can exceed the number of sites

- Status: **confirmed**, wrong_result
- Location: src/equipoise/post_growth_annealing.py:213-224
- Claim: post_growth_annealing.py:198-209: each BrouwerDefectSpec gets its own independent site occupancy. Charge states of one site do not exclude each other, and the summed vacancy count can exceed the number of sites (6.6 of 3 in the extreme case). There is no input for shared sites and no warning. The error is of order the site occupancy, below 0.1 % for occupancies below 1e-3.
- Evidence: b_redox.py against my own shared-site partition function solved by bisection, 3 O sites, V0/V+/V2+, 1200 K, Eg = 3 eV. Strongly reducing energies (1.2/-0.8/-2.6): p = 1e-15 code sum 6.633, Ef 2.935; shared-site sum 3, Ef 2.449. Moderate (3.0/1.0/-1.0): p = 1e-15 code 2.427 vs 2.361; p = 1e-8 0.0048081 vs 0.0048057. Dilute (4.2/2.2/0.2): equal to 3e-5 relative.
- Impact: Low to medium. The unphysical case needs very negative formation energies. It matters only when delta is a sizeable fraction of the site count and several charge states are entered.

### SAT-09: Short-time annealing profiles: default grid under-reports uptake by up to 58 %, and surface_concentration is the outer cell centre, not the surface

- Status: **confirmed**, wrong_result
- Location: src/equipoise/post_growth_annealing.py:394, 521-556
- Claim: post_growth_annealing.py:404-405, 441-444, 511: with the default 80 uniform cells the uptake is low by 12 % at Fo = 1e-4 and 58 % at 1e-5, without a warning. surface_concentration is the outermost cell centre c_vec[-1], half a cell inside, and reads 0.1-0.9 for Fo <= 1e-3 when the Dirichlet surface value is 1.
- Evidence: c_fick.py against my own 2e5-term series (slab, sphere) and Bessel series / short-time expansion (cylinder), default grid. Slab Fo = 1e-5: 0.00150 vs 0.00357 (-57.9 %), surf 0.116; 3.5e-5: -31.4 %, surf 0.328; 1e-4: -12.0 %, surf 0.595; 1e-3: -1.1 %, surf 0.887; 1e-2: -0.2 %. Cylinder and sphere show the same relative errors.
- Impact: Medium. It affects thick crystals with slow diffusion (0.5 mm half-thickness, D = 1e-12 cm2/s, 24 h: about 31 % low). n_radial_cells can be raised, but nothing tells the user to. Correct to 0.2 % for Fo >= 1e-2.

### SAT-10: Closed-form precursor balance rejects carbonate routes: BaCO3 + TiO2 -> BaTiO3 raises ValueError

- Status: **confirmed**, robustness
- Location: src/equipoise/solid_state_synthesis.py:320-335
- Claim: solid_state_synthesis.py:313-324: precursors are balanced against 1 f.u. of target with no by-products, so carbonate, hydroxide or nitrate routes raise ValueError even when CO2 is in phases and O is open. They work only if C (H, N) is also declared open. Neither the docstring nor the error message says this.
- Evidence: e_ss.py with BaCO3, TiO2, CO2, BaTiO3: mu = None and {'O': 0.0} both raise "ValueError Precursor set ('BaCO3', 'TiO2') cannot balance target 'BaTiO3' non-negatively." With {'O': 0, 'C': 0}: tot -410.000, forms BaTiO3. evaluate_interfacial_pair_reaction on the same pair returns BaTiO3 + CO2.
- Impact: Medium. These are the standard precursors for oxide synthesis. The failure is loud and has a workaround.

### SAT-11: final_step_driving_force is the target's inverse-hull depth, identical for every non-direct precursor set, not the drive left after the reported first step

- Status: **confirmed**, documentation
- Location: src/equipoise/solid_state_synthesis.py:304-312, 368
- Claim: solid_state_synthesis.py:298-304, 353: for every set whose first interface does not form the target, final_step_driving_force is the target's inverse hull depth, independent of precursors and of first_step_products. A code comment at line 298 says so; the public docstring and field name do not. It is a recognised worst-case proxy, not the drive left after the reported first step.
- Evidence: e_ss.py, A-B-C-D with AB, CD, ABCD: ('A','B','C','D') first CD -250 final -5.000; ('AB','C','D') first CD -250 final -5.000; ('A','B','CD') first AB -150 final -5.000; all trap True. Hand value after CD forms from A+B+C+D: A+B+CD -> ABCD = (-0.82+0.50)/4 = -80 meV/atom; the auditor's -105 belongs to their own energies.
- Impact: Low to medium. Indirect routes tie on this key and share one trap verdict, so the ranking between them falls to the total driving force. This is a labelling problem, not a wrong number.

### SAT-12: TTT cross-check S(R_c) = 1 is tagged "analytic" but compares the code with itself and passes with a wrong nucleation model

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:5165-5188, 5244-5246
- Claim: cross_check.py:5165-5188, 5244-5246: S(R_c) = 1 and X = 0.01 hold for any tau(T), so the 'analytic' tag is right only for the two wetting-factor values. The record's reference text also names the JMAK Avrami law, which is not checked. The barrier, Zeldovich factor, attachment rate, growth velocity and pi/3 coefficient have no check anywhere. The unit test has the same gap.
- Evidence: d_ttt.py repeats the suite formula with evaluate_cnt_jmak_point patched in memory. orig (Rc 5071.11, err 8.67e-16). jmak_rate = 1e-3*(2+sin(T/50)), i.e. no physics at all: (4.963, 8.67e-16). Wrong JMAK with I*u^2: (116545, 8.67e-16). All pass the 1e-6 tolerance. docs/verification_policy.md:30 defines self_consistency as 'an internal relation of one code path; both sides share the same bugs'.
- Impact: Medium for trust in the map and README. The code itself is correct: my own CNT and JMAK derivation agrees to 1.5e-12.

### SAT-13: "Exact" critical cooling rate is 1.6-3.4 times the rate from the direct JMAK integral with the same I(T) and u(T)

- Status: **confirmed**, documentation
- Location: src/equipoise/ttt_kinetics.py:297-307, 398-402
- Claim: ttt_kinetics.py:286-293, 377-380: the Scheil integral is computed exactly as written, but additivity is not exact when I(T) and u(T) have different T dependence. Compared with the direct JMAK integral of the same I and u, R_c is 1.9 to 3.2 times too high in my four cases, and trajectory_transformed_fraction at R_c is 14 to 100 times too high. The docstring calls the rate 'exact' and does not state the isokinetic assumption, although an inline comment says 'Isokinetic JMAK mapping'.
- Evidence: d_ttt.py with my own I(T), u(T) and direct extended volume (4pi/3) int I [int u dt]^3 dt, 8000 points. default: Rc code 5071.11, own Scheil 5071.11, full 2018.81, ratio 2.512; X at Rc code 0.01, direct 0.000252. Other cases: gamma 0.02 ratio 2.747; Ed 2.5 eV, Teq 1500 ratio 3.199; gamma 0.008 ratio 1.928.
- Impact: Low to medium. The bias is conservative, and the Cahn-Scheil rule is standard and named. A caveat in the docstring is enough.

### SAT-14: Heterogeneous nucleation uses every bulk atom as a wall site and the full-sphere attachment area; not documented or adjustable

- Status: **confirmed**, documentation
- Location: src/equipoise/ttt_kinetics.py:134-138
- Claim: ttt_kinetics.py:118-129: contact_angle_deg changes only the barrier (and n*). The site density stays 1/Omega and the attachment area stays that of a full sphere. The docstring does not say so and there is no site-density argument. For real wall nucleation R_c is overestimated by a factor of order 50.
- Evidence: d_ttt.py, site density backed out of the returned rate: theta 180, 90 and 60 deg all give N = 6.667e28 per m3; Rc 5071, 1.043e6, 1.511e8 K/s. For the wall sites of a 1 cm3 melt with 6 cm2 of wall (about 1e22 per m3) R_c would be about 51 times lower (N^(1/4)). Attachment area at line 127 is 4*pi*r*^2 for all theta.
- Impact: Low to medium. The result is an upper bound (safe side) for quenching. The R_c change from the barrier itself (4 decades from 180 to 60 deg) dominates.

### SAT-15: Built-in container Gibbs energy (dfH298 - T*S_abs) is mixed with user pools of formation energies without a convention check

- Status: **confirmed**, documentation
- Location: src/equipoise/container_compatibility.py:52-59, 155-163
- Claim: container_compatibility.py:151-158 adds a missing container with G = dfH298 - T*S298(absolute). Pools in the dfG(T) convention or with DFT total energies are not commensurate. The first turns a real -203 meV/atom attack into 'safe'; the second gives a spurious -4.5 eV/atom attack. The required convention is not stated and not checked.
- Evidence: a_cont.py, BaO on Al2O3 at 1400 K, 298 K dHf and S data from memory, reaction dG -137.27 kJ in both conventions. H-TS pool, container auto-added: incompatible -203.15. dfG(T) pool, container auto-added: 'safe 0.00'. dfG(T) pool including Al2O3: incompatible -203.25. The opposite direction also occurs (g_last.py): with DFT total energies in the pool (SiO2 = -23.7 eV/fu) and builtin SiO2_quartz auto-added, the inert pair gives 'incompatible -4518.1 (SiO2)'.
- Impact: Medium. The dfG(T) case is a silent false 'safe'. The DFT case is obviously absurd to the user. Including the container in the pool under its builtin name avoids both.

### SAT-16: Default nc_per_fu = nv_per_fu = 1.0 is about 700 times a physical effective DOS, and the 300 K reference is undocumented

- Status: **confirmed**, documentation
- Location: src/equipoise/post_growth_annealing.py:176-177, 194, 205-206
- Claim: post_growth_annealing.py:168-169, 188: nc_per_fu and nv_per_fu are 300 K values scaled by (T/300)^1.5, which is not documented. The default 1.0 per f.u. is about 660 times the free-electron-mass value for a 60 A^3 formula unit, so absolute delta in the intrinsic V_O regime is about 76 times too large with defaults. Brouwer slopes are unaffected.
- Evidence: b_redox.py, V_O2+ E = 0.5 eV, 1200 K, 1e-15 bar, Eg = 3 eV: nc = 1 delta -7.038e-05, n 1.409e-04; nc = 1.506e-3 delta -9.251e-07, n 1.85e-06. Ratio 76 = (1/1.506e-3)^(2/3). Reference Nc(300 K, m* = 1) = 2.51e19 cm^-3 times 60 A^3.
- Impact: Medium for absolute delta, none for slopes. It is an arbitrary default rather than a formula error.

### SAT-17: fractional_equilibration returns 1.0 whenever the final c_eq equals the initial concentration

- Status: **confirmed**, wrong_result
- Location: src/equipoise/post_growth_annealing.py:523-524
- Claim: post_growth_annealing.py:506-507: when the last c_eq equals initial_concentration within 1e-15, fractional_equilibration is hard-coded to 1.0 whatever the profile. NaN or None would be right for the undefined ratio.
- Evidence: c_fick.py, 30 s at c_eq = 1 (Fo 0.3) then 2 s at c_eq = 0, c0 = 0: 'frac_eq 1.0 avg 0.4717'.
- Impact: Low. It occurs only for cycles that return exactly to the starting composition. volume_average_concentration remains correct.

### SAT-18: Duplicate defect names silently corrupt delta

- Status: **confirmed**, robustness
- Location: src/equipoise/post_growth_annealing.py:211-223, 257
- Claim: post_growth_annealing.py:197-209, 240: c_map is keyed by name with no uniqueness check, so a duplicated name makes delta use the last concentration twice. In my case delta is 525 times too small, with a clean neutrality residual. The Fermi level is correct because q_tot is accumulated before the overwrite. The Darken factor inherits the wrong delta.
- Evidence: b_redox.py, V+ and V2+ on 3 sites, 1200 K, 1 bar: names ('V_O','V_O') delta -1.496e-04, map {'V_O': 7.48e-05}; distinct names delta -7.851e-02, V1 7.843e-02, V2 7.48e-05. charge_neutrality_residual 6.7e-15 in both cases.
- Impact: Low to medium. Naming both charge states 'V_O' is an easy slip, and the error is silent. A ValueError like the one in build_temperature_hull_entries would fix it.

### SAT-19: Module header promises exact series for slab, cylinder and sphere; the cylinder is not implemented

- Status: **confirmed**, documentation
- Location: src/equipoise/post_growth_annealing.py:1-8, 326, 337
- Claim: The module header (post_growth_annealing.py:6-7) reads as if the exact series covers slab, cylinder and sphere. Only slab and sphere are implemented (line 329). The function docstring lists them correctly. The numerical cylinder branch is correct but untested.
- Evidence: c_fick.py: both exact_isothermal_fick_fractional_uptake and solve_isothermal_annealing_time raise "ValueError Exact series supports geometry='slab' or 'sphere'; got 'cylinder'." grep finds no cylinder diffusion check in cross_check.py or tests/test_synthesis_suite.py. Numerical cylinder solver against my Bessel-zero series: -0.2 % at Fo 0.01, -0.1 % at 0.1 and 0.5.
- Impact: Low. It fails loudly and the numerical route works.

### SAT-20: Pair-reaction optimum is searched on a grid: driving force up to 2.1 % low and a leftover reactant listed as a product

- Status: **confirmed**, robustness
- Location: src/equipoise/solid_state_synthesis.py:172-190, 232-240
- Claim: solid_state_synthesis.py:174-192: exact mixing fractions are added only for single phases on the tie line. For multi-phase products the optimum is taken from the 41-point grid, so the driving force is low by at most 2.4 % and an unreacted reactant usually appears in product_coefficients and dominant_products.
- Evidence: e_ss.py BaCO3 + TiO2: x 0.38, -101.68, {TiO2 0.0027, CO2 0.124, BaTiO3 0.124}; exact x = 0.375, -102.5. g_last.py, constructed metathesis pairs with exact value -100: kink 0.392 gives -98.026; 0.9 gives -98.222; 0.01 gives -98.990; each lists a leftover reactant. Analytic bound: for a piecewise-linear hull with grid step h = 0.024 the relative error is at most h = 2.4 %.
- Impact: Low. The energy error is small. The spurious extra 'product' is cosmetic; the container audit filters out both reactants.

### SAT-21: TTT nose is reported from the grid edge without a flag when the grid does not bracket it

- Status: **confirmed**, robustness
- Location: src/equipoise/ttt_kinetics.py:225-259
- Claim: ttt_kinetics.py:218-253: if the smallest tau is at the first or last grid temperature, that edge is returned as nose_temperature_K and nose_time_s with no flag. The same applies to CCTQuenchReport when t_end_K lies above the true nose.
- Evidence: d_ttt.py: grid 1000-1150 K nose 1000.0 K, 1.485e10 s; grid 400-600 K nose 600.0 K, 0.0978 s; grid 500-1150 K nose 702.0003 K, 0.0315808 s. evaluate_cct with t_end_K = 900 also returns nose 904.69 K, 69.56 s, which is just its lowest sample.
- Impact: Low to medium. The nose value equals the edge temperature, so it is easy to spot in compute_ttt_diagram and less so in the CCT report. critical_cooling_rate is not affected.

### SAT-22: Out-of-range regrind_step_indices are silently ignored

- Status: **confirmed**, robustness
- Location: src/equipoise/solid_state_synthesis.py:510, 541
- Claim: solid_state_synthesis.py:507, 537: regrind indices 0, negative, or beyond the last step are ignored without an error. A regrind on the last step is recorded as done but has no time to act.
- Evidence: e_ss.py, three-point schedule: indices () 0.71858, (0,) 0.71858, (-1,) 0.71858, (5,) 0.71858, all was_reground False; (1,) 0.95392. (2,) = last step: 0.71858 with was_reground True.
- Impact: Low. was_reground in the returned steps shows that nothing happened.

### VK-1: Sealed-ampoule CVT/PVT silently returns a state that violates the agent inventory, with a flux set by a hard-coded 1e-9 cutoff, when the inert/agent fill is small

- Status: **confirmed**, wrong_result
- Location: src/equipoise/vapor_growth.py:1829-1868 (p_lo loop: `if p_lo <= p_sub_max*(1+2e-9): break`; the bisection then runs without a valid bracket)
- Claim: vapor_growth.py:1837-1868. When the sealed fill is below V2/(R T2)*(p_sub(T1)-p_sub(T2)), the loop leaves at line 1847 with no valid lower bracket. The bisection then converges to p_sub(1+~1e-9) and returns it silently. The returned state holds 1.5 to 2e4 times the agent that was fed, contradicting the docstring ('solved self-consistently from conservation'). The flux is set by the 1e-9 cutoff and hardly depends on the fill. Above the threshold, P and J match the exact closed form. I showed this for PVT in inert gas, not for agent-based CVT, where p_sub is usually negligible.
- Evidence: Own derivation for a molecular vapour plus inert gas: P=(n+a p1+b p2)/(a+b), a=V1/RT1, b=V2/RT2. This is valid only if P>max(p1,p2), i.e. n > b(p1-p2). Own script v1_sealed.py compares that closed form with the code, with warnings turned into errors (none was raised).
HgI2-like, 393/385 K, threshold 7.3e-3 mbar:
 fill 1.0e-05 mbar: Ar out/fed 730.8, code J 2.0887e-09, mg/h 3.417
 fill 1.0e-03 mbar: Ar out/fed 7.308, J 2.0889e-09, mg/h 3.417
 fill 5.0e-03 mbar: Ar out/fed 1.462, J 2.0889e-09, mg/h 3.417
 fill 2.0e-02 mbar (valid): code P 6.0702e-05 and J 1.4278e-10, both equal to my closed form, mg/h 0.2336, ratio 1
BiI3-like, 600/540 K, threshold 0.207 mbar:
 fill 1e-05 mbar: ratio 2.073e+04, 66.22 mg/h
 fill 0.1 mbar: ratio 2.073, 66.34 mg/h
 fill 0.3 mbar (valid): 7.183 mg/h, matches the closed form
The same failure appears with the hot and cold ends swapped (540/600 K, 0.01 mbar: ratio 20.73).
- Impact: High for PVT of volatile solids (HgI2, BiI3 type) in evacuated ampoules or with sub-mbar inert gas. The user gets a plausible mg/h, about 10x above the lowest valid-fill value, with no warning. It should raise an error when n(p_lo) >= target.

### VK-2: Sealed CdTe/Ar ampoule (20 cm3, 1-10 mbar Ar) crashes with RuntimeError because the gas-solver tolerance is absolute in moles

- Status: **confirmed**, crash
- Location: src/equipoise/vapor_growth.py:853 (b_norm_inf = max(1.0, ...)), used in the inner convergence test of solve_gas_phase_equilibrium; reached from simulate_cvt_ampoule_transport:1787-1868 and solve_heterogeneous_zone_saturation
- Claim: vapor_growth.py:845-846 use max(1, |b|), so the inner Newton tolerance is an absolute 1e-12 mol. The isobaric loop needs ln P to 1e-7. Models where the species amounts are not fixed uniquely by the elements therefore raise RuntimeError once the feed is below about 3e-6 mol (fixed-P ZnSe+I2) or about 1e-5 mol (sealed CdTe/Ar). For a 20 cm3 ampoule this means up to 10 mbar Ar at 1123 K and up to 15 mbar at 1023 K. The result depends on the unit of amount.
- Evidence: Own scripts v2_scale.py and v2b.py, with my own thermochemistry and a closed-form reference P. CdTe with gas Cd, Te2, Te, Ar, 20 cm3.
1123/1073 K, all with valid P>p1 for 1-10 mbar: Ar 1, 5 and 10 mbar give 'RuntimeError: Isobaric gas equilibrium failed to match P=0.010126662092725221 bar (got 1.012667e-02 bar)'; 15 and 20 mbar are OK.
1023/973 K: 0.3, 1, 5, 10 and 15 mbar all fail; 20 mbar is OK.
Scale test, 3 mbar: scale 1 gives RuntimeError; scale 1000 (n and V together) gives code P 1.801692e-02 and own P 1.801692e-02.
The 3-species model without Te(g) works at both scales.
Fixed-P ZnSe+I2 at 1 bar: n=1e-5 mol OK; 3e-6, 1e-6 and 1e-7 mol give RuntimeError.
- Impact: High for dissociative PVT with residual or low inert fill, which is a normal condition. Ordinary iodine loads (1-5 mg/cm3) are fine. The failure is loud but the message does not point to the cause. Scaling moles and volume by the same factor avoids it.

### VK-3: Rayleigh PVT: a schedule that does not start at 0 is integrated from the wrong initial state

- Status: **confirmed**, wrong_result
- Location: src/equipoise/vapor_growth.py:2330-2334 and 2389-2415
- Claim: vapor_growth.py:2331 accepts f_sched[0]>0. The code then assigns the full charge (sum n = 1) to f_sched[0] and removes only f-f0. The result is wrong under either interpretation of the first point, and f*x_cum+(1-f)*y no longer equals y0. Schedules starting at 0 are exact.
- Evidence: Own exact solution n_i=n_i0 s^alpha_i (v3_rayleigh.py), alpha=(1,3), y0=(.8,.2). I tested both possible readings of a schedule that starts at f0.
Schedule [0.3,0.6,0.9]:
 f 0.9: yB code 0.053068, exact if the charge is at f=0: 0.003861, exact if y0 is the state at f0: 0.007787, mass balance residual +7.347e-02
Schedule [0.1,0.5,0.9]:
 f 0.9: yB code 0.014935, exact 0.003861 or 0.004754, residual +2.313e-02
Schedule [0,0.3,0.6,0.9]: agrees to all printed digits, mass balance 8e-17.
- Impact: High when triggered and silent: a user who asks for output at [0.1, 0.5, 0.9] gets a residual composition wrong by a factor of about 4 at the end of the run. The fix is to prepend 0 or reject f0>0.

### VK-4: max_sublimed_fraction_for_drift_limit is a linear interpolation on the user's output grid and can be several times too large

- Status: **confirmed**, wrong_result
- Location: src/equipoise/vapor_growth.py:2424-2432
- Claim: vapor_growth.py:2418-2426 find the drift-limit crossing by linear interpolation between the user's output points, and this is not documented. With 0.1-wide steps the error is below 3% for volatility ratios of about 3 and 0.05-0.3, but +84% for alpha=30. With a 3-point schedule it reaches 8.5x at alpha=30 and is -21% to +15% for moderate ratios. If the limit is never exceeded, the function returns the end of the schedule, which is only a lower bound.
- Evidence: Own bisection on the exact solution (v3_rayleigh.py), drift limit 0.02:
alpha 30, y0 .01: exact f_safe 0.0051. Code: 3 points 0.043 (true drift there 0.1394), 10 points 0.0093 (0.0363), 46 points 0.0054 (0.0213).
alpha 3, y0 .2: exact 0.0554. Code: 0.0437 / 0.054 / 0.0554.
alpha 3, y0 .02: exact 0.2059. Code: 0.2372 / 0.2062 / 0.206.
alpha .3, y0 .02: exact 0.8704. Code: 0.7997 / 0.8564 / 0.8697.
alpha .05, y0 .05: exact 0.8591. Code: 0.7189 / 0.836 / 0.8589.
- Impact: Moderate, and only for strongly volatile dopants or coarse schedules. A fine schedule converges to the right value. The auditor's 'several times too large' holds only at high volatility contrast.

### VK-5: Verification of the kinetics half is mostly self-referential: 21 of 22 injected formula or unit errors pass the unit tests, and all 22 pass the cross-check records

- Status: **confirmed**, misleading_verification
- Location: tests/test_vapor_growth.py:346-410, 557-600; src/equipoise/cross_check.py:4985-5038, 5223-5228
- Claim: The record 'vapor_growth_bcf_terrace_pde_and_matthews_blakeslee' solves no PDE and has no independent h_c. It re-evaluates the code's own outputs yet is declared 'analytic' at tolerance 1e-10. The Grove record is an identity between the code's own outputs. h_c, r_c, lambda_s, growth rates in um/h and nm/min, depletion length, mg/h, the drift limit and the Rayleigh excess term have no effective check. The Stefan flux, Rayleigh power law, Fuller H2-N2, HK molar flux, partition grid and BCF capture efficiency (finite-difference BVP with a negative control, in the unit tests) are properly tested, so not everything is self-referential.
- Evidence: I built my own mutant set and private copy (v5_mut.py), with positive controls to show that the harness works.
Baseline: unit pass, cross True [].
Positive controls: Stefan flux to arithmetic mean caught by both; Rayleigh ignoring alpha caught by both; Fuller x1.2 caught by the unit test only.
Of 14 other mutants, 13 give 'unit:pass cross:XC True []': MB 8pi to 2pi; MB eps to eps^2; BCF r_c halved; BCF lambda_s x10; BCF rate x1000; BCF 2D barrier x0.1; HK growth rate /60; Grove flux using k_s; Grove depletion length /4; Rayleigh drift limit = end of schedule; Rayleigh excess-term sign flipped; CVT rate per minute; CVT nu_ref ignored. Only the Bauer threshold mutant was caught, by the unit test.
Reading cross_check.py confirms that the BCF/MB record compares eta with tanh(zeta)/zeta, using zeta from the report's own outputs, plus the report's own residual.
- Impact: No wrong number today: my own references agree with the current formulas. The 'verified' label gives no protection for the headline outputs of this half of the module.

### VK-6: Stoichiometric ratio arguments are named the inverse of how they are used

- Status: **confirmed**, documentation
- Location: src/equipoise/vapor_growth.py:1453/1462/1488 (vapor_to_solid_stoich_ratio) and 1999/2012/2034 (precursor_to_solid_stoich_ratio)
- Claim: The arguments vapor_to_solid_stoich_ratio (line 1480) and precursor_to_solid_stoich_ratio (line 2033) must be given as solid formula units per vapour or precursor molecule, the inverse of the plain reading of the name. The only hint is the undefined symbol nu_{s/v} (nu_{s/p}). In addition, HertzKnudsenFluxResult.molar_flux_* and molecular_flux_per_cm2_s are multiplied by this factor, so for nu != 1 they are solid-formula-unit fluxes, while mass_flux_mg_per_cm2_h is the vapour flux. The formula itself is correct.
- Evidence: Own case (v_small.py): GaAs from As4, 4 formula units per As4 molecule, 1e-6 bar, 600 K.
'ratio 4.0 code um/h 404.1544041494206 own (4 fu per As4) 404.1544041494205 own molecular flux 6.2134775439300376e+16 code molecular_flux 2.4853910175720157e+17'
'ratio 0.25 code um/h 25.259650259338787 own (4 fu per As4) 404.1544041494205'
- Impact: Moderate for oligomeric vapours (As4, P4, Mo3O9): a user who reads the name literally is wrong by nu^2 (16x for As4). No effect at the default of 1.

### VK-7: Default CVT diffusivity uses one species pair chosen by pressure, which can be the light by-product instead of the metal carrier; not documented

- Status: **confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:1717-1739, 1874-1877
- Claim: vapor_growth.py:1717-1739. The default D is the Fuller value for the most abundant solid-bearing gas paired with the most abundant agent-only gas. For Fe2O3+HCl this is H2O-HCl, not the metal carrier. The choice is not described in the public docstring. Against pairwise Stefan-Maxwell the default flux is off by 1.87x (Fe2O3/HCl), 0.69x (ZnO/HCl) and 0.86x (ZnS/I2), and is right for the binary Ti/I2 case. Metals use a default volume of 18.0.
- Evidence: Own Stefan-Maxwell solver using an exact matrix exponential, my own Fuller D and mass-action zones (v7_sm.py). With a common D it reproduces the code (Fe2O3: 8.821119479944424e-09 vs 8.821119477525005e-09).
With pairwise D:
Fe2O3+6HCl: pair D FeCl3-HCl 0.844, H2O-HCl 2.518; code auto D 2.5236; code/SM 1.873
ZnO+2HCl: code auto D 1.0421 (ZnCl2-HCl); code/SM 0.693
ZnS+I2: auto D 0.278; code/SM 0.860
Ti+2I2: code/SM 1.002
- Impact: Moderate to low: within about a factor of 2, comparable to other uncertainties of a 1D model (Fuller volumes for metals, convection). Trends and direction are unaffected. It needs a documentation note.

### VK-8: Parasitic-phase audit always inspects the nominal sink zone, even when the crystal deposits in the source zone

- Status: **partly confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:1904-1910
- Claim: vapor_growth.py:1908-1915 always test competing solids against the zone-2 gas, even when transport_direction is 'sink_to_source' and the crystal grows in zone 1. The field name (sink_parasitic_phases) states which zone is inspected, so this is a limitation of a labelled output rather than a wrong value. If the user labels the zones by the actual transport direction, the audit is right.
- Evidence: Own test (v8_zone.py): Ti+2I2 (exothermic) with a TiI2-like competitor placed 30 meV supersaturated at 1500 K and 30 meV undersaturated at 1300 K.
't_source 1500.0 t_sink 1300.0 sink_to_source J -2.9165496893141e-12 sink_parasitic_phases ()'
't_source 1300.0 t_sink 1500.0 source_to_sink J 2.916549689312297e-12 sink_parasitic_phases ('TiI2_s',)'
The competitor needed an unphysical entropy of 368 J/(mol K) to behave this way.
- Impact: Low. It needs exothermic transport with the hot end labelled as source, plus a competitor stable only at the depositing end. Both the auditor's example and mine are contrived.

### VK-9: No-solution case in Matthews-Blakeslee returns h_c = b with force_balance_residual = 0.0 although the force balance is not satisfied

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/vapor_growth.py:2743-2747
- Claim: vapor_growth.py:2718-2723. When the Matthews-Blakeslee equation has no root, h_c is set to the Burgers vector and force_balance_residual_dimensionless is hard-coded to 0.0. The true relative residual for InAs/GaAs is 0.245. The flag is_sub_monolayer_dislocated=True is set, but critical_monolayers=1.41 contradicts its name.
- Evidence: Own C and brute-force root scan (v_small.py):
'InAs/GaAs eps -0.06685 ... C 3.44 code h_c 4.284 ML 1.414 sub True code residual 0.0 | own upper root None own residual at h_c 0.2454'
Analytically, for core=1 the minimum of h-C(ln(h/b)+1) is C ln(b/C) > 0 when C<b, so there is no root.
Where roots exist the code matches mine (Ge/Si 12.357 A, Si0.8Ge0.2/Si 134.8 A).
- Impact: Low. The boolean flag warns a careful user, and 'h_c <= b' is a reasonable physical reading at 7% misfit. The zero residual is misleading; NaN would be honest.

### VK-10: Growth-mode classifier labels every wetting film with any misfit as Stranski-Krastanov

- Status: **partly confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:2697-2702
- Claim: vapor_growth.py:2690-2695. Any wetting film with |eps|>1e-12 is labelled Stranski_Krastanov, and Frankvan der Merwe is returned only for an exact match. This can be defended as the strict Bauer limit, because the strain energy of any misfitted film grows with thickness. As a practical classifier it carries no information: AlGaAs/GaAs at 0.04% misfit is labelled SK. The rule is not stated in the docstring.
- Evidence: Own runs (v_small.py):
'AlAs/GaAs eps -0.00138 Stranski_Krastanov ... code h_c 1059.3452'
'Al.3Ga.7As/GaAs eps -0.00041 Stranski_Krastanov ... code h_c 4412.7511'
The Bauer sign is correct (gamma_f+gamma_i-gamma_s>0 gives Volmer_Weber).
- Impact: Low. Only the text label is affected; h_c and the elastic energy are correct. It should be documented, or combined with a thickness or energy criterion.

### VK-11: Inverse vapor feed returns a feed that does not give the target crystal when the target lies inside a miscibility gap, without an error

- Status: **confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:2210-2266
- Claim: vapor_growth.py:2202-2275. For targets between the binodal compositions no feed gives the target as equilibrium crystal, yet the function returns a feed without raising or warning. The docstring promises the 'exact' feed. The returned keys achieved_site_fractions and max_site_fraction_error do report the mismatch (0.43-0.86).
- Evidence: Own binodal for omega=0.26 eV, T=1000 K (v_small.py): 'own binodal y = 0.06914164818926494'.
target 0.06 achieved 0.06 err 0.0
target 0.07 achieved 0.9317 err 0.8617
target 0.15 achieved 0.95873
target 0.3 achieved 0.95779
target 0.7 achieved 0.04221
target 0.95 achieved 0.95
The failure starts exactly at the binodal.
- Impact: Low to moderate for InGaN-like alloys. The error is visible in the result but easy to miss if only the pressures are read.

### VK-12: Sealed-ampoule solve is slow for ordinary multi-species chemistry

- Status: **confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:1809-1868 (nested bisections over solve_gas_phase_equilibrium)
- Claim: One sealed 5-species CVT point takes 15-22 s of CPU and about 3600-3800 full gas equilibria from nested bisections (vapor_growth.py:1809-1868). A fixed-pressure point takes about 5 s. The results are correct.
- Evidence: Own timing with a solve counter (v12.py), load about 2.2 on 4 cores, CPU time equal to wall time. ZnSe+I2, 5 gas species, 20 cm3:
'I2 mg/cm3 5.0 wall 21.9 cpu 21.9 gas solves 3606 ... I out/in 1.0000000000919211'
'I2 mg/cm3 1.0 wall 15.2 cpu 15.2 gas solves 3773'
'fixed P wall 5.0 solves 81'
- Impact: Low: slow, not wrong. A 10-point sealed scan takes about 3-4 minutes.

### VK-13: Fuller diffusion volume depends on the species name: 'H2_g' gives a different value from 'H2'

- Status: **confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:421-430
- Claim: vapor_growth.py resolved_diffusion_volume looks up the molecular volume by exact species name. 'H2_g' or 'N2_g' silently falls back to atomic increments (H2 4.62 instead of 6.12, N2 9.08 instead of 18.5). D for a renamed H2-N2 pair is 1.42x too large, and for I2 in renamed H2 1.06x. The composition would identify the molecule.
- Evidence: Own run (v_small.py) at 298 K, 1.01325 bar: 'H2-N2 0.7786730603182741 H2_g-N2_g 1.1073129958884007 ratio 1.4220512463032926', 'I2-H2 0.45946370763856453 I2-H2_g 0.4868497740342378 1.0596044169330048'. The published H2-N2 value used in the repo test is about 0.78, so the renamed pair is 42% too high.
- Impact: Low to moderate. The '_g' suffix is the naming style used in the repo's own examples. The effect on CVT/PVT rates is up to about 40% when both gases have table entries (N2, H2) and about 5% for heavy carriers in H2.

### CT-1: '85/85 strongly verified' does not hold for most of the output of the 7 new modules: 56 of 74 physics mutations survive both the tests and the CheckRecords

- Status: **not independently verified**, misleading_verification
- Location: tests/test_vapor_growth.py; tests/test_synthesis_suite.py; src/equipoise/cross_check.py:4904-5188
- Claim: I applied 74 single-line physics mutations (wrong factor, sign, unit, dropped term, wrong table entry) to a private copy. The tests kill 14, the matching CheckRecord kills 10, either kills 18, and 56 survive both. I chose the mutations after reading the tests, so the rate is not an unbiased estimate, but each survivor is a real, user-visible quantity that nothing checks. Per module (mutants / killed by tests / killed by record / survive both): vapor_growth 25/4/1/21; solid_state_synthesis 6/2/1/4; post_growth_annealing 10/2/2/8; container_compatibility 7/1/1/6; powder_xrd 10/1/2/7; pourbaix_leaching 7/2/2/3; ttt_kinetics 9/2/1/7.

Survivors with the largest practical effect:
- V12: BCF growth rate x1e4.
- V03/V05: Hertz-Knudsen and Grove growth rate per minute labelled per hour.
- V08: Grove rate x10.
- V15/V16: Matthews-Blakeslee prefactor x2 and sign of nu cos^2(alpha).
- P04: Arrhenius sign of the annealing diffusivity inverted. Every test and record uses activation_energy_eV=0.
- P06: annealing time in minutes labelled hours.
- P01/P02/P03: H2/H2O, CO/CO2 and getter entropy terms. The buffers are only asserted to be < -20 in log10 pO2.
- P05/P07: cylinder solved as slab, and surface exchange ignored.
- C02: ampoule pressure from fill moles taken at 298 K instead of T.
- C04/C06: Ag service limit above its melting point, and silica softening limit 1983 K.
- S02/S03: calcination rate /4, and sign of the open-element mu*N term.
- X01/X02/X03/X04: Lorentz factor, Debye-Waller sign, s=sin(theta)/lambda x2, Mg form factor.
- B01/B02/B06: dGf of CO3^2-, H2O and Fe2+.
- T01-T04, T06, T08, T09: CNT/JMAK factors.
- Evidence: Script: mutate.py. Full table: mutation_log.txt and mutation_results.json in the same folder. Baseline: 'BASE tests [] [] suite True all rec True'. Summary output: 'TOTAL [74, 14, 10, 18, 56]' (mutants, killed by tests, by record, by either, survive both).

Killed: V13 (BCF step kinetics) tests; V22 (Stefan flow) both; V23 (Cp c term) tests; V25 (Fuller exponent) tests; S05 tests; S06 both; P09, P10 both; C07 both; X05 record only; X07 record only; X10 tests; B03 tests; B04 record only; B05 tests; B07 record only; T05 tests; T07 both.

Survive both: V01-V12, V14-V21, V24, S01-S04, P01-P08, C01-C06, X01-X04, X06, X08, X09, B01, B02, B06, T01-T04, T06, T08, T09.

Example lines: 'V12 | unit: BCF growth rate m^-2 -> cm^-2 dropped (x1e4) | tests pass | records pass'; 'P04 | annealing: Arrhenius sign (D falls on heating) | tests pass | records pass'.

The mutant copy was restored and is identical to the checkout (diff -r clean). No other test file references these modules (grep).
- Impact: The map tells a user that every module is under a strong check. In practice, headline outputs (growth rate in um/h or nm/min, critical thickness, anneal time, redox pO2, TTT nose, PXRD intensities, service limits) could be wrong by orders of magnitude and CI would stay green. This does not show that the present values are wrong, only that nothing checks them.

### CT-2: TTT record: S(R_c)=1 and the 'JMAK Avrami law' are identities of the code and pass for any nonsense tau(T)

- Status: **not independently verified**, misleading_verification
- Location: src/equipoise/cross_check.py:5165-5188 and 5244-5246
- Claim: R_c is the quadrature of 1/tau(T). The check then feeds the linear trajectory with that R_c back into the same function, which uses the same tau, the same 8-point nodes and the same 32 panels. S=1 is therefore an arithmetic identity. X=0.01 follows from X = 1-exp(ln(1-x_on)*S^n) at S=1, for any n. The only physics tested is the wetting factor at 60 and 90 degrees. The CNT barrier, Zeldovich factor, growth velocity, JMAK prefactor and Avrami exponent are not tested, yet the record is declared 'analytic' and named 'cnt_wetting_jmak_and_scheil_critical_quench'. The unit test's negative control (2*R_c survives, 0.5*R_c fails) has the same property, because S = 1/factor by construction.
- Evidence: probes.py part B replaces _tau_for_fraction by the meaningless 3+sin(T/40). Output: 'B. nonsense tau(T)=3+sin(T/40): R_c 288.19762470616416 |S-1| 9.992007221626409e-16 |X-0.01|/0.01 8.673617379884035e-16'. The record tolerance is 1e-6, so it passes.

Mutations T01 (CNT barrier x3), T03 (JMAK u^3 -> u), T04 (nucleation barrier removed), T06 (exponent n dropped) and T08 (1/n dropped) survive both the tests and the record.
- Impact: The critical cooling rate depends exponentially on the CNT barrier, so a factor error there changes R_c by many decades with no failing check. An honest reference_kind for these two components is self_consistency, which the repository's own policy counts as weak.

### CT-3: Barlow thin-wall component is multiplied by an unexplained 1e-4: the raw deviation 3.9e-6 fails the stated 1e-8 tolerance by a factor of 389

- Status: **not independently verified**, misleading_verification
- Location: src/equipoise/cross_check.py:5100
- Claim: cc_err = worst(cc_cauchy_err, cc_barlow_err * 1.0e-4). The published 'measured' value 3.889e-10 (JSON, HTML map) is the raw deviation divided by 10^4, so the effective tolerance for this component is 1e-4, not the advertised 1e-8. The factor has no comment. The raw deviation is correct physics: at t/r = 1e-5 the leading-order Lame-minus-Barlow difference is (t/2r)(p_i-3p_o)/(p_i-p_o). A proper check would compare with that expansion.
- Evidence: components.py output: '--- 7 cauchy 5.333497991939982e-11 barlow raw 3.888913332955958e-06 barlow*1e-4 3.888913332955958e-10 tolerance 1e-8'.

My own expansion (probes.py part D): 'Barlow raw rel dev 3.8889133329167436e-06 leading-order expected (t/2r)(pi-3po)/(pi-po) = 3.888888888888889e-06'.

Without the factor the record and the whole suite would report FAIL. With it, mutation C05 (outer radius in Barlow) passes with recorded value 6.11e-10.
- Impact: The Lame and Barlow formulas are correct, and gross errors (> 1e-4 relative) would still be caught. The harm is to the credibility of the published number and tolerance.

### CT-4: BCF / Matthews-Blakeslee record solves no PDE, tests only the zeta>300 fallback branch, and accepts a residual returned by the code under test

- Status: **not independently verified**, misleading_verification
- Location: src/equipoise/cross_check.py:5012-5036 and 5226-5228
- Claim: The record is named 'vapor_growth_bcf_terrace_pde_and_matthews_blakeslee' and the comment above it says 'BCF parabolic/linear spiral asymptotics'. No PDE is solved and no asymptotic exponent is evaluated.

The single operating point gives zeta = 8163, so the code takes its zeta > 300 branch (eta = 1/zeta) and is compared with tanh(zeta)/zeta, where zeta is built from the code's own output fields. The tanh branch, the finite step-kinetics term and the vicinal branch are never executed by the record.

The Matthews-Blakeslee component is force_balance_residual_dimensionless, i.e. the root finder's own residual with its own prefactor. Any prefactor gives about 0. The unit test asserts the same self-residual plus h_c(capped) > 2 h_c(uncapped), so the prefactor is untested there too.

A genuine finite-difference BVP check of the capture efficiency does exist in tests/test_vapor_growth.py and is sound.
- Evidence: components.py output: '--- 4 bcf 2.710505431213761e-20 zeta 8163.186668849458 MB residual(returned by code) 1.5184230544999488e-16'.

The settrace run lists as never executed by the records: '2538: l_A = h_s / math.tan(math.radians(theta))', '2547: rho_step = d_s / ...', '2558: th_z = math.tanh(zeta)'.

Mutations V09 (lambda_s x2), V10 (19 r_c -> 4 r_c), V11, V12, V14, V15 (8 pi -> 4 pi) and V16 (sign of nu cos^2 alpha) leave the record at 1.518e-16 and survive the tests. V13 (step kinetics) is caught by the test only.
- Impact: Critical thickness and spiral growth rate, the two numbers a grower would take from these functions, have no absolute check. My own evaluation of the BCF rate agrees with the code (see found_correct), so this is a verification gap, not a wrong result.

### CT-5: tests/test_synthesis_suite.py promises 'Hendricks-Teller O(log N) vs direct O(N^2)' and 'supercell invariance' but tests neither: the HT assertion compares the result with itself

- Status: **not independently verified**, misleading_verification
- Location: tests/test_synthesis_suite.py:9 and 274-296
- Claim: The comment reads 'Hendricks-Teller O(log N) binary doubling vs direct O(N^2) double sum'. The assertion is |res - ht| <= 1e-12 with good = ht (the same object, difference identically 0) and bad = a model with another layer thickness. No direct sum is computed. The negative control only shows that the output depends on its input. The test name also says 'supercell_invariance', but no supercell is built in the test body. Both properties are checked only in the CheckRecord, where the direct sum is real but uses the same Q-matrix formula, so it validates the doubling algorithm and not the diffraction formula.
- Evidence: Source lines 274-296: lambda res: within(max|res.intensity_per_layer - ht.intensity_per_layer|, 1e-12), good=ht, bad=ht_bad.

Mutation X07 (finite-size weight 1-k/N dropped): tests pass, record FAIL. Mutation X05 (V instead of V^2, which breaks supercell invariance): tests pass, record FAIL.
- Impact: Anyone relying on the unit tests alone has no protection for the stacking-fault profile or for the absolute scale used in wt% unmixing. The CheckRecord covers both algorithmically.

### CT-6: Record names, references and comments claim quantities that are never evaluated: unmixing, selective wash, +1/4 slope, JMAK

- Status: **not independently verified**, misleading_verification
- Location: src/equipoise/cross_check.py:5061, 5102, 5165, 5229-5246
- Claim: Claim against what is computed:
- 'powder_xrd_supercell_invariance_unmixing_and_hendricks_teller': unmix_multiphase_xrd_weights is never called in cross_check.py. The word appears only in a comment ('exact 2-phase wt% unmixing') and in the name.
- 'pourbaix_leaching_nernst_carbonate_pka_and_selective_wash': find_selective_leaching_window and evaluate_pourbaix_stability_point are never called.
- 'brouwer_slopes' (plural), comment '-1/6 & +1/4 power-law slopes': only the -1/6 slope is computed. hole_per_fu is not used.
- 'JMAK Avrami law': only the identity described in CT-2.

The unit tests do evaluate unmixing, the +1/4 hole slope and a selective window. The generated map, HTML and README present the records, not the tests.
- Evidence: grep for 'unmix_multiphase|find_selective|evaluate_pourbaix_stability|evaluate_cnt_jmak|compute_ttt|hole_per_fu' in cross_check.py returns nothing.

coverage.py records, public functions never executed by the suite: powder_xrd ['refine_lattice_parameters_from_peaks', 'unmix_multiphase_xrd_weights']; pourbaix_leaching ['evaluate_pourbaix_stability_point', 'find_selective_leaching_window']; container_compatibility ['audit_container_compatibility', 'rank_containers_for_synthesis']; post_growth_annealing ['evaluate_redox_buffer_oxygen_potential', 'scan_brouwer_diagram', 'solve_isothermal_annealing_time']; solid_state_synthesis ['rank_precursor_reaction_pathways', 'simulate_calcination_conversion_schedule']; vapor_growth 8 functions, including evaluate_fuller_binary_diffusivity, evaluate_hertz_knudsen_sublimation_flux, solve_condensation_temperature and solve_vapor_solid_partitioning.
- Impact: Readers of docs/verification_map.html will believe wt% unmixing and flux-wash windows are cross-checked. The pool-level Pourbaix hull and the crucible corrosion audit, the main user-facing functions of two modules, are in no suite.

### CT-7: Several components declared 'analytic' use the code's own table, output or formula as the reference

- Status: **not independently verified**, misleading_verification
- Location: src/equipoise/cross_check.py:4951-4952, 4997-5002, 5055-5059, 5150-5163
- Claim: - Carbonate pKa: pKa1 and pKa2 are computed from the same BUILTIN_AQUEOUS_IONS entries whose crossover is then tested. This tests the pH/E_h coefficients (mutations B04 and B07 are caught) but no table value.
- 'NIST-JANAF Cl2 parity': the vapor_growth table is built with **_DIATOMIC_GAS_THERMO_REF, so both sides read the same tuple. It tests two copies of the constant-Cp formula, not JANAF.
- Grove series resistance: 1/k_eff = 1/k_s + 1/h_g uses three output fields. The axial factor uses the returned L_depl. k_s, h_g, the flux, the units and L_depl = u*h/k_eff are untested.
- Carter 'limit': called at exactly z = 1.0, where the code returns the Ginstling-Brounshtein expression literally, so the difference is 0.0. The Carter formula for z != 1, the only reason to use that model, is executed by no test and no record.
- kkt_max_residual_eV and element_conservation_max_error are self-reported.

Under docs/verification_policy.md section 1 these are self_consistency. All ten records are declared 'analytic', and all use signal_scale = 1.0.
- Evidence: probes.py: 'A. same-table: dict entry identical object? True'.

components.py: '--- 3 grove inv 0.0 axial 0.0', '--- 5 hull 0.0 carter-GB 0.0', '--- 9 pka 6.366492554691791 10.329345102493907 0.0 0.0'.

Mutation B01 (CO3^2- shifted by +20 kJ/mol, pKa2 about 13.8) leaves the record at 0.0 and passes the tests. B05 (H2CO3 shifted) passes the record and is caught only by the test's pKa1 assertion. V05-V08 (Grove) and S01 (Carter exponent) survive both.

Line 419 of solid_state_synthesis.py ('num = ((1.0 + eps * a) ** (2.0 / 3.0)) ...') is in the never-executed list for both the tests and the records.
- Impact: A transcription error in the aqueous-ion table (22 ions; only the H2CO3/HCO3- pair is compared with a quoted value) or in the gas table would shift predicted leaching windows or gas pressures unnoticed. pKa2 = 10.329 is currently right but not asserted anywhere.

### CT-8: docs/verification_map.json was spliced: ten new records were inserted under the previous run's provenance (timestamp, commit, date)

- Status: **not independently verified**, documentation
- Location: docs/verification_map.json (provenance block); README.md:126; README.ja.md:126
- Claim: The provenance block (git_commit 1602847, dirty, 2026-12-23T13:01:28Z) is identical to the one in the parent commit's JSON, which has 182 checks and none of the seven modules. In HEAD, 28 of 29 suites are identical including their elapsed_s. Only the dfpt suite differs: +10 checks, new details, elapsed 1.6041 -> 1.8301 s. The total went from 58.0812 to 58.306.

tools/update_verification_map.py writes a fresh timestamp for both --run and --report, so this file is not the output of either mode. One suite was re-run later and merged by other means, without updating the provenance. The README line '192 checks ... Total run time 58 s (cpp backend, v0.11.0-dirty, 2026-12-23)' therefore describes a 29-suite run that did not take place in that form. The tool's docstring also asks for a run 'at a clean commit'.
- Evidence: diff_map.py (parent JSON vs HEAD JSON): 'prov equal: True'; 'total_elapsed_s 58.0812 58.306'; 'dfpt_tensors_elasticity_and_distributions | new 10 gone 0 changed [] ... elapsed 1.6041 1.8301'; 'suites byte-identical incl. elapsed_s: 28 of 29'.

The numbers themselves are genuine. rerun_suite.py (seed 42, numpy 2.5.3) reproduces all ten new values: 6 bit-identical, the other 4 (post_growth, powder_xrd, ttt and none else beyond rounding) equal to within about 1e-14.

counts.py: 'suites 29 checks 192 weak 16 family modules 85 strong 85'. Redrawing from the JSON reproduces README.md, README.ja.md, the HTML and both SVGs byte for byte.
- Impact: No wrong numbers: the other 28 suites do not depend on the files changed here. But the provenance record exists to say which code produced the numbers, and for these ten it names a commit and time at which the modules were not in the recorded report.

### CT-9: dG/dn_i finite-difference test passes when the Gibbs energy is NaN (builtin max drops NaN)

- Status: **not independently verified**, robustness
- Location: tests/test_vapor_growth.py:147-157 (same pattern at line 171)
- Claim: max_err_g = max(max_err_g, abs(dg_dn - mu)) starts from 0.0, and max(0.0, nan) returns 0.0. This is the first pattern listed in docs/verification_policy.md as the reason for the policy. CI rule V2 only covers cross_check.py, so the lint reports 0 violations. The Helmholtz twin uses the same accumulator but is saved by its negative control, which then also yields 0.0 and trips assert_falsifiable.
- Evidence: nan_probe.py, monkeypatching the method in process: 'baseline pass'; 'G(n,T,P) returns NaN: pass'; 'F(n,T,V) returns NaN: FAIL'.

probes.py part G: 'max(0.0, abs(nan-1)) = 0.0 -> within(..,1e-8)= True'.
- Impact: Low today, because the CheckRecord version uses worst() and would catch it. The fix is to use verification.worst in the test.

### CT-10: Selective-leaching test cannot detect a wrong window: every scanned pH from 1 to 13 is 'safe', and no negative control is given

- Status: **not independently verified**, misleading_verification
- Location: tests/test_synthesis_suite.py:308-326
- Claim: The synthetic target MO2 is stable and K2CO3 dissolves at all 13 scanned pH values, so has_selective_window is True everywhere and 'optimal' is simply the grid edge, pH 1. The test asserts only has_selective_window, optimal_pH is not None, and flux energy above hull > 50 meV/atom. No pH boundary of any real oxide is compared, and there is no case that must return no window.
- Evidence: probes.py part E: 'safe pH (1.0, 2.0, ..., 13.0) optimal 1.0 target 0.0 flux 751.3340706979901'.

Mutations B01 (carbonate dGf), B02 (H2O dGf of vapour), B04 (ion charge sign in the E_h term) and B07 (OER slope sign) all pass this test. B04 and B07 are caught only by the CheckRecord.
- Impact: The advertised use of the module, choosing a wash pH that removes flux and spares the crystal, has no quantitative check in the tests or the suite.

### CT-11: No CHANGELOG entry, no prose documentation and no reference-list entries for seven new modules; suite title and methods not updated

- Status: **not independently verified**, documentation
- Location: CHANGELOG.md:5; docs/references.md; src/equipoise/cross_check.py:5263-5265
- Claim: The commit adds seven public modules and about 200 lines of exports in __init__.py, but CHANGELOG.md is untouched. Its newest section is the already released 0.11.0, which quotes 78/78 modules and 179 checks, and the package version stays 0.11.0. In README.md and README.ja.md the modules appear only inside one table row of the generated matrix.

docs/references.md, which the map uses to link publications, has no entry for any source named in the new records or modules. The CrossCheckItem title, methods_compared and metric_name still list only the older topics.
- Evidence: git show --stat HEAD does not list CHANGELOG.md. grep of docs/references.md for Grove, Stefan, Burton, Matthews, Carter, Ginstling, Carslaw, Brouwer, Hendricks, Persson, Fuller, Cromer, Schaefer, Avrami, Lame, Barlow and Scheil returns 0 for every name.

grep -n 'vapor_growth|ttt_kinetics' over README*.md and docs/*.md matches only line 156 of the two READMEs.

Title at line 5263: 'DFPT Dielectric LST, Nye Property Tensors, Elasticity, Distribution Quadrature, Superposition CEF, Fitting & Multiplet ED'.
- Impact: Users cannot discover the modules or their limits from the docs, and two different code states both report version 0.11.0.

### CT-12: New records and tests give no origin for their tolerances, and the ten records have no negative control

- Status: **not independently verified**, misleading_verification
- Location: src/equipoise/cross_check.py:5217-5246; tests/test_vapor_growth.py; tests/test_synthesis_suite.py
- Claim: Policy section 2 asks for the origin of each tolerance, and section 6 for a demonstration that a check can fail. None of the ten records has a note, a tolerance origin or a negative control. All use signal_scale 1.0, although the compared signals range from 0.17 (Brouwer slope) to eV-scale potentials. Some tolerances are far looser than the measured error: the Grove/Rayleigh record has tolerance 5e-4 against a measured 1.3e-10.

In the tests, 9 assert_falsifiable calls use a genuinely wrong input or model and are sound (Cp x1.05, solid energy +0.02 eV, Stefan vs Schaefer, Robin BVP vs fast sink, slab vs sphere, Jander vs Carter, among others). Two only alter the test's own formula (Lame sign +1/-1, Helmholtz PV flag). Two are satisfied by construction (Hendricks-Teller self-comparison in CT-5, TTT survival at 2 R_c and 0.5 R_c in CT-2). The lint passes because it checks tag syntax only.
- Evidence: check_verification_rules.py --paths on both files: 'verification rules: 0 violation(s) - OK'. The same with --diff-base HEAD~1.

components.py: 'rayleigh 1.3283101361594857e-10' against tolerance 5e-4; slab error 7.13e-05 and sphere error 1.72e-04 against 2e-3.

No snapshot, calibrated or tuned tags are present in either test file.
- Impact: Low by itself, but it is why CT-2 to CT-7 passed the repository's own gate.

### CT-13: The PXRD 'MgO' and 'NaCl' test cells are CsCl-type (one formula unit per cell), so no real or published powder pattern is ever compared

- Status: **not independently verified**, misleading_verification
- Location: tests/test_synthesis_suite.py:237-262; src/equipoise/cross_check.py:5102-5128
- Claim: Both the test and the record place one Mg at (0,0,0) and one O at (1/2,1/2,1/2) in the 4.212 A cubic cell and label it MgO. That is a CsCl-type cell with a quarter of the MgO density and the wrong strongest line. Unmixing and refinement use the simulator's own pattern as the 'observed' data, so they remain valid round trips, but no peak position, intensity or density is compared with an external value.
- Evidence: probes2.py: 'cell used in test and record density 0.896 [... ((0, 1, 1), 29.98, 100.0) ...]'; 'real rocksalt MgO density 3.583 [((1, 1, 1), 36.93, 10.5), ((0, 2, 0), 42.91, 100.0), ((0, 2, 2), 62.3, 52.5), ...]'.

Mutations X01 (Lorentz factor), X02 (Debye-Waller sign), X03 (s x2), X04 (Mg form factor) and X06 (Cu K-alpha1 = 1.94 A) survive both the tests and the record.
- Impact: With a correct rocksalt cell the code gives density 3.583 g/cm3 and (200) as the strongest line, as expected for MgO, so the simulator looks right. The check does not establish it.

### GAS-1: evaluate_cvd_deposition_point names the wrong primary phase: ranking by dG per atom selects metal droplets instead of the compound

- Status: **confirmed**, wrong_result
- Location: src/equipoise/vapor_growth.py:1262-1291 (docstring 1231-1235; map uses it at 1356)
- Claim: src/equipoise/vapor_growth.py:1262-1291 picks the solid with the most negative dG per atom. The docstring (1231-1235) states this criterion in parentheses, but calls the result 'the thermodynamically dominant depositing phase'. That is only true among solids of equal composition. For Ga(l) versus GaAs it returned Ga(l) in 12/12 realistic MOVPE conditions where the gas+solid equilibrium is single-phase GaAs. dG per atom is at best a first-nucleation heuristic, not a stability test.
- Evidence: Own script verify-gas-equilibrium/g1.py. It uses my own species data entry and my own 70-digit Decimal solver (NASA-CEA reduced Gibbs iteration, myref.py), not the auditor's. GaAs MOVPE, TMGa 1e-4, H2 1, 0.1 bar, V/III = 1.5/10/50/200, T = 750/900/1000 K: the code returns primary=Ga(l), single=False at all 12 points. Example: '50 900.0 code per-atom GaAs -0.598, Ga(l) -0.863, As(s) 0.185 primary Ga(l) single False | code fu GaAs -1.197, Ga(l) -0.863 | true GaAs takes 1.0000 of limiting; after GaAs -0.0, Ga(l) 0.334, As(s) 0.186'. After GaAs is removed until dG(GaAs)=0, Ga(l) and As(s) are undersaturated at all 12 points (Ga(l) +0.077 to +0.504 eV), so gas+GaAs is the unique equilibrium. The driving forces themselves are right (dG per fu equals my reference to the printed digits); only the ranking is wrong. The repo's own test uses two polymorphs of the same composition (M_s, M_meta), where per-atom ranking happens to be valid, so it cannot see this.
- Impact: High for any metal-plus-compound candidate list with a strongly pyrolysing precursor (III-V, nitrides). The target compound is not reported as primary and map_cvd_deposition_field gives target fraction 0. Workaround: compare per-fu energies along the actual conversion reaction, or omit the elemental solid.

### GAS-2: is_single_phase_deposition and the CVD map judge the inlet gas without solids, so real single-phase windows are reported as co-deposition

- Status: **confirmed**, wrong_result
- Location: src/equipoise/vapor_growth.py:1236-1297 and 1341-1371
- Claim: vapor_growth.py:1236-1297 and 1341-1371 evaluate all solids against the solid-free equilibrium of the inlet feed. The flag is_single_phase_deposition therefore means 'only one solid is supersaturated in the undepleted gas'. The docstring says the solids are tested against an equilibrated gas, but it also promises to tell 'whether single-phase deposition occurs cleanly without parasitic co-deposition', which this does not determine. In every case I ran, the error was pessimistic: true single-phase windows were rejected and no false single-phase result appeared.
- Evidence: Own script g2.py: SiCl4/CH4/H2, 0.1 bar, solids SiC, Si, C, 4 feeds x 3 temperatures (1300, 1500, 1700 K). The code gives single=False at 12/12 and 'map fraction 0.0 None'. In my gas+SiC equilibrium, 6 of the 12 are truly single-phase SiC: the feeds (0.005, 0.005) and (0.02, 0.01). Example: '0.005 0.005 1500.0 primary SiC supersat (SiC, Si, C) single False margin 0.331 | SiC takes 0.993 of limiting; after SiC 0.0, Si 0.46, C 0.217 TRUE single: True'. The other 6 really co-deposit C or Si, so their flag is right. Driving forces at the inlet gas agree with my solver to 6e-14 eV.
- Impact: High for the map function: a textbook SiC window is reported as empty. The individual driving forces remain usable. A gas+solid equilibrium (or removing the primary phase to saturation and re-testing the rest) is needed.

### GAS-3: Element-balance tolerance is absolute (1e-12 x max(1 mol, largest element)), so element potentials and driving forces can be wrong by 0.1-0.5 eV with clean diagnostics

- Status: **confirmed**, wrong_result
- Location: src/equipoise/vapor_growth.py:845-846, 904-905, 951
- Claim: The convergence test max|grad| <= tol*max(1, |b|_inf) (vapor_growth.py:845-846, 905) is absolute for feeds below 1 mol. When a major-species balance is exactly stoichiometric (Ga:Cl = 1:1 and similar), or an element is below about 1e-11 mol, element potentials of those elements are wrong by 0.1-0.8 eV while the diagnostics read about 1e-12. Feeds without such a degeneracy (HVPE + HCl, x1e-5) were exact. Lowering `tol` alone does not cure it: at x1e-5 and 600 K, tol=1e-24 with max_iter=1000 still gives -1.3895 vs -1.6736, because of the absolute eigenvalue floor (1e-11*max(1, ev), lines 909-913) and the Armijo stall. The fix is to normalise the feed, use a per-element relative tolerance, and address GAS-4. Part (a), at 1 mol and below about 550 K, is close to the limit of double precision and of low practical weight.
- Evidence: Own scripts g3.py, g3b.py, g5b.py, m3.py against my 70-digit solver. HVPE GaCl .01/NH3 .3/N2 .69 at 1 bar. (a) Feed ~1 mol: 300 K dG(GaN) code -1.9801, ref -2.3516; 500 K -1.7331 vs -1.8928; exact from 600 K up. (b) Feed x7.4e-4: 600 K -1.3936 vs -1.6572, exact from 800 K. (c) Feed x1e-5: 600 K -1.1835 vs -1.6572; 800 K -1.0281 vs -1.1905 (cons=3.2e-13, kkt=1.8e-13, relative element error 3.2e-06). (d) Ampoule, 10 cm3 with 1e-5 mol: 600 K -1.0114 vs -1.4804; 800 K -0.8097 vs -0.9796; 1000 K -0.4883 vs -0.4904. Contrary to the auditor's note, the sign does flip: a scan over GaCl fractions gave 72 sign flips for Ga(l), all at total feeds of 1e-5 or 1e-6 mol and none at 7.4e-4 or 1 mol. Example: 'scale 1e-05 GaCl 0.0001 H2 0.0 T 800.0 P 0.1 code 0.110 ref -0.243 cons 5.5e-13'. It reaches condensation temperatures silently: Ga(l) from GaCl 1e-5, NH3 .05, H2 .9, N2 .05 at 1 bar has ref 1049.699 K; the code gives 1049.699 at scales 1 to 1e-4, 972.127 at 3e-5 and None at 1e-5. The auditor's WF6/H2 300 K example did not reproduce with my data and species set (exact there). 1 ppb SiH4 in 7.4e-4 mol H2 gave a 3% element error at 1000 K.
- Impact: Medium to high for feeds entered in real amounts of 1e-5 mol or so (ampoules, molar flows): wrong or missing condensation temperatures and wrong signs, with no warning. Negligible for feeds normalised to about 1 mol above about 600 K, so rescaling is an effective workaround.

### GAS-4: Line search stalls on round-off: the isobaric solver raises or takes seconds, and solve_condensation_temperature fails with DFT-referenced energies

- Status: **confirmed**, crash
- Location: src/equipoise/vapor_growth.py:934-946 (Armijo test), 984-1024 (outer loop, raise at 1021)
- Claim: The Armijo test at vapor_growth.py:934-946 compares changes in Phi below its round-off (about eps*|b.psi|) and rejects good steps, so the inner solve stops short. The isobaric outer loop then runs all 60 iterations and either passes the loose 1e-7 check slowly or raises at line 1021. Failures are intermittent and grow with |mu|/kT; results that are returned are correct. The error message is misleading, since the printed pressure equals the target to 7 digits.
- Evidence: Own scripts g4.py and g4c.py: same physics with all element references shifted by e eV/atom. GaAs MOVPE: shift 0 gives 1376.5602 K at 1 bar in 7-12 s; shift -5 and -8 at 1 bar give 'RAISED RuntimeError Isobaric gas equilibrium failed to match P=1.0 bar (got 1.000000e+00 bar)'; at 0.03 bar shift -5 worked (1208.4901, 11.9 s) and -8 raised. SiC from SiCl4/CH4/H2: raised at shift -3 (1 bar), -5 and -8 (0.03 bar), worked in the other shifted runs. GaN HVPE: raised only at -8, 1 bar. Cause confirmed with my own private copy of the module that only adds a round-off allowance of 4e-15*(|phi| + |b|.|psi|) to the Armijo test: no failure at any shift, 'slack Tcond shift 0/-5/-8 = 1376.5601847367952' in 0.1-0.2 s, and 30 equilibria in 0.03 s instead of 1.1-5.4 s. The isochoric solver did not fail under the shift.
- Impact: High for users feeding DFT total energies: a condensation temperature needs about 100 or more solves, so one stall aborts it. With JANAF references nothing failed in my runs, but one call takes 7-13 s instead of 0.1-0.2 s.

### GAS-5: Isobaric solver raises for small total feeds (about 1e-6 mol and below)

- Status: **confirmed**, crash
- Location: src/equipoise/vapor_growth.py:905, 951, 1017-1024
- Claim: The isobaric mode of solve_gas_phase_equilibrium raises for most or all conditions once the total feed is about 1e-6 mol or less. solve_condensation_temperature can already raise at 1e-5 mol, because it needs all its grid points to succeed. Same root cause as GAS-3 (absolute tolerance), combined with a final ln P check at 1e-7.
- Evidence: Own script g5.py, 10 conditions per system (600-1400 K, 0.1 and 1 bar). Even a plain H2 .9/HCl .1 mixture solves 10/10 at scales 1 to 1e-5 but 0/10 at 1e-6 and 7.4e-7 ('Isobaric gas equilibrium failed to match P=1.0 bar (got 9.999994e-01 bar)'). HVPE: 0/10 at 1e-6 and below. GaAs: 7/10 at 1e-6, 4/10 at 1e-7, 0/10 at 1e-10. SiHCl3/H2: 8/10 at 1e-6, 0/10 at 1e-7. Condensation temperature of GaN: 1321.715 K at scale 1, raised at 1e-5 and at 7.4e-7.
- Impact: Medium. sccm-scale molar flows and small ampoule loads fail for even the simplest chemistry. It fails loudly and rescaling the feed avoids it, but the message does not say so.

### GAS-6: 'Globally convergent' solver fails on a feasible P-O-H gas at 300-450 K and blames the feed

- Status: **confirmed**, crash
- Location: src/equipoise/vapor_growth.py:868-898 (start), 900-955 (max_iter=120, message at 953)
- Claim: The least-squares start (vapor_growth.py:868-898) can leave a species at exp(>100) mol. Newton lowers that exponent by about one unit per step, so max_iter=120 is not enough once the start residual exceeds roughly 110-120 kT. The solver then raises ValueError and blames the feed, although the feed is feasible and 400-500 iterations converge. solve_condensation_temperature starts at 300 K by default, exposes no max_iter and aborts on one failing grid point.
- Evidence: Own scripts g6.py, m1.py, m4.py. P-O-H (P .1, O .4, H 1, 0.01 bar): fails at 300, 350, 400 K ('failed to satisfy element conservation (residual=6.816e+20); feed may be stoichiometrically infeasible'), works from 450 K. 'max_iter 120 ValueError', 'max_iter 400 ok P4O6 0.025, H2 0.25, H2O 0.25', which matches my reference. It is wider than the auditor reported: P-O fails to 400 K; Al-F (Al, AlF, AlF3, Al2F6, F, F2) and B-O-H (including H3B3O6) fail at 300 K. In each case max_iter=500 gives agreement with my reference (Al-F 3.3e-14, B-O-H 6.9e-14). W-O, W-O-H, Al-O-Cl-H, WF6, Nb-Cl and GaAs MOVPE pass at 300 K. solve_condensation_temperature with the default t_min_K=300 raised for P(red), AlF3 and B2O3; with t_min_K=600 it gave 1396.28 K (AlF3) and 1395.54 K (B2O3).
- Impact: Medium. It affects phosphorus oxides, aluminium fluorides and boron oxides at 300-450 K, mainly through the default scan range. It is a loud failure; t_min_K of about 500-600 K, or max_iter=500 on direct calls, avoids it.

### GAS-7: Mass-action, KKT and diatomic 'analytic' checks hold by construction and pass when the equilibrium is 60x wrong

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/vapor_growth.py:1046-1055; tests/test_vapor_growth.py:101-105, 112-137; src/equipoise/cross_check.py:4920-4927, 4951-4953, 5217
- Claim: n_i = exp(u + A^T psi - c_i) makes the Kp ratios and kkt_max_residual_eV hold for any psi, so they are not evidence of convergence; only element_conservation_max_error is, and it is absolute. In tests/test_vapor_growth.py:112-137 and cross_check.py:4920-4927 the combined check is still valid for the unit-scale case tested. The diatomic check (test lines 101-105, cross_check.py:4951-4952) is a same-table, same-formula consistency check labelled analytic. The analytic sublimation check has as many species as elements, so it takes the closed-form rank == M path and never exercises the Newton solver. No test varies feed scale or energy reference, or compares with an independent multi-reaction solution.
- Evidence: Own script g7.py with the predicates of the repo test: 'scale 1e-12 ([True x5]) Pcode/Pref 1.221 rel elem A 0.3' and 'scale 1e-14 ([True x5]) Pcode/Pref 59.96 rel elem A 75'. So the full set passes with a 60x wrong pressure, but only at a feed scale the repo test never uses. At the test's own scale of about 1 mol the set is sufficient: mass action plus genuine element conservation to 1e-11 characterises the unique equilibrium, and Pcode/Pref = 1. A solve cut short at 0-5 iterations is rejected by the conservation guard. The Kp test would also detect a wrong c_i, p_ref or stoichiometry. _VAPOR_DIATOMIC_THERMO_REF unpacks _DIATOMIC_GAS_THERMO_REF, and both sides apply the same constant-Cp formula.
- Impact: The checks are not wrong for the case they run, but the record overstates coverage and could not reveal GAS-3 to GAS-6. A feed-scaling test and an energy-shift invariance test would.

### GAS-8: from_diatomic_reference uses a constant 298 K heat capacity without saying so; error reaches 30 meV per O2 at 1500 K

- Status: **confirmed**, documentation
- Location: src/equipoise/vapor_growth.py:304-336 and table 183-187
- Claim: from_diatomic_reference (vapor_growth.py:304-336) sets only cp_a, from the 298 K heat capacity. Its docstring does not say so. The function it names, phase_stability.ideal_diatomic_gas_delta_mu_eV, does document 'constant-Cp integration from t_ref_K = 298.15 K' (phase_stability.py:76), so this is a disclosed convention there and an omission here.
- Evidence: Own script g8.py, code minus NIST Shomate G per molecule. O2: 1000 K +8.2 meV, 1500 K +29.9, 2000 K +64.1. N2: 1500 K +14.8, 2000 K +36.2. H2: 1500 K +7.6, 2000 K +19.0. Cl2: 1500 K +26.6, 2000 K +51.2. The Shomate S(298.15) reproduces the table to 0.005 J/(mol K). Shomate coefficients were entered from memory; that entropy match is the check on them.
- Impact: Low: below 10 meV per molecule up to 1000 K; about a factor 1.26 in the equivalent p(O2) at 1500 K.

### GAS-9: clausius_clapeyron_dlnP_dinvT_K has the opposite sign to its name

- Status: **confirmed**, documentation
- Location: src/equipoise/vapor_growth.py:1080, 1164-1168
- Claim: SublimationEquilibriumResult.clausius_clapeyron_dlnP_dinvT_K holds -d lnP/d(1/T), positive, opposite to its name; only a comment inside the function says so. effective_sublimation_enthalpy_eV_per_mol_gas is correct in value (eV per gas molecule), but the name says 'per mol gas'.
- Evidence: Own script g9.py, ZnSe = Zn + 1/2 Se2 with the closed form P = 3(K/2)^(2/3): '900.0 P/Pan-1 -6.4e-12 field 28813.6577 true dlnP/d(1/T) -28813.6577 dH field 2.482968909 dHrxn per gas molecule 2.482968911'; same pattern at 1200 K (28477.857 vs -28477.857).
- Impact: Low. It matters only to someone who extrapolates ln P with the field exactly as named.

### GAS-10: Extensive G and F labelled eV are actually mol x eV per molecule

- Status: **confirmed**, documentation
- Location: src/equipoise/vapor_growth.py:588-589, 623-624, 1057-1058 (fields gibbs_free_energy_eV, helmholtz_free_energy_eV)
- Claim: gibbs_free_energy_eV and helmholtz_free_energy_eV (methods and result fields, vapor_growth.py:588-589, 623-624) return sum over n_i[mol]*mu_i[eV per molecule]. The unit is therefore mol*eV/molecule: multiply by 96485 for J, not eV. dG/dn = mu holds as documented in that mixed unit.
- Evidence: Own script g9.py: 'G -1.873290520898085 sum n mu (mol*eV) -1.873290520898085' for a feed of 1 mol Zn + 0.5 mol Se2, with PV/(NRT) = 1.0000000000184306 confirming that the amounts are in mol (volume uses the molar gas constant).
- Impact: Low. Only absolute extensive energies are mislabelled; nothing in the module combines them with other energies.

### GAS-11: parasitic_margin_eV_per_atom changes meaning between branches: larger when a competitor co-deposits, zero when there is no competitor

- Status: **confirmed**, robustness
- Location: src/equipoise/vapor_growth.py:1281-1284, 1356-1360
- Claim: parasitic_margin_eV_per_atom (vapor_growth.py:1281-1284) is the next phase's undersaturation for single-phase points, the gap between two supersaturated phases otherwise, and 0.0 when no competitor can form. map_cvd_deposition_field (1356-1360) maximises it, so it ranks a point with no possible competitor below any point with a slightly undersaturated one. None of this is documented.
- Evidence: Own scripts g9.py and m3.py. 'no competitor T True 0.0'; 'comp undersat .05 T True 0.05'; 'comp supersat -.01 T False 0.19'. Map with two feeds, one without element B (competitor AB impossible, dG=inf, margin 0.0) and one with B (AB only 0.01 eV/atom undersaturated, margin 0.01): optimal_target_point is the feed with B, the less safe one.
- Impact: Low to medium. The optimum is affected only when some feeds omit an element, or when only one solid is supplied; the multi-phase value misleads only readers of individual points.

### GAS-12: solve_condensation_temperature returns None both for 'never saturated' and 'saturated over the whole range'

- Status: **confirmed**, documentation
- Location: src/equipoise/vapor_growth.py:1174-1268 (docstring 1186-1195)
- Claim: solve_condensation_temperature returns None whenever no unsaturated/saturated crossing lies in [t_min_K, t_max_K]. The docstring defines the result as a zero crossing in the bracket, which is consistent, but it never mentions None or that 'saturated throughout' and 'never saturated' look the same. Bracket ends are correctly not returned as roots.
- Evidence: Own script g9.py, single species with exact dew point 1177.5640388 K: '300.0 1127.56 None' (supersaturated everywhere), '1227.56 2500.0 None' (undersaturated everywhere), '300.0 3500.0 1177.5640387701083'.
- Impact: Low. It matters for user-narrowed ranges; the default upper limit is 3500 K.

### GAS-13: Diffusion volumes are cited to Fuller 1966 but are not the 1966 values; unlisted elements silently get 18.0

- Status: **confirmed**, documentation
- Location: src/equipoise/vapor_growth.py:145-179, 402-410
- Claim: The comment at vapor_growth.py:144 and the docstring at 1417 cite 1966 for diffusion volumes that differ from the 1966 table. Of the elements in the mass table, 67 (not 60) have no entry and silently use 18.0 in resolved_diffusion_volume (402-410), including Si, P, As, Se, Te, B and all metals.
- Evidence: A web search found the University of Michigan reproduction of Table D-1, citing Fuller, Schettler and Giddings (1966): C 16.5, H 1.98, O 5.48, N 5.69, Cl 19.5, S 17.0 (https://websites.umich.edu/~elements/7e/14chap/summary-example1.html). The code has C 15.9, H 2.31, O 6.11, N 4.54, Cl 21.0, S 22.9. That is the later revised set as I remember it from Poling/Prausnitz/O'Connell; the search did not confirm that attribution. My run: '67 elements fall back to 18.0; SiCl4 102.0, GaCl 39.0, Hg 18.0, SO2 35.12, HCl 23.31'.
- Impact: Low. The numbers are usable. The undocumented fallback makes halide and metal-vapour diffusivities rough estimates.

### Found by the verifier of SAT (one agent, not cross-checked)

All runs are in verify-solid-state-annealing-ttt/ (a_cont.py, b_redox.py, c_fick.py, d_ttt.py, e_ss.py, f_extra.py, g_last.py). I list the missed items in order of practical impact.

M1 (wrong_result): the container audit blames the container for the sample's own metastability.
- Location: container_compatibility.py:160-190, using solid_state_synthesis.py:219-229. The driving force is measured from the raw A|B mixture. The sample's own decomposition energy is not subtracted.
- Case: ABO3 lying 80 meV/atom above AO + BO2, held in an Au crucible with no Au compound in the pool. Output: 'Au incompatible attack -78.40 (AO, BO2)', with the warning 'Severe interfacial corrosion (-78.4 meV/atom) forming (AO, BO2).'
- 30 and 50 meV/atom above the hull give 'caution'. Pt and MgO are also 'incompatible', so the whole ranking collapses.
- Samples tens of meV/atom above a DFT hull are common targets, so this is a realistic false alarm.
- Fix: subtract the hull energy of each reactant alone.
- The same effect counts decomposition of a metastable precursor as an interface reaction in the ranking. That run gave optimal x = 0.98 (grid edge), -78.4 meV/atom and products AO + BO2, with inert C as the partner.

M2 (wrong_result): SAT-04 also hits single-atmosphere runs. The auditor stated the opposite.
- A cold first segment uses up the 4 damped steps.
- Case: 60 s at 300 K, then a plunge to 1000 K for 24 h, with c_eq = 1 throughout. Default surface concentration is 0.281 instead of 1.000, and the average is 0.9604 against 0.9732.
- With a 240 h hold: surface 0.091, average 0.9566 against 1.0000.

M3 (wrong_result): darken_thermodynamic_factor goes to 0 at the stoichiometric point.
- Location: post_growth_annealing.py:245-254. It uses d ln|delta| / d ln pO2, where delta = [O_i] - [V_O].
- With both V_O (2+) and O_i (2-) present, |delta| goes through zero while the physical factor peaks.
- Output near the crossing ([V] and [O_i] about 4.2e-5): code 1.054, 0.3425, 0.1150, 0.0115, then None at delta = 0. The defect-normalised factor 0.5*([V]+[O_i]) dlnpO2/d(delta) is 18.0, 20.3, 20.5, 20.6, 20.6.
- D_chem built from the code value would go to 0 where it should be largest. This concerns oxides that cross from deficient to excess oxygen (La2NiO4+d, UO2+-x, LaMnO3+-d type).
- With one defect type it is correct (3 for the -1/6 regime). The definition is not documented.

M4 (misleading_verification): the Barlow check is rescaled so that it passes.
- Location: cross_check.py:5100, 'cc_err = worst(cc_cauchy_err, cc_barlow_err * 1.0e-4)', recorded with tolerance 1e-8 as 'analytic'.
- The real Barlow deviation is 3.889e-06, about 390 times the declared tolerance. It is entered as 3.889e-10. The effective tolerance is 1e-4, and this is not stated in the record.
- The deviation itself is the expected finite-wall term, so the formula is right. The record is what misleads.
- The other half of the check, d(sigma_r)/dr + (sigma_r - sigma_theta)/r = 0, holds for any constants A and B, so it does not test the pressure boundary conditions.

M5 (documentation, low to medium): carriers use Boltzmann statistics with no limit and no warning.
- Location: post_growth_annealing.py:193-194.
- With a physical Nc (1.5e-3 per f.u. at 300 K) at 1200 K, donor 0.05 per f.u.: E_F - E_c = 0.148 eV in the code against 0.292 eV with Fermi-Dirac. At 0.2 per f.u.: 0.291 against 0.805 eV.
- This shifts formation energies of charged defects in heavily doped oxides.

M6 (robustness, contrived): invert_spherical_diffusion_alpha stops on an absolute g tolerance of 1e-13, so alpha is unreliable for kt below about 1e-12. At kt = 1e-15 it returns 4.77e-7, where 9.5e-8 is right. No practical effect.

Checked and found correct:
- Ginstling-Brounshtein and Carter (z = 0.7, 1, 1.5, 2.5) against my own integration of the shell-growth ODE, to 8 decimals. The kt = 2Dt/r^2 prefactor agrees. Jander was checked by formula and its small-kt limit.
- Ramp quadrature in the calcination schedule: 1.1e-4 absolute error at worst (300 to 1300 K in one segment, Ea = 4.5 eV).
- CNT barrier, Zeldovich factor (including the cap), rate, growth velocity and JMAK t(1%) against my own derivation: 1.5e-12.
- The Scheil integral against my fine quadrature, and its convergence with panel number.
- Nose position on an interior grid.
- Exact slab and sphere series: 7e-16, including across the short-time switch.
- Slab, cylinder and sphere solver for Fo >= 1e-2: within 0.2 %.
- mu_O at 1000 K, 1 bar: -1.0955 eV (Reuter-Scheffler about -1.10, from memory).
- Brouwer slopes of n: -0.1665 (intrinsic) and -0.247 (acceptor-doped).
- Shared-site and independent-site solutions agree in the dilute limit.
- Lame hoop and axial formulas, by reading against the closed form.
- Builtin container dHf and S298 values against standard tables, from memory.

### Found by the verifier of XRD (one agent, not cross-checked)

All scripts are in . M1-M5 are ranked by practical impact.

M1 (wrong_result, high): find_selective_leaching_window counts a flux as dissolved when it only turns into another insoluble solid. pourbaix_leaching.py:295-297 tests only the flux's energy above hull. It never looks at r_flx.dissolved_aqueous_products, although that field is available. Script p2.py (target TiO2, NBS/CRC energies, default settings):
- Sn metal flux with SnO2, Sn2+, Sn4+ and SnO3^2- in the pool: 'window True safe (0.0 ... 14.0)', but the products are SnO2 with aqueous=() at every pH from 0 to 12. Only pH 13-14 gives an ion.
- Al metal flux: all pH 0-14 'safe', but pH 5-9 gives solid Al(OH)3.
- Bi metal flux: all pH 0-14 'safe', but pH 10-14 gives solid Bi2O3.
- x5.py, Sn flux scanned over pH 1-12: 'window True optimal 2.0', 3985 meV/atom, products {'SnO2': 1.0}, aqueous ().
Metal self-fluxes (Sn, Al, Bi) are standard in crystal growth, and the docstring says the flux 'dissolves spontaneously'. The fix is to require aqueous products.

M2 (wrong_result for realistic data, not documented): unmix_multiphase_xrd_weights fits only scales and a linear background. Peak positions and widths are frozen, and the docstring does not warn about it. Script x4.py/x5.py, true 50/50 MgO/Si, table elements only:
- MgO cell 0.1% larger than the reference -> 44.8/55.2; 0.3% -> 19.8/80.2; 0.5% -> 7.1/92.9; 1% -> 1.3/98.7.
- MgO lines 2 times broader than the reference -> 39.3/60.7 (r_wp 0.159); 4 times broader -> 26.8/73.2.
- 5 wt% NaCl with lines 2 times broader -> 3.3% with r_wp 0.015; with a 0.3% cell mismatch -> 2.0% with r_wp 0.049.
Cell differences of 0.1-0.5% are normal for doped samples, and calculated cells are often off by 1% or more. These errors exceed XRD-1 and XRD-2. For major phases a large r_wp exposes the problem; for minor phases it hardly does. A zero shift common to all phases does not bias wt% (0.05 deg: 50.0/50.0) but raises r_wp to 0.57.

M3 (crash, low frequency): evaluate_pourbaix_stability_point can raise "RuntimeError: Full-pool LP unexpectedly infeasible for phase 'Li+'", depending only on the order of species in the pool. The raise is at phase_stability.py:805, from _solve_nonnegative_lp_simplex. Scripts lp2.py and lp4.py: pool [CaF2, TiO2, TiO2+] + all built-in ions fails at all 13 pH values and all 6 activities tried, while ions + [TiO2, CaF2, TiO2+] works. Rates with the full built-in pool: [flux, target] + ions 2/80 pairs, the two other natural orders 0/80 each, random orders 6/900. Minimal pools: 0/400. Returned values were always right against a hand reference (0 wrong in 520 successful calls). The function computes the hull for every species although only the query phase is needed, so an unrelated ion can stop the calculation.

M4 (robustness, low): simulate_hendricks_teller_stacking_diffraction silently uses f=1 for any block name missing from block_form_factors (powder_xrd.py:627-633). Keys {'a','b'} instead of {'A','B'} give the same output as no form factors: [56.15 80.59] instead of [142.03 185.99].

M5 (robustness, low): PourbaixSpeciesSpec accepts an aqueous ion with charge omitted. The default is 0 even for a species named 'Nd3+', which silently gives a wrong Eh term.

Could not confirm: the built-in NO3- value (-111.25 kJ/mol) is labelled NBS 1982, but from memory the NBS 1982 value is -108.74. A web search did not show either number. The practical effect would be negligible.

Checked and found correct:
- LP factor, |F|^2/V^2 scaling, exp(-2 B s^2) in intensity, s = sin(theta)/lambda, multiplicities and density: absolute ratio 1.0000 for MgO against my own hkl loop, and 70.0/30.0 recovered for MgO/NaCl.
- hkl enumeration: 12 random triclinic cells re-expressed in skewed bases gave identical profiles and matched my brute-force sums (0 failures).
- _solve_nnls: 0 of 400 random problems worse than exhaustive subset search, with data scales from 1e-3 to 1e6.
- Hendricks-Teller: agrees with explicit random stacks (|z| <= 1.5).
- Pourbaix potential: Fe2O3/Fe2+, Fe3+/Fe2+, Fe2+/Fe, Fe2O3/Fe3O4 and Zn2+/Zn boundaries at pH 0, 3 and 7 agree with hand half-reactions to 0.1 mV. pKa1 6.37 and pKa2 10.33 at 298 K.
- Missing graphite-monochromator option: at most 0.3 wt% points in my tests.
- Observed data out to 130 deg with the default 5-90 deg reference range: no wt% bias (50.0/50.0).

### Found by the verifier of VK (one agent, not cross-checked)

Ranked by practical impact. All scripts are in .

M1 (crash, and a silent wrong result at the extreme): the dopant range of solve_vapor_solid_partitioning and solve_inverse_vapor_feed_for_target_crystal.
With any non-zero interaction, the logit Newton solver (melt_growth.py:_minimize_sublattice_free_energy, called at vapor_growth.py:2187) fails for dilute species. Its stopping test and line search use absolute free-energy differences that scale with y.
Scripts: v_dopant.py and v_dopant3.py. Reference: my own exchange law solved in ln y.
Ternary host Al0.3Ga0.7 + Zn, 900 K, omegas of only 0.02-0.05 eV:
'Zn 1e-07 ... rel -3.0e-10'
'Zn 1e-08 (~ 2e+14 cm-3) RuntimeError Vapor-solid partitioning failed to converge ... (residual=3.019e-08 eV)'; every lower value down to 1e-12 also fails.
Binary hosts: failure starts at y=1e-9 (900 K) or 1e-10 (1300 K). omega=0 always works.
Below 1e-14 the KKT test ignores the species, so the answer is wrong with no error. For omega=-0.8 eV, 1300 K: 'exact y 1e-11 code 7.91768172156948e-15 reported residual eV 0.0' and 'exact y 1e-12 code 1e-15 reported residual eV 0.0'.
Impact: moderate. A site fraction of 1e-8 is about 2e14 cm-3, which is ordinary background or light doping in CVD/PVT semiconductors. The inverse-feed function crashes even though its analytic feed was already correct.

M2 (wrong_result): Rayleigh PVT with source_regular_interactions_eV does not check whether the source lies inside its own miscibility gap. The partition solver does handle this gap.
Script: v_missed.py, omega=0.30 eV, 1200 K, alpha=(1,2), y0=0.5; my own binodal is 0.0807/0.9193. A two-phase source has fixed activities, so the vapour stays at x_B=0.6667 and the residue at f=0.6 is y_B=0.25 (lever rule, by hand).
Code: '(0.3, 0.6962, 0.423), (0.6, 0.7403, 0.1995)' for (f, vapour x_B, residue y_B). It reports a growing drift that should be zero, with no warning.
Impact: low to moderate. It affects only strongly immiscible sources.

M3 (silent accuracy loss, same root cause as VK-2, but in the gas-solver half): constant-volume equilibria of tiny amounts return without an error.
Script: v2b.py, I2=2I, 1100 K, 20 cm3, against my own quadratic.
'n_I2 1e-09 ... rel err +1.43e-04', 'n_I2 1e-11 ... +1.10e-02', 'n_I2 1e-12 ... +1.41e-01'. The final check at vapor_growth.py:944 accepts residuals up to 1e-6 mol absolute.
Impact: low, since the pressures are below about 1e-5 bar. A tolerance relative to |b| fixes VK-2 and this together.

M4 (documentation): critical_monolayers and the elastic energy per monolayer default to a monolayer of 0.5*a_film, which is right only for (001) zincblende or diamond. For GaN/AlN the code uses 1.5945 A, while c/2 is 2.593 A. The number of monolayers is then 1.6x too high unless monolayer_thickness_angstrom is given.

Checked and found correct with my own references:
- Stefan flux equals the exact common-D Stefan-Maxwell solution (matrix exponential) for Fe2O3/HCl, ZnO/HCl, ZnS/I2 and exothermic Ti/I2, including sign and direction. Relative agreement is 3e-10 to 5e-7.
- Zone saturation agrees with my own mass action to between 5e-10 and 5e-9.
- Sealed P agrees with the closed form above the VK-1 threshold (CdTe/Ar, HgI2-like, BiI3-like). Iodine is conserved to 1e-9 for ZnSe/I2 at 1 and 5 mg/cm3.
- BCF: lambda_s, r_c, 19 r_c terrace, R and step velocity agree with v=2 x_s J Omega tanh(L/2x_s) to 3e-10 for S=1.001-20, vicinal and spiral.
- Grove flux, um/h, nm/min, depletion length and axial rate agree to 2e-10.
- Rayleigh from f=0 agrees with the exact solution to 3e-9 or better, up to alpha=1e4 and for a ternary.
- Matthews-Blakeslee: my derivation gives 8 pi for one interface of an uncapped layer and 4 pi for a capped layer, which matches the code. Roots match a brute-force scan (Ge/Si 12.36 A, Si0.8Ge0.2/Si 134.8 A).
- Hertz-Knudsen flux and growth rate for As4 to GaAs agree to 1e-15.
- Fuller H2-N2 gives 0.779 against the published 0.78.

### Found by the verifier of GAS (one agent, not cross-checked)

All runs are mine, in . Ordered by practical weight.

M1 (wrong_result, extends GAS-3). The tolerance problem reaches solve_condensation_temperature silently. Ga(l) from GaCl 1e-5, NH3 .05, H2 .9, N2 .05 at 1 bar (g5b.py): reference 1049.699 K. The code gives 1049.699 for feeds scaled 1 to 1e-4, 'scale 3e-05 code: 972.127', 'scale 1e-05 code: None'. The sign of the Ga(l) driving force flips in 72 cases of the scan (g3b.py), all at total feeds of 1e-5 or 1e-6 mol. The auditor reported no sign flips.

M2 (documentation/robustness, realistic trap). The two species constructors use different energy zeros and nothing warns about it. from_diatomic_reference adds H(298)-H(0) to its reference, so with the default 0.0 it means '0 K energy = 0'. from_janaf takes 298 K formation enthalpies, i.e. H(298) of the element = 0. Mixing them shifts H2 by +87.8 meV per molecule (m2.py). Effect with otherwise identical data: 'GaN Tcond janaf 1290.65' vs 'diatomic_reference 1322.23' (+31.6 K); Si onset from SiCl4/H2 1030.2 K vs 1020.8 K. The docstring does say the anchor is e.g. 2*E_0(X), so each constructor is right on its own terms. The fix is a warning, or an option for a 298 K anchor.

M3 (documentation/robustness). solve_equilibrium_vapor_pressure gives no hint when a solid does not vaporise congruently. The docstring does say 'congruent (or dissociative) ... with its stoichiometric vapor', so the number is what it defines, but the returned vapour can be supersaturated with the liquid metal. GaN at 1200 K (m3.py): code P = 5.996e-05 bar with p_Ga = 4.00e-05 bar, while Ga(l) saturates at 9.52e-07 bar. The N2 pressure over GaN+Ga(l), the usual decomposition pressure, is 3.524e-02 bar, about 590 times higher. GaAs at 1100 K: dG(Ga(l)) = -0.188 eV in the returned vapour. For nitrides and III-V compounds above their congruent temperature, users will take this number for the decomposition pressure.

M4 (crash, extends GAS-6). The same failure occurs at 300 K for P-O, Al-F and B-O-H gases, so solve_condensation_temperature raises with its default t_min_K=300 for AlF3 and B2O3 deposition (1396.3 K and 1395.5 K with t_min_K=600).

M5 (robustness). evaluate_cvd_deposition_point raises ValueError, instead of giving +inf, when a solid's stoichiometry cannot be built from the gas species active for that feed. One such feed aborts a whole map. Example (m3.py): SiCl4/Ar feed in a model with SiCl4, SiH4, HCl, H2, Ar and solid Si gives 'Solid composition {Si: 1} cannot be balanced from active gas species [SiCl4, Ar]'.

M6 (wrong number, contrived). Species whose log-amount is below -700 are clamped at exp(-700) (_eval_phi_and_n) and still enter the least-squares projection in _gas_potential_for_composition. WF6 with F2 excess at 300 K, W atoms included: dG(W) = 11.13 eV, true 16.84 eV, although the solver's own element_potentials_eV gives 16.8367. The sign is unaffected and it disappears once H2 is present or above about 450 K. Using element_potentials_eV directly would avoid it when the element potentials are unique.

M7 (cosmetic). A feed mixing element and species names fails with an empty list: 'Unknown feed keys []; valid elements=(Se, Zn), species=(Zn, Se2)'.

Checked and found correct:
- H and S as integrals of Cp and Cp/T: 60-point Gauss quadrature, errors 4e-16 eV and 2e-18 eV/K.
- p_ref handling in c_i by derivation; 1 bar standard state used throughout.
- Multi-reaction isobaric equilibria at feeds of about 1 mol and 600 K or above: GaN HVPE, WF6/H2, SiCl4/CH4/H2, driving forces equal to my 70-digit solver (1e-14 to 6e-14 eV for the Si-C system), including trace species.
- Isochoric total pressure against my solver.
- Sublimation pressure against the closed form 3(K/2)^(2/3) (6e-12 relative), and against my solver for ZnSe with Zn, Se, Se2, Se6, ZnSe vapour (500-1300 K) and GaAs with As, As2, As4 (700, 1100 K), to 9 digits. Clausius-Clapeyron enthalpy equals the reaction enthalpy per gas molecule to 2e-9 eV.
- For M + 1/2 X2 vapour, the stoichiometric pressure is also the minimum total pressure (derived).
- Dew point to 3e-11 relative.
- Solid-solution driving force and composition: brute-force grid for (Ga,In)N, dG equal to 8 digits.
- from_solid_sublimation delta-Cp term by derivation.
- Atomic masses: only Li, S, Ge, Se and Mo differ from current IUPAC values by more than 1e-4 relative (at most about 1.6e-4); Tc, Pm, Th, U, Pa, Ra are absent and raise a clear error when needed.

## B. phase_stability.py

### RL-1: Critical pressure is returned as 0.0 whenever A >= 0 at the lowest probed pressure

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py fit_landau_soft_mode_pressure, `if points[0].landau_A_meV_per_atom >= 0.0: pc_est = 0.0` (~:1931)
- Claim: As stated. The SrTiO3 example needs a qualifier. Its 9.6 GPa transition is at room temperature. In static 0 K DFT, A is already negative at P=0 and falls further, and the code then returns None (`softens, A(0)<0 -> P_c None`), not 0. Better examples are modes stable at P=0 that soften under pressure: BaZrO3 (about 10-17 GPa) and stishovite to CaCl2-type (about 50 GPa).
- Evidence: v_fit.py, exact quartic data with my own parameters (B=6). Softening mode A=0.4*(50-P), grid 0..80: `P_c 0.0 extrap False | A [20.0, 12.0, 4.0, -4.0, -12.0]`, so the crossing at 50 lies between the 40 and 60 GPa grid points. A=2(P-7.3), grid 9,12,16: `P_c 0.0`; grid 0..12 gives 7.3. A=3+0.1P (never zero for P>0): `P_c 0.0`, also when the grid starts at -5 GPa. The docstring only says P_c is where A(P_c)=0, so 0.0 is not a documented 'already stable' convention. Replacing the 0.0 with 1234.5 leaves both existing tests passing.
- Impact: High for pressure-softened modes and for grids that start above P_c. The per-pressure A values in the report are correct, so a careful user can recover the crossing. The headline P_c is wrong and extrapolated=False gives no warning.

### RL-2: Substitution enthalpy of a metastable host is wrong by E_hull(host)*z/n and depends on supercell size

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py estimate_dilute_substitution_solubility, `marginal_dh = (dh_probe_fu - (1.0 - eps) * dh_host_fu) / (eps * y_ref)` (~:1590)
- Claim: As stated. The code returns the hull distance of the whole supercell per dopant, not the marginal enthalpy the docstring promises. The result therefore depends on supercell size.
- Evidence: My derivation: probe height = dh_host + eps*(n/z)*(dE/n - D), so the term to subtract is dh_host. The code leaves an excess of dh_host*z/n. v_sol.py uses a different system (Sr4Ti3O10 host, N for O, 17 atoms) and a reference hull from dual-vertex enumeration. Host 5 meV/atom above hull, exact 0.750000: z=1,2,4,8 give 0.835, 0.920, 1.090, 1.430, and each difference equals dh_host*z/n to 1e-6. z=8, n=4 gives 0.920. At z=8, n=1 the solubility ratio at 1500 K is 0.00521. Host 20 meV/atom, z=8: dH=3.47, ratio 7e-10. On-hull hosts are exact for every z.
- Impact: High. DFT hosts 5-20 meV/atom above the hull are common, and dilute cells are large. host_is_on_hull=False is reported, but nothing says that dH_sub is then invalid. On-hull hosts are unaffected.

### RL-3: First-order case (B<0): unphysical minimum, or high-symmetry reported against the input data

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py fit_landau_soft_mode_pressure, `b_eff = max(b_val, min_quartic_B)` and `else: is_hs = True` (~:1903-1914)
- Claim: The unphysical Q_eq and dH_min for A<0, B<=0, and the is_high_symmetry=True verdict against negative input enthalpies, are both real and unflagged. P_c itself matches its docstring ('second-order critical pressure where A(P_c)=0'), so reporting A=0 is not a separate error. The missing piece is a warning that B<0 makes the transition first order.
- Evidence: v_misc.py, sextic with A=0.8(P-3), B=-12, C=18, probes at Q=0.2 and 0.6. P=0: `A=-2.486 B=-7.200 Qeq=49.86 dHmin=-1545.546`, exact minimum -1.347 at Q=0.910. P=3.8: input `{0.2: 0.0082, 0.6: -0.1336}`, code `dHmin=0.000 hs=True`, exact -0.240 at Q=0.780. P=4.2: input -0.076 at Q=0.6, again hs=True. Code P_c is 3.108; exact A=0 at 3, first-order transition at 4.875.
- Impact: Medium. The huge well depth is self-evidently wrong. The false high-symmetry verdict is not. A negative landau_B is the only hint, and it disappears when larger-Q probes make the fitted B positive (see missed).

### RL-4: Single-probe fits use an undeclared B = 4 meV/atom, which shifts P_c arbitrarily

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py fit_landau_soft_mode_pressure pass 2, `else: b_val = 4.0` (~:1893)
- Claim: As stated. One probe cannot determine both A and B, so the function is guessing. The value 4.0 does appear as landau_B in each point, but nothing marks it as assumed.
- Evidence: v_fit.py, A=3(P-5), true P_c=5, one probe per pressure, no default B, grid 0..20. Q=1: B_true=1 gives 5.5, B_true=4 gives 5.0, B_true=12 gives 3.667, B_true=40 gives 0.0. Q=0.3: 5.045, 5.0, 4.88 and 4.46. All report extrap=False. The analytic shift is (4-B_true)*Q^2/(2*dA/dP), which matches. The docstring mentions neither the constant 4.0 nor the rule of borrowing B from the nearest pressure.
- Impact: Medium. The error is large for one probe at Q=1 (0 instead of 5 GPa at B=40) and small for Q of 0.3 or less unless B is large. Passing default_quartic_B avoids it.

### RL-5: A relaxed point that collapses to high symmetry is assigned A=0, so P_c is set to that grid pressure

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py fit_landau_soft_mode_pressure pass 1, `else: ... a_val = 0.0` for dh_ref >= 0 (~:1868)
- Claim: As stated. A collapsed relaxation only shows A>=0. The code turns that inequality into A=0, so P_c is always the first collapsed grid pressure.
- Evidence: v_fit.py, exact model A=2(P-7.3), B=6, relaxed minima passed through relaxed_minimum_pressures, the last one collapsed to Q=0.01 with dH>0. Grid (0,5,10): `P_c 10.0`; (0,5,15): `P_c 15.0`; (0,5,30): `P_c 30.0`. All report extrap False, with A values [-14.6, -4.6, 0.0]. The two A<0 points are exact, and linear extrapolation from them alone gives 7.3.
- Impact: Medium. It occurs whenever a relaxation scan continues past the transition, and the error is as large as the grid spacing beyond P_c. The invented B=4 also spreads to neighbouring single-probe points (see missed).

### RL-6: max_solubility is not the equilibrium solubility limit outside x<<1 (0.5 at dH=0 where mixing is complete)

- Status: **partly confirmed**, documentation
- Location: src/equipoise/phase_stability.py estimate_dilute_substitution_solubility, y_max = M/(1+exp(dH/kT)) (~:1463 docstring, ~:1617 code)
- Claim: y_max = M/(1+exp(dH/kT)) is the fixed-host-potential lattice-gas formula. It is exact when the sink consumes no host and correct to first order in c otherwise. For an end-member sink the exact limit is M*exp(-dH/kT), already reported as dilute_boltzmann. The formula is stated and the function is named 'dilute', so the defect is the unstated validity range and the word 'max', not a coding error.
- Evidence: I derived the tangent from a sink at y_s substituents per host unit: ln c - ln(1-c) + (M/y_s)ln(1-c) = -dH/kT. A grid tangent agrees to 4 digits. v_misc.py at 1200 K, c=y/M. End-member sink (y_s=M): dH=0.1 code 0.2755 vs 0.3802; dH=0.2 0.1263 vs 0.1446; dH=0.4 0.0205 vs 0.0209. Dopant-rich sink (M=2, y_s=8): 0.2755 vs 0.2931 at 0.1. Sink that consumes no host (y_s to infinity): 0.2755 vs 0.2755, exact.
- Impact: Low. The error is about 2% at c near 0.02, 13% at 0.14 and 28% at 0.38, all at or beyond the edge of the dilute regime. It matters only for low-enthalpy isovalent alloys.

### RL-7: Cell strain includes rigid rotation, so probes at 0<Q<1 collapse if the two files use different settings

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py extract_landau_distortion_mode, `f_def = solve(c0, c1) - I` (~:1748); build_landau_probe_structure `c_q = c_base @ (I + q^2 F_def)`
- Claim: As stated on the facts. C(Q)=C0(I+Q^2 F) is documented and correct when both files share one Cartesian frame. The defect is that this precondition is neither stated nor checked, and the package's own CIF round trip breaks it for primitive centred cells. I rate it robustness because the input frames are inconsistent.
- Evidence: v_misc.py, my own case: rocksalt fcc primitive cell in the QE ibrav=2 setting, against the same crystal after export_cif_structure/parse_cif_structure. `same metric True`, solve(c0,c1) is orthogonal, rms displacement 3.8e-16. Probe volumes: Q=0 43.904, 0.35 27.537, 0.5 15.356, 0.75 6.434, 1 43.904. The correct value is constant. Pure misorientation about z at Q=0.7: 1 degree -7.6e-5, 5 degrees -1.9e-3, 30 degrees -6.7e-2 relative volume.
- Impact: Medium to low. It affects primitive fcc or bct cells when a CIF is mixed with a QE file. Conventional orthogonal cells and cells relaxed from the parent file are safe. A volume collapse of tens of percent would probably show up in the DFT step.

### RL-8: Tests miss the metastable-host bug and accept a probe builder that ignores all displacements

- Status: **confirmed**, misleading_verification
- Location: tests/test_phase_stability.py test_estimate_dilute_substitution_solubility (:221); tests/test_projected_wannier_landau_and_threads.py test_cif_export_round_trip_and_landau_soft_mode_fitter (:490-496)
- Claim: As stated. The solubility docstring claims a 'metastable-host differential tangent' check, but that term is multiplied by zero in every call. The Landau test would accept random atomic displacements.
- Evidence: v_mut.py replaces the functions at run time and runs the two existing tests. `displacements zero (2, 0)`, `sign flipped (2, 0)`, `random displacements (2, 0)`, `host term -> 5*dh_host (garbage) (2, 0)`, `correct dh_host (2, 0)`, `Pc fallback=1234.5 (2, 0)`, where the second number counts failures. The negative control `strain zero` fails once. Recorded host states in the solubility test: all four calls have host_is_on_hull=True with at most 1e-12 meV/atom. A grep over the repo finds the audited functions in only three test files and in no cross_check suite.
- Impact: Medium. The gap hides RL-1 and RL-2. The displacement code itself is correct in my checks. The verification map counts phase_stability as verified, but its single CheckRecord covers only the equation of state and the P dV hull.

### RL-9: Per-atom reaction energy in open systems counts product atoms only, so it differs from the hull and from the reverse reaction

- Status: **confirmed**, documentation
- Location: src/equipoise/phase_stability.py evaluate_reaction_thermodynamics, `total_atoms = sum(... p_dict)` (~:1396)
- Claim: As stated. The per-atom value divides by product atoms, and the report exposes total_atoms, but the docstring does not say this or that it differs from the hull function for gas-releasing reactions.
- Evidence: v_misc.py, Cu-O at mu_O=-2. `['Cu2O'] ['Cu'] -0.125 1.0 -125.0` and `['Cu'] ['Cu2O'] 0.25 3.0 83.33` (columns: eV, total_atoms, meV/atom). The hull gives 83.33 meV/atom for Cu2O with 3 atoms. The same reaction read in the two directions therefore differs by a factor 1.5 per atom, while the eV totals are consistent (0.25 eV per Cu2O).
- Impact: Low. Signs and eV totals are correct. It matters only when per-atom driving forces from open-reservoir reactions are ranked or compared with hull distances.

### RL-10: Aliovalent substitution is accepted with isovalent statistics and no stated limitation

- Status: **confirmed**, documentation
- Location: src/equipoise/phase_stability.py estimate_dilute_substitution_solubility docstring and formula (~:1463-1477)
- Claim: The function accepts charge-compensated cells but omits the configurational entropy of the compensating defect. For unassociated defects the code underestimates solubility 5 to 9 times in this example. For fully bound complexes a different multiplicity applies. The missing statement of scope is the defect.
- Evidence: v_alio.py, my own case: MgO with 2 Al_Mg + V_Mg against Al2O3, cations and vacancies on one sublattice, exact tangent by grid. dH=0.6 eV/Al at 1800 K: code y 2.05e-2, independent-defect tangent 9.56e-2, ratio 4.67. dH=0.9 at 1800 K: ratio 8.74. dH=0.6 at 1300 K: ratio 7.55. The marginal enthalpy returned by the code is exact (0.6, 0.9). The docstring calls it a 'non-interacting lattice-gas' formula and does not restrict it to isovalent substitution.
- Impact: Medium for doped oxides. The comparison assumes that the supercell energy represents isolated defects, so it is one limit and not the full answer.

### RL-11: Adding a chemical-potential shift for a closed element switches off its conservation check when another element is open

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py evaluate_reaction_thermodynamics, `project_shifted_elements_as_open=bool(open_chemical_potentials_eV is not None)` (~:1341)
- Claim: As stated. The imbalance is visible in open_reservoir_delta_atoms. The switch is not documented in this function.
- Evidence: v_misc.py, unbalanced Cu2O + Cu -> 2 CuO. Open O only: `raise Element 'Cu' is not conserved: reactants=3 vs products=2.` Open O plus shift {'Cu': -0.3}: `ACCEPT -0.75 {'Cu': -1.0, 'O': 1.0}`. Shift for Cu only, nothing open: raises again. The cause is project_shifted_elements_as_open=bool(open_chemical_potentials_eV is not None).
- Impact: Low. It needs both arguments together and an unbalanced reaction.

### eos-gas-1: scan_convex_hull_pressure never reports polymorph transitions of an element, or of a compound with no competing decomposition

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py scan_convex_hull_pressure (~:1000-1003, `if d0 is None or d1 is None: continue`), fed by compute_convex_hull_stability other_idx / inv_dist_meV=None (~:775-800)
- Claim: scan_convex_hull_pressure never lists a polymorph transition at any terminal composition of the supplied set. This covers elements, single compounds, and compound end members of a pseudo-binary or pseudo-ternary system. The per-pressure reports and stable_phases are correct; only `transitions` is silently incomplete, against the docstring.
- Evidence: My script v_scan.py uses quartz/coesite BM3 data. The reference Pc comes from my own Eulerian-strain E(V) minimised over V by brute force.
SiO2 only, grid 0-10 GPa step 0.5: `Pc own 1.60012806`, `transitions []`, stable set `('quartz',)` at P=0 and `('coesite',)` at 2.5 GPa. The distance of quartz is None at P=0 and 4.49 at 2.5 GPa.
MgO-SiO2 with MgSiO3 (SiO2 is a compound end member): `[]`, although the stable set changes from quartz to coesite.
Control with elements Si and O2 added: `[('quartz', 1.60013, 'destabilizes'), ('coesite', 1.60013, 'stabilizes')]`.
Cause: the (None, positive) pair hits `if d0 is None or d1 is None: continue`. For a terminal composition the distance is None or positive, never negative, so no transition can ever be reported.
- Impact: High for users who read `transitions`: graphite/diamond, quartz/coesite and B1/B2 give an empty list with no warning. A user who also looks at stable_phases against pressure sees the change.

### eos-gas-2: QE parser doubles the composition of an scf output written with verbosity='high', which the package's own exporter sets for nspin=2

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py phase_entry_from_qe_pw_output, site-list fallback (~:1140, re.finditer 'tau(')
- Claim: For every scf output written with verbosity='high', both site lists are counted, so all element counts double while energy and volume per f.u. stay correct. Per-atom quantities are halved, and mu*N terms in open-element hulls are doubled. relax and vc-relax outputs, or an explicit composition=, are not affected.
- Evidence: Now confirmed on real pw.x outputs, which the auditor did not have. I ran the parser over 247 pw.x outputs from the QE repository and compared the parsed atom count with 'number of atoms/cell'. Every mismatch is an exact doubling from a verbosity='high' scf:
`pw_lda+U/lda+U_orbital_resolved.in 4 {'Co': 2.0, 'Li': 2.0, 'O': 4.0}`
`pw_irrbz/scf.in 3 {'Mo': 2.0, 'S': 4.0}`
`ph_U_metal_us Fe.scf 2 {'Fe': 4.0}`; also Ni.scf and epw_soc Pb.
LiCoO2: -634.96 eV/atom parsed, -1269.92 correct.
export_qe_pw_input with starting magnetization writes `calculation = 'scf'`, `verbosity = 'high'`, `nspin = 2`.
If every entry is doubled, closed-hull distances halve (-500 to -250, 50 to 25 meV/atom).
In an open-element hull the boundary moves: FeO/Fe mu_O is -2.70 with right counts and -1.35 with doubled counts.
- Impact: High for spin-polarised scf data from the package's own exporter. A mixed closed hull is absurd by hundreds of eV and would be noticed. If all entries are doubled, distances are silently halved in a closed hull. In an open-O hull the redox boundary is off by a factor of 2, so verdicts can flip.

### eos-gas-3: QE parser silently drops atoms whose legal label is not 'letters + digits'

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py phase_entry_from_qe_pw_output, ATOMIC_POSITIONS and tau() regexes (~:1125-1142)
- Claim: Labels with a letter, '_' or '-' suffix are dropped or turned into fictitious elements, with no check against 'number of atoms/cell'. An exception appears only if no line at all matches. A non-matching first line does not raise as long as a later line matches, contrary to the auditor's wording.
- Evidence: v_qe3.py, my own synthetic text in the layout of summary.f90 and output_tau:
`relax ['O','O','Feu','Fed'] -> {'O': 2.0}`, and the same for scf
`['Fe','Fe','O_a','O_b'] -> {'Fe': 2.0}`
`scf/relax ['O-h','Fe'] -> {'Fe': 1.0}`: O is lost even when it is the first line, because `\s*` lets the block start matching later
`['Fea','Feb','O'] -> {'O': 1.0}`
`['C1','C2','Oa','Ob'] -> {'C': 2.0, 'Oa': 1.0, 'Ob': 1.0}`
`['Fe1','Fe2','O','O']` is correct.
In a hull, the truncated FeO becomes a pure-O phase and pushes the real O reference 557833 meV/atom above the hull.
INPUT_PW.def lines 4256-4259: "case-insensitive ... 'Xn' (e.g. Fe1) or 'X_*' or 'X-*' (e.g. C1, C_h; max total length cannot exceed 3 characters)".
- Impact: Moderate to low. The package's exporter writes digit labels (Ni1, Ni2), which parse correctly, and most users do the same. With letter suffixes the resulting hull is wrong by hundreds of eV, which is usually visible.

### eos-gas-4: Bulk modulus is silently ignored whenever reference_pressure_GPa is not zero, including the residual stress stored by the QE parser

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py PhaseThermodynamicEntry.volume_at_pressure_angstrom3_per_fu and enthalpy_eV_per_fu (~:400, :415, guard abs(reference_pressure_GPa) <= 1e-12)
- Claim: As stated. The linear branch itself is a legitimate tangent approximation. The defect is that a supplied bulk modulus is dropped without an error or warning. The parser has no bulk-modulus argument and no code in the repository combines the two, so the user must add it (dataclasses.replace or a hand-built entry).
- Evidence: v_eos.py: V0=20, B0=100, B0'=4, compared with my own BM3 inversion:
`5 V own 19.1078 ref0 19.1078 ref1e-3 20.0 dH meV 14.44`
`10 ... 53.99`, `20 ... 192.44`, `50 ... 932.95` (meV/atom)
A reference pressure of 0.001 GPa therefore switches the EOS off completely.
Real QE As.bfgs00.out through the parser: `Pref -0.006`. After dataclasses.replace(bulk_modulus_GPa=60), dH is 23.4, 84.6 and 287.9 meV/atom at 5, 10 and 20 GPa, equal to the auditor's values.
Of 88 QE outputs with a stress block, 0 have exactly zero pressure.
The guard is `abs(reference_pressure_GPa) <= 1e-12`. A code comment calls the other branch 'Linearized tangent', but no docstring says that bulk_modulus_GPa is then ignored.
- Impact: High for a pressure hull built from parsed QE entries plus bulk moduli: tens to hundreds of meV/atom at 5-20 GPa. Passing reference_pressure_GPa=0 avoids it. Entries with explicit E0, V0, B0 and the default reference pressure are correct.

### eos-gas-5: Interrupted vc-relax output gives an entry combining the energy of step n with the cell of step n+1

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py phase_entry_from_qe_pw_output (energy: last '!' line, volume: last CELL_PARAMETERS, ~:1078-1118)
- Claim: A non-converged vc-relax (killed, or ended at nstep with JOB DONE) yields E of step n with V of step n+1, without a warning. The module docstring limits the parser to 'converged' outputs and metadata['bfgs_converged'] is False, so this is missing input validation rather than a wrong result on supported input. job_done alone does not detect the nstep case.
- Evidence: v_qe2.py truncates the real As.bfgs500.out after each printed step. The volume of each energy comes from the last 'unit-cell volume' line before that '!' line:
`step 1: V_entry=31.368 V_of_E=36.360 (cell) H err from P*dV = -779.0 meV/atom`
step 2 -667.8, step 3 +174.9, step 4 +26.7, step 5 +10.1, step 7 -25.0, steps 8 and 9 about -2; `md False False`.
For the P=0 run (As.bfgs00.out) the error is 0 at P=0.
All completed scf, relax and vc-relax outputs in the 230-file sample gave a consistent E/V pair; only the two vc-md files did not.
The exception is a vc-relax stopped at nstep. In move_ions.f90, bfgs() updates the cell, terminate_bfgs prints 'maximum number of steps', and output_tau then prints the new cell. A simulated ending of this kind parses with `bfgs_converged False, job_done True`.
- Impact: Moderate to low. It matters only at P>0 or in P*DeltaV: hundreds of meV/atom in the first steps, a few meV near convergence. The energy of an unrelaxed cell is unreliable anyway.

### eos-gas-6: refine_transitions=False interpolates across a jump and gives two different pressures for one polymorph transition

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py scan_convex_hull_pressure, else branch (~:1030, p_c = p_lo + (p_hi-p_lo)*(-f_lo)/(f_hi-f_lo))
- Claim: As stated. It concerns only polymorph transitions with refine_transitions=False. For a phase whose distance is continuous (AB against A+B), the linear estimate is fine.
- Evidence: v_scan.py, quartz, coesite, Si and O2, true Pc = 1.60013 GPa:
refine_transitions=False, grid [0,5,10]: `[('quartz', 4.97696, 'destabilizes'), ('coesite', 0.01576, 'stabilizes')]`
refine_transitions=False, 1 GPa grid: `[('quartz', 1.99931, 'destabilizes'), ('coesite', 1.00112, 'stabilizes')]`
Default (bisection): both 1.60013.
The inverse distance jumps from hundreds of meV (against decomposition) to a few meV (against the other polymorph). The linear root therefore always sits at one end of the interval and carries no information about Pc.
- Impact: Low. The option is off by default, nothing in the repository or its tests uses it, and the error is bounded by one grid step. The two pressures of one transition differ by about one full step.

### eos-gas-7: EOS fit gives no parameter uncertainty and no flag for a minimum outside the data or for data with no minimum

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py fit_birch_murnaghan_eos (~:256-347)
- Claim: The fit is numerically correct but returns only the parameters and an rms residual. There is no parameter error, no V0-outside-data flag and no rejection of data without a minimum. The docstring does not promise these, so this is a missing safeguard, not a broken promise.
- Evidence: v_fit.py: V0=40, B0=120, B0'=4.5, 7 points, 1 meV noise, 200 fits, compared with my own exact cubic least squares in V^(-2/3). The optimum agrees to 3e-6 A^3, 6e-5 GPa and 1.3e-4 in B0'.
+-6%: sd(B0') 1.64, range 0.76 to 9.03
+-10%: sd(B0') 0.35
0.80-0.92 V0: sd(V0) 0.49, sd(B0) 21, B0 range 41-162
No minimum: E=0.1V gives `v0 17.80, b0 31.27, b0_prime -3.10, rms 0.0056` for V sampled 30-50. Concave data give `v0 25.84, b0 390.2`. No warning in either case.
Four identical volumes return `b0_GPa 8.01, rms 0.0`, with only NumPy's polyfit warning.
- Impact: Low to moderate. 1 meV of random noise is pessimistic for a converged E(V) curve, and sd(B0') scales with it (about 0.16 at 0.1 meV for +-6%). One-sided or very narrow scans are where users can be misled.

### eos-gas-8: cross_check record 'phase_stability_birch_murnaghan_and_pdv_hull' is declared analytic but compares the code with itself

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py ~:4600-4633 and CheckRecord at :5197
- Claim: The record should be declared self_consistency. It cannot detect a wrong EOS energy, P(V) inversion or GPa*A^3 factor, and its hull term is 0 against 0. It is not empty: it still tests that the fitter recovers the parameters and that the enthalpy includes P*V.
- Evidence: v_mut.py executes the block extracted from cross_check.py with my own mutants (tolerance 1e-8):
`original ps_err=5.72e-15 pass=True dh_exact=-0.1903`
`E-E0 doubled 4.60e-14 pass=True`
`wrong f^4 term added to E 8.68e-15 pass=True`
`V solved at 2P 5.72e-15 pass=True`
`unit factor doubled 1.05e-14 pass=True`
`P ignored in enthalpy 5.51e-01 pass=False`
dh_exact is negative, so the hull term compares 0 with worst(0, dh)=0.
Unit tests: the first three mutants fail test_birch_murnaghan_eos_and_thermodynamic_identity. The unit-factor mutant fails only test_estimate_dilute_substitution_solubility.
Policy: 'analytic' means an 'exact identity of the physics (not of the code)'; 'both sides share the same bugs' is self_consistency.
- Impact: No wrong number today: E(V) and P(V) agree with my independent form to 4e-15. README and the verification map list phase_stability as checked against 'analytic' on the strength of this record, which overstates it.

### eos-gas-9: Constant-Cp gas potential is biased upward by 4-20 meV/atom at 1000-1500 K, with no accuracy statement

- Status: **partly confirmed**, documentation
- Location: src/equipoise/phase_stability.py ideal_diatomic_gas_delta_mu_eV (:56-114)
- Claim: The size of the documented constant-Cp approximation is not given: +1.5 to +6 meV/atom at 1000 K and +4 to +20 meV/atom at 1500 K. The docstring does state the approximation and the H(0 K) reference. What is missing is an error estimate and a note that reference_eV_per_atom must contain the zero-point energy. Passing t_ref_K, S0, Cp and H near the working temperature removes most of the error.
- Evidence: v_gas.py uses my own rovibrational partition function. It agrees with JANAF S and H-H(Tr) values (entered from memory, not looked up) within 0.2 meV/atom: O2 at 1000 K own -1.09978, JANAF -1.09961; N2 at 1500 K -1.63622 and -1.63623.
Code minus own value (meV/atom, pressure factor):
O2 1000 K 4.27 (1.104), 1500 K 15.15 (1.264)
F2 1000 K 6.36, 1500 K 19.80 (1.359)
Cl2 1500 K 12.06; N2 1500 K 7.36; H2 1500 K 4.00
All are below 1 meV/atom at 600 K.
Refuted part: the docstring formula reads `(1/2)*[H^0(T) - H^0(0) - T*S^0 + ...]`, so the 0 K enthalpy reference is stated. 'With constant-Cp integration from t_ref_K = 298.15 K' is also stated.
- Impact: Low. Below typical DFT error for hulls. As a gas pressure it is about 10% in pO2 at 1000 K and 26% at 1500 K, or 0.04-0.10 in log10 pO2.

### eos-gas-10: Pressure scan misses a transition lying exactly on a grid point or a re-entrant window inside one step, and does not sort the grid

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py scan_convex_hull_pressure (~:985-1040)
- Claim: As stated. The docstring does say the grid must be sorted, so the unsorted and descending cases are unvalidated misuse. The genuine logic gap is the exact hit on a grid node; missing a window inside one step is ordinary grid resolution.
- Evidence: v_scan.py, A, B, AB with exact Pc = 5 GPa:
`[0,2.5,5,7.5,10] []` (distances 31.2, 15.6, 0.0, -15.6, -31.2)
`[0,5,10] []`
`[0,3,6,10] [('AB', 5.0, 'stabilizes')]`
`[0,4,8] [('AB', 5.0, 'stabilizes')]`
`[10,6,3,0] [('AB', 5.0, 'destabilizes')]`
`[0,10,3] [('AB', 5.0, 'stabilizes'), ('AB', 5.0, 'destabilizes')]`
The test is `d0 > 1e-6 and d1 < -1e-6` on adjacent pairs, so a value inside +-1e-6 meV at a node breaks both pairs. I did not re-run the re-entrant BM3 case: a window inside one step cannot be seen by comparing end points.
- Impact: Low. An exact hit needs |distance| < 1e-6 meV at a node, which practically happens only in constructed or textbook data. The others need a coarse grid or a misordered one.

### hull-lp-1: False 'stable' verdicts with large total energies: absolute 1e-11 eV reduced-cost tolerance makes Bland's rule cycle, and max_iter returns success

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:485-492 (rc < -tol), :509-515 (max_iter fallback returns True), :807 (max(0, ...) clip)
- Claim: As stated, with a sharper condition: the two tied entries must agree to about 1e-11 eV/atom, so in practice one is an exact rescaling of the other. In my pools wrong e_hull appeared from about 0.3x all-electron energies.
- Evidence: Own pools and an exact rational LP (first checked against brute-force enumeration: 150 LPs, 0 mismatches). verify-hull-lp/f1.py, f1b.py, unmodified module. Ce-Fe-O at all-electron energies with Fe/Ce/O each also entered under a second cell size, 60 orders: 17 bad reports, 14 false-stable points.
'CeFeO3 raw phi_i-phi_LP = -499.558 meV reported 0.0 True inv -499.558 exact 79.805 gap 7.3e-12; min reduced cost of returned solution -1.708 eV'.
Mn-O and Yb-Mg-Ga-O: 0 wrong e_hull, but Yb-Mg-Ga-O had 29 wrong inverse points.
Every bad report had hit max_iter (18 of 18). Bad reports by duplicate energy difference per atom: 0 eV 18, 1e-12 eV 13, 1e-11 eV 5, 1e-10 eV or more 0.
Tolerance scaled to 1e-13*max|c|: 0 bad.
Without exact duplicates: 0 failures. Offsets 0, 1000 and 5000 eV/atom, 900 random hulls with 1 to 6 elements (collinear, 12:19-type, equal-energy, no references): max error 2.5e-8 meV.
- Impact: Narrow. It needs all-electron total energies and an exactly rescaled duplicate entry. Two independent DFT runs of the same phase differ by far more than 1e-10 eV and do not trigger it. Formation energies and pseudopotential energies are safe. When it does trigger, the error is a silent false 'stable' of tens of meV or more.

### hull-lp-2: Root cause of the order-dependent 'Full-pool LP unexpectedly infeasible': SVD rotation plus an unscaled 1e-11 pivot threshold lets roundoff become a pivot

- Status: **confirmed**, crash
- Location: src/equipoise/phase_stability.py:496-508 (d[i] > tol), :541-552 (Ur.T @ A), :803-805 (raise)
- Claim: The root cause is right: arbitrary rotation inside repeated singular values plus the absolute 1e-11 pivot test. The Phase I two-column loop to max_iter is only one route (Li+ and F- in the earlier pool). The usual route is Phase I ending normally on a near-singular basis, after which Phase II reports a false 'unbounded', which is returned as infeasible.
- Evidence: f2.py to f2e.py, own 14 solids plus the built-in ions, pH 7.
Original: 13-element pool 6/150 orders raise; 18-element pool 18/100 raise. Relative pivot threshold: 0 and 0. No SVD rotation: 0 and 0. Wrong e_hull: 0 in every case.
All 63 failing LPs contained a step with pivot/max|d| <= 9e-11 (median 1.3e-16).
The earlier order [CaF2,TiO2,TiO2+]+ions: 13/13 pH values raise for 'Li+'; the same pool reversed: 0/13. Li+ trace: 'pivot 3.46e-11 max|d| 1.71e+07 cond 1.3e+08', next cond 1.4e+17, then columns 1 and 2 alternate for 500 iterations.
Exit route of the 63 failures: Phase I 'optimal' then Phase II falsely 'unbounded' 50, 'optimal' then a residual check 12, singular 1.
- Impact: Multi-element Pourbaix or leaching calls with about 12 or more elements fail for roughly 4-20% of pool orders, deterministically for a given order. 600 generic random hulls of 3 to 18 elements with varied stoichiometry gave no failure, so unit-vector (ion-like) columns matter. Only exceptions occur here, plus the silent flags of hull-lp-4.

### hull-lp-3: Pools with ppm-level dopant entries raise, or silently report a phase thousands of meV above the hull as stable

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:496-508, :541-552
- Claim: The range is wider than '100 ppm or less'. Exceptions and wrong values also occur at 0.06-0.6 % dopant (wrong e_hull seen at x = 6e-4, 1.6e-3, 2.2e-3 and 5.5e-3). The duality gap is not always about 1e-15: in several wrong cases it was 1e-3 to 3e-1 eV and the code still returned it without an error.
- Evidence: f3.py, m2.py: Ga-In-Si-Mg-O pool with three lightly doped hosts and all references. Original code, 150 pools per dopant range:
x=1e-2..1e-1: 0 failures
x=1e-4..1e-2: RuntimeError 20, wrong points 3, false stable 1
x=1e-6..1e-4: RuntimeError 84, wrong points 2
x=1e-8..1e-6: RuntimeError 111, wrong points 7
300 more pools at 1e-3..1e-2: RuntimeError 19, wrong points 3.
'GaInO3:Si6.0e-04 e_hull 1.0e-10 stable True, exact 10.084 meV, gap 1.0e-13'. By hand, its own listed products sum to -10.4513 eV against -10.4009 eV, i.e. 10.08 meV/atom.
Relative pivot plus no rotation: 0 failures at x >= 1e-4; 1 to 13 exceptions per 150 below that; no wrong values.
- Impact: More realistic than the auditor says, because the module builds this case itself. estimate_dilute_substitution_solubility adds a 1e-3 probe next to its host. With default settings and random entry order in an oxide pool with 7 elements (La, Cu, O, Sr, Ni, Mg, Al), 13/400 calls raised 'Full-pool LP unexpectedly infeasible' (0 with both fixes). No wrong solubility value was found there.

### hull-lp-4: A numerical failure of the reduced-pool LP is reported as 'terminal vertex' with inverse distance None

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:830-849 (else: is_terminal = True)
- Claim: As stated. In the 18-element pool silent wrong flags (22 %) were as common as exceptions (18 %). A phase with e_hull > 0 and is_terminal_vertex=True is a contradiction that could be checked at no cost.
- Evidence: f2.py against the exact LP, reports that returned without an exception:
13-element pool: 8 of 150 orders contain a wrong inverse/terminal field; 18-element pool: 22 of 100.
'La2CuO4 stable False terminal True inv None, exact e_hull 648.042, exact inverse 648.042'.
'Fe3+ stable False terminal True inv None, exact 997.148'.
Both the relative pivot and the no-rotation variants give 0 in both pools. At :848 the else branch sets is_terminal=True for any feasible=False, and the solver returns that value for singular, falsely unbounded and residual failures too.
- Impact: Same trigger as hull-lp-2 and hull-lp-3: large ion pools or dilute compositions. pourbaix_leaching does not read these fields. scan_convex_hull_pressure skips any interval whose inverse distance is None, so a spurious None there would drop a transition silently; I read this in the code and did not observe it. The solid_state_synthesis.py:304 fallback was also not seen to trigger.

### hull-lp-5: The 'primal-dual optimality certificate' (duality_gap) is zero for any feasible basis, so it cannot detect a non-optimal hull

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/phase_stability.py:593-607, module docstring :14; tests/test_phase_stability.py:41 and :71
- Claim: The gap is zero for every well-conditioned basis, optimal or not, so it only measures conditioning. On ill-conditioned bases it can reach 1e-3 to 3e-1 eV, and the code never raises on it. The two tests as a whole can still fail, because they also assert hull values; only the gap assertion is vacuous.
- Evidence: f567.py. Three-element hull, all 131 feasible bases enumerated: max gap 6.7e-16, yet 126 bases are non-optimal (worst min reduced cost -20.7 eV).
Quaternary data of tests/test_phase_stability.py with Phase II stopped at its starting basis: 'ABCX_high e_hull 0.000 inv -400 STABLE', max gap 8.9e-16 (correct: 100 meV, unstable). The assertion max_duality_gap < 1e-11 at :41 and :71 still passes.
Algebra: c_B.B^-1 b equals b.B^-T c_B for every basis.
- Impact: The advertised 'explicit primal-dual optimality certificates' certify nothing about optimality. Returning min(c - A^T y) helps, but use it together with the gap and residual: in a dilute-pool test it flagged 11 of 12 wrong reports.

### hull-lp-6: No guard on reservoir potentials: Delta-mu applied to total energies gives a wrong redox verdict, and unknown open elements are ignored

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py:655-687, :724 (open_els), :770-773 (max(0, h_atom) for pure open phases)
- Claim: This is a missing guard, not a formula error. The gas function documents reference_eV_per_atom for obtaining an absolute mu, and using it gives the right answer. The name chemical_potential_shifts_eV is misleading, because the value is subtracted as an absolute mu on the entries' energy zero.
- Evidence: f567.py, Mn-O, Delta-mu_O(1273 K, 1e-10 bar) = -2.7046 eV from the module's own function.
Formation energies: stable ('MnO',).
Total energies with the same Delta-mu passed as chemical_potential_shifts_eV: stable ('O2','MnO2'), MnO e_hull 1797.3 meV, O2 H/atom -2.195 eV shown as e_hull 0.000 STABLE.
Total energies with reference_eV_per_atom=-4.9: stable ('MnO',), identical distances to the first case.
Key 'o' instead of 'O': closed ('Mn','O'), all five phases stable, report still echoes {'o': -2.7046}.
- Impact: An easy mistake with DFT total energies that silently reverses a redox verdict. Two cheap checks would catch it: raise or warn on an open element absent from all entries, and warn when a pure-reservoir phase has a negative grand potential.

### hull-lp-7: Open-element hull reports distances per total atom but product weights per closed-element atom, undocumented and unlike the cited convention

- Status: **confirmed**, documentation
- Location: src/equipoise/phase_stability.py:798, :807, :835-843; comment at src/equipoise/solid_state_synthesis.py:218
- Claim: As stated. In addition, solid_state_synthesis.py:304 takes this per-total-atom inverse distance as the final-step driving force, then ranks it and tests it against the trap threshold beside total_driving_force, which is per closed-element atom. BaTiO3 at mu_O=-1 eV: -131.6 reported against -329.1 meV per closed atom.
- Evidence: f567.py, mu_O = -4.2 eV: MnO reported 104.878 meV; per Mn it is 209.756 (hand: 1000*(4.2 - 3.99024) = 209.756). The same reaction read from the Mn entry gives inverse -209.756.
200 random open hulls against the exact LP (1298 non-reservoir points): e_hull and inverse distance all correct per total atom, atom balance including the reservoir 2e-15, reaction energies consistent. So only the normalisation is at issue.
pymatgen v2024.8.9 source read: GrandPotPDEntry.composition drops the open elements and e_above_hull = entry.energy_per_atom - hull energy, i.e. per non-open atom.
- Impact: Stable sets are unaffected. Distances are n_closed/n_total times the literature or pymatgen value (2x smaller for MnO, 2.5x for BaTiO3 or Fe2O3). Literature cut-offs in meV/atom become too lenient, and the precursor ranking with an open element mixes two normalisations.

### PSV-1: The only phase_stability CheckRecord is declared 'analytic' and strong but compares the code with itself; the hull term is 0 vs 0

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:4603-4633, 5197-5198; README.md:126 and :156; docs/verification_map.json:4408
- Claim: Confirmed. One precision: the 'H = E + P*V' assembly is written out again inline, so the record does catch a wrong sign or a missing P*V term in the entry method. It cannot see the E(V) formula, the B0 convention, the GPa*A^3 constant or the hull solver. It should be declared self_consistency / same_code_regression, and the hull term has zero signal.
- Evidence: p1.py: fit rel [1.8e-16, 8.3e-16, 5.7e-15]; 'H rel 0.0 eabove 0.0 dh_exact -0.19033899865611525'. m10.py, in-process changes: 'e_above always 0: (True, 5.72e-15, analytic)'; 'hull 100 meV/atom too high: (True, 5.72e-15, analytic)'. My mutants: B0 convention halved everywhere gives PS True 3.3e-14; 1/150.2 for 1/160.2 gives PS True 4.6e-14. docs/verification_map.json has one record with subject phase_stability (against=[], reference_kind analytic). The same strong-check claim is in docs/physics_validation.md:195 ('Every computational module ... 0 weak-only') and docs/cross_verification_matrix.md:35. The finding does not list those two.
- Impact: No present number is wrong: E(V) and P(V) agree with an independently written Eulerian-strain form to 2.5e-14. The README, docs and map overstate what is verified for this module.

### PSV-2: estimate_dilute_substitution_solubility is wrong for a metastable host: Delta H grows with supercell size; the test docstring claims this case is verified

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:1601; tests/test_phase_stability.py test_estimate_dilute_substitution_solubility docstring
- Claim: As stated. The excess is exactly E_above(host per f.u.) * z_host / n_sub. The host term should be subtracted in full, not times (1-eps).
- Evidence: p2.py uses my own model: host AX, sink AY, a ground-state AX polymorph and defect energy 0.30 eV. The hull function is written by hand and its slope compared with the code.
Host on hull: 0.3000 for z = 2, 8, 32.
Host +10 meV/atom: code 0.3200 / 0.4400 / 0.9200 eV for z = 2 / 8 / 32; exact slope 0.2800 for all z.
Host +50 meV/atom: code 0.4000 / 1.0000 / 3.4000; exact 0.2000.
y(1200 K) for +50 meV, z=8: 6.3e-05 against 1.26e-01.
My closed form (f(eps)-(1-eps)f(0))/(eps/z) reproduces the code to 1e-11, so line 1601 is the cause. The mutant that drops the host offset survives all tests and the dfpt suite. No docstring describes this as a convention, and the test docstring claims 'supercell invariance, metastable-host differential tangent'.
- Impact: Any host above the hull at the DFT level, treated in a supercell, gets an enthalpy that grows with cell size, and its solubility can be underestimated by orders of magnitude. The only hint is host_is_on_hull=False.

### PSV-3: phase_entry_from_qe_pw_output doubles the composition for scf output that prints both position lists (verbosity='high')

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:1143-1145 (never executed by any test)
- Claim: As stated. It is limited to outputs without an ATOMIC_POSITIONS block (scf and nscf-type runs) with verbosity='high'. relax and vc-relax outputs are not affected.
- Evidence: The QE source summary.f90 prints the crystallographic list with the same '(6x,i4,8x,a6," tau(",i4,") = ("' format inside IF (iverbosity > 0).
p3.py on the real benchmark: 'hp_insulator_us ... LiCoO2.scf nat 4 parsed 8.0 {'Co': 2.0, 'Li': 2.0, 'O': 4.0} E/atom -623.806 cryst list'. It is the only one of 21 files with that list. 18 others parsed the right atom count, and 2 have no '!' energy line and raise.
cov.py: lines 1144-1145 are never executed by the tests or the dfpt suite.
- Impact: Energy and volume per atom are halved for verbose scf runs. The result is grossly wrong and so often noticed, but there is no error although 'number of atoms/cell' is in the file. Passing composition= avoids it.

### PSV-4: scan_convex_hull_pressure reports no transition between polymorphs of an element or of a single composition

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:1000-1009; the module docstring and CHANGELOG 0.10.0 claim 'transition pressures'
- Claim: As stated. Transitions are silently omitted when the phase's composition is a vertex of the entry set (elements, or a single-compound scan), and when P_c falls exactly on a grid point. For compounds interior to the hull the result is correct.
- Evidence: p4.py, my own entries. Exact Fe polymorph P_c = 12.324 GPa:
'single composition [] [(a),(a),(a),(b),(b)]'
'Fe polymorph in Fe-O [] [(a,O2,FeO) x3, (b,O2,FeO) x2]'
Interior compound polymorphs are found: '[(FeO, 8.0109, destabilizes), (FeO2nd, 8.0109, stabilizes)]', exact 8.01088.
Grid coincidence: 'Pc=10 on grid 0,5,10,15 []' but 'Pc=10 on grid 0,6,12 [(AB, 10.0, stabilizes)]'.
- Impact: Elemental or single-compound polymorph transitions are a standard use, and `transitions` is empty. The reports in the same object show the change of stable phase. The exact-grid case is mostly constructed.

### PSV-5: fit_landau_soft_mode_pressure returns critical_pressure_GPa = 0.0, extrapolated=False, whenever A >= 0 at the lowest probed pressure

- Status: **confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:1910-1911 (line 1911 never executed by any test)
- Claim: As stated. An upward crossing after A < 0 at the lowest pressure is located correctly.
- Evidence: p5.py with exact quartic input:
'A=0.4(50-P) (0.0, False, [(0,20,True),(20,12,True),(40,4,True),(60,-4,False)])', exact 50
'A=1.6(P-6.25), 10..20 (0.0, False, ...)', exact 6.25
'never soft (0.0, False, ...)'
Line 1911 is not executed by any test (cov.py). The docstring defines the result as the pressure where A(P_c) = 0, and the field is Optional[float], so None was available.
- Impact: Pressure-induced softening, or a series that starts above P_c, returns a confident P_c = 0 GPa. The per-pressure A, B and is_high_symmetry values in the same report contradict it, so a careful reader would notice.

### PSV-6: The 'primal-dual optimality certificate' (duality_gap) is an algebraic identity and cannot detect a non-optimal hull; two tests assert it

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/phase_stability.py:593-595, 509-515, module docstring item 2; tests/test_phase_stability.py (two `max_duality_gap_eV_per_atom < 1e-11` asserts)
- Claim: The gap is an identity and certifies nothing: correct. 'No wrong hull today' and 'the real cap was not reached' are false. For composition-ordered lists of more than about 505 phases the simplex stops at 500 pivots and returns a non-optimal hull, with ok=True and gap ~1e-15. The result then depends on entry order.
- Evidence: p6.py: 2893 random feasible bases give max gap 1.6e-15 with dual infeasibility 0.49..69.8, so the gap is an identity. With Phase II capped: 'cap 6 max err 379.9 meV, wrongly stable 3, gap 1.1e-15'.
The real cap of 500 IS reached. m4.py uses unmodified code and a binary solution-phase curve sampled at 701 compositions, with A and B listed first, plus one compound 5 meV/atom above the curve:
'ordered n 702 ... cmpd 0.0 True ... max gap 1.7e-15'
'shuffled n 702 ... cmpd 5.000 False ... max gap 2.0e-15'
m2.py (LP only): errors of 2.7 meV at n=601 up to 44 meV at n=1501. m6.py: first error between 505 and 510 points.
- Impact: Hulls with fewer than about 500 entries, or in random order, are correct. Sampled solution-phase curves or large sorted enumerations can get wrong energies above hull and wrong stability verdicts, with a clean certificate.

### PSV-7: Mutation test, part 1 (constants, units, gas, EOS, QE): 56 of 81 mutants survive overall, including Rydberg replaced by Hartree and JANAF table errors

- Status: **confirmed**, misleading_verification
- Location: tests/test_phase_stability.py; tests/test_open_hull_defect_wannier_gcta.py; tests/test_vapor_growth.py:92-98; src/equipoise/cross_check.py:4952
- Claim: As stated in substance: unit constants, the JANAF table, the Z normalisation, the B0 convention and the returned P(V) are not pinned by any test. Survivor totals depend on the mutant list (31 of 47 in mine, 56 of 81 in theirs).
- Evidence: Own harness (mymut.py): 47 single mutants written from the code, about one per formula, constant or normalisation in each public function. Each ran the 6 test files that use the module's numbers plus the full dfpt suite. 31 survive.
Survivors here: Ry->Hartree; 1/160.2->1/150.2; O2/N2 entropies swapped; O2 H(298)-H(0) = 0; H2 Cp = 20.786; B0 halved everywhere; returned P(V) sign flipped; b0_prime_fixed ignored; enthalpy per atom not divided; QE energy or volume not divided by Z; QE a.u. volume not converted.
Killed: Cp ln(T/T0) dropped, B0' term sign in E, second-order solver, kbar->GPa, first QE energy, linear branch P-Pref.
Base run: 41 tests pass, no failed record.
- Impact: No wrong number today. A later edit of these constants or normalisations would pass the tests and the verification map.

### PSV-8: Mutation test, part 2 (LP, hull, scan, reactions, solubility, Landau): survivors include all atomic displacements dropped and pressure not forwarded

- Status: **confirmed**, misleading_verification
- Location: tests/test_phase_stability.py; tests/test_open_hull_defect_wannier_gcta.py; tests/test_projected_wannier_landau_and_threads.py:436-517
- Claim: As stated, with two notes. N6 (sign of the odd displacement) is physically equivalent to Q -> -Q and should not count. L2, L4, L5, H8, D6 and X5 changed nothing in their battery. Part of the L3 gap is a present defect: a real capped simplex gives wrong hulls (see PSV-6).
- Evidence: Same harness as PSV-7. Survivors here: all probe displacements dropped; even mode scaling as Q; R used for R^-1 (the only test operation is a mirror); Q_eq^2 = -A/2B; extrapolated P_c sign; grand-potential wrapper ignoring pressure; scan dropping open reservoirs; pure reservoir always stable; higher polymorph kept in the reduced pool; atom weights; pV per f.u.; open inverse distance per closed atom; 10 meV stability tolerance; simplex cap 4; reduced-cost tolerance 1e-3; anchor_coeff ignored; volume-less Delta E sign; host offset dropped; substitutions_per_entry ignored.
Killed: transition direction, refinement, reservoir sign, per-atom reaction enthalpy, site multiplicity, sink pressure, odd/even swap, strain transpose, single-probe quartic.
- Impact: build_landau_probe_structure could output undistorted structures and all tests would pass. The untested simplex cap and the metastable-host branch both hide real errors.

### PSV-9: Assertions that cannot fail, or compare clipped zeros, tagged as analytic checks

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_phase_stability.py (bm_entries assertion in the reaction test); tests/test_open_hull_defect_wannier_gcta.py:114-134; tests/test_vapor_growth.py:92-98
- Claim: (a) cannot fail. (b) can fail, but only for errors that lift FeO above the hull; the raw inverse distance should be asserted. (c) is a valid cross-check of the formula and per-atom factor but blind to the table values, so the '# analytic: identical NIST-JANAF' tag overstates it.
- Evidence: p9.py. (a) With E(V) replaced by nonsense, dH = -2.6471, dE = -2.8681, pV = 0.2210, asserted residual -5.6e-17. It is an identity (de_eV = dh - pv).
(b) FeO is 125 meV/atom below the hull, so a clipped 0 is compared with 0. Wrong mu handling passes: 'sign +N diff 4e-13'; 'N^1.02 diff 2e-13, raw -174.2 vs -126.4'. But a large error fails: 'count=1 diff 1187.5, stable eq False', so this assertion can fail.
(c) vapor_growth imports _DIATOMIC_GAS_THERMO_REF, but it evaluates its own Cp formula. Dropping Cp ln(T/T0) is killed by exactly this test.
assert_falsifiable count in both named files: 0.
- Impact: The compressible reaction Delta E(P) and small errors in closed-mode mu handling are untested. My direct value of Delta E (-0.373035 eV) agrees with the code, so nothing is wrong now.

### PSV-10: CHANGELOG 0.11.0 lists 12 public names that do not exist

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:12
- Claim: As stated.
- Evidence: p10.py: hasattr on the module and on `equipoise` for every backticked name in CHANGELOG lines 12 and 50.
Line 12: False/False for GrandPotentialHullPoint, GrandPotentialHullReport, DefectSiteEnergySpec, DefectPairInteractionSpec, DiluteDefectEquilibriumReport, build_binary_defect_lattice_gas_ce, evaluate_dilute_defect_fermi_dirac_equilibrium, SupercellWannierShellSummary, summarize_supercell_wannier_shells, unfold_supercell_wannier_to_unit_cell, PairingBondTerm, SiteStructureFactorSpec. That is 12 of 14.
The two existing functions: in module True, in equipoise True, in __all__ False.
Line 50: all 18 names exist. grep finds GrandPotentialHullPoint only in CHANGELOG.md.
- Impact: Imports taken from the 0.11.0 release notes fail with ImportError. No numerical effect.

### PSV-11: A NaN pressure or NaN B0' makes every phase 'stable' at 0 meV with duality gap 0

- Status: **confirmed**, robustness
- Location: src/equipoise/phase_stability.py:808-810, 767, 889 (builtin max(0.0, nan)); __post_init__ does not validate bulk_modulus_prime
- Claim: As stated. The NaN must come from the caller, as pressure_GPa or bulk_modulus_prime. A reference_pressure_GPa of NaN did not change the P = 0 verdict.
- Evidence: p11.py. AB2 is really +333.33 meV/atom above A + 2B:
'P=nan [(A,0.0,True),(B,0.0,True),(AB2,0.0,True)] gap 0.0'
'B0'=nan P=0 [(A,0.0,True),(B,0.0,True),(AB2,0.0,True)] gap 0.0'
With an unrelated unstable phase CB added, the NaN entry also makes CB stable at 0.0.
A NaN chemical potential is rejected with a ValueError, and a NaN energy in fit_birch_murnaghan_eos raises LinAlgError. In my trials the package's own fit did not hand over a NaN B0'.
- Impact: Needs a NaN from user code, so it is uncommon. When it happens every phase is reported as stable.

### PSV-12: Public functions and branches that no test or cross-check runs

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/phase_stability.py; list in evidence
- Claim: As stated. The denominator depends on the counting (1295 in mine, 1131 in theirs), and the 219 missed lines agree. Three of these branches hold present errors, not two: the tau list, the P_c = 0 branch and the simplex max_iter exit (510-515).
- Evidence: cov.py: my own sys.settrace run over the six files, tests/test_cluster_expansion.py and the dfpt suite (50 tests passed).
'exec lines in functions 1295 missed 219', 126 of them not raise or message lines.
Never executed: 103; 165 and 195-203 (tension); 453; 510-515 (simplex cap exit); 767-795 (pure reservoir); 960-973 (trajectory); 1030; 1048-1052; 1099-1118; 1128; 1144-1145; 1353; 1405-1410; 1499; 1509; 1565-1567; 1615-1619; 1752-1753 (Landau mode without parity); 1849-1857; 1875; 1880; 1911; 1920-1925.
grep: no test calls b0_prime_fixed=, refine_transitions=, .trajectory( or enthalpy_eV_per_atom(.
- Impact: The untested branches include commonly used ones (scf QE outputs, elemental references as reservoirs, tension) and three with wrong results.

### Found by the verifier of RL (one agent, not cross-checked)

Scripts are in verify-reactions-landau/ (v_missed.py unless noted).

ADDITIONAL FINDINGS

M1 (wrong_result, medium). An invented B=4 spreads to other pressures. In pass 1 of fit_landau_soft_mode_pressure, the placeholder B=4 of a collapsed relaxed point is stored in b_known. Single-probe pressures nearest to it then use it instead of a really fitted B.
- Case: A=2(P-7.3), B=40, relaxed points at 0 and 12 GPa, single probes at Q=0.75 at 4, 7 and 9 GPa.
- Output: `(A) 5.2279 true 7.3`. At P=7 the code has A=9.53 (true -0.6), B=4.0. At P=4 it borrows B=40 and is exact.

M2 (wrong_result, medium). There is no goodness-of-fit output, so first-order data can look like a normal quartic. This is worse than RL-3 because even the negative-B hint is gone.
- Case: sextic A=0.8(P-3), B=-12, C=18, five probes Q=0.3 to 1.1 per pressure.
- Output: B=+3.65 at every pressure, P_c=4.927 (A=0 is exactly at 3), and A=-0.74 at P=4 where the true value is +0.8. No residual field exists in LandauPressurePoint or LandauSoftModeReport.

M3 (wrong_result when the inputs disagree, low to medium). In estimate_dilute_substitution_solubility, if host_entry is an object whose name is already in hull_entries but whose energy differs, the hull uses the old energy and the probe uses the new one. The difference is divided by eps*y_ref.
- Case: 10 meV per formula unit difference, z=16.
- Output: `(D) -9.99 160.24 0.0 True`, i.e. dH=160.24 eV instead of about 0.4, with host_is_on_hull=True and no error. The value is obviously absurd, but the solubility simply becomes 0.

M4 (documentation, medium). All cell strain is scaled as Q^2, although the parity operation could identify strain that is odd (linear in Q). This is wrong for pseudoproper ferroelastics such as stishovite to CaCl2-type.
- Rutile cell with the B1g mode, diagonal mirror supplied as the parity operation, strain e1=-e2. The probe at Q=-1 has (mode, strain)=(-1,+1); the mirror image of Q=+1 is (-1,-1).
- Toy energy with linear coupling, bare mode zero at 100 GPa, true P_c=50 GPa: the zero of the code's A(P) is at 76.1 GPa. critical_pressure_GPa itself is 0.0 because of RL-1.
- The Q^2 scaling is documented; its restriction to modes without linear strain coupling is not. Later literature describes the stishovite transition as pseudoproper, seen near 50-55 GPa (search summaries only).

M5 (documentation, low to medium). In evaluate_reaction_thermodynamics, chemical_potential_shifts_eV given alone never changes a balanced reaction, because every element is conserved. The same argument does change compute_convex_hull_stability.
- v_misc.py: 2 Cu + 1/2 O2 -> Cu2O gives -1.75 eV both without a shift and with {'O': -1.9}. The hull with the same shift reports Cu2O unstable by 50 meV/atom. A user passing a gas (T,p) shift gets an unshifted energy with no notice. The docstring does not say so.

M6 (robustness, low). A nonzero dH supplied at Q=0 is silently dropped. A common 1 meV/atom offset on all probes including Q=0 gives P_c=2.3 instead of 7.3 (v_fit.py). The input is defined as Delta H, so this is a misuse case, but the data contradict themselves and could be rejected.

M7 (robustness, low). substitutions_per_entry is not checked against the composition. A two-dopant cell with the default value 1 returns dH=0.8 instead of 0.4 eV and y=4.4e-4 instead of 2.0e-2. Omitting only host_formula_units_per_entry leaves dH correct for an on-hull host.

CHECKED AND FOUND CORRECT
- balance_reaction_stoichiometry: 4000 random reactions against my own rational null-space solver, 238 solvable, 0 accept/reject mismatches, maximum coefficient error 5e-13. Non-unique, unbalanceable, zero and negative cases all raise. Charge is not modelled.
- Reaction energy: sign, P dV term and per-atom value for a closed reaction at 20 GPa match direct sums to about 1e-11 (v_sol2.py).
- Solubility enthalpy for on-hull hosts: 60 random cases with P=0, 10 and 40 GPa, open O reservoir, z=1, 4, 16 and one or two substituents, against my dual-vertex hull. Maximum error 2e-10 eV, so supercell reference and exchanged-species sign are right.
- Same enthalpy after adding DFT-size total energies of thousands of eV per atom: change below 4e-7 eV at the default probe_fraction and 5e-5 eV at 1e-5.
- extract_landau_distortion_mode: atom permutation, origin shift and periodic wrapping are handled (difference 4e-17), and the odd/even split was correct for the mirror tested.
- Quartic conventions, two-probe fit, the relaxed-minimum formula for dH<0, and an upward crossing inside the grid reproduce exact models. No frequency conversion or solvus inversion is offered.

NOT TESTED: Birch-Murnaghan entries inside the solubility function, and parity operations that are not their own inverse.

### Found by the verifier of eos-gas (one agent, not cross-checked)

Scripts are in . Items 1 and 2 extend eos-gas-2 and eos-gas-5.

1. Doubled composition also moves open-element phase boundaries (wrong_result, extends eos-gas-2). If every entry comes from a verbosity='high' scf, the mu*N term is doubled but E is not. v_open.py, FeO with formation energy -2.7 eV: `FeO/Fe boundary mu_O: right counts -2.7000002 doubled counts -1.3500002`. This is worse than the halved distances the auditor reported, because verdicts change over a 1.35 eV window. The package's exporter writes verbosity='high' for magnetic scf runs, so open-O hulls of magnetic oxides are exactly the exposed use.

2. A vc-relax that stops at nstep has the E(n)/V(n+1) mismatch and still says JOB DONE (robustness, extends eos-gas-5). In the QE source (PW/src/move_ions.f90, Modules/bfgs_module.f90), the last step updates the cell, prints 'The maximum number of steps has been reached.', then prints the new CELL_PARAMETERS and ends normally. My simulated ending, built from the real As.bfgs500.out, parses with `bfgs_converged: False, job_done: True`. I had no complete real output of this kind.

3. Element labels are not case-normalised (wrong_result, low likelihood). INPUT_PW says labels are case-insensitive. v_qe3.py: `relax ['NI','O'] -> {'NI': 1.0, 'O': 1.0}` and `['fe','o'] -> {'fe': 1.0, 'o': 1.0}`. In a hull with an ordinary Ni entry: `elements ('NI','Ni','O')`, stable `('NiO_a','NiO_b')`. Two NiO polymorphs 0.5 Ry apart are both reported stable, with no warning.

4. solve_birch_murnaghan_volume can fail close to the BM3 pressure maximum when B0' < 4 (robustness, contrived). The coarse x0.85 bracket steps over the maximum. For B0=100, B0'=3 and P=216 GPa it raises `Could not bracket Birch-Murnaghan volume`, although P(V/V0=0.395) = 215.86 GPa and the maximum is 218.5 GPa. The same happens in tension at 99.9% of the spinodal pressure for B0'=6. It raises rather than returning a wrong number, but one such phase aborts a whole pressure scan.

5. A str path that does not exist is treated as output text (cosmetic). `phase_entry_from_qe_pw_output("x", "/no/such/file.out")` raises `No converged '! total energy' found in QE output`, not a file-not-found error.

Checked and found correct:
- BM3 E(V) and P(V) against my own Eulerian-strain form, B0' from -2 to 9 and V/V0 from 0.5 to 1.3: maximum deviation 3.6e-15.
- V(P) against tabulated roots for B0' from 1 to 10, in compression up to about 95% of the pressure maximum and in tension up to 99% of the spinodal.
- EOS fit on noiseless data for E0 down to -1e6 eV, V0 up to 4000 A^3, unsorted input, soft (B0=5, B0'=10) and diamond-like cases: parameters recovered.
- QE energy and volume over 230 real outputs with converged energies: all scf, relax and vc-relax files are right, including hybrids, where the '!!' line is correctly taken as final. nscf outputs raise a clear error.
- Enthalpy: E + PV of the last BFGS step of As.bfgs500 is -24.752968 Ry, against QE's own 'Final enthalpy' -24.752959 Ry.
- Default refined Pc for quartz/coesite: 1.60013, against 1.600128 from my brute-force minimisation.
- The bar/atm difference at 1000 K is only 0.57 meV/atom. O2 at 1 bar gives -0.272, -0.611 and -1.096 eV at 300, 600 and 1000 K; the Reuter-Scheffler values (from memory) are -0.27, -0.61 and -1.10.
- The '!' energy is the smearing free energy E-TS. This is what the docstring says it uses, so I do not count it as a defect.

### Found by the verifier of hull-lp (one agent, not cross-checked)

All scripts are in . Reference: my own exact rational two-phase LP, checked against brute-force enumeration (150 LPs, 0 mismatches).

M1 (crash, realistic). estimate_dilute_substitution_solubility (:1452) triggers the hull-lp-3 failure by itself. It inserts a probe with probe_fraction=1e-3 (default) next to the host and calls the same LP. m2.py, oxide pool with 7 elements (La, Cu, O, Sr, Ni, Mg, Al; 16 phases), random entry order, default settings: 'original {ok: 387, RuntimeError: 13}'; with relative pivot plus no SVD rotation '{ok: 400}'. First failure: host LaAlO3, Mg on Al, z=1, "Full-pool LP unexpectedly infeasible for phase 'LaAlO3'". All returned marginal enthalpies agreed with the exact LP within 1 meV. m1.py, La2CuO4 host: 5/80 raise at 1e-3 and 13/80 at 1e-4.

M2 (wrong_result, unusual size). max_iter=500 is also reached at ordinary formation energies without any tie, because Bland's rule is slow, and the fallback returns ok=True. m5.py compared with max_iter=20000: 12 elements, 600 phases, 1800 points: 3 wrong e_hull, all three false stable, 'p57 0.0 True, max_iter=20000: 27.317 meV', max gap 2.3e-14. Direct LP calls (m3b.py): 15 elements, 1500 phases: 36 of 75 LPs non-optimal. Up to 10 elements and 4000 phases: none non-optimal, but up to 446 iterations. No failure at 12 elements/300 phases or 18 elements/200 phases. This matters only for database-scale pools.

M3 (misleading_verification). The hull part of the cross_check 'phase_stability_birch_murnaghan_and_pdv_hull' (cross_check.py:4623-4633) cannot detect an error that raises the hull. The exact AB value is dh = -0.190339 eV/atom, so the check compares the clipped e_hull (0) with worst(0, dh) = 0. m4.py: with the LP objective deliberately shifted by +0.7 eV/atom, 'e_hull error seen by cross_check 0 eV'. The signed quantity is available and correct (inverse = -190.339 meV) but is never compared. This breaks the repo rule to audit before clipping. Fix: compare inverse_hull_distance with dh_exact, or use a pressure or energy where AB is unstable.

M4 (crash, contrived). There is a second, independent cause of spurious infeasibility: the absolute |det| > 1e-11 test when artificials are driven out (:575). For compounds that each contain 12 or 14 elements the determinant of a valid basis is legitimately smaller, so a constraint row is dropped. m6.py, 60 pools each: original 2 exceptions at 12 elements and 2 at 14. The rotation and pivot fixes do not help (2 and 6); lowering only the determinant threshold gives 0 and 0. None at 10 elements or fewer.

Fix note: neither fix from hull-lp-2/3 is enough alone. The relative pivot alone still gave 2/80 exceptions in M1 at 1e-3, and no rotation alone gave 6/80 at 1e-4. The two together left no wrong value in any test and only a few exceptions below 1e-4 dopant.

Checked and found correct (exact LP as reference):
- 900 random hulls with 1 to 6 elements at 0, 1000 and 5000 eV/atom offsets, including duplicates, collinear phases, 12:19-type ratios, equal energies and pools without elemental references: e_hull, inverse distance, stable flag and mass balance all correct (max error 2.5e-8 meV).
- Open-element hulls: 1298 points, including reservoir exchange and reaction grand energy.
- A linear mu shift with project_shifted_elements_as_open=False leaves e_hull unchanged (50 pools, tolerance 1e-7 meV).
- Pourbaix e_hull was never wrong whenever a value was returned.

### Found by the verifier of PSV (one agent, not cross-checked)

All scripts are in .

M1 (wrong_result; contradicts the report's 'No wrong hull today'). phase_stability.py:463 and 509-515: the 500-pivot cap of _simplex_phase is reached on ordinary ordered input and returns ok=True.
Setup (m4.py, unmodified code): binary A(1-x)B(x) mixing free energy at 1000 K sampled at 701 compositions, endmembers listed first, plus a compound placed 5 meV/atom above the curve.
- 'ordered n 702 max |err| meV 5.000 ... cmpd 0.0 True inv -3.747 max gap 1.7e-15'
- 'shuffled n 702 max |err| meV 0.000 ... cmpd 5.000 False inv 5.000 max gap 2.0e-15'
The same 702 phases give opposite stability verdicts depending on list order.
LP-only errors with composition order (m2.py): 2.7 meV (n=601), 11 (801), 24 (1001), 44 (1501). m6.py puts the onset between 505 and 510 phases.
If the endmembers are not listed first, Phase I hits the cap and the LP reports infeasible at n=1001 (m1.py), which compute_convex_hull_stability turns into a RuntimeError.
Enumerated binary structures sorted by composition and descending energy (m9.py): LP errors of 103 meV (n=2000) and 239 meV (n=4000). No error at n=800 or n=1100, for random or ascending-energy order, or for ternary grids up to 861 points.
Fix: flag or raise at the cap, scale the cap with n, use Dantzig pricing with a Bland fallback, and report min reduced cost instead of the gap.

M2 (wrong_result). The QE parser silently drops atoms whose label has a letter or suffix, which QE allows. PW/Doc/INPUT_PW.def (qe-7.2) says: '"Xn" (e.g. Fe1) or "X_*" or "X-*" (e.g. C1, C_h; max total length cannot exceed 3 characters)'. The regexes at lines 1134 and 1144 accept only [A-Za-z]{1,2}\d*.
m3.py, synthetic text in pw.x format, Fe2O2 cell:
- labels Fe, Fe, O_a, O_b: {'Fe': 2.0} for both scf and relax; E/atom -2721.1 against -1360.6 true
- labels Fea, Feb, O, O in scf: {'O': 2.0}
- labels O, O-1, Fe, Fe in relax: {'O': 1.0}
Fe1/Fe2 labels work. Comparing with 'number of atoms/cell' would catch both this and PSV-3. No test uses a labelled species.

M3 (documentation). Besides README:126, docs/physics_validation.md:195 says every module 'is verified by at least one strong check ... 0 weak-only' (and still counts 75 modules and 172 checks, against 85 and 192 in the README). docs/cross_verification_matrix.md:35 lists 'Birch-Murnaghan + P Delta V Hull' as compared with Analytic. Both rest on the self-comparing record of PSV-1. The physics_validation line also cites 'falsifiable negative controls in tests/test_cross_check_strength.py', but that file never mentions phase_stability.

M4 (robustness, never tested). fit_landau_soft_mode_pressure with a fitted B < 0 (first-order case) uses the floor min_quartic_B = 1e-3 and returns nonsense without a flag. m8.py, input A=-2, B=-8: 'equilibrium_Q 44.72, delta_enthalpy_min -1000.0 meV/atom'. For A=+2, B=-8 it returns is_high_symmetry=True, although the quartic is unbounded below.

M5 (test gap). The Landau parity test uses only a mirror (R = R^-1), so using R for R^-1 survives. By derivation the present code is correct (u_i = u_k R^-1).

Checked and correct:
- E(V) and P(V) against an independently written Eulerian-strain form (max deviation 2.5e-14)
- grand-potential hull at 0 and 20 GPa against a hand minimum over phases (Fe 926.460, Fe2O3 149.660 meV/atom)
- unrefined linear P_c 8.01088317 against 8.01088317
- interior polymorph P_c 8.0109
- compressible reaction Delta E -0.373035 eV
- solubility for hosts on the hull at z = 2, 8 and 32
- 300 random hulls with 2 to 4 elements and 1e-6 near-duplicate compositions raised no error (stability only; energies were not compared)

## C. Commit 5ffb9e7: FLEX/FLEX+HF and melt_growth fixes

### MN1: simulate_flux_evaporation_and_cooling does not conserve mass for a solid-solution target; crystal composition can be entirely wrong

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:2000-2045 (_equilibrate_step), crystal bookkeeping at about 2060-2110
- Claim: As stated. The inventory error is first order in the step. A start below the liquidus is one single step, so n_substeps has no effect. Both the crystal composition and the crystallised amount are wrong.
- Evidence: Own SiGe lens from published fusion data (Ge 1211.4 K, 36.94 kJ/mol; Si 1687 K, 50.21 kJ/mol), melt Si0.3 Ge0.7, script verify-melt-new/v1.py.
Start at 1100 K (below solidus): 'fu 0.99997 ... {'Si': 0.000114, 'Ge': 0.99989}'; a fully frozen charge must give Si 0.30.
Hold at 1350 K: 'lever fs=0.47133 ... code ns=4 fs=0.28542 ... ns=200 fs=0.28542'; inventory Si 0.2521, Ge 0.7479.
Cooling to 1300 K, own fractional ODE: 'fs=0.53193 ycum_Si=0.47235'.
Code: 2 points fs=0.43489, y=0.39615, total Si 0.23113; 3 points y=0.42900, total Si 0.25708; 26 points y=0.46879; 101 points y=0.47145, total Si 0.29897.
Code reading: the melt is reduced with frozen nu0, the crystal is booked with y_f.
- Impact: High for coarse schedules or a start below the liquidus: 0.04-0.08 error in y here, up to 0.30 below the solidus. Below 1% from about 25 temperature points when starting above the liquidus, except for the systems described in 'missed' item 1.

### MN2: The `sublattice` option for a line-compound target never removes the partitioned dopant from the melt

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1914-1984 (_eval_dg_and_nu), cum_sp_moles update at about 2105
- Claim: As stated. Total A is also not conserved (0.295 of 0.45), because the melt loses the full A:1 stoichiometry while the crystal books y_A<1. The `sublattice` argument is not described in the docstring at all.
- Evidence: v2.py: target A_s={A:1}, sublattice (A,B), melt S0.5 A0.45 B0.05, partition ratio 5 at 1250 K, 1400->1100 K:
'npt=31 fu=0.31900 y_cum B 0.48687 booked B=0.15531 melt B=0.05000 total B=0.20531 (start 0.05)'; npt=121 gives 0.20480.
Own Rayleigh integration with the same crystallised amount and B removed from the melt: 'y_B=0.15557, B in crystal 0.04963'.
k=0.2: code y_B 0.03514, reference 0.03083, total B 0.0612.
simulate_scheil_gulliver_crystallization with the same sublattice conserves B: 'scheil fn total B 0.05000000000000001'.
- Impact: High for a dopant with k>1 (dopant content 3 times too high here, more B in the crystal than was charged). Moderate for k<1 (14% here). Schedule refinement does not help.

### MN3: Primary-field map silently drops a phase that is supersaturated at all high T and declares another phase primary (made worse by the fix)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:869-885 (returns None), 988-1010, 1278-1330
- Claim: The fix is partial, not simply worse. The absurd temperature is gone, and the verdict is now right when the retrograde phase is undersaturated at the primary liquidus (40 bar). When the retrograde phase stays supersaturated down to that liquidus, the primary phase changed from right to wrong. The only hint is None in phase_liquidus_temperatures_K, which also means 'never saturates'.
- Evidence: v3.py: own carbonate flux, CaCO3 calcination 170 kJ/mol and 146 J/mol/K (T*=1164 K at 1 bar), flux Tm 996 K.
x=0.7, 1 bar: 'NEW CaCO3_s T=1423.0 win=611.0 sec=F_s tgtfrac=1.0 dG at T_liq {'CaCO3_s': -0.0, 'CaO': -0.3914...}', map entry 'CaO': None. compute_crystallization_path_window: 9.9e-07 K, limited by CaO.
OLD: 'CaO 76886.7 75463.7'.
x=0.4: CaCO3 primary at 1202 K, window 293 K, CaO dG -0.057.
p=0.01 bar, x=0.1: F_s primary with CaO at -0.057 eV.
p=40 bar, x=0.7 (T*=1474 K): NEW CaCO3_s with CaO dG +0.061, which is right; OLD still named CaO.
- Impact: High for carbonate or hydroxide fluxes below the decomposition pressure, the open-reservoir case the module targets. Adding a check of all other phases at the reported liquidus would catch it.

### MN4: compute_crystallization_path_window overshoots co-precipitation for a solid-solution primary (no bisection, steps of 1.5% of the melt)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1201-1255
- Claim: As stated for the mechanism and sign. Two corrections: a low-melting flux is not safe (19-30 K error with a 505 K flux, not 3 K), and raising n_path_steps does not always improve the result (n=256 was worse than 64 there, because dxi is also capped at half of the remaining species).
- Evidence: v4.py: SiGe solution in flux F with competitor F_s; own midpoint integration with 8000 steps (4000 steps agree to 0.06 K or better, 0.3 K for the 505 K flux).
F .9, 1000 K flux: 'exact window 8.52 cryst 0.0039'; code n=64 'window 36.47 cryst 0.0153 F_s dG -0.0045'; n=256 17.20.
F .8, 1000 K: exact 146.13, code 158.86 / 147.37.
F .8, 903.8 K: exact 193.07, code 203.60 / 199.85.
F .6, 1100 K: 278.77, code 303.33 / 281.83.
F .8, 505 K: 556.60, code 575.63 (n=64), 586.66 (n=256).
Line-compound control: T_cop 954.56009, exact eutectic 954.56009.
- Impact: Medium to high. The window is 5-10% too wide with 20-40% solute and 4 times too wide with 10% solute. The co-precipitation temperature is 10-30 K too low at the defaults.

### MN5: Solid-solution step stops when a minor species runs out: supersaturated melt returned with is_saturated=True

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:2004-2027 (max_dn_list, early return) and the is_saturated line at about 2125
- Claim: As stated. It shares its root cause with MN1 (stoichiometry frozen over the increment). The is_saturated flag also accepts any negative Delta G, so it cannot report an incomplete step.
- Evidence: v5.py: S .6, A .396, B .004, partition ratio 6, cooling 1500->900 K. Own fractional integration: 'fu=0.35074 ycum_B=0.01140' (converged with 20000 and 40000 steps).
'npt=2 ns=1: fu=0.04032 dG_end=-0.12389 is_saturated=True ycum_B=0.00001'
'npt=2 ns=4: fu=0.11950 dG_end=-0.11128 is_saturated=True ycum_B=0.00904'
'npt=3 ns=4: fu=0.35074 dG_end=0.00000 ycum_B=0.00308'
'npt=13 ns=4: fu=0.35018 dG_end=-0.00082 is_saturated=True ycum_B=0.00770'
With B .04: npt=2 ns=4 fu=0.15503, dG_end=-0.104, is_saturated=True.
- Impact: Medium. On one-segment ramps the yield is low by a factor 2-9 with a positive saturation flag. From about 3-10 points the yield recovers, but the dopant content is still 30-70% low.

### MN6: Evaporation schedule that starts above zero is ignored: the solvent already lost at the first grid point stays in the melt

- Status: **partly confirmed**, robustness
- Location: src/equipoise/melt_growth.py:1945-1960 and 2055, 2088 (flux); same pattern in simulate_scheil_gulliver_crystallization:1700, 1835
- Claim: The offset vals[0] is ignored without a warning. This is consistent if initial_melt_moles means the melt at temps[0], as the Scheil fu schedule is also treated. That convention is not documented, and the exhaustion check contradicts it: it compares the absolute schedule with the initial moles, so [9, 10.5] is refused although only 1.5 mol would be removed. Either require vals[0]==0 or define the convention.
- Evidence: v6.py: S 10, A 2, hold at 1200 K, exact yield with 1 mol S left 1.38656.
'[0.0, 9.0] solvent left 1.0 cryst 1.38656'
'[9.0, 9.0] solvent left 10.0 cryst 0.0'
'[8.0, 9.0] solvent left 9.0 cryst 0.0'
'[9.0, 10.5] ValueError ... would completely exhaust solvent'
Scheil function: '[9.0, 9.0]' leaves 10.0.
The crystallised schedule has the same offset rule: fu [0.5, 0.6] from 2 A leaves 1.9 A.
- Impact: Low to medium. Splitting a run into segments and passing the current melt gives the right result (or a false exhaustion error). Passing the original charge with a nonzero start silently gives too little or no crystal.

### MN7: Solvent is created silently when the crystal also consumes the evaporating component

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1957 (check) and 2088-2089 (max(1e-18, ...))
- Claim: As stated.
- Evidence: v6.py: target AS2, S 10, A 2, 1200 K, evaporation [0,5,9]:
step 2: 'S inventory 5.0 evap 5.0 fu 1.9766 nS 1.0467 sat True'
step 3: 'S inventory 3.99999 evap 9.0 fu 1.99999 nS 1e-18 sat False dG 5.49'. The total is 13.0 mol S from 10 charged.
Evaporation [0,5,7]: inventory 4.0 + 7.0 = 11.0 mol, 'sat False dG 5.35'.
Code: the check vals[-1] >= n_liq uses the initial moles only; the subtraction is max(1e-18, n - dv).
- Impact: Low. It needs a crystal that contains the volatile component and a schedule close to dryness. The returned crystal amount is limited by A and looks normal; the only signs are is_saturated=False and a Delta G of several eV.

### MN8: Competitors are checked only at schedule points, not at every sub-step as documented; co-precipitation T depends on the grid

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1927-1934 (docstring) vs 2114-2116
- Claim: As stated. The onset temperature is also only the end of a sub-step (900 K against 917.9 K with the default 4 sub-steps on a two-point ramp), without interpolation or notice.
- Evidence: v6.py: ideal eutectic A 1200 K / B 1000 K, x_A=0.7. Own exact values: eutectic 683.368 K, liquidus 917.881 K. Cooling 1250->550 K:
'2 4 T_cop 550.0 B_s onset 900.0'
'2 400 T_cop 550.0 B_s onset 917.5'
'3 100 T_cop 550.0'
'11 4 T_cop 620.0'
'701 1 T_cop 683.0'
The path function gives 683.36839. The competitor call sits after the sub-step loop and records t_b, while the docstring says 'At every sub-step ... competing_solids are checked'.
- Impact: Medium. A one-segment ramp returns its end temperature as the co-precipitation temperature (133 K too low here). Fine schedules are correct to the grid spacing, always on the low side.

### MN9: compute_crystallization_path_window with one solid returns a made-up crystallised fraction of 0.98 and the initial melt as terminal melt

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1072-1081
- Claim: As stated. The window itself (onset minus t_min_K) is a usable convention; the crystallised fraction and the terminal melt are placeholders, not results.
- Evidence: v4.py: Sn-like flux (505 K) with 10% A (1600 K, 0.5 eV), one solid, t_min 700 K:
'coprecipitation_temperature_K=700.0, path_primary_window_K=278.62, coprecipitating_phase=None, crystallized_liquid_fraction_before_coprecipitation=0.98, terminal_melt_fractions={'Sn': 0.9, 'A': 0.1}'
Own result at 700 K: 'x_A 0.00944 cryst 0.09142'.
Code: early return when there are no competitors, filled with max_crystallized_fraction and x0.
- Impact: Low to medium. Only single-solid calls are affected, but 0.98 crystallised from a melt with 10% solute could be taken as a yield.

### MN10: Liquid miscibility gap is not detected: a metastable single-liquid liquidus is returned without notice

- Status: **confirmed**, robustness
- Location: src/equipoise/melt_growth.py:838-906, 1278-1330 (no mention in docstrings)
- Claim: As stated: a missing stability check, not a wrong formula. Errors here are -14 to +57 K.
- Evidence: v10.py: regular liquid W=0.32 eV, A 1500 K / 0.30 eV, B 600 K. Own monotectic from the binodal: 1441.05 K, binodal x_A=0.128/0.872. Independent check: brute-force lower hull of G(x), first solid at 1441.1 K for all x inside the gap.
Code: x=0.2 1490.45, x=0.35 1498.28, x=0.5 1463.05, x=0.65 1430.49, x=0.8 1426.82 K.
Outside the gap it agrees: x=0.9 1450.17 (hull 1450.4), x=0.97 1481.99 (1482.0).
None of the docstrings of the solver, the map, the model or the interaction term mentions a gap or metastability.
- Impact: Low to medium. It matters only for strongly demixing liquids whose binodal reaches the liquidus (W of about 0.3 eV or more at these temperatures).

### flexfix-1: Tc search uses an unconverged temperature point as the lower bracket end, with an invented eigenvalue, and returns a wrong kT_inst as 'instability_found'

- Status: **confirmed**, wrong_result
- Location: src/equipoise/fluctuation_instability.py:896-902 (stage 2, 'Unexpected Stoner non-monotonicity inside bracket')
- Claim: As stated. In stage 2 an unconverged point becomes the lower bracket end with an invented eigenvalue, so the root can be lost. The error reaches the result only if the true crossing lies below the failed point. If the failed point is itself close to the root, the answer stays within tolerance (own injection: 0.09222 vs 0.09217).
- Evidence: Own scripts a1.py, a1ref.py, m6.py, m8.py. Unpatched default search (square lattice, U=3t, n=0.95, nk=8, target 0.6): 'instability_found 0.08136 0.6 (0.08112, 0.08147)', and point kT=0.08112 is NC. Own continuation (linear mixing, tol 1e-6): lam(0.08136)=0.58974, lam(0.0784)=0.6000, root 0.07840. The root lies outside the bracket; kT is 3.8 % high.
The same search with n_coarse 5 and 3 and targets 0.56/0.58/0.61/0.62 agreed with my reference within 0.4 %. Only 0.6 failed, for both n_coarse values.
Points with 0.0925<kT<0.0965 forced unconverged (U=3, t'=-0.2, n=0.85, target 0.4): 'none ... 0.09684 0.4 (0.09605, 0.0969)' and 'relative ... 0.09684', against 0.09208 when all points converge.
- Impact: A few percent error in kT_inst in unpatched default runs near half filling. It is returned as 'instability_found' with a very narrow false bracket and only the generic tolerance warning. The other affected runs I tried ended honestly as 'normal_state_not_converged'.

### flexfix-2: With the NumPy backend an unconverged FLEX point is reported as a Stoner instability; C++ reports it as unconverged

- Status: **confirmed**, wrong_result
- Location: src/equipoise/fluctuation_flex.py:808-812; checks at src/equipoise/fluctuation_instability.py:623 and 1289-1299
- Claim: As stated. The different meaning of alpha_spin for unconverged runs is mentioned in the run_flex_hartree_fock docstring, but the sweep and the Tc search ignore it. They test alpha >= 1 before testing convergence.
- Evidence: a2.py, model with t'=-0.15, own Stoner factor computed from the returned x0.
U=5, n=1, kT=0.1, linear mixing: 'cpp=True conv=False it=114 frac=0.46875 alpha_reported=0.9517', 'cpp=False conv=False it=114 frac=0.46875 alpha_reported=2.0303', with own U*chi=2.0303 and f*U*chi=0.9517 for both.
C++ sweep: 'True False normal_state_not_converged' plus a warning; Tc: 'normal_state_not_converged None'. NumPy sweep: 'False False stoner_unstable ()'; Tc: 'stoner_instability_first (0.1, 0.1) ()'.
Same pattern at U=4.5, n=0.95, kT=0.09 with DIIS 5 (0.9778 vs 1.3037).
- Impact: High for use_cpp=False or when the extension is not built. An unconverged ramp stage is reported as a magnetic instability with a Stoner bracket and no warning.

### flexfix-3: Stoner bracket can end at an unconverged probe, and a detected Stoner point can be dropped

- Status: **confirmed**, wrong_result
- Location: src/equipoise/fluctuation_instability.py:816-838
- Claim: As stated. The second half (a detected Stoner point is dropped from the verdict) occurs in unpatched runs with default FLEX settings. The first half (a Stoner bracket ending at an unconverged probe) was seen only with injected outcomes.
- Evidence: First half, injected (a3inj.py), Stoner below 0.055 and NC in 0.055-0.09: 'stoner_instability_first (0.0841, 0.0917)', but 0.0841 and 0.0707 are 'normal_state_not_converged' and only 0.05 is Stoner.
Second half reproduced without any patch (a3nat3.py, U=8, n=0.88, kT 0.08-0.18, 2 coarse steps): 'normal_state_not_converged None', points (0.12, 'STONER'), (0.08, 'NC'). m4.py shows the same for hf_mode none and relative (0.1201 Stoner, 0.105 NC).
In my scans of U=4-12, Stoner refusals always lay above the unconverged range. So the first half did not occur naturally.
- Impact: Moderate. The verdict and the Stoner bracket depend on which failure the lowest coarse point had. The Stoner refusals seen here are themselves iteration failures (see 'missed').

### flexfix-4: If target_irrep is not among the computed modes, a converged stable state is reported as Stoner-unstable or as not converged

- Status: **confirmed**, wrong_result
- Location: src/equipoise/fluctuation_instability.py:788-793 and 811-839
- Claim: As stated. The false 'stoner_instability_first' at kT_max predates 5ffb9e7. The false 'normal_state_not_converged' at later points is new. Raising gap_n_eig is a workaround, but nothing tells the user so.
- Evidence: a4.py, U=3, t'=-0.2, nk=8.
n=0.85 B2g, n_eig 4: 'stoner_instability_first stoner (0.2, 0.2) warn ()', alpha_S 0.798, converged True.
n=0.7 B2g, n_eig 4: 'normal_state_not_converged', all 5 points converged=True, alpha_S 0.669-0.702. With n_eig 10 the same call gives 'below_threshold_at_kT_min', lambda 0.0077 to 0.0243.
n=0.85 A1g, n_eig 4: 'normal_state_not_converged'. With n_eig 12 it gives 'below_threshold_at_kT_min', lambda 0.045 to 0.084.
Eliashberg, U=1.5, B2g: 'stoner_instability_first (0.2, 0.2)', alpha_S 0.59.
The temperature sweep handles the same case correctly (stable, converged, eigenvalue None).
- Impact: Common when a subleading symmetry channel is requested with the default gap_n_eig=4. The verdict names a failure that did not happen and gives no warning.

### flexfix-5: Thread-count invariance 'to within relative 1e-12' is false near the Stoner limit with DIIS

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:100; cpp/flex_eigen.hpp:1849-1855 (threaded DIIS inner products for dim >= 32768)
- Claim: CHANGELOG line 100 ('to within relative 1e-12') is false near alpha_S = 1 with DIIS. The deviation reaches 3.2e-7 and the iteration count can change (279 vs 275). It stays at or below the solver tolerance. Away from criticality the bound holds.
- Evidence: a5.py, t'=-0.2, U=4, n=1, kT=0.12, nk=24, DIIS 5.
tol 1e-4: '1 thread: dSig 0', '2: 2.4e-08', '3: 2.4e-08', '4: 9.1e-09', all 208 iterations.
tol 1e-6: 1 thread it 279; 2 threads it 275, dSig 3.2e-07; 3 threads it 278, 2.4e-07; 4 threads it 275, 3.2e-07.
diis_history=0: bit-identical for 1-4 threads.
Mild one-band case <= 7.3e-15, two-orbital case <= 1.0e-14. Six runs on three concurrent Python threads: difference 0.0.
- Impact: Small. Results still agree within tol. Only the documented number is wrong.

### flexfix-6: C++ Stoner refusal still has no q_spin / q_charge (earlier finding not fixed)

- Status: **partly confirmed**, cosmetic
- Location: cpp/flex_eigen.hpp:2295 and 2492; src/equipoise/fluctuation_flex.py and fluctuation_flex_hf.py (C++ refusal branches)
- Claim: The behaviour is as described and 5ffb9e7 did not change it, but it is a declared limitation in the CHANGELOG, not a hidden defect. Only the run_flex docstring does not mention it.
- Evidence: a6.py, U=10, half filling: C++ refusal keys for flex and hf are ['alpha_charge','alpha_spin','fraction','last_converged_fraction','reason']. NumPy has q_charge and q_spin in addition, and names q in the message.
CHANGELOG.md line 17 says: 'Wave vector of the instability in the Stoner refusal of run_flex (NumPy backend) ... The C++ backend does not report them yet.'
- Impact: Loss of a diagnostic on the default backend. No numerical effect.

### flexfix-7: Occupation pin target is still the truncated Matsubara occupation; it can exceed 1 per spin

- Status: **partly confirmed**, robustness
- Location: src/equipoise/fluctuation_flex_hf.py:419-420 (d_free) and _density_matrix_from_green
- Claim: The target is a truncated Matsubara sum and can exceed 1 per spin without a warning when omega_max is only a few times the level depth. The dressed occupation is truncated in the same way, so most of the error cancels. The shift is limited by the general n_freq truncation, not by the target. This is a missing resolution check, not a wrong result at reasonable n_freq.
- Evidence: a7.py, own diagonalisation as reference, kT=0.05, N=32. split -0.9: target error 8.3e-05; split -3: 2.8e-03; split -6: target 1.01796 vs exact 0.99924 (1.9e-02), and 2.7e-03 at N=64.
Effect on the answer (a7b.py, exact target patched in, split -0.9), code vs exact target: N=24 shift 0.126505 vs 0.125899, N=48 0.120839 vs 0.120763; limit at N=192 0.11872. The target causes only 4-8 % of the truncation error of the shift.
For split -2 (occupation 0.992) the exact target at finite N was not better: N=48 0.0726 against 0.0883 for the code at N=96 (that run was not converged).
- Impact: Small for shallow bands. For deep levels at n_freq 32-64 the occupations are off by 0.3-2 % and unphysical, but the whole FLEX calculation is then under-resolved too.

### flexfix-8: The 'independent' reference added to the pin test runs the same code as the tested target

- Status: **confirmed**, misleading_verification
- Location: tests/test_flex_occupation_pin_and_guards.py:60-61
- Claim: As stated. In addition, the use_cpp=True half of the mixing test exercises only the Python check, not the new C++ check.
- Evidence: a7.py on the model of the test: 'target - test reference 4.44e-16', 'target - exact 8.32e-05', 'pinned - exact 8.06e-05'. The test uses pin_tol=1e-5.
Reading the code: noninteracting_reference uses the same _solve_mu and truncated density as d_free in run_flex_hartree_fock.
grep in tests/test_*flex*.py finds NaN only as mixing=float('nan'). That value is rejected by the Python guard before C++ is called, so neither the C++ parameter validation nor the C++ NaN propagation is tested.
- Impact: The test still verifies the pin loop through its negative control. The word 'independent' is wrong and the C++ NaN fix has no regression test.

### flexfix-9: Static-only Hartree-Fock on NumPy: unconverged result carries flex.converged=True and the gap solver accepts it

- Status: **confirmed**, robustness
- Location: src/equipoise/fluctuation_flex_hf.py:463 (dynamic=False branch)
- Claim: As stated. The accepted unconverged state can put the eigenvalue on the wrong side of 1 (1.278 instead of 0.977) without a warning.
- Evidence: a6.py, two-orbital model, mode='full', dynamic=False, hf_max_iter=1.
C++: 'outer False flex False change 2.46 -> refused normal_state_not_converged'.
NumPy: 'outer False flex True change 2.46 -> SOLVED 1.27778 warn []'.
Converged reference on both backends: lam 0.97685.
- Impact: Limited to the NumPy backend with dynamic=False when the user ignores out.converged and passes out.flex to the gap solver.

### flexfix-10: select_bulk_gap_eigenmode still depends on the Arnoldi seed when two blocks are degenerate

- Status: **confirmed**, robustness
- Location: src/equipoise/fluctuation_flex_gap.py:685-722 (docstring at 699-701)
- Claim: As stated, and it extends to near-degeneracy below the Arnoldi tolerance. At t_perp=1e-4 the result flips between None and a lower mode, depending on the seed. The docstring claim that mirror-symmetric two-layer splits do not flip with the seed fails there.
- Evidence: a10.py, two layers, seeds 0-5.
t_perp=0: leading_bulk (0.08305, 0.999), (0.20741, 0.965), (0.20741, 0.987), (0.20741, 0.951), (0.20741, 0.64), (0.20741, 0.975).
t_perp=1e-4: (0.08305, 0.999), None, None, (0.08305, 0.992), None, (0.08305, 0.967).
t_perp=0.01: None for all six seeds.
- Impact: Mostly contrived. It needs decoupled or almost decoupled identical blocks, for example the end point of an interlayer-hopping scan.

### flexfix-11: NaN input: NumPy raises a raw LinAlgError before its new guard; the 'diverged' status is never reported

- Status: **confirmed**, robustness
- Location: src/equipoise/fluctuation_flex.py:751-753; cpp/flex_eigen.hpp:2507-2513 and the final Stoner evaluation
- Claim: As stated. The 'diverged' branch in NumPy is not reached for a NaN seed, and neither backend reports that status to the caller.
- Evidence: a6.py, seed with one NaN or Inf element, DIIS 0 and 3, FLEX and FLEX+HF.
C++: 'conv False aS -inf finite False' in all 8 cases.
NumPy with NaN: 'LinAlgError Eigenvalues did not converge' in all 4 cases.
NumPy with Inf: 'conv False aS 0.8698' (FLEX) and '0.9041' (HF), sigma not finite.
No case returned converged=True, so the main defect F2 is fixed.
- Impact: Contrived: needs NaN or Inf in the input. A clear error message would be better, but no wrong number is returned as converged.

### MF1: New partition solver raises RuntimeError on ordinary dopant inputs; more than half of default Scheil runs with a small omega crash

- Status: **confirmed**, crash
- Location: src/equipoise/melt_growth.py:466-481 (Armijo line search), :1513-1519 (residual limit); inherited by :1465, :1533, :1651
- Claim: Correct. I measured 43 % (13/30) of default Scheil runs failing against their 55 %, so say 'about half', not 'more than half'. The single-call rate is 1-9 % for a dilute species and depends on the energy reference. tol=1e-9 cures most, not all, single-call failures; Scheil has no such option.
- Evidence: Own scripts v1_part.py, v2_scheil.py, v3_part2.py; reference = bisection of the scalar equilibrium equation and own RK4. Default Scheil (8 intervals, F=0.8, xB0 1e-4..1e-2, |w|<0.08 eV): `RuntimeErrors {'new': 13, 'old': 0} of 30`, e.g. `xB=8.61e-04 w=+0.018 g=+0.069 T0=1274 | new: RuntimeError 2.368e-08 eV > 1.000e-08 eV | old: 8.93122e-04 | my ref 8.87698e-04`. Successful new runs equal my reference to 6 digits. Single calls, xB 1e-5..1e-3: 2/150 (Tm=1700 K), 14/150 (Tm=T), 6/150 (E_ref=-30 eV); pre-fix 0/150 in each. For 1-50 % solute 0/150 (2/150 at E_ref=-30 eV). Returned values are good to 1e-7.
- Impact: High. Dopant segregation with a regular-solution term is a core use. It fails loudly, but it is a regression: the pre-fix code returned results within a few percent.

### MF2: Any species with equilibrium site fraction below about 1e-9 makes the partition solver fail when omega != 0

- Status: **confirmed**, crash
- Location: src/equipoise/melt_growth.py:436-444 (absolute eigenvalue floor)
- Claim: The mechanism is right. The statement 'an exactly zero component does not raise' is wrong. The zero is clipped to 1e-15, so y_B is about 1e-15*K/x_solute. It exceeds the 1e-14 mask whenever the solute fraction is below about 0.1*K, and then the solver raises. With my numbers the flux-cation case needs a site energy of about 2.5 eV or more, not 2 eV.
- Evidence: v4_mf2.py (A,B,K site, x_K=0.9, T=1300 K): `w=+0.05 gK=3.0: new RuntimeError res=1.962e-02 | old yK=2.603e-11 | exact yK~2.636e-11`; `w=-0.05 gK=2.5: new RuntimeError res=2.011e-04`. Binary: `xB 1e-09 ['new RuntimeError 2.332e-06', 'old 8.3682e-10'] exact 8.3650e-10`. Silent path: solid_solution_driving_force at gK=3 returns yK 2.1726e-11 against exact 2.6357e-11 (18 % low). Binary scan -20..+20 kT: `worse than grid: 0 of 429 ; would raise: 74`, minority fraction 4.7e-15..7.1e-09. v20_zero.py, B exactly 0 in the melt: `xA 0.02 (w=0.05, g=0.0) new RuntimeError res 4.999e-02 | pre-fix 4.04e-14`.
- Impact: Higher than stated. The undoped member of a dopant series (dopant listed with 0 moles) in a 2 % flux melt crashes with any omega != 0. The pre-fix code handled it.

### MF3: Liquidus solver returns None for a real cooling liquidus when the phase is also supersaturated at t_max

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:868-884 (return before the scan)
- Claim: Correct: the early return contradicts the docstring ('None if no cooling saturation root exists') and depends on t_max_K. Two branches inside 500-3000 K needed about 7-8 cations per released CO2 in my scan.
- Evidence: v5_liq.py, own constant-Cp CO2 potential, K2CO3-MCO3 (x_M=0.2), hypothetical solid MnO(CO3)n-1: `n=8 dG max at 1566 K, off=0.02: own roots in [500,3000] [(1918.15, 'heating'), (1236.94, 'cooling')] | solver: {1500.0: 1236.94, 2000.0: None, 2500.0: None, 3000.0: None} | primary K2CO3_s`. `off=0.1: roots (2386.9, 'heating'), (867.8, 'cooling') | solver {1500: 867.8, 2000: 867.8, 2500: None, 3000: None}`. For n=6 there is no cooling root in the window. For n=7 only a 536 K one appears, and it is also returned as None.
- Impact: Low to moderate. The mechanism is generic but the example compound is contrived; simple oxides (one cation per CO2) have only the heating root, which is case MF4. A user who sets a realistic t_max_K avoids it.

### MF4: A phase supersaturated at every temperature is dropped, and a different phase is reported as primary with a wide window

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:882-884, :985-1022 (compute_liquidus_and_primary_phase), used by :1235 field map and :1352 scan
- Claim: Correct, and worse than before for the phase identity: the pre-fix code gave an absurd temperature but the right primary phase. The new code gives a plausible temperature with the wrong primary phase and a 632 K window. The field map and the scan inherit it.
- Evidence: v5_liq.py, MgO from K2CO3-MgCO3 (x=0.1), CO2 at 1 bar, tabulated 298 K dHf and S for MgCO3, MgO and CO2, so not an invented phase. `new primary K2CO3_s T 1131.8177874907383 secondary None window 631.82 {'MgO': None, ...}`. Own dG(MgO) at 700/1100/1500 K = -0.301/-0.841/-1.38 eV, and the code's own driving force agrees. `path window: K2CO3_s 2.558e-07 coprecip MgO`. `field map target MgO: fraction 0.0`; scan for target MgO: has_primary_liquidus_window=False, limiting_competitor 'K2CO3_s'. Pre-fix: `primary MgO T 76886.71875 secondary K2CO3_s`.
- Impact: High. Oxide growth from carbonate flux with a CO2 reservoir is the module's advertised use, and this is a real system with table data. The output looks reasonable and gives no warning.

### MF5: Path window for a solid-solution primary phase is overestimated by up to 33 K at default settings

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1202-1253
- Claim: The defect is real and reaches +39 K at the default in my cases (their maximum was +33 K). 'The bias always widens the window' holds at n_path_steps=64 and 256, but a small n_path_steps can end early with a window up to 210 K too short and no competitor. Raising n_path_steps does not converge monotonically; the last step must be bisected, as the line-compound branch does.
- Evidence: v6_ss.py, ideal A-B solid solution from flux F; own RK4 path with a bisected end point. T_F=1100/A1800/B1600, default n=64: `x0 (0.3, 0.35, 0.35) ref window 519.59 | win 558.73 (err +39.14)`; `(0.5, 0.25, 0.25) 395.12 | 426.07 (+30.95)`; `(0.8, 0.1, 0.1) 138.35 | 163.60 (+25.26)`. T_F=900: `(0.8,0.1,0.1) 95.77 | 119.75 (+23.99)`. n=256 still gives +1 to +19 K, e.g. `(0.3,0.35,0.35), T_F=1000: err +19.30`, where n=64 gives +7.14. n=16: `win 792.06 (err -209.63) None`.
- Impact: High for solid-solution targets. The advised end temperature lies 2-39 K below the true co-precipitation point, and no error estimate is given.

### MF6: Two sublattice species sharing one liquid component are double counted: Scheil creates mass, inverse feed ignores its constraint

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1689, :1735 and :1862 (Scheil sums), :1590-1608 (inverse melt_dict overwrite)
- Claim: Correct, with one limit. The melt and crystal trajectory conserves mass as long as the schedule stays within the real supply (I checked F <= 1.8); there only the reported solid fraction is wrong, by up to 3 points. Mass is created only when the schedule asks for more than exists. The inverse feed is always wrong when two species share a component, and it reports near-zero error.
- Evidence: v9_dup.py: Mg 1.2 mol, Fe 0.6 mol, species Mg/Fe2/Fe3, Fe2 and Fe3 both mapped to Fe. `F=0.3: reported fs=0.18053 true 0.16667`; `F=1.0: 0.58679 true 0.55556`. `F=2.4: reported fs=1.00000 ... solid Mg 1.6000 Fe 0.8000; Mg total 1.6000 (1.2) Fe total 0.8000 (0.6)`, no error. F=2.6 raises 'exceeding available 2.4000e+00', but only 1.8 exist. Inverse with Fx=0.8 and solute 0.2 requested: `{'Fx': 0.86127, 'Mg': 0.0867, 'Fe': 0.05202} 9.02e-14`.
- Impact: Moderate. It needs a mixed-valence sublattice, which the new redundancy error message steers users towards. The inverse feed is the harmful part.

### MF7: Misspelled reservoir names in open_potential_fn are still ignored, so a pO2 scan silently does nothing

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:690-703; target_phase at :1235 and :1352
- Claim: Correct. The unknown override key is ignored and the reservoir default (0 eV unless set) is used, so the scan verdict flips from False to True for reducing conditions.
- Evidence: v10_keys.py, reservoir named 'O', controls -1.0/-0.5/-0.2 eV: `'O' [(-1.0, False, None, 0.0), (-0.5, False, None, 0.0), (-0.2, True, 1614.83, 293.61)]`; `'O2' [(-1.0, True, 2202.05, 880.82), (-0.5, True, 2202.05, 880.82), (-0.2, True, 2202.05, 880.82)]`; 'o' gives the same as 'O2'. Direct driving force with override key 'O': +0.272 eV; with 'O2': -0.228 eV. Misspelled target_phase: `[(False, 'MO2_s')]`, no error.
- Impact: Moderate to high. It is an easy slip, the output is plausible, and the commit fixed the same defect for melt compositions only. A result that is constant over all control values is the only hint.

### MF8: Cross-check that claims to cover strong attraction passes with the pre-fix oscillating solver

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:4868-4882 (record melt_growth_rk4_scheil_power_law_and_strong_attraction)
- Claim: Correct for the cross-check record. The unit test in tests/test_melt_growth.py (melt 0.48/0.52, site energy 0.01 eV) does catch the defect, so the fix itself is protected in CI; only the declared cross-check evidence is empty.
- Evidence: v11_mut.py runs the literal cross_check.py lines 10a-10d with my own reinstated damped fixed-point solver (the M1 defect): `M1_picard cross-check {'mu_fd_err': '3.8e-10 PASS', 'liquidus_seltz_evap_err': '2.5e-11 PASS', 'scheil_part_err': '9.0e-05 PASS', 'markov_err': '1.6e-15 PASS', 'strong_err': '0.0e+00'}`. Unit tests on the same mutant: `run 9 fail ['test_strong_attraction_and_miscibility_gap_pa...']`. The check input is A=B=0.5 with equal site energies, so the Boltzmann seed is already the answer.
- Impact: No wrong number. The verification map and README list this record as evidence for strong-attraction partitioning, and it cannot fail for that reason.

### MF9: Markov checks take the transition matrix from the code itself; a flipped Boltzmann sign passes everything

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:4885-4915; tests/test_melt_growth.py TestMarkovWulffAndValidation.test_asymmetric_3block_markov_vs_linear_solve_and_monte_carlo
- Claim: Correct. The renewal length and stationarity are tested; the mapping from energies, temperature and patch size to probabilities is not tested any more. The numbers returned today are right.
- Evidence: v11_mut.py, five mutants of the energy-to-transfer-matrix step. Cross-check mg_markov_err: Boltzmann sign flipped 3.0e-15 PASS, block energies ignored 1.1e-15 PASS, block energies doubled 6.9e-16 PASS, temperature doubled 8.9e-16 PASS, patch size ignored 8.9e-16 PASS. Whole unit-test file: `run 9 fail []` for all except the ignored block energies. A 6.5 % domain-length error is caught by both. In 1602847 the cross-check compared fidelity with exp(-4J/kT)/(1+exp(-4J/kT)); this commit removed it. Current code against my 120-digit transfer matrix (patch 1-30): max|dP| 1.3e-15, domain ratio 1.000000.
- Impact: No wrong result today; lost protection of the physical part of the function. The record is labelled 'analytic' although its reference uses the code's own transition matrix.

### MF10: Partition and Scheil are 25-70 times slower with omega != 0; Scheil across a miscibility gap did not finish in 7 minutes

- Status: **confirmed**, robustness
- Location: src/equipoise/melt_growth.py:466-481 (40 backtracks per iteration once stalled), :1762-1845 (depth 8-10 subdivision)
- Claim: Correct, and somewhat understated for Scheil: 50-170 times slower with omega != 0 than with omega = 0 at the same number of solves, because of the stalled line search. The single-call slowdown in my runs was about 10-13 times, not 25-70. I did not reproduce a 7-minute run; I stopped the gap cases at 120 s without completion.
- Evidence: v16_time.py on the shared machine, load about 3-4. xB0=0.3, 1300->1000 K, F=0.9, 10 intervals: `w=0: 5332 solves 0.6s`; `w=0.03: 4917 solves 29.4s | pre-fix 0.06s`; `w=0.10: 4955 solves 99.7s | pre-fix 0.10s`; `w=0.15: 4811 solves 81.0s`. Across a gap, 1200 K, F=0.6, 4 intervals: omega=2.5 kT `stopped after 120 s 3258 solves`; omega=3 kT `stopped after 120 s 2468 solves`; pre-fix 0.05 s. Single solve: 6-17 ms new against 0.6-1.3 ms old; ternary 15-47 ms.
- Impact: Moderate. One non-ideal Scheil curve takes 0.5-2 minutes instead of under 1 s, and any scan becomes impractical. Fixing MF1 removes most of it.

### MF11: Path window reports 'no competitor' and an end at t_min when saturation and t_min fall in the same path step

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:1153-1165
- Claim: Correct, but the severity is understated. t_min_K does not have to be within 'a few tens of kelvin': one of the 64 path steps can drop more than 100 K for a refractory solute, so the window error reached +95 to +100 K, including at default arguments. The error is still bounded by T_eutectic - t_min_K.
- Evidence: v8_mf11.py, 59 random ideal A-flux eutectics (A 1500-2400 K, flux 700-1200 K): t_min=T_eut-20 K wrong 27/59; T_eut-50: 13/59; T_eut-100: `wrong 12/59, max window error +100.0 K`. With t_min 700 K and A melting at 2000 K: `800.0 T_eut 798.53 code None 700.0 window 786.07 ref 687.53`. v12_mf11b.py, pure defaults (t_min 500 K), flux melting at 596 K: `A Tm 1900.0 x0=0.1: ref F_s end 595.4 win 487.8 | n=64: None end 500.0 win 583.2 | n=1000: F_s end 595.4 win 487.8`.
- Impact: Moderate. Refractory crystals from low-melting fluxes (eutectic at 500-800 K) are common, and the function then says that no phase co-precipitates.

### MF12: peritectic_temperature_K is still only the highest target liquidus on the supplied grid, and the default scan still optimises the wrong window

- Status: **partly confirmed**, documentation
- Location: src/equipoise/melt_growth.py:1313-1335 (docstring), :1352-1457
- Claim: The numbers are right, but both behaviours are documented. The PeritecticPointResult docstring says the field is the highest primary liquidus along the path and not an invariant solve, and the scan docstring says the default ranks by fixed-composition separation. This is a misleading field name and an unhelpful default, not wrong code. For an incongruent compound the value converges to the peritectic temperature as the path grid is refined.
- Evidence: v7_path.py and v21_peri.py, analytic A-B binaries with compound AB. Incongruent, T_per=1422.85 K: scan n=11 gives 1406.76 (-16.09), n=21 1416.17 (-6.67), n=71 1421.43, n=281 1422.79. Congruent: `eutectics 1346.8, 1817.5; congruent mp 2047.4; reported 'peritectic_temperature_K' 2047.4`. Default scan n=21: optimum x_A=0.225 with reported 122.51 K, true path window there 74.86 K; follow_crystallization_path=True gives x_A=0.365 with 129.82 K.
- Impact: Low to moderate. A user who reads only the field name can take a congruent melting point for a peritectic temperature, and the default picks a melt with about 55 K less real window in my case.

### MF13: Solver described as globally minimising occasionally returns a local minimum with zero residual

- Status: **confirmed**, wrong_result
- Location: src/equipoise/melt_growth.py:485-507 (seeds), docstring :353-360
- Claim: Correct. It occurs only in a pocket of ternary parameters near a first-order switch between two minima of nearly equal free energy; I found none in 1200 random ternaries. Within that pocket about 20 % of inputs return the wrong branch, with a perfect residual.
- Evidence: v14_one.py, own functional and 700-point simplex grid. Claimed case: `code [0.08949 0.86276 0.04775] res 8.33e-17 F -1.35390 | grid min [0.61429 0.12 0.26571] F -1.37621 diff kT 0.0223`. Random energies within about 10-20 meV of it: `misses 31 / 150`. Random sampling, v13_min.py: missed 0/400 ternaries at |w|<4 kT, 0/400 at 8 kT, 0/400 at 20 kT. Binary scan -20..+20 kT: 0 of 429 worse than the grid.
- Impact: Low. The docstring's 'globally minimizing' is not guaranteed, but the free-energy error is about 0.02 kT and the case is rare.

### MF14: Miscibility gap is not reported; inverse feed inside the gap ends in 'did not converge' after up to 34 s

- Status: **partly confirmed**, robustness
- Location: src/equipoise/melt_growth.py:1521-1530, :1589-1625
- Claim: The missing gap report and the misleading 'did not converge' message are real. The branch returned and the refusal itself are correct. My inverse failures took 0.5-2 s, not 34 s, so the run time is input-dependent and not a main point.
- Evidence: v15_gap.py: `omega=3.0kT binodal 0.07072/0.92928; code at equal melt: {'A': 0.07072, 'B': 0.92928}`, and 1e-6 richer in A gives `{'A': 0.92928, 'B': 0.07072}`. Result keys: site_fractions, formula_amounts, partition_coefficients, equilibrium_residual_eV, so there is no gap flag. Inverse at 3 kT: yB=0.05 ok; yB=0.10, 0.20 and 0.50 give `RuntimeError Inverse melt feed solver did not converge within 300 iterations (err=8.471e-01)` in 2.0 s, 1.3 s and 0.5 s.
- Impact: Low to moderate. This is a missing diagnostic, not a wrong number. No docstring promises a gap report.

### CD-1: Markov stacking: cross-check and test no longer test any energy; the exact Ising test that did was deleted (made worse)

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py check melt_growth_asymmetric_markov_stationary_and_renewal_domain (10d); tests/test_melt_growth.py::test_asymmetric_3block_markov_vs_linear_solve_and_monte_carlo; deleted: 1602847 test_symmetric_binary_ising_stacking_exact_transition_probability
- Claim: The Markov record and unit test check only the linear algebra on a P taken from the code. J sign, N_patch, g scale and beta are unprotected, and deleting the 1602847 Ising check lost four of these detections. The record is self_consistency, not analytic. Exception: the unit test does fail when g is ignored (k4) or the domain length is wrong (k10).
- Evidence: My mutants against the new tests plus cross-check section 10: k1 J sign, k2 N_patch ignored, k3 g x2, k5 beta/2 and k7 fidelity AB-only all survive. The 1602847 test file kills k1, k2, k5, k7 and passes unmodified on 5ffb9e7. The 1602847 cross-check run on the new module (oldxc.py) gives BASE ok 9.0e-05/5e-03; k1 FAIL 8.2e-01; k2 FAIL 2.7e-01; k5 FAIL 1.5e-01; k7 FAIL 4.6e-01. User effect: k1 changes fidelity 0.7664 to 0.0417 and domain 33.55 to 6.37 A. The unmodified code is right: it equals my closed form and transfer-matrix values.
- Impact: No wrong number today. A later sign or temperature-factor error in stacking energies would pass all tests while the map shows an analytic check at 1e-11.

### CD-2: 'Strong-attraction' cross-check passes on the broken solver it was written for, and with the interaction switched off

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py section 10c (mg_strong_err), record melt_growth_rk4_scheil_power_law_and_strong_attraction
- Claim: The strong-attraction part of the cross-check sits at the symmetric point, where y=0.5 holds for any omega and also for the broken 1602847 solver, so it cannot detect the bug it is named after. The unit test at 0.48/0.52 does detect it.
- Evidence: beh.py with omega=-0.80 eV. On 1602847: x=0.5 gives y=0.5, residual 0.0; x=0.48 gives 0.372764, residual 2.5e-1 eV (exact 0.495890). On 5ffb9e7: x=0.48 gives 0.49589. With omega=0, x=0.5 also gives 0.5. Mutants p4 (interaction ignored), p5 (interaction x2) and p6 (single start) leave the cross-check ok; only the unit test kills them.
- Impact: The bug is guarded by the unit test, so protection exists. The CheckRecord and the published map overstate what the cross-check shows.

### CD-3: The APIs added by this commit are almost unverified: 11 of 14 mutations in solid solution, path window and evaporation survive

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/melt_growth.py: SolidSolutionPhaseSpec, solid_solution_driving_force_and_composition, compute_crystallization_path_window, simulate_flux_evaporation_and_cooling
- Claim: The substance holds, but the auditor's 14 include two mutations (L7, L9) in older line-compound and override code. Strictly on new APIs the auditor's count is 10 of 12 surviving, or 11 of 13 with Scheil evaporation.
- Evidence: 17 mutants of my own on the new APIs: 14 survive tests plus cross-check. Killed: line-compound path direction, evaporation sign, cooling ignored. Survivor effects: s2 solid-solution liquidus 2042 to 4142 K; s3 1264 K; w1 crystallized fraction 0.0614 to 0.9386; w3 window 721 to 0 K; e2 co-precipitate Fl_s to XO_s. Line coverage (cov.py): compute_crystallization_path_window 84/192. Unmodified values agree with my references (solid-solution liquidus 2042.1234532 K, y_A 0.0447904).
- Impact: The solid-solution branch, competitor test and evaporation options are effectively untested. This is not hypothetical: I found wrong path windows in exactly this untested code (see missed, 1 and 2).

### CD-4: Older melt_growth physics still unprotected: 35 of my 45 mutations survive, and 8 of the earlier audit's 16

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_melt_growth.py; src/equipoise/cross_check.py section 10
- Claim: 35 of 45 is the auditor's whole mutation list and counts again the survivors of CD-1 (5) and CD-3 (10). On pre-existing physics alone it is 25 of 33 (29 of 40 in my list). The Euler example misleads: only the terminal f_s assertion is blind to it, while the same test's composition check and the cross-check both reject Euler.
- Evidence: 40 mutants of my own on pre-existing melt physics: 29 survive. Effects: a1 T_line 1142 to 36521 K; a4 1022 K; p1 y_A 0.0149 to 0.0432; n2 r_c 36 to 540; n3 75.6 to 37.8. All 8 mutations of the earlier audit named as surviving also survive in my run. The Euler mutant (c7) is killed by the Scheil unit test and by the cross-check.
- Impact: No present error: unmodified code matches my references for liquidus, partition, Scheil, inverse feed and nucleation. The gap matters for future edits, and most of it predates this commit.

### CD-5: Peritectic/p_O2 scan and primary-field map lost their only test

- Status: **confirmed**, misleading_verification
- Location: tests/test_melt_growth.py (scan_peritectic_liquidus_by_control and map_primary_crystallization_field imported but never called)
- Claim: As stated. In addition, the never-run option follow_crystallization_path=True can return a wrong window (see missed, 1).
- Evidence: In the new test file both functions occur only in the import list. Tracing tests plus cross-check section 10 (cov.py): scan_peritectic_liquidus_by_control 0/73 lines, map_primary_crystallization_field 0/34. Mutants a11 (overrides ignored; scan opens True to False) and a13 (map coverage 1.0 to 0.0) are killed by the 1602847 test file and survive now. That old file passes unmodified (6 OK) on 5ffb9e7.
- Impact: Two public functions lost their only test although it still passed. My peritectic scan reference (2219.44578 K) agrees, so there is no wrong default result today.

### CD-6: CHANGELOG describes none of 5ffb9e7's new functions, exceptions or changed results, and its test description is now false

- Status: **confirmed**, documentation
- Location: CHANGELOG.md (only the FLEX thread sentence changed); version still 0.11.0 in pyproject.toml and __init__.py
- Claim: As stated. No name or argument was removed; the compatibility risk is changed numbers and new exceptions under an unchanged version 0.11.0.
- Evidence: API diff: exactly 8 new exports, several new arguments, min_bulk_weight default 0.5 to 0.55, nothing removed. Results, 1602847 to 5ffb9e7: partition 0.372764 to 0.49589; Scheil 0.777501 to 0.569645; domain 47.088 to 42.734 A; unstable value 76886.7 to None; mixing=1.5 accepted to ValueError; unknown key accepted to ValueError; Tc search raising a refusal to status normal_state_not_converged. CHANGELOG has none of this, says 179 checks (README 182), and line 39 still lists the Gibbs-Duhem, peritectic and Ising tests that were removed. Tag v0.11.0 is 1602847; HEAD 6c83ea9 does not touch CHANGELOG.
- Impact: Users of the tagged 0.11.0 and of the current branch get different partition, Scheil and domain-length results under the same version string, with no note.

### CD-7: FLEX fixes only partly guarded: 9 of 17 mutations survive

- Status: **confirmed**, misleading_verification
- Location: tests/test_flex_occupation_pin_and_guards.py, tests/test_fluctuation_flex_hf.py, tests/test_fluctuation_streaming_and_instability.py
- Claim: As stated; my count is 12 of 13 on my list. Also surviving: non-finite Stoner factor or residual not caught, and the parity filter dropped. Weights differ: a 0.95 threshold or 1000 kT cap is a tuning default, whereas the pin target and the Stoner label change physical conclusions.
- Evidence: 13 Python mutants of my own, against the pin/guard file and the FLEX, FLEX+HF, instability, sublattice and projected-Wannier tests (baseline passes): 12 survive, including all nine kinds named by the auditor. Only the warm pin shift sign is killed. User effects (fprobe.py): pin target d_ref in mode='full' turns occupations [0.3586, 0.8414], equal to my bare Fermi sum, into [0.6, 0.6] with converged False. Coarse-scan mutant: max_iter=10 changes status normal_state_not_converged to stoner_instability_first with a false bracket (0.130, 0.143) although alpha_spin is 0.72-0.74.
- Impact: The shipped code gives the right results in these probes. The fixes for the earlier FLEX findings could be undone without any test failing.

### CD-8: Map provenance names a commit that lacks the code and four checks it reports

- Status: **partly confirmed**, documentation
- Location: docs/verification_map.json provenance; README.md matrix header; docs/verification_map.svg and .html
- Claim: The map was generated from an uncommitted tree on top of 1602847, so its commit id does not identify the code; the content reproduces at 5ffb9e7. The dirty flag is shown openly in the JSON and README. The run-time difference is not evidence of a defect.
- Evidence: docs/verification_map.json: git_commit 1602847, git_dirty true, describe v0.11.0-dirty, no host or CPU field. Its 4 melt_growth records do not exist in cross_check.py at 1602847. My full rerun of 5ffb9e7: 29/29 suites pass, the same 182 check names and kinds, 164 of 182 measured values equal to 1e-6; tolerances differ only by rounding (at most 6e-8 relative). It took 303.4 s, but at load 5-9 on a shared machine, so it says nothing about the recorded 58.1 s.
- Impact: Low. A reader who checks out the named commit cannot reproduce four records; at 5ffb9e7 they can. The previous map (0.9.2) was also made from a dirty tree, so this is existing practice.

### CD-9: Five of nine new melt_growth tests and all four new check records have no negative control

- Status: **partly confirmed**, documentation
- Location: tests/test_melt_growth.py: Seltz/Lux-Flood, strong attraction, inverse feed, Scheil/evaporation, Wulff; cross_check.py section 10
- Claim: The counts are right, but a missing control is a breach of the project's own policy (section 6), not proof that a test is blind, and the policy places assert_falsifiable in tests rather than CheckRecords. Also: test_flex_occupation_pin_and_guards.py line 11 says 'Each check has a negative control', yet the two tests added by 5ffb9e7 have none.
- Evidence: assert_falsifiable per melt test: chemical potential 1, SvL 1, path window 2, Markov 1; Seltz, strong attraction, inverse feed, Scheil/evaporation and Wulff 0. The 4 CheckRecords have none. tools/check_verification_rules.py on these files prints '0 violation(s) - OK'. But the strong-attraction test kills p4, p5, p6, and the Scheil test kills Euler, without any control.
- Impact: Process gap. Mutation results (CD-1 to CD-5, CD-7) are the real measure of blindness; the rules tool cannot flag this omission.

### Found by the verifier of MN (one agent, not cross-checked)

All scripts are in .

1) simulate_flux_evaporation_and_cooling freezes the whole melt at the first supersaturation for solid solutions with a melting minimum or eutectic. WRONG RESULT, HIGH. No schedule refinement helps, so this is separate from MN1 and MN5.
Location: _equilibrate_step, the branch `if not math.isfinite(dg_hi) or dg_hi <= 0.0: return st_f, dn_hi` (melt_growth.py, about :2020).
Cause: the code tests only the end point dn_hi. With frozen nu0 and a non-ideal solid, Delta G(dn) goes negative, zero, positive and negative again, because the leftover melt becomes nearly pure in the second endmember, which is below its own melting point. The interior root is skipped and 99.99% of the limiting species is precipitated.
Reproduction A (m2.py, m3.py): NaCl-KCl type, published fusion data (1073.8 K, 28.16 kJ/mol; 1044 K, 26.28 kJ/mol), ideal liquid, solid W=0.115 eV, melting minimum about 951 K, 20% KCl. My brute-force liquidus is 1022.539389 K and the code's solver agrees to 1e-6 K.
At T_liq-0.5 K: 'exact fractional fu=0.01442 ... ycum_K=0.0691'.
Code: 'npt=2 fu=0.85889 ... ycum_K=0.9998 total K=0.9998 (0.2)'; 'npt=51 fu=1.00000 ... total K=0.9949'; 'npt=501 fu=1.00000 liq=0.00000 ... ycum_K=0.9950 total K=0.9950 (0.2) ... sat=True'.
Delta G along the increment: 'dn/dn_max=0.015: -0.000015', '0.02: +0.000028', '0.8: +0.018', '0.9999: -0.005694'.
Reproduction B (m1.py): Ag-Cu type eutectic, brute-force T_E 1019.4 K, Ag0.8Cu0.2 cooled to 1024 K, above the eutectic: 'npt=201 fu=1.0000 liquid=0.0000 ... ycum_Cu=0.9946 total Cu=0.9946 ... sat=True'.
Limits: at these W values it affects solvent-free melts. With 5-40% solvent the same NaCl-KCl phase 3 K below the liquidus was correct (m7.py). Ideal lenses are not affected above the solidus.
Impact: alkali halides, alloys and any congruent-minimum solid solution grown from its own melt.

2) compute_crystallization_path_window ignores the second composition of a solid solution with a miscibility gap. WRONG RESULT, MEDIUM. (m6.py)
Same Ag-Cu type system, Ag0.8Cu0.2, plus a solid that never saturates (to avoid the MN9 early return).
Exact: single-phase window 1089.5-1019.4 = 70 K, crystallised fraction at most 0.49, eutectic liquid x_Cu 0.367.
Code: 'coprecipitation_temperature_K=1049.46, path_primary_window_K=40.09, coprecipitating_phase=None, crystallized_liquid_fraction_before_coprecipitation=0.973, terminal_melt_fractions {'Ag': 0.715, 'Cu': 0.285}'.
The Euler steps jump between the two solid branches at the eutectic, and the code reports the last liquidus it reached. That single 64-step call took 200 s on the shared machine.

3) The same SublatticePartitionSpec gives different crystals through the new and the old API. WRONG RESULT / UNDOCUMENTED CONVENTION, MEDIUM. (m8.py)
SolidSolutionPhaseSpec balances elements and silently ignores liquid_component_map. Mapping both species to the solvent 'F' gave an identical result.
solve_equilibrium_crystal_partitioning exchanges one liquid formula unit per site. The Scheil function and the `sublattice=` option of the flux function call it.
With liquid endmembers La2O3/Nd2O3 (x 0.18/0.02) and equal site energies: 'SS API ... La 0.75', 'partition API La 0.8999'. Own derivation with mu(LaO1.5)=mu(La2O3)/2: 0.75.
So the partition, Scheil and `sublattice=` results are wrong for any endmember with more than one exchanged cation (La2O3, Al2O3, K2CO3 for K). No docstring says that endmembers must be written per cation.

4) Minor: crystals never dissolve on reheating, and non-monotonic temperature schedules are accepted without notice. (m5.py)
Schedule 1300->900->1300 K keeps 'cumulative_crystallized_fu 0.3507' at 1300 K, with driving force +0.222 eV. is_saturated=False is the only sign. The docstring mentions only that no crystal forms while undersaturated.

Checked and found correct:
- Ideal SiGe liquidus and solidus against my van Laar solution: about 4e-8 K, y to 1e-10.
- Minimum-melting regular solid solution against direct minimisation over y: liquidus 1e-6 K.
- Ag-Cu type liquidus and solid composition against a brute-force common tangent: within 0.35 K (grid limit).
- _minimize_sublattice_free_energy: 450 random 2-4 species cases with interactions up to 1 eV gave no wrong minimum against grid search plus polishing. 31 extreme cases left a large residual for trace species; none occurred for interactions up to 0.5 eV (3240 cases).
- Line-compound path window against the exact eutectic: 1e-6 K.
- Line-compound isothermal evaporation yield against the analytic value: 1e-11.

### Found by the verifier of flexfix (one agent, not cross-checked)

Scripts are in .

(1) wrong_result, predates 5ffb9e7 but inside F1/F2 scope: the Tc search reports 'stoner_instability_first' although a converged paramagnetic state with alpha_S < 1 exists. The ramp in run_flex counts every iterate that overshoots alpha >= 1 as a split. After max_ramp_splits=40 it refuses with 'flex_stoner_unstable', and the search turns this numerical failure into a physical verdict.
- Case: square lattice, U=8t, n=0.88, nk=8, default FLEX settings (m2.py, m4.py, m7.py).
- Default cold run_flex refuses at kT=0.14, 0.13, 0.125, 0.12 and 0.115 ('STONER frac=1.000 done=0.875' at 0.12). C++ and NumPy both refuse at 0.12.
- Own slow continuation (mixing 0.05, tol 1e-7) at the same temperatures: 'kT 0.12 True aS 0.97466 audit True resid 9.7e-08 lam 0.47690', 'kT 0.115 True aS 0.97754 lam 0.50023'.
- Search with target 0.48, kT 0.115-0.18: 'stoner_instability_first None (0.115, 0.1216) ()'. There are no warnings. The true crossing lambda=0.48 lies near kT=0.119, inside the reported 'Stoner' bracket. Target 0.49 gives the same wrong status; target 0.5 also, with hf_mode none and relative.
- Impact: realistic at strong coupling. The verdict names a magnetic instability that my converged solutions exclude. Retrying from the nearest converged temperature with smaller mixing, or a status such as 'ramp_failed', would avoid it.

(2) robustness: the Tc search does not report an unconverged gap (Arnoldi) solve.
- PairingInstabilityPoint.converged, added in this commit, covers only the normal state. The warning of run_flex_gap is discarded. The temperature sweep does have gap_converged.
- m3.py: gap_max_iter=8 or 6, all solves (kT, False, ...), result 'instability_found 0.09158' and '0.09231 warn ()' with all point flags True; reference 0.09166.
- With gap_max_iter=4 the result is 'stoner_instability_first' without a warning.
- With the default 40 iterations, all solves I logged on four one- and two-orbital cases converged, so the impact is small.

(3) misleading_verification: eigenvalue_at_solution from the final interpolation is always exactly the target. The formula is targ + (f_lo*|f_up| + f_up*|f_lo|)/denom with f_lo >= 0 >= f_up, so the added term is identically zero. No eigenvalue is evaluated there. In the case of flexfix-1 it prints 0.6, while the converged eigenvalue at that kT is 0.58974. The field looks like a confirmation of the root but cannot disagree with it.

(4) cosmetic: 'stable' and 'converged' have different meanings in the two APIs (m5.py).
- Unconverged point: sweep stable=True, converged=False; search stable=False, converged=False.
- Stoner-refused point: sweep converged=False; search converged=True.
Code that filters on these flags gives different results for the two routines.

(5) documentation: the CHANGELOG has no entry for these user-visible changes:
- the default min_bulk_weight changed from 0.5 to 0.55;
- sublattice_groups must now partition all orbitals, otherwise ValueError;
- the new argument initial_pin_shift, which is also missing from the docstring.

Checked and correct:
- FLEX+HF C++ vs NumPy, two orbitals, full and relative: differences <= 8.3e-10 at tol 1e-9.
- Three concurrent Python threads: bit-identical results.
- With hf_mode none, I found no case where a warm start hit max_iter and a cold run with the same settings converged (23 searches or fewer, limited by run time).

### Found by the verifier of MF (one agent, not cross-checked)

All run with my own scripts in .

(N1) crash, regression, realistic. A species with exactly zero moles crashes the partition solver and Scheil when omega != 0 (melt_growth.py:436-444 and the 1e-14 mask in _kkt_residual). The auditor stated the opposite. The zero is clipped to 1e-15, so y is about 1e-15*K/x_solute and exceeds the mask in a dilute flux. v20_zero.py, T=1200 K, B=0, omega=0.05 eV, equal site energies: single call `xA 0.02 new RuntimeError res 4.999e-02, pre-fix 4.04e-14`; Scheil `xA 0.1 new RuntimeError res 4.999e-02, pre-fix 3.72e-14`. For xA=0.5 or 0.1 a single call with equal site energies does not raise. The undoped end of a dopant series hits this.

(N2) wrong_result, new API simulate_flux_evaporation_and_cooling (melt_growth.py about 1990-2110). For a solid-solution target the solid is booked with the composition at the END of the sub-step, while the liquid is depleted with the composition at the START, so A and B atoms are not conserved. The docstring promises 'the exact crystallized increment'. v19_evap.py, start 12 K above the liquidus, reference = own RK4 fractional crystallisation (fu 1.53359, y_A 0.59072): `default n_substeps=4, 2 temperatures: fu 1.52365 reported cumulative y_A 0.57561 (err -0.0151); from liquid depletion 0.60117; A atoms solid+liquid 1.46105 vs 1.5 added`. With 11 temperatures: 1.49618 vs 1.5, err -0.0015. With 41: err -0.0004. If the first temperature is already below the liquidus, refining does not help: start 60 K below, n_substeps=64 gives 1.47247 vs 1.5, err -0.0123. No test checks solid-solution mass balance.

(N3) wrong_result, compute_crystallization_path_window with only one solid (melt_growth.py:1063-1072). It returns max_crystallized_fraction as the crystallised fraction and the STARTING melt as the terminal melt, without following any path. v21_peri.py, A from flux B, x_A=0.3: `code f 0.98 terminal {'A': 0.3, 'B': 0.7} T_end 500.0 | exact at 500 K: x_A 4.55e-04, crystallised fraction 0.2997`. Only 30 % of the melt can crystallise. The window itself (onset - t_min) is consistent. Moderate: a user who passes only the target phase gets an impossible yield.

(N4) robustness, low. solve_inverse_melt_feed_for_target_crystal still uses a damped fixed-point iteration for the liquid non-ideality, so the M1 type of oscillation remains there. v17_missed.py, T=1500 K, ideal crystal, target taken from a known melt: solute-solute L0=-0.6 eV (-4.6 kT) at solute fraction 1.0, and L0=-0.9 eV (-7.0 kT) at 0.6 and 1.0, give `RuntimeError: Inverse melt feed solver did not converge within 300 iterations (err=inf)`. L0 down to -0.4 eV, or solute fraction 0.3, recovers the known melt. It fails loudly, and such strong attraction between species sharing one site is unusual.

(N5) wrong_result, low. Scheil checks companion consumption and evaporation separately, not their sum. With 1.0 mol flux, companion consumption 0.8 and evaporation 0.8 it returns a melt with `'F': 0.0` and no error (v17_missed.py P5). Also, a nonzero first entry of the 'cumulative evaporated moles' schedule is ignored: F=5, A=B=0.7, schedule [3,3] leaves 6.4 mol, not 3.4.

Independent confirmation of what is fixed. M1: 0 of 429 binaries from -20 to +20 kT are worse than a fine grid, and 0 of 1200 random ternaries miss the global minimum. M4: successful Scheil runs match my RK4 to 6 digits, also with omega != 0, and F=0.99, 0.9999 and 1.0 run without an error. M2: line-compound path windows match the analytic eutectic binaries to 0.01 K when t_min_K is well below the eutectic. M5: Markov probabilities and domain lengths match a 120-digit transfer matrix for patch sizes 1-30.

### Found by the verifier of CD (one agent; items 1 and 2 were reproduced a second time with other systems, see MG-5a and MG-5b)

Scripts are in .

1. WRONG RESULT, silent (new API, line-compound branch). compute_crystallization_path_window misses the co-precipitating phase when the primary liquidus falls below t_min_K between two path grid points: `if tl_k is None: return` runs before competitors are tested in that interval, and the window is reported down to t_min_K. eut.py, same kind of melt as the repo test, exact eutectic 1161.94 K: x=0.25, t_min_K=900 exact 1057.51 K (K2CO3_s), code 1319.45 K, phase None. scan_peritectic_liquidus_by_control(follow_crystallization_path=True, t_min_K=900) returned the same 1319.4458, None. pathbug.py, ideal binary with exact eutectic 1047.0 K: 11 of 23 compositions wrong at t_min_K=900 (e.g. 778.3 K exact, 925.3 K returned) and 13 of 23 at 1000. Limit: it needs t_min_K raised; there were no errors at 500 (the default) or 700 in the systems I ran. The repo test uses only 500.

2. WRONG RESULT, solid-solution branch of the same function. The step loop can run out before co-precipitation and then returns phase None as if none occurred. The default step count is also coarse. sspath.py (n_scan=24, t_min_K=800) against my own integration (ssref.py: window 1017.1 K, Fl_s at 1025.0 K): n_path_steps=16 gives 721.4 K, None; 32 gives 753.8 K, None; 64 (default) gives 1095.2 K, Fl_s at 946.9 K, 78 K off; 128 gives 1012.7 K. Second melt: reference 728.7 K, 64 steps 751.9 K, 32 steps 416.5 K, None. A call takes about 45 s at 64 steps.

3. CRASH and slowdown in Scheil with a nonzero sublattice interaction. simulate_scheil_gulliver_crystallization raises RuntimeError when the preferred species is nearly used up. scheilcrash.py/scheilcrash2.py, k_B=4, 1200 K, feed 0.8/0.2: omega=-0.05 eV, f_s=0.8 (my reference y_B=2.5195e-03) gives 'residual=2.379e-08 eV > 1.000e-08 eV'; omega=+0.05, f_s=0.95 gives residual 1.022e-08; omega=-0.05, f_s=0.95 gives 2.393e-08. Cause: solve_equilibrium_crystal_partitioning now refuses some dilute inputs (dilute.py: 2 of 24, at x_B=1e-6), where 1602847 returned a value for all 24. Successful runs took 34.9 s (f_s=0.5) and 121 s (f_s=0.8), against under 0.1 s on 1602847 and 0.3-0.7 s with omega=0; timings are from a loaded machine. When it finishes, the new value is right (4.0766e-02 equals my reference; 1602847 gave 9.5214e-03). The repo test for terminal solidification uses only omega=0 with k=0.4.

4. Net loss of coverage from this commit: 6 of my mutants (overrides ignored, map counts non-target points, J sign, N_patch ignored, beta/2, fidelity AB only) are killed by the 1602847 tests and survive the new ones, although the old file passes unmodified on the new code. Restoring it costs nothing.

5. Self-consistency presented as independent: test_inverse_feed's 'independent chemical potential balance' calls the module's own excess_chemical_potentials_eV and chemical_potentials_eV.

6. Stale docs: docs/cross_verification_matrix.md (dfpt row) still lists Gibbs-Duhem and 1D Ising Markov checks, removed by this commit. docs/physics_validation.md line 195 still says 172 checks (older leftover).

7. By reading only, not run: the C++ guards for mixing, tol and divergence are not reached by the new test even with use_cpp=True, because the Python guard raises before dispatch.

## D. cluster_expansion (Python and C++)

### SF-1: LOOCV reads almost zero for saturated or high-leverage fits, because 1-H_ii is clamped at 1e-6

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cluster_expansion.py:1589 (_solve_ridge_with_analytic_loocv); consumed at :1779-1804 and in the certificate
- Claim: Clamping 1-H_ii at 1e-6 makes the reported LOOCV too small whenever leverage reaches 1. This covers saturated OLS, a structure that alone carries a species, and ridge with fewer structures than independent orbits at alpha <= about 1e-7. With alpha='auto' in that last regime I found underestimates of typically 2-3x and up to about 10x, not 'up to 2x'. LOOCV and the chosen alpha then also change with element reference shifts. For alpha >= 1e-5 the formula is exact. The fitted model itself is not made worse by the resulting alpha choice; the wrong item is the reported quality number.
- Evidence: Own refits by stacked least squares, with my own chemical subspace. v1b.py: ternary fcc, 19 orbits, random 40-member subsets, alpha='auto', package/explicit LOOCV ratio:
'n_train 12: min 0.136 median 0.3220 ... fraction <0.9: 1.00; shift changes LOOCV >1% in 1.00, max 6.339'
'n_train 14: min 0.103 median 0.4852; fraction <0.9: 0.85'
'n_train 16: median 0.6025; fraction <0.9: 0.68'.
v1b.py: 'saturated OLS n_train=n_orb 5 LOOCV 2.32e-06 ... holdout 11.87 dof 0'.
v1_loocv.py: single-Mg set 'pkg LOOCV 2.219 refits(min-norm) 60.311 [Mg one -301, rest 2.265]'.
Control: for alpha >= 1e-5, and for weighted fits (5.2218 vs 5.2218), package and refits agree.
v1c.py: true test RMSE at the package-chosen alpha versus the alpha exact LOOCV would choose: n=12 29.5 vs 30.1 meV, n=15 25.1 vs 27.3, n=18 19.0 vs 19.6.
- Impact: High for the certificate, low for the ECIs. Fewer structures than orbits with auto ridge is the default use case, and there the headline LOOCV is usually wrong. residual_dof=0 is still reported. For the lone-species case the honest answer is 'undefined'.

### SF-2: Orbit labels are not unique, so ECIs assigned by label go silently to only one of several inequivalent orbits

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:660, :706-709 (labels); :1293 (from_orbit_eci); :1439-1453 (from_sublattice_defect_energies); :1265 (to_dict)
- Claim: As stated. A string label can stand for several inequivalent orbits. from_orbit_eci and from_sublattice_defect_energies assign the value to the last one and leave the others at zero without a message. Integer orbit indices, positional arrays and fitting are not affected. The tuple selector raises correctly.
- Evidence: v2_labels_def_strain.py, SrTiO3 with O/Va: orbits 3 (m=6) and 4 (m=3) both print 'pair:3.905A:O1[phi1]-O1[phi1]'. With that label set to 0.4 eV, in a 4x4x4 cell:
'pair through Ti (z): 0.4000', 'pair not through Ti (x): 8.0e-15'.
Tuple key: 'matched 2 pair orbits (expected 1): [3, 4]'.
to_dict to from_orbit_eci round trip: '[0.0, 0.1, 0.2, 0.3, 0.4] -> [0. 0.1 0.2 0. 0.4]'.
Unique labels: fcc triplets to 5.8 A '12 orbits, 4 unique'; bcc triplets to 4.1 A '4, 2'; fcc pairs to 8.6 A '10, 9'; bcc pairs '11, 10'.
- Impact: High for anyone keying by label, which is a documented input, or rebuilding a model from to_dict output. Triplet tables are hit almost always. Pairs are hit in perovskites at the second O-O shell and in fcc/bcc at larger cutoffs.

### SF-3: With coordinate noise of 1e-4 to 1e-3 A, the discovered operations are not a group and orbits overlap

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:225-325 (_discover_decorated_space_group), :570-600 (_orbit_group)
- Claim: As stated, but the window is narrow. It needs site noise of about 1e-4 to 1e-3 A per component, comparable to symprec_angstrom=1e-3. Below it the full group is found. Above it the result was a valid but smaller group in all perovskite and rocksalt draws. Inside the window clusters are counted in two orbits, multiplicities are wrong, and directly assigned interactions are double-counted, with no warning.
- Evidence: Own closure and overlap audit (v3_noise.py, 25 random noise draws per level):
perovskite: noise 1e-4 A '0/25'; 2e-4 A 'not a group 20/25; duplicated clusters across orbits 9/25', e.g. 16 ops with multiplicities [1,3,9,7,5,5,3] against ideal [1,3,12,6,3]; 3e-4 A '22/25; 17/25'; 1e-3 A and above '0/25'.
hcp: 3e-4 A '9/25; 8/25'. Rocksalt conventional cell: 2e-4 A '25/25; 14/25'.
Defect model on one noisy perovskite (14 ops): 'single costs (input 2.0) [1.98333, 1.98333, 2.03333]', 'NN pair interaction histogram (input 0.1) {0.3: 4, 0.1: 8, 0.2: 12}'.
Ideal cells: closed groups, no overlap.
- Impact: Moderate. It needs a primitive cell from an unsymmetrised relaxation. For fits it adds collinear, spurious orbits; for direct ECI or defect models the energies are wrong by a multiple of the pair interaction. Symmetrised or CIF-generated cells are fine.

### SF-4: LASSO coordinate descent stops after 1500 sweeps without converging and says nothing

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:1595-1649 (max_iter=1500, no convergence flag), called at :1814-1848
- Claim: The loop stops after 1500 sweeps and reports nothing, as stated. The finding understates one point: alpha='auto' is not safe. In dilute sets the auto choice falls at 1e-6 to 5e-6. In 3 of 6 random dilute problems the unconverged result had a holdout error 4 to 12 times that of the converged LASSO, with ECI errors of 70-160 meV.
- Evidence: Own covariance descent finished by an exact active-set solve, KKT/alpha about 1e-11. v4_lasso.py, ternary fcc, 19 orbits, rank 19, 34 structures, solute 0.05-0.4, 2 meV noise:
'alpha 1e-06: KKT/alpha pkg 2.12e+01 conv 1.5e-10 (sweeps 5600); max|dECI| 166.020 meV; holdout pkg 26.37 conv 3.17'
'alpha auto (4.6e-06): KKT/alpha pkg 5.19e+00; max|dECI| 112.562 meV; holdout pkg 17.51 conv 2.01'.
v4b.py, auto alpha, five more seeds: holdout pkg/converged 4.16/3.27, 32.87/2.75, 3.07/2.88, 35.24/8.81, 2.12/2.09.
With warnings set to 'error' nothing was raised. For solute 0.05-0.6 or wider, the ECI error was below 0.1 meV.
- Impact: Moderate to high for LASSO on dilute multicomponent alloy sets, including default settings. Wide composition ranges converge. A holdout set would reveal it; the CV value (about 7 meV against a 33 meV holdout) does not.

### SF-5: unidentified_orbit_indices misses most undetermined orbits, and condition_number stays finite when the fit is underdetermined

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cluster_expansion.py:1743-1754
- Claim: As stated. The 0.95 threshold leaves unflagged any orbit whose squared null-space share is below 5 %, although its ECI is not determined by the data. condition_number is finite when n_train < n_orbits and the training rows are independent; it is inf only when rank < min(n_train, n_orbits). The code comment gives a different threshold (0.5). When only a few structures are missing, most orbits can go unflagged; when many are missing, nearly all are flagged.
- Evidence: v5_ident.py, quaternary fcc, 22 orbits, noise-free planted ECIs, own SVD null space:
'n_train 21: rank 19 cond inf dof 2 flagged 13 truly undetermined 22 unflagged 9; worst unflagged orbit 1 singlet:A[phi1] fit 132.84 true 100.00 meV'
'n_train 18: rank 18 cond 139.7 dof 0 flagged 15 truly undetermined 22 unflagged 7; worst unflagged orbit 3 singlet:A[phi3] fit 69.17 true 30.00 meV'
'n_train 11: rank 11 cond 11.9 dof 0 flagged 22'.
- Impact: Moderate. The list looks like a complete answer to 'which ECIs can I trust', and it is not. Rank, num_orbits and residual_dof are correct and show the deficiency to a careful reader.

### SF-6: Sharing one sublattice label between inequivalent sites gives wrong isolated-defect energies

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:1471-1501 (pair_shift_per_site averaged per label in from_sublattice_defect_energies)
- Claim: As stated. When one user-supplied label covers symmetry-inequivalent sites with different pair coordination, the averaged background makes every isolated-defect energy wrong, contrary to the docstring ('costs exactly E_f'). With automatic labels, or distinct labels per Wyckoff orbit, the result is exact.
- Evidence: v2_labels_def_strain.py, own layered tetragonal cell (a=3.9, c=13, in-plane O1/O2, apical O3/O4), V=0.4 eV on both pair orbits, 4x4x1 cell:
"labels {'O': 'O'} ... isolated vacancy cost (input 2.0): {'O1': 1.6, 'O2': 1.6, 'O3': 2.4, 'O4': 2.4}"
"labels None sublattices ('O1', 'O3') ... {'O1': 2.0, 'O2': 2.0, 'O3': 2.0, 'O4': 2.0}".
Code: pair_shift_per_site is divided by the number of sites with the label and then used for every singlet orbit with that label.
- Impact: Moderate. It needs explicit element-level labels together with nonzero pair interactions. The error scales with the difference in total pair interaction per site and can invert the site preference (0.8 eV here).

### SF-7: For LASSO the chemical-potential subspace is penalised, contrary to the 'strictly unpenalized' statement

- Status: **confirmed**, documentation
- Location: src/equipoise/cluster_expansion.py:1652-1669 (_fit_lasso_with_chem_proj); docstring at :1688-1691
- Claim: As stated. Only y is residualised against composition; the design matrix is not, so later changes along the composition directions are penalised. The fit_cluster_expansion docstring says the subspace is 'left strictly unpenalized', which is true for ridge and not for LASSO. Invariance to element reference shifts does hold. The helper's own docstring describes the code correctly.
- Evidence: v4_lasso.py, own joint minimiser (composition columns projected out of both X and y), dilute set:
'alpha 1e-04: holdout pkg 29.28 joint 16.68; train pkg 8.80 joint 7.11; chem-gradient pkg 9.05e-05 joint 1.5e-15'. The package itself is converged on its own objective here (max|dECI| 0.000).
Wide composition set, alpha 1e-4: 'holdout pkg 14.60 joint 14.12; chem-gradient pkg 1.12e-04'.
At alpha <= 1e-5 the converged two-step and joint holdouts are similar: 3.17/3.12, 2.01/2.62, 2.90/2.14 meV.
- Impact: Low to moderate. It is a different, more strongly shrunk estimator than documented. It is visible for alpha >= 1e-4 on asymmetric compositions and small at auto-chosen alpha.

### SF-8: Lattice-strain check depends on the supercell basis and rejects modestly strained structures in skewed cells

- Status: **partly confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:916-922 (build_supercell_mapping), :796-803 (encode_structure)
- Claim: Only encode_structure (:796-803) depends on the supercell basis: it measures A' A_ref^-1 - I. The check at :916-922 is taken in the primitive-lattice basis, so it does not depend on the supercell vectors. That measure still differs from the Cartesian strain by a factor of 0.46 to 1.22 for fcc and bcc. The encode check also over-rejects well-reduced but elongated cells, because the measure grows with aspect ratio.
- Evidence: v8_strain.py, 3 % tetragonal strain, P=[[1,0,0],[3,1,0],[0,0,4]]: 'mapping-measure 0.023 encode-measure 0.360 | mapping ok | encode: Structure lattice strain 0.3600 exceeds'. The check in build_supercell_mapping gives 0.023 for every P; only encode_structure varies.
v8c.py, 120 random fcc enumeration supercells of 2-8 atoms through compute_correlation_vector:
"fcc tetragonal 3% HNF {'ok': 42, 'Structure lattice strain': 78}"
"fcc tetragonal 3% reduced {'ok': 70, 'Structure lattice strain': 50}"
"bcc tetragonal 3% HNF {'ok': 111, ...: 9}"; "isotropic 5% ... {'ok': 120}".
No silently wrong correlation vector in 1920 cases.
- Impact: Higher than reported: moderate. At 3 % tetragonal strain, 65 % of Hermite-form and 42 % of reduced fcc enumeration cells are rejected, and such cells are the standard CE training set. It always fails with a ValueError, and raising lattice_strain_tol gets past the strain check.

### SF-9: Certificate and docstring details that do not match the code: LASSO 'LOOCV', LASSO objective, correlation range

- Status: **confirmed**, documentation
- Location: src/equipoise/cluster_expansion.py:1815-1831 and :1181 (loocv field); :1606 and :1609 (objective); :1093 (range)
- Claim: As stated: (a) for LASSO with n_train > 8 the loocv field holds an 8-fold CV error; (b) sample weights are normalised by their sum, unlike the documented 1/(2N) objective; (c) correlations are bounded by 1 only for binary sublattices. The module header does mention 'K-fold / LOO' for LASSO, but the certificate field does not say which was used.
- Evidence: v9.py:
(a) 'alpha 1e-05 certificate 5.569385270866597 own 8-fold 5.569385270866587 own LOO 5.252153275605946'; at 1e-4 '6.8936 / 6.8936 / 6.5920'.
(b) 'weight 10 KKT resid documented 1/(2N) form /alpha 27.65866685416021 normalised by sum w form 2.0852870211834906e-09'.
(c) ternary fcc, pure species: 'pure species 1 [1. 0. -1.4142 0. 0. 2.]', so values exceed 1.
- Impact: Low. The CV and LOO values differed by about 5 % here. The weight and range statements matter only when transferring alpha between codes or when bounding ternary correlations.

### MC-1: Warren-Cowley SRO in the MC result is one final snapshot, not a thermal average

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:2986 (C++ wrapper) and :3360 (Python body); docstrings :36-41 and :2223
- Claim: Both backends report the Warren-Cowley parameters of the last configuration only, with no thermal average, no error bar and no label. The value is an unbiased single sample. Its scatter does not shrink with run length, only with cell size.
- Evidence: v1_sro.py. Own canonical enumeration of C(16,8) states on a 4x4 torus (J=+0.02 eV, 900 K): "own exact alpha1 = -0.4059".
MC, 40 seeds each:
"400 alpha mean -0.375 std 0.276 min -1.000 max 0.000; via mean E: mean -0.4049 std 0.0283; equals final snapshot 40/40"
"40000 alpha mean -0.356 std 0.218 min -1.000 max 0.000; via mean E: mean -0.4057 std 0.0026; equals final snapshot 40/40"
Python backend: reported Au-Cu -0.625, final configuration -0.625, mean-energy route -0.400.
"16x16: snapshot mean/std -0.2969 0.0471 mean-E route -0.2911 0.0036".
Code at :2986 and :3360 passes only the final occupancy. The docstrings say "Thermodynamic averages" and "alpha_n(T)".
- Impact: High for small cells (scatter 0.2-0.3 on a true -0.41). Moderate for a few hundred sites (0.047 on -0.29). Workaround: average compute_warren_cowley_sro over many final structures or seeds.

### MC-2: chemical_potentials_eV is silently ignored for a precompiled Hamiltonian and for unmatched species keys

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:3059-3060 (run_configurational_mc), :3424-3425 (exact_configurational_thermodynamics), :2015-2018 (key lookup)
- Claim: As stated. mu works when passed to compile_supercell_hamiltonian or together with a ClusterExpansionModel. It is dropped silently when passed to run_configurational_mc or exact_configurational_thermodynamics with a compiled Hamiltonian, in both backends, and for any key that does not exactly match an allowed species.
- Evidence: v2_mu.py, zero-ECI binary at 800 K, analytic c=1/(1+exp(-mu/kT)), Python warnings turned into errors:
"mu -0.2 analytic 0.0521 model 0.0528 ham 0.4974 ham py 0.5061 exact(ham) 0.5 exact(model) 0.0521 ham compiled w/ mu 0.0528"
"mu 0.2 analytic 0.9479 model 0.9472 ham 0.4974 ham py 0.5061 exact(ham) 0.5 exact(model) 0.9479 ham compiled w/ mu 0.9472"
With an uncompiled model and mu=+0.2, the keys 'Au3+', 'au', 'AU', ' Au' and 'Xx' all give 0.4974. species_counts accepts 'Cu2+'/'Au3+' in the same package. Nothing in either docstring says mu is ignored for a compiled Hamiltonian. The tests only use the working route (mu passed to compile_supercell_hamiltonian).
- Impact: High. A mu sweep over one compiled Hamiltonian gives the mu=0 composition at every point, and the exact reference agrees with the wrong answer.

### MC-3: Feasible species_counts are rejected as "Infeasible" for partially overlapping sublattice domains

- Status: **confirmed**, crash
- Location: src/equipoise/cluster_expansion.py:2351-2374 (build_random_supercell_configuration), called from run_configurational_mc
- Claim: Greedy placement without look-ahead raises "Infeasible species_counts" for feasible compositions when two sublattices overlap only partly, so each has a species the other lacks. Identical and nested domains are fine. The comment about preferring the most constrained species is not implemented.
- Evidence: v3_fill.py, 200 seeds. Feasibility was checked by my own split search:
"Li(Li,Ni)/TM(Ni,Mn) 4 {'Li': 60, 'Ni': 36, 'Mn': 32} feasible split on A: {'Li': 60, 'Ni': 4, 'Mn': 0} failures 200/200 Infeasible species_counts ..."
"Li,Va/O,Va 4 {'Li': 60, 'O': 62, 'Va': 6} ... failures 145/200"
"Li,Va/O,Va 2 {'Li': 7, 'O': 7, 'Va': 2} ... failures 100/200"
"run_configurational_mc failures 20 /20"
No failures (0/200) for identical domains or nested ones such as (La,Pr,Ba)/(La,Ba). sublattice_species_counts works as a workaround. The docstring does say "greedy", but the error text says "Infeasible".
- Impact: Moderate to high. Layered-oxide antisite and Li/O vacancy cells fail for most or all seeds. The error is loud, and sublattice_species_counts or an explicit initial occupancy avoids it.

### MC-4: energy_tau_int_sweeps is in units of samples, not sweeps

- Status: **confirmed**, wrong_result
- Location: cpp/cluster_expansion_eigen.hpp:763 (ce_madras_sokal_tau_int on the thinned series); src/equipoise/cluster_expansion.py:2999
- Claim: The C++ field energy_tau_int_sweeps is in units of recorded samples. It is too small by sample_interval_sweeps, a factor 2 at defaults. A zero-variance series returns 0.5 instead of undefined.
- Evidence: v4_tau.py, 16x16 Ising at 1.03 Tc. The reference needs no autocorrelation code: tau = Var(run mean)*N/(2 var) over 160 seeds: "tau from spread of run means (sweeps): 23.6 +- 2.7".
"interval 1 reported tau 21.68 +- 1.21 x interval 21.7"
"interval 2 reported tau 10.88 +- 0.58 x interval 21.8"
"interval 10 reported tau 2.34 +- 0.10 x interval 23.4"
"frozen seed 1 E/J -1.7500000000000142 tau 0.5 SEM 0.0"
Python backend: None. The field of the same name in classical_mc.py is computed on a series recorded every sweep, so it is in sweeps there. This confirms a unit slip rather than a convention.
- Impact: Moderate. It is a diagnostic only: nothing in the package uses it and the reported SEMs are unaffected. A user planning run length from it is misled by the interval factor.

### MC-5: Reported standard errors are far too small for slow order parameters, with no convergence flag; C_V has no error bar

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:3329-3357; cpp/cluster_expansion_eigen.hpp:708-730 and 755-778
- Claim: Default-length runs can report occupancy SEMs far below the true scatter, and nothing warns of it. This happens for symmetry-related domain states and for runs trapped well below T_c. For the B2 alloy at T >= 0.95 T_c with tempering the errors were honest within about 16%. C_V has no error bar and is 4-5% low near T_c at defaults. The sister module classical_mc.py does warn when the run is shorter than 20 tau.
- Evidence: v11_ising.py, 16x16 Ising, defaults, 200 seeds, own Kaufman reference (checked against 4x4 brute force): "T/Tc 1.00 ... C ex 1.4987 mc 1.4436 z -3.58 | E spread/rmsSEM 1.35 | occ spread/rmsSEM 3.61 frac>3sig 0.49"; "T/Tc 1.03 ... C ex 1.5430 mc 1.4718 z -4.99".
v5_sem.py, B2 alloy, 432 atoms, 80 seeds, defaults: "T/Tc 0.60 occ long 0.983 mean 0.931 spread 0.1656 medSEM 0.0017 spread/rmsSEM 3.27 frac>3sig 0.12 min 0.017". Without tempering: "mean 0.718 spread 0.4331 medSEM 0.0017 ... frac>3sig 0.33".
At T/Tc 0.95-1.60 with tempering the ratio is 0.94-1.16.
Long runs (v14_ising2.py): E ratio 0.88-0.97, occupancy 1.12-1.19.
- Impact: Realistic below the ordering temperature: one default run can report 0.02 or 0.98 with +-0.002. Partly a general limit of MC, but a tau-based or start-dependence warning is missing.

### MC-6: audit_canonical_swap_detailed_balance cannot detect a broken sampler or a non-ergodic chain

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cluster_expansion.py:3593-3706; used at cross_check.py:4712-4721 and 5199 (declared "analytic") and tests/test_cluster_expansion.py:236
- Claim: The audit rebuilds its own proposal and Metropolis matrix from total energies, so its residual is about zero by construction. It cannot see a wrong delta-energy kernel, a missing channel or a reducible chain. The z-tests of MC against enumeration in the same suite are genuine.
- Evidence: v6_audit.py. Own exact c_A(S0) = 0.9887. The kernel was replaced and the audit rerun; the list is [row, detailed balance, stationarity]:
"ok ['0.0e+00', '1.7e-21', '1.1e-16'] sampled 0.9903"
"zero ['0.0e+00', '1.7e-21', '1.1e-16'] sampled 0.4933"
"flip sign [same] sampled 0.0107"
"factor 2 [same] sampled 1.0000"
I also cut _canonical_swap_channels to one of three channels in a ternary cell: "db 0.0e+00 stat 0.0e+00 classes [3, 3, 3, 3]". The audit passes although the chain is split into four classes.
cross_check.py folds this residual into a check declared "analytic" (:5199), whose reference text names "Markov detailed balance".
- Impact: No wrong physics: my runs show the kernels are right. The stated detailed-balance guarantee gives no protection against regressions and breaks the repo rule that a property enforced by construction is not a test.

### MC-7: Canonical swaps are non-ergodic when sublattice domains form a cycle (AB, BC, CA)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:2378-2428 (_canonical_swap_channels); consumers :3231-3269 and cpp/cluster_expansion_eigen.hpp:370-405
- Claim: As stated. With pair swaps only, cyclic partial overlap of three or more sublattice domains makes the canonical chain reducible. The composition of each sublattice stays at its random start value, with SEM 0 and no warning.
- Evidence: v6_audit.py, connected classes of the module's own transition matrix: "[('Li','Va'),('Li','Mn'),('Mn','Va')] states 10 classes [8, 1, 1]"; "[('A','B','C'),('C','D'),('A','D')] states 8 classes [4, 4]". Ergodic (one class): (Li,Va)/(O,Va), (La,Pr,Ba)/(La,Ba), (Li,Ni)/(Ni,Mn).
v7_misc.py, (4,4,4) cell, own combinatorial sum: "exact c_Li(S0) T 900.0 0.3725", "T 5000.0 0.4766".
MC: seed 0 gives 0.5312, seed 3 gives 0.4844, seed 5 gives 0.4219. Each is the same at 900 K and 5000 K, with SEM 0.0 and acceptance about 0.25. Seeds 1, 2 and 4 stop with the MC-3 error.
- Impact: Low in practice: it needs an unusual domain pattern and is close to contrived. When it occurs the partitioning is meaningless. A connectivity check that raises would be enough.

### MC-8: Semi-grand-canonical "mean energy" and "Helmholtz free energy" contain -mu*N but are not labelled so

- Status: **confirmed**, documentation
- Location: src/equipoise/cluster_expansion.py:2223-2235 (result fields), :36 ("internal energy"), :2742 ("Helmholtz free energy F(T)"), :2015-2018
- Claim: In the semi-grand-canonical ensemble mean_energy, lowest_energy and free_energy per primitive cell are E - sum mu N and the grand potential. The numbers are right. The result fields and docstrings do not say so, and only the compile step hints at it.
- Evidence: v7_misc.py, zero-ECI alloy, mu_Au = 0.2 eV, 800 K:
"SGC zero-ECI: mean_E -0.18947 -mu c -0.18958 F -0.20343 -kT ln(1+e^mu) -0.20369 -TS -0.01411 lowest -0.2000 []"
The true cluster-expansion energy is 0 and the true F is -0.01411. The reported free energy equals the grand potential. The empty list means that no key of to_dict() mentions mu. Only the compile_supercell_hamiltonian docstring says that -sum mu N is folded into the tables. The result class and module docstring call the values internal energy and Helmholtz free energy.
- Impact: Moderate. Plotting energy against composition from a mu sweep is off by mu*c unless the user adds it back. C_V is affected in the same way, because it is the fluctuation of E - mu N.

### MC-9: Canonical runs without a composition silently mean different things in the MC and in the "exact" reference

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:3080-3090, :3451-3466; build_random_supercell_configuration :2371-2375
- Claim: As stated, plus one more case: species_counts with allow_inter_sublattice_swaps=False samples one random sublattice split per seed, again without a warning.
- Evidence: v7_misc.py:
"exact canonical no counts states: 512 MC c_Au: [0.625, 0.4375, 0.4375, 0.3125, 0.6875, 0.4375]"
Same Hamiltonian and same sublattice_species_counts (1 A + 1 B on each of two sublattices):
"exact 4 {'A': 0.5, 'B': 0.5} MC default {'A': 0.9905, 'B': 0.0095} MC inter=False {'A': 0.5, 'B': 0.5}"
Added case, species_counts with allow_inter_sublattice_swaps=False: "c_A(S0) by seed: [0.578125, 0.4375, 0.5, 0.484375, 0.484375]". The sublattice split is random by seed and then frozen.
- Impact: Low to moderate. It needs a forgotten argument or a comparison of the two functions with sublattice_species_counts, which then disagree silently (0.50 against 0.99).

### MC-10: audit_canonical_swap_detailed_balance fails with ZeroDivisionError for allow_inter_sublattice_swaps=False

- Status: **confirmed**, crash
- Location: src/equipoise/cluster_expansion.py:3650-3676
- Claim: As stated. The option fails when atoms can redistribute between sublattices, so that some enumerated state leaves a sublattice without one of the channel species. It works when the sublattice compositions are fixed by the global counts.
- Evidence: v6_audit.py, two (A,B) sublattices, cell (2,1,1), counts A=2, B=2: "inter=False: ZeroDivisionError float division by zero".
Control with (Li,Va)/(O,Va), where no atom can change sublattice: "inter=False, no transferable species: 0.0", so the option works there.
Cause at :3665-3676: list_a or list_b is empty for states whose sublattice lacks a channel species, because the states are enumerated from global counts and the channels come from states[0] only.
- Impact: Low. It affects an audit helper with a non-default option, and it fails loudly.

### SRO-1: Warren-Cowley alpha is normalised by the global concentration, so a fully random alloy with two or more sublattices gets alpha of -1, +1 or -3 instead of 0

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:2106-2218 (conc at 2135-2138, use at 2203-2208)
- Claim: The code implements 1-P/c_B with c_B averaged over all active sites, as the formula is written. The docstring's reading (0 = random, <0 = A-B attraction) holds only when all active sites form one sublattice. For two or more sublattices a random alloy gives large non-zero alpha.
- Evidence: Own periodic neighbour list, two references: global c_B (the module's) and site fraction of B on the neighbour's sublattice. 30 random configurations each (v1_sro.py).
Rocksalt, 128 sites: 'r=2.1 Mg-F: module -0.9896 own-global-c -0.9896 own-sublattice-ref +0.0052 +- 0.0078'; 'r=2.97 Mg-Ni: module -1.0743 ... own-sublattice-ref -0.0372'.
Perovskite (La,Sr)Ni(O,Va)3, 256 sites: 'r=2.758 Sr-Va: module -0.2722 ... +0.0458 +- 0.0238'; 'r=3.9 La-Sr: module -3.1037 ... -0.0259 +- 0.0104'.
One sublattice is right: L1_2 -1/3, +1; L1_0 -1/3, +1; B2 -1, +1. Coordination numbers 6/12 match.
- Impact: High for any coupled cation+anion or oxygen-vacancy model, the module's advertised use: a random arrangement is reported as strong ordering or dopant-vacancy attraction. Single-sublattice alloys are unaffected.

### SRO-2: SRO in ConfigurationalTemperaturePoint comes from the final configuration only, although the class docstring says 'Thermodynamic averages', and it has no error bar

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:2222-2233 (docstring and field), 2982 (C++ backend), 3359 (Python backend)
- Claim: warren_cowley_shells is the SRO of the last configuration at each temperature. The class docstring says 'Thermodynamic averages', and the module header lists alpha(T) beside true averages. The value is unbiased but does not converge with run length, and nothing says so. The same key from exact_configurational_thermodynamics is a real thermal average.
- Evidence: v2_snap.py, 4x4 square lattice, 8 O + 8 F, J=0.02 eV, own enumeration of 12870 states: alpha(O-F) = -0.7834, -0.3475, -0.2218 at 600/1000/1500 K, one-snapshot spread 0.281, 0.255, 0.200.
MC, 60 seeds:
'nprod 400 cpp mean [-0.821 -0.325 -0.196] std over seeds [0.257 0.279 0.187]'
'nprod 8000 cpp mean [-0.685 -0.31 -0.308] std over seeds [0.313 0.243 0.268] first [[-0.25, -1.0, -1.0], ...] == final snapshot True'.
Twenty times more sweeps leaves the scatter equal to the full thermal spread. SRO entries hold only shell_index, distance_angstrom, directed_pair_count, warren_cowley_alpha: no error or single-snapshot flag.
- Impact: High for anyone quoting alpha(T). Scatter is 0.2-0.3 absolute on 16 sites and should shrink roughly as 1/sqrt(N) for larger cells. Averaging over seeds, or over final structures, works around it.

### TI-1: Thermodynamic integration returns F and S with no quadrature check, warning or error bar; default temperatures give 5-12 meV/cell errors and a spurious or negative entropy when the ordering temperature is above the grid

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:2731-2794; default temperatures_K=(300,600,1000,1500) at 3024; docstring 3044-3046
- Claim: As stated. The formula, the beta=0 anchor and the Hermite rule are correct. The defect is that an unresolved first panel (beta=0 to the highest T) gives a silent F and S error, including negative entropy, with no warning, error estimate or suggested high-T points.
- Evidence: Reference: my own 8x8 canonical (N=32) Ising transfer matrix with composition projection (ln count at beta=0 42.0523 = ln C(64,32)).
v3_ti.py, default temperatures, 6 seeds:
'Tc=2000 J=76.0meV T=1500: ... dF=-11.04(0.46) meV S_TI=+0.1276(0.0021) S_ex=0.0408'
'Tc=3000 J=113.9meV T=1500: ... dF=+12.97(0.73) meV S_TI=-0.0884(0.0056) S_ex=0.0116'.
U is correct within errors.
v12.py, exact U and C fed in: default grid still gives dF=-11.36 and +12.50 meV; a grid up to 20000 K gives |dF|<=0.03 meV, so it is pure quadrature error.
Tc=1000 K: |dF|<=0.54 meV.
Single T=300 K call: F -0.06493 vs exact -0.07623, S=-0.4264.
fcc AB (T_ord about 1200 K): dF 0.7-2.2 meV.
- Impact: High when the ordering temperature exceeds the highest grid temperature (|J| above about 0.06 eV on a square lattice with defaults) or for a single-temperature call. About 0.5 meV or less when Tc lies inside the default grid.

### DEF-1: Dilute equilibrium multiplies the formation energy by the number of symmetry-inequivalent site types that share a sublattice label

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:3816-3819 (_extract_isolated_defect_energies_from_ce, order==1 branch)
- Claim: As stated: E_f is summed over the symmetry-distinct singlet orbits sharing a label, so it is multiplied by their number.
- Evidence: v5_def.py, Ruddlesden-Popper-like cell (2 planar + 2 apical O), E_f=1.0 eV. True energies are total-energy differences for one defect in a 3x3x1 supercell:
"labels {'O': 'O', 'Ni': 'Ni'} sublattices ('O',) singlet orbits [2, 2] true E {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0} dilute Ef {'O': 2.0} delta 3.330455388269087e-10 exact 3.649873756783965e-05"
"labels None sublattices ('O1', 'O2') ... dilute Ef {'O1': 1.0, 'O2': 1.0} delta 3.649873756783966e-05".
With automatic labels, sites that are all named 'O' split into ('O', 'O_sl3') and are fine.
- Impact: High when triggered: vacancy content is 10^5 too low at 1000 K here. It needs an explicit label spanning inequivalent sites. The API accepts an element-keyed label map, so {'O':'O'} for a layered oxide is a natural call. The model and its Monte Carlo energies stay correct.

### DEF-2: Isolated-defect energies ignore triplet ECIs, so evaluate_dilute_defect_equilibrium is wrong for any model with 3-body terms

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:3810-3827
- Claim: As stated. Orbits of order 3 are skipped although the docstring promises 'exact isolated single-defect formation energies'. The missing term is delta_s*s_host^2*J per triplet containing the site, i.e. 2*3*m*J for one site per cell. Models from build_defect_lattice_gas_ce carry no triplet ECIs.
- Evidence: v5_def.py, simple cubic O/Va, singlet J=0.3 eV, one triplet orbit (multiplicity 8), true energy from a 4x4x4 supercell with one defect:
"Jt 0.0 true {0: 0.6} extracted {'X': 0.6}"
"Jt 0.002 true {0: 0.696} extracted {'X': 0.6} f 0.0009456 f(true E) 0.00031058 analytic 2*J1+2*3*m*Jt 0.696".
My analytic value equals the supercell difference. No warning or error was raised.
- Impact: Moderate: only for fitted or hand-made binary models with triplet_cutoff_angstrom>0 passed to evaluate_dilute_defect_equilibrium. A 2 meV triplet ECI already shifts E_f by 0.1 eV, a factor 3 in concentration at 1000 K.

### DEF-3: build_defect_lattice_gas_ce does not give 'exactly E_f' per isolated defect when a label covers inequivalent sites and pair interactions are present

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:1352-1510 (pair_shift_per_site averaged over the label), wrapper at 3712-3734
- Claim: As stated: the one-body correction is averaged over the label, so isolated-defect energies are wrong when label-mates have different numbers of interacting neighbours. The site-weighted mean stays E_f. It is exact when the sites of a label have equal pair backgrounds.
- Evidence: v5_def.py, same cell labelled 'O' for all oxygens, E_f=1.0 eV, V=+0.2 eV on the 2.722 A planar-planar orbit:
"V=+0.2 on 3 true single-defect E per prim site {1: 0.8, 2: 0.8, 3: 1.2, 4: 1.2} extracted {'O': 2.2}" (docstring: exactly 1.0 each).
Pair orbit 4, where both site types have the same number of partners: all four sites 1.0.
Automatic labels, E_f 1.0/0.7: true {1: 1.0, 2: 1.0, 3: 0.7, 4: 0.7}, extracted the same, for both pair orbits.
- Impact: Moderate. Needs a coarse explicit label plus a pair interaction acting on only some of its sites. It then creates a false site preference (0.4 eV here) that drives the Monte Carlo occupancies.

### SRO-3: With the default supercell (4,4,1) and default 4.5 A cutoff, periodic self-images are counted as neighbours and bias alpha

- Status: **partly confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:2149-2163 (mask only removes d<=1e-7); defaults at 3020 and 3035
- Claim: The number is the correct alpha of the periodic (4,4,1) crystal, so no formula is wrong. What is missing is a warning when a cell edge is shorter than the SRO cutoff. The default one-cell-thick supercell with the 4.5 A default cutoff triggers this for any crystal with c<4.5 A, and a non-interacting alloy then shows +0.29.
- Evidence: v2_snap.py, cubic a=3.9 A, one active site per cell, zero ECIs, default supercell_dims and sro_cutoff, 60 seeds:
'SRO-3 default (4,4,1), a=3.9, zero ECI alpha1 La-Sr mean 0.2917 +- 0.0124 ... analytic 1-(4/6)(8/15)/.5 = 0.2889 -1/15 -0.0667'.
The cause is confirmed: of the 6 first neighbours, 2 are the atom's own images.
- Impact: Moderate for default-argument runs on 3D crystals with a short c axis, which are also poor finite-size models for energy and order. None for layered cells with long c or supercells thicker than the cutoff.

### TI-2: Exact contingency-table DP for the infinite-temperature entropy grows very steeply and runs by default after every canonical MC

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:2602-2670 (sub_vecs x states double loop); compute_free_energy=True default at 3037
- Claim: The steep N^5 growth is real, but only when the sublattice processed last (alphabetical label order) has the longer species list. In the other order it is about 28 times cheaper at 100 cells. The last stage tries every count vector for every state although the target fixes that vector, so the cost is avoidable.
- Evidence: v4_inf.py, n_mc_samples=16:
A=(La,Pr,Ba), B=(La,Pr,Ba,Sr): 32 cells 0.16 s, 50 1.02 s, 64 2.63 s, 80 9.75 s, 100 23.71 s, exponent about 4.9 between 64 and 100.
Same chemistry with A and B exchanged: 100 cells 0.84 s.
A3 + B2 (La,Ba): 0.00 s.
(La,Pr,Ba)+(La,Pr,Sr), 100 cells: 0.02 s (v9.py).
The counts are exact: 25 random 2-3 sublattice domain sets against my own polynomial count, max error 1.1e-15, mean energies all within 4 sigma.
- Impact: Moderate to low. 3+4 species over overlapping A-sites at 200 or more cells takes roughly 20 minutes or longer (extrapolated) after the MC, with no message. compute_free_energy=False avoids it.

### SRO-4: SRO neighbour table needs about 105 bytes x N^2 and 25 s at 4096 atoms, built after the MC finishes

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:2143-2163
- Claim: As stated: about 97 bytes x N^2 and quadratic time, evaluated after sampling. The table is cached per mapping, so it is built once per run. sro_cutoff_angstrom=0 skips it, which the docs do not say.
- Evidence: v7_mem.py, tracemalloc peak inside compute_warren_cowley_sro, fcc, default cutoff:
'N=512 t=0.3s peak 26 MB bytes/N^2=98.3 directed pairs kept 9216'
'N=1728 t=4.7s peak 291 MB bytes/N^2=97.4 directed pairs kept 31104'
'N=2744 t=13.1s peak 732 MB bytes/N^2=97.3 directed pairs kept 49392'.
At N=10^4 this extrapolates to 9.7 GB, of which about 180000 pairs would be kept.
- Impact: Moderate. Harmless up to a few thousand active sites. At about 10^4 sites it needs roughly 10 GB, and a failure there loses the finished MC result.

### DEF-4: Dilute result drops all defect-defect interactions of the supplied model without a flag or validity measure

- Status: **partly confirmed**, documentation
- Location: src/equipoise/cluster_expansion.py:3830-3931, result class 3738-3764
- Claim: The function docstring and the result class both say 'non-interacting', so this is a documented approximation and not a wrong formula. The gap is that a model with non-zero pair ECIs is accepted without saying that they are dropped or when f is too large for the dilute form.
- Evidence: v6.py, 4x4 square lattice, own sum over 65536 states:
'V=0.0 mu=0.3 T=1200: own exact f=0.126299 Om=-0.013962 S=0.37929 | dilute f=0.126299 Om=-0.013962 S=0.37929'
'V=0.2 mu=0.4 T=1200: own exact f=0.162389 ... S=0.41066 | dilute f=0.275470 ... S=0.58862'
'V=-0.15 mu=0.2 T=1000: own exact f=0.500000 | dilute f=0.029847'
'V=-0.15 mu=0.0 T=1000: own exact f=0.003194 | dilute f=0.003012'.
Result keys contain no validity or interaction flag.
- Impact: Low to moderate. Users who read 'non-interacting' are warned. The dangerous case is attraction: the dilute answer looks safely dilute (3 %) while the exact system is condensed (50 %).

### SGC-1: In the semi-grand ensemble the 'mean energy' and 'Helmholtz free energy' fields are actually <E - mu N> and the grand potential, and the result does not record mu

- Status: **confirmed**, documentation
- Location: src/equipoise/cluster_expansion.py:2222-2235, 2261-2275, docstring 2741-2747
- Claim: As stated. The values are correct as <E-mu N> and Omega. compile_supercell_hamiltonian documents '-sum_s mu_s N_s', but the MC result fields and the TI docstring ('Helmholtz free energy') do not, and mu is not stored. lowest_energy_eV_per_prim has the same shift.
- Evidence: v6.py, non-interacting vacancies, E_f=0.40, mu=0.35, T=800 K, 12x12x1:
'module U 0.016301 F -0.027213 | <E> 0.130492 <E-muN> 0.016312 Omega -0.027222 F=Omega+mu f 0.086959'.
The result keys are ensemble, temperatures_K, lowest_energy_eV_per_prim, ... with no chemical potential.
- Impact: Moderate for users building F(x,T) or hull energies from semi-grand runs: the error is mu*x (0.114 eV per cell here). None for canonical runs.

### DEF-5: evaluate_dilute_defect_equilibrium silently takes the first listed species as host, and the model does not remember the host it was built with

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:3806 (h_code, d_code = 0, 1); docstring 3839-3855
- Claim: As stated: with no argument, species index 0 is taken as host, which is not documented, and the model does not store the host used to build it.
- Evidence: v5_def.py, allowed=('Va','O'), built with host_species='O', E_f=0.6 eV, 1000 K:
"DEF-5 {} {'X': -0.6} [0.99905437]"
"DEF-5 {'host_species': 'O'} {'X': 0.6} [0.00094563]"
"DEF-5 {'host_species': 'O', 'defect_species': 'O'} {'X': 0.6} [0.00094563]" (inconsistent pair accepted; the builder's code raises for the same input).
- Impact: Low. It needs the vacancy listed first and the keyword forgotten on the second call, and a 99.9 % defect fraction with negative E_f is easy to spot.

### TI-3: The standalone TI function can use the wrong entropy anchor because the MC result does not store allow_inter_sublattice_swaps

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:2731-2757; ConfigurationalMCResult fields 2261-2275
- Claim: As stated. The offset in S equals the difference of the two anchors (0.248 kB per cell) at every temperature. The built-in path in run_configurational_mc is correct.
- Evidence: v6.py, two Fe/Al sublattices, 8 cells, 6:2 and 3:5:
'own ln Omega: intra 0.919695 pooled 1.168109 stored 0.919695'
'built-in (-0.034368, 0.828859) exact -0.034354 0.824478 standalone default (-0.043061, 1.081071)'.
No key in the result records the swap constraint.
- Impact: Low. Only when the public TI function is called again by hand on a run made with allow_inter_sublattice_swaps=False without repeating the flag; it then overwrites correct values in place.

### TI-4: The entropy anchor counts states the swap MC cannot reach when species domains overlap cyclically (contrived)

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:2558-2690 (component DP) versus _canonical_swap_channels 2378-2428
- Claim: As stated. The underlying defect is non-ergodic canonical sampling for cyclic domains, so U and occupancies are wrong as well as S. The two-site swap has no channel that changes per-sublattice counts, and no warning is given. The case is contrived.
- Evidence: v9.py, domains (La,Pr),(Pr,Ba),(Ba,La), 4 cells, La4Pr4Ba4, singlets only, T=600 K, exact U=-0.01199, S=1.3467:
'TI-4 seed 0 U 0.02 S 1.4845 nLa(A) 1.0 max ln(reachable)/4 1.0397'
'TI-4 seed 3 U 0.0 S 1.4622 nLa(A) 2.0 max ln(reachable)/4 1.3438'.
U depends on the starting configuration and S exceeds the maximum of the reachable set.
- Impact: Low. It needs at least three sublattices with cyclic partial overlap and no sublattice allowing a shared pair.

### DOC-1: CHANGELOG names defect lattice-gas functions and classes that do not exist

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:12
- Claim: As stated: 12 of the 14 names in CHANGELOG.md:12 do not exist in the named modules.
- Evidence: hasattr checks (v5_def.py, v9.py): DefectSiteEnergySpec, DefectPairInteractionSpec, DiluteDefectEquilibriumReport, build_binary_defect_lattice_gas_ce and evaluate_dilute_defect_fermi_dirac_equilibrium are False in both equipoise and equipoise.cluster_expansion. build_defect_lattice_gas_ce, evaluate_dilute_defect_equilibrium and DiluteDefectEquilibriumResult are True.
In their own modules: GrandPotentialHullPoint, GrandPotentialHullReport, SupercellWannierShellSummary, summarize_supercell_wannier_shells, unfold_supercell_wannier_to_unit_cell, PairingBondTerm and SiteStructureFactorSpec are False; ideal_diatomic_gas_delta_mu_eV and compute_grand_potential_hull_stability are True.
- Impact: Low. Import errors for readers who follow the changelog.

### CEV-1: Physics errors in the swap energy, triplets, defect pairs, C_V, SEM and mu > E_f pass every cluster_expansion check

- Status: **confirmed**, misleading_verification
- Location: tests/test_cluster_expansion.py; tests/test_open_hull_defect_wannier_gcta.py:172-352; src/equipoise/cross_check.py:4635-4770
- Claim: The finding holds. One correction: the CheckRecord 2 system does have interacting pairs on swappable sites, but its observable cannot see them. With e1 that record's own Monte Carlo run returns max_energy_drift_eV = 37.7 eV, which nobody reads, and the record passes with z = 0.29. CheckRecord 2 alone killed two of my mutants: ECI not divided by multiplicity, and beta x0.8.
- Evidence: I wrote 43 mutants of my own (mymut.py, chosen per public function and formula) and ran them on the Python backend with 11 tests (1 skipped) and both CheckRecords: 9 killed, 34 survived. Two survivors do not count: c1 only flips an arbitrary basis sign, and a10 changed nothing in my probe. That leaves 32.
Survivors, probe correct -> mutant:
e1 swap dE without the shared-pair update: drift 8.9e-16 -> 37.6 eV
e4 pair table transposed: x_Pr 0.0003 -> 0.93
e6 triplet sign: 0.0003 -> 0.042
d1 inter-sublattice defect shift: E_f 0.8 -> 0.2
o2 exact C_V 0.241 -> 0.060; o3 SEM/10; o6 MC SRO taken from the start state
Canonical test Hamiltonian: 6 pairs, 0 joining swappable sites, 0 triplets.
Baseline (v_backends.py, my own geometric brute force, 3 species + pairs + triplets): |dE| < 3e-13; z(E, C_V, x, F) <= 1.6 for both backends.
- Impact: No present bug: the shipped energies, C_V, SEM, occupancies and F agree with my brute force on both backends. A later regression in any of these quantities would ship with green tests.

### CEV-2: The detailed-balance audit never touches the Monte Carlo sampler, yet is declared an "analytic" check

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cluster_expansion.py:3593-3704; src/equipoise/cross_check.py:5199 (cluster_expansion_sanchez_holdout_and_detailed_balance)
- Claim: The audit checks its own re-implementation of the proposal and Metropolis rule. It shares only total_energy_eV and the channel list with the sampler. Detailed balance of that matrix holds by construction for any energy table. Row sums and the channel symmetry are weakly informative; nothing in it tests the sampler.
- Evidence: v_db.py counted the calls made during the audit: {'total_energy_eV': 20, '_canonical_swap_channels': 1}. It makes no call to delta_energy_swap_eV, delta_energy_single_flip_eV, or either Monte Carlo kernel.
Random energy tables: row 2.2e-16, DB 1.5e-23, stationary 1.1e-16, so it passes.
In my mutation runs the record stayed at 6.915571956829234e-11 for every acceptance, swap-energy and replica-exchange mutant.
- Impact: The verification record named 'detailed_balance' (kind analytic) gives no evidence about the Monte Carlo kernels. The sampler itself agreed with my brute-force reference.

### CEV-3: CheckRecord 2 compares one occupancy only and misses a 5 % temperature error 89 % of the time

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:4700-4770, 5201 (cluster_expansion_swap_mc_vs_exact_enumeration)
- Claim: One occupancy is compared, and a 5 % temperature error is missed about 90 % of the time (92 % in my run). The suggested remedy is wrong. On this (3,1,1) cell the 20 states collapse to 4 levels labelled by one integer, so adding <E> barely helps. What would help is a different cell, more sweeps, and asserting max_energy_drift_eV.
- Evidence: v_rates.py, C++ backend, my own seeds:
beta x1.00 N=1500 reject 1.40 %, max z 10.3
beta x1.05 N=300 reject 7.67 %
beta x1.10 37.33 %; x1.15 73.33 %; x0.90 46.67 %
P(|t5|>3.5) = 0.0173
e_prims_inline occurs twice (definition and append).
states 20, distinct energies 4, distinct (E, x) pairs 4.
The same runs tested on <E> reject 10.67 % at beta x1.05, against 7.67 % for x.
- Impact: Default runs use seed 42, so CI is not flaky. `equipoise verify --seed N` has about a 1.5 % chance of a false failure from this record. Sampler errors of 5-10 % in temperature pass.

### CEV-4: Certificate LOOCV is up to 11 times too small when training structures do not exceed the number of orbits

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:1586-1592 (denom = np.maximum(1.0e-6, 1.0 - h_diag)), used by the default alpha="auto"
- Claim: The finding holds, and the factor reaches about 25 in my runs, not 11. It needs n_train <= n_orbits. The chosen model is not worse than with a correct LOOCV; only the reported figure is false. The same certificate does show residual_dof 0-1 and lists 9-14 of the 14 orbits as unidentified.
- Evidence: v_fit.py, my own cell with 14 orbits, 4 meV noise, alpha='auto', certificate against brute-force refits through the public API:
n=8 seed=3: 19.3 vs 156.0 meV (ratio 0.12)
n=10 seed=4: 16.4 vs 200.0 (0.08)
n=12 seed=4: 6.3 vs 147.4 (0.04), hold-out 107.9
n=14 seed=1: 12.9 vs 16.9; n=16 and 22: ratio 1.00
All 18 runs with n <= 12 are too small.
v_auto.py: at the chosen alpha 1e-8, 1-H = 2.7e-8 ... 7.1e-7, so the 1e-6 clip is active on 10 of 10 structures.
Hold-out rms over 12 seeds: auto alpha 89.3 meV, brute-force LOO alpha 94.7.
- Impact: In an early cluster expansion with too few structures, the default fit reports a LOOCV of about 10 meV when the true leave-one-out error is 25-200 meV.

### CEV-5: Monte Carlo Warren-Cowley SRO is one final snapshot, not a thermal average, and nothing checks it

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:2986 (C++ path), 3360 (Python path); claim at lines 41-43 and CHANGELOG.md:49
- Claim: The field is a one-configuration sample of alpha_n. It is unbiased but does not converge with sweeps, and it has no error bar. The module docstring lists it among the per-temperature outputs as alpha_n(T), and the exact function returns a true thermal average under the same name.
- Evidence: v_misc.py, 6x6x6 simple cubic, 1100 K, 24 seeds; at x=1/2 alpha1 = <ss> = <E>/3J exactly:
sweeps 200: reported std 0.0728; from <E> 0.0232
sweeps 1000: 0.0883; 0.0088
sweeps 4000: 0.0752; 0.0052
Seed 0: reported alpha -0.39506 equals the value of final_structure (-0.39506), while <E> gives -0.3263.
400 seeds: snapshot mean -0.3128 +- 0.0048, from <E> -0.3191 +- 0.0011.
Mutant o6 (SRO taken from the starting configuration) passes everything.
- Impact: alpha1(T) from a 216-site run carries about +-0.08 noise on a signal of -0.32 however long the run is. Averaging over seeds recovers the right value.

### CEV-6: energy_tau_int_sweeps is in units of samples, not sweeps

- Status: **confirmed**, wrong_result
- Location: cpp/cluster_expansion_eigen.hpp:763; src/equipoise/cluster_expansion.py:2972-2999
- Claim: The finding holds. energy_tau_int_sweeps is in units of recorded samples, so at default settings it is half the true value in sweeps. No other output uses it.
- Evidence: v_misc.py, 16000 production sweeps, 3 seeds:
interval 1: tau 5.814
interval 2: tau 2.944, x interval 5.888
interval 4: tau 1.565, x interval 6.261
Default sample_interval_sweeps = 2. Python backend: None.
cpp/cluster_expansion_eigen.hpp:763 passes the sampled series and stores the lag count with no factor.
- Impact: Minor. Only a user who plans run length or sampling interval from this field is misled, by the factor sample_interval_sweeps. The reported SEM is unaffected.

### CEV-7: chemical_potentials_eV is silently ignored when a compiled Hamiltonian is passed

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cluster_expansion.py:3059-3067 (run_configurational_mc) and 3424 (exact_configurational_thermodynamics)
- Claim: The finding holds. chemical_potentials_eV is honoured only when a ClusterExpansionModel is passed. supercell_dims is also ignored for a compiled Hamiltonian, which is expected; dropping mu silently is not.
- Evidence: v_misc.py, semi-grand canonical, 1000 K:
mu 0.0 model: MC 0.503 exact 0.500 | compiled: MC 0.503 exact 0.500
mu 0.2 model: MC 0.679 exact 0.678 | compiled: MC 0.503 exact 0.500
mu 0.5 model: MC 0.959 exact 0.958 | compiled: MC 0.503 exact 0.500
No warning is raised. The run_configurational_mc docstring does not mention the restriction.
- Impact: A mu scan over one compiled Hamiltonian gives a flat isotherm, and the package's exact function agrees with it. The supported way is to recompile with mu.

### CEV-8: One NaN training energy gives an all-zero model with the default fit and no exception

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:1784-1793 (loo_cand < best_loo)
- Claim: The finding holds and the damage spreads. The all-zero default model gives a complete, finite Monte Carlo result: ideal random mixing with acceptance 1.0. The certificate does show loocv inf and train RMSE nan, but nothing is raised.
- Evidence: v_fit.py, one NaN energy among 30:
default: eci [0. 0. 0.] loo inf train nan pred 0.0, warnings []
alpha=1e-6, lasso, ols: eci nan
v_more.py, that model passed on to run_configurational_mc:
default: E 0.0, xSr(A) 0.2525 +- 0.006, acc 1.0, F -0.0522
correct model: xSr(A) 0.1897
fixed alpha: E nan but xSr(A) 0.3125 with sem 0.0
- Impact: One failed first-principles energy parsed as NaN makes the default fit return zero interactions. Occupancies then look plausible unless the certificate is read.

### CEV-9: Random starting configuration rejects feasible stoichiometries for some seeds

- Status: **confirmed**, crash
- Location: src/equipoise/cluster_expansion.py:2299 (build_random_supercell_configuration), used by run_configurational_mc at 3084
- Claim: The finding holds. The failure rate is near 50 % when the shared host is at half filling and close to zero for light doping.
- Evidence: v_misc.py, A(La,Sr) + B(La,Ba), 300 seeds, all compositions feasible:
(2,2,1) La4 Sr2 Ba2: 74/300 fail
(4,4,1) La24 Sr4 Ba4: 2/300
(4,4,1) La28 Sr2 Ba2: 0/300
(4,4,1) La16 Sr8 Ba8: 143/300
(6,6,1) La36 Sr18 Ba18: 146/300
Message: 'Infeasible species_counts {...} for sublattice 'A' with allowed_spec...'
- Impact: This is a loud error with a wrong diagnosis. Another seed, sublattice_species_counts or an initial structure avoids it.

### CEV-10: Detailed-balance audit divides by zero with allow_inter_sublattice_swaps=False

- Status: **confirmed**, crash
- Location: src/equipoise/cluster_expansion.py:3676 (q_pair = 1.0 / float(n_ch * len(list_a) * len(list_b)))
- Claim: The finding holds. With allow_inter_sublattice_swaps=False the audit still enumerates states by global counts. Some states then have an empty bucket on a sublattice, so 1/(n_ch*len(a)*len(b)) divides by zero.
- Evidence: v_db.py, the CheckRecord Hamiltonian at 1100 K:
intra only {'La': 3, 'Ba': 3} ZeroDivisionError float division by zero
intra only {'La': 5, 'Ba': 1} ZeroDivisionError float division by zero
- Impact: Loud and rare. The intra-sublattice audit mode is unusable for global counts such as these.

### CEV-11: CHANGELOG 0.11.0 lists five cluster_expansion names, none of which exist

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:12
- Claim: The finding holds. 12 of the 14 API names on that line never existed in src, including all five for cluster_expansion.
- Evidence: I grepped *.py, *.hpp and *.cpp, and ran git log -S on src for each name on CHANGELOG.md:12.
DefectSiteEnergySpec, DefectPairInteractionSpec, DiluteDefectEquilibriumReport, build_binary_defect_lattice_gas_ce, evaluate_dilute_defect_fermi_dirac_equilibrium: src=0, history=0.
Also 0/0: GrandPotentialHullPoint, GrandPotentialHullReport, SupercellWannierShellSummary, summarize_supercell_wannier_shells, unfold_supercell_wannier_to_unit_cell, PairingBondTerm, SiteStructureFactorSpec.
Only ideal_diatomic_gas_delta_mu_eV and compute_grand_potential_hull_stability exist.
- Impact: Readers of the 0.11.0 release notes cannot import any of the listed defect cluster-expansion names.

### CEV-12: C++/Python equivalence is claimed in a test docstring but never tested

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_cluster_expansion.py:605-612 (test_cpp_kamestm_wavefront_bitwise_thread_invariance_and_large_offset_cv); cpp/test_cpp.py
- Claim: The docstring claim is false for that test, and there is no direct C++ against Python comparison. 'Never tested' is too strong: mean energy, two occupancies, F and S of each backend are compared with exact enumeration in CI. C_V, SEM, tau, triplets, Monte Carlo SRO, final and lowest structures are not checked on either backend.
- Evidence: The docstring item 'Matches the pure-Python engine & exact enumeration' has no matching assertion in that test: the body compares 1 vs 4 threads and offset 0 vs -50000. cpp/test_cpp.py has no cluster-expansion test.
However, .github/workflows/ci.yml has a python-only job and a linux-cpp20 job that both run tests/. There the canonical, semi-grand and TI tests compare each backend with exact enumeration.
My boundary mutants on the C++ path: mean E +5 meV killed; ladder off killed; beta x0.9 killed by CheckRecord 2 (z=5.84). C_V x2, occupancy SEM/10, triplets zeroed, final state of the wrong temperature and lowest structure all survive.
- Impact: A C++-only regression in those unchecked outputs would pass. My comparison finds both backends correct today: |z| <= 1.6 for E, C_V, x and F with triplets.

### CEV-13: Free-energy test tolerances are wide: 44 meV on F, and 10 meV on the semi-grand value

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_cluster_expansion.py:535-603 (test_thermodynamic_integration_free_energy_and_entropy_vs_exact)
- Claim: F and S share one unweighted z, so an error in F alone is seen only above 33-44 meV. The code cannot make such an error except in the reported F itself. A real integration error is caught from about 5 meV. T1 and T3 survive because the test system is too mild, not because of the tolerance. The 10 meV semi-grand limit is loose (about 7 sigma).
- Evidence: v_ti.py, 100 seed sets:
F +20 meV, S untouched: test rejects 5 %; +44 meV: 53 %; shipped seeds first reject at 33 meV.
But line 2788 computes s_k = beta*(U - F), so an integration error also moves S:
consistent dF=2 meV: 37 % rejected; 5 meV: 98 %; 10 meV: 100 %.
v_t1.py, exact inputs at 600 K: plain trapezoid changes F by 0.28 meV, wrong beta=0 slope by 0.03 meV.
Semi-grand: error std 1.51 meV, max 3.3 over 61 seeds; tolerance 10 meV = 12 % of |F|.
- Impact: The free-energy test is stronger than reported: about 3-5 meV/prim for integration errors. It says nothing about the quadrature order. A separate z for F would reject 5 meV in 100 % of runs.

### CEV-14: Swap chain can be non-ergodic for cyclic sublattice domains; the audit does not notice

- Status: **confirmed**, robustness
- Location: src/equipoise/cluster_expansion.py:2390 (swap proposal), 3593-3704 (audit)
- Claim: The finding holds, for cyclic domains only. The audit returns the transition matrix, so counting its unit eigenvalues is a one-line addition.
- Evidence: v_db.py, A(La,Sr) B(Sr,Ca) C(Ca,La), (2,1,1):
states 10, communicating classes 3, row 0.0, DB 0.0, stationary 1.4e-17
exact xLa(A) 0.591; MC seed 0: 0.000 sem 0.0; seeds 1 and 2: 0.500 sem 0.0
Models with one class: shared host La (8 states), chain La-Sr-Ca (12), La,Sr | La,Sr,Ba | La,Ba (19), and the CheckRecord case (20).
- Impact: Contrived. Domains with a common host or a chain of shared species are ergodic in every case I tried. When it does happen the answer depends on the seed and SEM 0 is reported.

### Found by the verifier of SF (one agent, not cross-checked)

All scripts are mine, in .

MISSED FINDINGS

M-1 (robustness, low to moderate): build_supercell_mapping crashes for valid skewed supercells whose |det P| is a multiple of 128.
- Location: cluster_expansion.py:969-984. Cell fractions are keyed as round(f*24000) and the count is then checked.
- Cause: when the exponent of Z^3/(P Z^3) contains 2^7, f*24000 falls exactly on k+0.5. Round-off then splits one cell into two keys.
- Evidence (m3_det.py, 25 random integer matrices per determinant): 'det 128 RuntimeError 12 / 25', 'det 256 RuntimeError 18 / 25', 'det 384 RuntimeError 19 / 25'. There were 0/25 failures for 100, 120, 125, 126, 127, 130, 192, 216, 250 and 320.
- Example (m2_misc.py): P=[[-5,-5,-6],[-4,1,6],[-5,2,4]] raises 'Expected 128 primitive cells in supercell P, found 323.'
- Impact: loud failure. The eight regular cells I tried passed, including 1x1x128, layered cells with det 128 and conventional fcc 4x4x4 (det 256). Low-symmetry 128- or 256-cell supercells can fail.

M-2 (robustness, low to moderate): a non-finite training energy is accepted, and auto ridge then returns an all-zero model.
- Location: fit_cluster_expansion, :1735 and :1796-1806. NaN never satisfies loo_cand < best_loo, so the initial zeros are returned.
- Evidence (m2_misc.py, one NaN among 24 energies): '[one NaN energy ridge] -> ([0.0, 0.0, 0.0, 0.0, 0.0], inf, nan, 0.0001) | warnings: []'. The tuple is ECI, LOOCV, train RMSE, alpha. LASSO and OLS return NaN ECIs.
- Impact: predictions become exactly 0 eV. Only the inf/nan certificate fields show it. from_orbit_eci does reject non-finite input.

M-3 (robustness, low): special positions written with three decimals silently lower the symmetry.
- Evidence (m2_misc.py), hcp with 0.333/0.667: 'ops 8 orbits 9' against 'ops 24 orbits 6' for exact and four-digit coordinates. symprec_angstrom=0.01 restores 24 operations.
- The operation count is available but nothing warns. SF-3 mentions the related corundum case.

M-4 (robustness, low): smaller input-handling gaps (m2_misc.py).
- holdout_indices given as a NumPy array raises 'The truth value of an array with more than one element is ambiguous', from (holdout_indices or ()) at :1737.
- compute_correlation_vector accepts occupancy code -1 and treats it as the last species: [-1,0] gives the same vector as [1,0].
- A misspelt key in site_species is ignored, and the site becomes a spectator without a message.
- A model built by from_orbit_eci carries a certificate with LOOCV 0.0, train RMSE 0.0 and condition number 1.0 rather than 'not available'.

CHECKED AND FOUND CORRECT
- Correlation vectors: compared with direct counting of neighbour pairs on explicit atoms, through the completeness relation of the point basis (m1_corr.py).
 - Lattices: ternary fcc, the same fcc with a strongly skewed primitive cell, hcp with shifted origin, perovskite with a ternary A site and O/Va, and a triclinic binary-plus-ternary cell.
 - Supercells: 1x1x1, 2x1x1, two non-diagonal cells, a left-handed cell and 2x2x2, i.e. including cells smaller than the cutoff. Atoms were permuted, shifted by lattice vectors and displaced.
 - Worst difference over 3768 pair counts: 2.1e-14.
- Symmetry operations: 48 (fcc, also with the skewed cell; perovskite), 24 (hcp), 192 (rocksalt conventional cell), 1 (triclinic). Pair multiplicities on the fcc, hcp and perovskite cells match the known shells.
- Point basis: orthonormality error is at most 7e-16 for M=2 to 5 and 4e-9 at M=20.
- Chemical-potential subspace: agrees with my own construction to round-off.
- Ridge: coefficients agree with an independent stacked least-squares solution to 1e-7 meV or better, also with absolute energies shifted by -500 to -4000 eV per atom. Weighted LOOCV agrees with explicit refits (5.22182 vs 5.22182 meV).
- Holdout: held-out structures are not used in the fit or in the choice of alpha (code reading).
- Strained cells: either gave the correct correlation vector or raised an error in 1920 cases, never a silent error.

LIMITS
- Triplet correlations were not checked by direct counting in my run; I only used them in fits.
- The 8 % strain figure and the HNF rejection counts in v8b.py come from the formula alone; v8c.py ran the package itself.

SIDE NOTE
A shell mistake of mine (an empty variable in a redirect) created a stray 76-byte file, /v3.out, in the root directory of this container. The safety check blocked my attempt to delete it, so I left it. It contains only a Python 'can't open file' message and can be removed by hand.

### Found by the verifier of MC (one agent, not cross-checked)

Scripts are in .

NEW FINDINGS
1. exact_configurational_thermodynamics (:3406) does not validate `ensemble` (robustness, silent wrong number). Any other spelling drops mu and the counts and sums over all states. v7_misc.py, mu=0.2 eV, 800 K: "exact ensemble='semi_grand_canonical' -> c_Au 0.9479", but "exact ensemble='semi-grand-canonical' -> semi-grand-canonical c_Au 0.5000". 'grand_canonical' and 'sgc' give the same 0.5000. run_configurational_mc raises ValueError for all three.
2. run_configurational_mc silently ignores conflicting inputs (robustness, low). "initial occ 4 Au + species_counts 8 Au -> {'X': {'Cu': 0.75, 'Au': 0.25}}". "ham(2,2,1)+supercell_dims(8,8,1): cells 4". This is the same pattern as MC-2.
3. The C++ semi-grand-canonical path does not range-check raw occupancy codes and reads out of bounds (v12_missed.py, contrived input). Codes 5 and -1 on a binary site return a normal-looking result. Code 400000000 exits with "rc -11" (segfault). The Python backend raises IndexError for code 7; code -1 also passes silently in Python. The canonical path raises.
4. replica_swap_acceptance_rate differs between backends (low). C++ counts equilibration sweeps, while Python counts production only (:3303, hpp swap_attempts). With 200 equilibration and 4 production sweeps, C++ gives [0.167 0.118 0.108 0.176] and Python gives [0, 0, 0.5, 0.5].
5. Degenerate sampling is reported as an exact result (low). With one recorded sample (100 production sweeps, interval 200): "SEM 0.0 C 0.0 tau 0.5". n_production_sweeps=0 returns values in C++ and raises "need at least one array to stack" in Python.
6. SRO docstring (:2116), overlapping the free-energy/SRO stage: alpha = 0 is promised for a random solution, but c_B is taken over all active sites. A random (La,Ba)/(O,F) alloy gives Ba-F = -1.04 in the first shell and Ba-Ba = -0.94 in the second.

Trapping, supporting MC-5: a 6-site cell with strong random ECIs at 700 K (contrived strength) gave 16 of 40 default-length runs more than 0.02 eV off, 6 of them with SEM below 1e-12. This is real trapping, not a kernel bug. My exact transition matrix has relaxation times up to 7.5e13 sweeps and predicts the size of the bias (0.23 eV predicted, 0.30 +- 0.07 measured).

CHECKED AND CORRECT
- Total energy, flip and swap delta-E against my own modular-arithmetic sum: 3 sublattices with 3/2/3 species, 66 triplet, 39 pair and 5 singlet orbits, and mu. Cells (1,1,1), (2,1,1), (1,2,2) and (3,2,1), including self-image clusters. Maximum error 7.5e-15 eV.
- C++ and Python against my own enumeration (12 canonical and 324 semi-grand-canonical states, triplets on, moderate coupling): all |z| <= 1.33 for E, C and occupancy.
- The module's exact enumeration agrees with mine to about 1e-11 relative.
- 16x16 Ising, 70 fresh seeds, long runs, against my Kaufman solution: |z| <= 0.94 for E and <= 1.40 for C at T/Tc = 0.85-1.15. An earlier 24-seed run showed z = 2.65 at 0.90 Tc and did not repeat.
- Block SEMs are honest when runs are long compared with tau (ratio 0.88-1.19), also for Kawasaki dynamics on 24x24 at 0.95 Tc (0.98).
- The sign of mu and the replica-exchange formula are right. C++ results are bitwise identical for 1, 2, 3 and 4 threads.
- Not repeated by me: the auditor's bcc T_c Binder crossing.

### Found by the verifier of SRO, TI and DEF (one agent, not cross-checked)

Scripts are in . I could not see the other auditors' reports, so some items may overlap.

M1 (wrong_result). chemical_potentials_eV is silently ignored when a CompiledSupercellHamiltonian is passed.
- Location: run_configurational_mc, src/equipoise/cluster_expansion.py about 3058-3068, and exact_configurational_thermodynamics about 3427-3434.
- mu is only used when the function compiles the model itself. No error, warning or docstring note.
- v11.py, E_f=0.40, mu(Va)=0.35, 1000 K: 'mu passed with model: 0.3586953125 with precompiled ham: 0.0093359375 | exact f(mu=.35) 0.35888 f(0) 0.009548'; 'exact enumerator model/ham: 0.35888061433641 0.009548212284600637'.
- Impact: high. Compiling once and scanning mu is the natural semi-grand workflow; every point would return the same mu=0 result. MC and exact enumeration share the fault, so comparing them does not reveal it.

M2 (wrong_result). Chemical-potential keys are not normalised or checked.
- Location: compile_supercell_hamiltonian about 2019-2024 ('if elem in chemical_potentials_eV').
- site_species=('O','Vac') is accepted and stored as 'Va', but chemical_potentials_eV={'Vac':0.35} is ignored. species_counts keys are normalised.
- v11.py: "Vac -> ('O', 'Va')"; 'misspelt species key: f 0.0093359375', i.e. the mu=0 value.
- Impact: moderate.

M3 (wrong_result). Orbit labels are not unique; string-keyed interactions go silently to the last orbit with that label.
- Location: label_to_idx in from_sublattice_defect_energies (about 1433) and from_orbit_eci (about 1294).
- In a cubic perovskite with automatic labels the two inequivalent O-O pairs at distance a share one label: [(3,'pair:3.900A:O[phi1]-O[phi1]',3),(4,'pair:3.900A:O[phi1]-O[phi1]',6)].
- v8_miss.py, V=0.3 eV given by label: 'pair energy O2(.5,0,0) with +x (through B): -0.0 with +y (not through B): 0.3'. from_orbit_eci by label sets only index [4].
- The tuple selector raises correctly ('matched 2 pair orbits (expected 1)'); the string selector does not.
- Impact: moderate to high for vacancy-ordering models. The B-bridged pair, usually the important one, gets zero interaction. Integer indices are safe.

M4 (robustness). build_random_supercell_configuration rejects feasible compositions.
- Location: about 2340-2370. Greedy random filling with no look-ahead raises 'Infeasible species_counts'.
- v9.py, 32 sites, A=(La,Sr), B=(La,Ba), La16Sr8Ba8 (feasible): 'fail 90 /200'. A=(La,Pr,Sr), B=(La,Ba): 'fail 80 /200'. Nested lists (La,Pr,Ba)+(La,Ba): 0/200.
- Impact: moderate. run_configurational_mc(species_counts=...) fails for about 40 % of seeds with a message blaming the user's input. sublattice_species_counts avoids it.

M5 (wrong_result, minor). energy_tau_int_sweeps is in samples, not sweeps.
- Location: cpp/cluster_expansion_eigen.hpp:763; no factor sample_interval_sweeps (default 2). The Python backend leaves it None.
- v8_miss.py, 16x16: interval 1: 4.16(0.13); 2: 2.16(0.08); 4: 1.18(0.05); 8: 0.74(0.03).
- Impact: low. The default result is half the true autocorrelation time in sweeps; the SEM uses blocking and is not affected.

M6 (documentation, low).
- evaluate_dilute_defect_equilibrium with a plain energy mapping sets every multiplicity to 1, so total_defects_per_prim is wrong unless sublattice_multiplicities is given: "mapping input default mults {'apical': 1.0, 'planar': 1.0}". The docstring does not state the default.
- exact_configurational_thermodynamics with its default ensemble='canonical' and no counts sums over all compositions and still reports canonical: 'ensemble canonical, no counts: canonical 16'.

Checked and found correct, own references:
- Shells, coordination numbers, sign and single-sublattice alpha for L1_0, L1_2 and B2.
- beta=0 entropy and mean energy for 25 random overlapping domain sets (entropy error 1e-15).
- Exact finite-size multinomials rather than Stirling.
- Canonical O/Va F and S against exact enumeration (within 0.3 meV and 0.004 kB).
- TI formula with a dense grid (|dF|<=0.3 meV, and <=0.03 meV for Tc=2000 and 3000 K).
- Fermi-Dirac f, Omega and S against 65536-state sums at V=0.
- Defect energies E_f from the lattice-gas builder with automatic labels.

### Found by the verifier of CEV (one agent, not cross-checked)

Scripts for all items are in .

M1. misleading_verification: the two "MC vs exact partition function" unit tests miss temperature errors of 20-30 %.
Location: tests/test_cluster_expansion.py, test_coupled_cation_anion_swap_mc_detailed_balance_and_exact_enumeration and test_semi_grand_canonical_mc_and_warren_cowley_sro.
I repeated both tests' own Hamiltonians, run lengths and z rule with the sampler at a scaled beta, 200 seed sets each (v_power.py):
- beta x1.00: canonical rejects 3.5 %, semi-grand 1.5 % (false alarms).
- beta x1.10: 27.0 % and 6.0 %. Shipped seeds pass both.
- beta x1.20: 47.0 % and 42.5 %. Shipped seeds pass the canonical test.
- beta x0.80: 5.5 % and 37.5 %. Shipped seeds pass both.
- beta x0.70: 37.0 % and 75.0 %. Shipped seeds pass the canonical test.
- beta x0.50: 99.5 % and 99.5 %.
There are two causes:
- The canonical reference occupancies at 600 K are 0.49988 and 0.49949, saturated at their maximum of 0.5. The site-preference comparison therefore carries almost no thermal signal.
- batch_zscore puts energy (-0.18 or -0.08 eV) and occupancy (0.5) into one unweighted norm. In the semi-grand test, separate z values would reject beta x1.20 in 97 % of cases instead of 42.5 %, with a 5 % false-alarm rate.
The negative control uses 1800 K against 600 K, a factor of 3, so it does not reveal this. Source mutants a1 (canonical beta x0.9), a2 (canonical beta x0.8) and a3 (semi-grand beta x0.8) pass all 11 tests. Only CheckRecord 2 catches a2 (z = 8.1).

M2. misleading_verification: CheckRecord 1 names "held-out ECI recovery" as its reference, but never compares an ECI.
Location: src/equipoise/cross_check.py:5199-5200.
Only the hold-out energy RMSE enters, and predictions use multiplicity_weighted_eci_eV. With mutant f1 (eci_eV = w_fit, not divided by multiplicity, so the pair ECIs are twice too large) the record stays at 6.915571956829234e-11 and passes. The known values 0.09, -0.09, 0.025, 0.025 and 0 are in the code and could be compared directly. Only CheckRecord 2 caught f1 (z = 30.8); no unit test did.

M3. misleading_verification: the fit-quality numbers a user reads are tested only by one-sided limits on noise-free data.
All of these pass everything:
- f2: hold-out RMSE 1000x too small, eV reported as meV. CheckRecord 1 then improves to 6.9e-14.
- f3: training RMSE 1000x too small.
- f4: LASSO CV error taken on training folds, 14.9 -> 2.2 meV in my probe.
- f5: alpha='auto' always returns 10.
One test with known added noise, asserting that hold-out RMSE is close to the noise level, would catch f2, f3 and f4.

M4. misleading_verification: coverage gaps (v_cov.py, 11 tests + CE block, C++ extension present).
- 2592 of 3061 lines are executed.
- Never executed: CompiledSupercellHamiltonian.delta_energy_swap_eV (0/8 lines) and predict_total_energy_eV (0/13).
- Also never executed: every triplet branch in total energy, single-flip dE and compilation; ridge alpha='auto'; OLS; initial_structure_or_occ; the mu > E_f branch.
- In the C++ job the Python canonical kernel never runs. In the python-only job the swap dE runs, but in the tests only on Hamiltonians where no pair joins swappable sites.

M5. documentation: compute_correlation_vector states that correlations lie in [-1, +1].
Location: src/equipoise/cluster_expansion.py:1094.
This is false for sites with 3 or more species, because the basis values reach sqrt(3/2) and -sqrt(2). With all-Pr on a La/Pr/Ba site I got a minimum of -2.000 and a maximum of 2.000 (v_thr.py). Energies are unaffected.

Checked and found correct:
- Energies with pairs and triplets, 3 species + binary, against my own geometric enumeration: difference < 3e-13 eV.
- E, C_V, x and F of both backends against that enumeration (90 states): |z| <= 1.6. The reported SEM is 0.81-1.01 of the seed scatter. The lowest energy is exact.
- Chemical-potential gauge invariance for ridge (auto and fixed alpha), LASSO and OLS with shifts of 2500 and 37000 eV/Sr: LOOCV, hold-out and alpha agree to all printed digits.
- Thread invariance for 1, 2 and 4 threads: 48 comparisons, both ensembles, swap intervals 1 and 3, all reported fields including SEM, tau, SRO and F. 0 differences.
- Both backends run in CI, in the python-only job and the linux-cpp20 job.

## E. New code in tpq (fermion FTLM, twist averaging) and abinitio (Wannier, projwfc, CIF)

### FTLM-1: Default canonical_n ensemble reports nonzero 'connected' singlet pairing for non-interacting electrons

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:3421 (Wick term in _run_fermion_ftlm_thermodynamics_impl); consumer src/equipoise/fluctuation_pairing.py:2925-2951
- Claim: The code returns exactly raw minus Wick with ensemble-averaged 1-RDMs. In canonical_n that is not zero at U=0, because the fixed total N correlates the spins. The 'P_conn == 0' guarantee is in the module docstring of the older fixed-sector TPQ route. The FTLM docstring neither repeats it nor warns that it fails. The size depends on filling: 25-50% of raw at U=0 for N=3,4,5 on 2x2, 1.6-2.7 times too large at U=4-8t for N=3 and 5 at 93 K, about 1-2% at half filling with U>=4t at 93 K, and zero for closed shells (N=2, 6).
- Evidence: Own bit-string ED (down spins first, descending orbitals), f1.py / f1b.py, 2x2 plaquette, t=100 meV, quad (0,1,2,3), T=50/93/300/1000/3000 K:
'N=4 U/t=0: pkg raw [0.04167 0.04167 0.04165 0.03638 0.01069] pkg conn [-0.02083 -0.02083 -0.02077 -0.01036 -0.00012]', own raw-Wick(ensemble G) identical, 'own per-(Nup,Ndn) subtraction [0 0 0 -0 -0]', fixed_sector and GC 0.
'N=3 U/t=0: pkg conn [-0.01563 ... -0.0002]', raw 0.0625.
Interacting, 93 K: 'N=3 U/t=4: pkg -0.02875 per-sector -0.01679'; 'N=4 U/t=0.5: pkg -0.00129 per-sector +0.02763 SIGN DIFFERS'; 'N=4 U/t=4: pkg +0.05874 per-sector +0.06008'; 'N=4 U/t=8: +0.02495 / +0.02510'.
N=2 and N=6 agree with per-sector at 93 K. The consumer selects canonical_n for integer filling (fluctuation_pairing.py:2928).
- Impact: Moderate to high for pair_singlet_conn on small doped clusters or at weak U. The sign flips only at weak U (seen at U=0.5t, N=4). For the half-filled 2x2 cluster at U>=4t and about 90 K, the consumer's default setting, the error is only 1-2%. At 300 K and U=4t it is a factor 2.3.

### FTLM-2: Returned chemical potential is arbitrary inside a charge gap, wrong by up to eV, with no warning

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:3086-3123 (_bisect_chemical_potential, stop at :3117)
- Claim: As stated. The error occurs only when <N> equals an integer target to 1e-11 over a finite mu range (gap much larger than kT). For eps=0 particle-hole symmetric models the bisection grid often hits U/2 by luck.
- Evidence: f2.py, own ED with a log-domain root for mu, 4-ring, <N>=4, T=50,100,300,600,1000,2000 K:
'U=4000 t=300 tp=-80 eps=700: own mu [2706.28 2706.28 2707.01 2710.42 2713.72 2713.82] pkg mu [2000. 2000. 2000. 2500. 2713.75 2713.82]'
'U=8000 t=400 eps=-3000: own mu [1000 x6] pkg mu [-2000. 0. 2000. 0. 0. 1000.]'
'U=8000 eps=0: own [4000 x6]; ascending T pkg [2000 4000 2000 4000 4000 4000]; descending T pkg [4000.12 4000.12 4000.12 2000.12 4000.12 2000.12]'
'U=600 t=100 eps=120, 50 K: own 420 pkg 500'
State quantities agree with own ED: max dU 5.6e-09, dC 6.7e-09, dS 3.6e-10; |N-4| <= 8.3e-12.
v1.py, random 2- and 3-site clusters at integer N and 30 K: mu off by 13-45 meV. At non-integer filling mu agrees to 5e-9 meV.
- Impact: Moderate. chemical_potential_meV of a gapped integer-filled cluster is meaningless at or below room temperature, by up to eV, with no warning. No other returned quantity is affected. Metallic or fractional filling is correct.

### FTLM-3: Deflation silently keeps fewer (often zero) states than requested; result still reports n_deflate=4

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:2880-2905 (residual filter :2896), result field :3513
- Claim: As stated. The result stays unbiased and the U, C and chi bars are roughly right. The defects are that the kept count is hidden and that n_deflate and method_used repeat the request.
- Evidence: f3.py, own exact spectra of all sectors of the 8-site ring (t=0.1 eV, U=8 eV, N=8), T=10,30,100 K, warnings enabled (none issued):
'K=45 seeds=24 n_deflate reported 4 ... kept per dim {4900: [0], 3136: [0], 784: [0, 1]}'
'chi rel rms dev [0.529 0.1289 0.0336]', 'S rel rms dev [0.2878 0.0292 0.0075]', 'C [0.2879 0.0654 0.0458]'
'K=100 ... kept {4900: [0,1,2], 3136: [0,2,3,4], 784: [0,3]}: chi [0.0075 0.0296 0.0247], S [0.0316 0.0138 0.0069]'
'K=200: chi [0.0014 0.0197 0.0169]'
Reported bars cover the scatter reasonably: chi at 10 K 'mean reported err 0.0007, spread 0.0009, frac |dev|<2err 0.79'. No significant bias in U, C, S or chi at K=45.
- Impact: Moderate. Mott-insulator parameters with kT below J at defaults give 30-50% scatter in chi, S and C at 10 K. The entropy scatter has no bar. Raising krylov_dim to 100 costs about a second per run and removes most of it, but nothing tells the user.

### FTLM-4: Entropy, spin-bond correlations, densities and mu carry no error estimate, yet scatter 10-30% at low T when the ground state is degenerate

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:2422-2458 (FermionFTLMResult fields), 3465-3494 (jackknife)
- Claim: As stated, but the entropy scatter is larger than quoted: 28% rms and up to 68% over 12 seeds. The near-zero energy error is itself correct, since all members of the multiplet have the same energy. The defect is that S, mu, orbital_density, spin_bond_corr and the density correlations have no error field.
- Evidence: f4.py, own ED, 7-ring (4,3), dim 1225, t=100, U=800 meV, defaults, T=10,50,300 K. Exact lowest levels: 'E0.. [0. 0. 49.426 ...]' (twofold ground state).
'exact S 0.82331 (Rln2/7), 0.82358, 2.24832; SS(10K) [-0.3672 x7]'
'seed 0 S [0.6617 0.662 2.201] Uerr [0. 0. 0.3137] SS(10K) [-0.3974 -0.3463 -0.3746 -0.3747 -0.3463 -0.3974 -0.3337]'
'seed 3 S [1.0164 1.0166 2.36]'; 'seed 5 S [1.0568 1.057 2.0612]'
12 seeds: 'S rms rel dev [0.2755 0.2754 0.053] max [0.6763 0.6759 0.0832]'.
The replica loop at :3473 unpacks S, densities, spin correlations and mu into '_' and discards them.
- Impact: Moderate. Any odd or doped ring or cluster with a degenerate ground state and a sector above 512 states shows random residual entropy and broken bond symmetry at low T, with nothing to flag it.

### FTLM-5: Only test of the stochastic FTLM branch passes with wrong trace weights, corrupted observables or zeroed error bars

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_fermion_ftlm_gcta_and_sublattice_gap.py:261-294; also tests/test_open_hull_defect_wannier_gcta.py:~592-616
- Claim: It is the only accuracy test of the stochastic branch, not the only test that enters it. Two weak-vs-strong tests run it with truncated Krylov spaces, but they check only the sign of a spin correlation, finiteness and regime labels. The accuracy test is weaker than the auditor says: its U tolerance (15 meV) is three times the whole thermal signal, and it passes with the stochastic contribution removed.
- Evidence: f5.py, f5b.py, f5c.py, m3.py (in-memory mutants).
The accuracy test passes with dim_rem -> dim, x1.3, x0.5, x3, uniform Krylov weights, observables x3+1, one sample repeated, and stochastic energies +100 meV. It also passes with the stochastic part deleted: 'stochastic part dropped entirely: U dev [0 -0 -0.08211] C dev [0 -0 -0.15664]'.
Tolerance vs signal: 'test tolerance [15.1 15.1 15.3]' meV, 'thermal part U(T)-U(100K) exact [0. 0.4071 5.10922]'.
The stochastic branch is also entered by test_weak_vs_strong_bilayer (8 sector solves) and ..._multiorbital_wannier_kanamori_path (38; dims to 4900, krylov 45). The latter FAILS for x3+1 and -5x+1 but passes x3, x0.5, x3 weight and +100 meV.
'nn=N^2/L^2 | sum rule test PASS'.
- Impact: Moderate. The engine is correct now (checked independently), but almost any regression in weights, energies, entropy or error bars of the stochastic branch would pass the test suite. The repository rule that tolerances be relative to the signal is not met.

### FTLM-6: Observable estimator is not the Jaklic-Prelovsek one it claims; small bias that more samples do not remove

- Status: **confirmed**, documentation
- Location: src/equipoise/tpq.py:2928 and 3036-3056
- Claim: The code uses the Ritz-diagonal approximation instead of the Jaklic-Prelovsek observable estimator that the docstring names. It is biased at finite krylov_dim for operators that do not commute with H, but has up to 5 times less noise at low T. This is a reasonable variance trade that should be documented, not a robustness failure.
- Evidence: f6.py, own H and own batched Lanczos, both estimators, T=600,1000,2000,4000 K.
6-ring (3,3), U=4t, krylov 15, 4000 vectors: dbl 'package-type rel [0.008 0.020 0.008 0.000] z [3.6 10.8 5.8 0.4]', 'textbook z [1.9 1.7 1.0 0.2]'. SzSz 'package-type rel [0.029 0.064 0.077 0.059] z [-12 -16 -19 -22]', 'textbook z [1.0 0.9 0.5 0.1]'.
7-ring dim 1225, krylov 45, 1500 vectors: SzSz 'package-type rel [0.002 0.011 0.021 0.022] z [-0.8 -2.3 -4.6 -8.1]', 'textbook z [-1.2 -1.3 -1.1 -1.0]'; dbl below 0.15%.
Error per 16 vectors at 600 K, dbl: package 0.0034, textbook 0.0170.
Conserved quantities are unbiased: m5.py, 400 seeds, all |z| < 1.9.
- Impact: Low at defaults: about 2% on high-T spin correlations and below 0.2% on double occupancy (dim 1225), under one error bar at 16 samples. At krylov_dim 15 it reaches 8% of <SzSz>. Raising n_samples does not remove it; raising krylov_dim does.

### FTLM-7: Grand-canonical chi_spin_zz in a field is the fixed-mu response, while specific heat is corrected to fixed <N>

- Status: **confirmed**, documentation
- Location: src/equipoise/tpq.py:3401-3407; docstring 3155-3157
- Claim: As stated, with one restriction: at integer filling the two derivatives agreed in every case I ran (<N>=3, 4), because charge fluctuations are frozen by the gap. It matters only for fractional <N> in grand_canonical with a Zeeman energy comparable to kT.
- Evidence: f7.py, own ED finite difference and own analytic Var(Sz)-Cov(Sz,N)^2/Var(N), 4-ring, t=100, U=800 meV, <N>=3.5:
'B=0 T=5: dM/dh|N 9.3787e-03 dM/dh|mu 9.3787e-03 pkg 9.3787e-03'
'B=5 T=5: dM/dh|N 6.1569e-03 (analytic 6.1569e-03) dM/dh|mu 7.7678e-03 pkg 7.7678e-03'
'B=10 T=5: 2.2392e-03 / 5.8090e-03 / pkg 5.8090e-03'
'B=10 T=20: 2.0987e-03 / 2.2216e-03 / pkg 2.2216e-03'
At integer <N>=3 and <N>=4 both derivatives and the package agree to all printed digits at every field and temperature tested.
- Impact: Low. It needs a fractional filling, grand_canonical, and a field of several tesla at a few kelvin (26% at 5 T and 5 K, factor 2.6 at 10 T and 5 K, 6% at 10 T and 20 K). The fixed-mu susceptibility is a legitimate quantity; only the label is missing.

### FTLM-8: n_elec_window truncates particle sectors with no dropped-weight report or documentation

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:3286-3291
- Claim: As stated. The only trace of the truncation is sectors_used in the result (n_sectors in the summary). No dropped-weight estimate is given.
- Evidence: f8f9.py, own full-Fock ED, 6-ring, t=100, U=200 meV, <N>=5, T=300,1000,3000 K:
'own full U [-87.9548 -59.1767 -8.9077] S [3.2612 7.6357 10.6165]'
'window None' reproduces this.
'window 0 N sectors [4, 5, 6] U [-88.0896 -62.395 -13.9853] S [3.1997 7.0845 9.9341] <N> [5. 5. 5.]'
'window 1' is identical to window 0.
'window 2 U [-87.9575 -59.9489 -11.3787] S [3.2601 7.5338 10.4062] <N> [5. 5. 5.]'
'window 3 U [-87.9548 -59.2522 -9.6381]'
No warning. The parameter does not appear in the docstring. sectors_used does list the sectors kept.
- Impact: Low, since it is opt-in and the default is exact in N. With window 1, U is off by 5% and S by 7% at 1000 K on a weakly correlated 6-ring.

### FTLM-9: target_n_elec silently rounded (canonical_n) or ignored (fixed_sector) while the result repeats the request

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:3250, 3263-3270, 3508
- Claim: As stated. In addition, fixed_sector accepts impossible targets such as 99 electrons on 3 orbitals without an error.
- Evidence: f8f9.py, 3-site chain, model (n_up, n_down) = (1,1):
'canonical_n target 2.5 -> n_elec_target 2.5 summary 2.5 <N> [2.] sectors [(0,2),(1,1),(2,0)]'
'canonical_n target 3.5 -> n_elec_target 3.5 summary 3.5 <N> [4.]'
'canonical_n target 2.4 -> 2.4 <N> [2.]'
'fixed_sector target 4 -> n_elec_target 4.0 <N> [2.] sectors [(1, 1)]'
'fixed_sector target 99.0 -> n_elec_target 99.0 <N> [2.]' (above the maximum of 6 electrons, not even range-checked)
No warning in any case.
- Impact: Low. mean_electron_count shows the filling actually computed. A doping scan with fractional targets in the default ensemble gives a staircase instead of an error.

### GCTA-1: Twist-averaged pair correlations of bonds crossing the cluster boundary lack the Bloch phase; default probes include such bonds

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:3853-3873 (pr_raw/pr_conn accumulation), default probes at :1452-1462 taken from hop_bonds[:6]
- Claim: The defect is in the default probes. hop_bonds[:6] (tpq.py:1464) includes boundary bonds and labels them 'bond(a,b)', but the bare operators measure the pair at the cluster-coordinate displacement. That number is a correct, translation-invariant correlator of a different pair (distance 3 on a 4-site chain), not a meaningless average, so explicit pair_probe_quads are fine if read as cluster coordinates. This convention is undocumented. The report's statement that 2x2 clusters are correct holds only for one-site cells: models with two or more sites per cell are wrong already at L=2, honeycomb 2x2 included.
- Evidence: Own Jordan-Wigner ED (a1.py), chain L=4, U=4t, n=0.8, T=200 K, 8 twists, (raw, conn). Code: bond(0,1)_(2,3) -0.004989/-0.003581; bond(0,3)_(1,2) +0.059186/-0.007298. Own, with c_4=e^{i phi}c_0: (0,1)(2,3) and the nearest-neighbour pair across the boundary (3,4)(1,2) are both -0.004989/-0.003581. Own, bare c_0: +0.059186/-0.007298, equal to the code. U=0 infinite chain: NN -0.008836, distance-3 pair +0.096844. mu matches to 1e-6.
Two-site cells fail at L=2 too (b1.py, b2.py). Uniform chain with 2 sites per cell, shape (2,): same two values as above. Honeycomb (2,1), U=300: default bond(0,3)_(1,2) 0.10422/-0.00355; own with the true NN image -0.00133/-0.00002.
Default pairs that contain a pure boundary bond: chain L=6 3/9, square 3x2 5/7, 4x2 5/7, honeycomb 2x2 5/7, square 2x2 0/2.
- Impact: High for anyone reading the default pairing table: raw values have the wrong sign and are about 10 times too large, and connected values are off by a factor of 2 or more. Wannier models with several sites per cell are affected on the default 2x2 shape. Quads chosen by hand inside the cluster are correct.

### GCTA-2: Structure factors at q off the cluster momentum mesh are silently wrong

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:3890-3896; docstring :3580-3583
- Claim: The formula is right at every momentum the periodic cluster supports. At other q the code returns the open-window interpolation of the cluster correlator, which is not the structure factor at that q; twists do not add new q. The numbers in the report are correct. A periodic cluster does not define S(q) there, so this is missing input validation and documentation rather than a wrong formula, hence the lower severity.
- Evidence: a2.py: U=0 chain, T=300 K, n=0.8, 16 twists, against my own 2*mean f_k(1-f_{k+q}) on 5040 k. q/pi = 0, .25, .333, .5, .667, .75, 1:
inf .0906 .2533 .3343 .4987 .6572 .724 .7959
L=2 .0906 .1939 .267 .4433 .6196 .6927 .7959
L=3 .0906 .2903 .4054 .5942 .6572 .6464 .5942
L=4 .0906 .3463 .4408 .4987 .5289 .5957 .7959
Values agree exactly where q*L is a multiple of 2 pi. Off the mesh the errors are 5 to 37 percent, and 25 percent at q=pi for L=3. 4*S_s = S_n to 1e-15 at U=0. No warning is raised, and the docstring gives no restriction on q.
- Impact: Moderate. A plot of S(q) along a path, or q=pi on an odd edge, is silently off by up to about a third. Users who restrict q to 2 pi n/L get exact cluster values. A warning or an error for off-mesh q would be enough.

### GCTA-3: No statistical, twist or finite-size error is returned, and the result does not say it is stochastic

- Status: **partly confirmed**, robustness
- Location: src/equipoise/tpq.py:2488-2542 (TwistAveragedThermodynamicsResult), docstring :3576-3578
- Claim: The missing error information and the unconditional docstring statement are confirmed. The quoted -0.233 and 0.158 errors are not from default arguments: t6_stoch.py uses n_twist_grid=2 and t'=-20. They are also relative errors on C = 3e-4 R per cell at 50 K, i.e. below 1e-4 R absolute. With the default 4 twists the sampling error is 0.1 to 2.5 percent, with no clear growth at low T in my runs. The twist-grid error is the large one: 26 percent (U=0) to 44 percent (U=6t) at 150 K for the default 2x2, 4x4 setup.
- Evidence: a3.py: GCTA result fields matching err/method/sample/exact/sector: []. FermionFTLMResult has method_used, n_samples and *_err.
U=0 chain L=7, n=0.8, default 4 twists, relative error of C at 50/100/200/400/1000 K: seed 42: .011 .012 .002 -.011 .004; seed 7: .008 .008 -.005 -.025 .017; seed 2026: .002 .001 -.009 0 .002. L=6 (all sectors exact): 0.
So 'machine precision at U=0' fails once a sector exceeds 512 states.
a8.py: square U=6t, n=.85, T=150 K, C/R on 2x2: 4x4 twists .099, 8x8 .1763, 12x12 .1772. At U=0: 4x4 .1354 against infinite lattice .1826.
- Impact: Moderate. The noise is small, but the default 2x2, 4x4 setup can be off by a factor of 1.8 in C at 150 K, and nothing tells the user to converge the twist grid. This is a missing diagnostic; no formula is wrong.

### GCTA-4: mu(T) in a charge gap is an arbitrary bisection point and depends on the order of temperatures

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:3086-3123 (_bisect_chemical_potential, |n-n_target| <= 1e-11), used at :3823
- Claim: mu is arbitrary within the gap whenever the gap exceeds roughly 50 kT. It then depends on the bracket and on the hint, and it occurs for a single temperature as well. Band insulators are affected, not only Mott states. If the lower bracket edge already lies in the gap, 'if n_lo >= n_target: return lo' (tpq.py:3110) returns that edge, here -2000 meV. Density, E, C, S and chi stay correct; only chemical_potential_meV is wrong.
- Evidence: a4.py: half-filled chain L=4, 4 twists, where particle-hole symmetry gives mu=U/2.
Ascending T = 50, 100, 300, 1000 K: U=400: 203.125 200 200 200; U=600: 250 299.805 300 300; U=800: 500 375 400 400; U=1200: 500 500 599.998 600. Descending T: exact in all cases. Density error at most 2.4e-12.
Single-temperature runs at U=800: 100 K 375, 50 K 500, 200 K 399.9996. The order of temperatures is therefore not needed for the error.
Own ED charge gaps: 239, 390, 558, 905 meV.
Band insulators (b5.py): band centres +-2500 meV give mu=-2000 at 100 K and 0 at 300 K (exact 0); centres (-1000, +500) give 0 at 100 K (exact -250).
- Impact: Low to moderate. It affects only the reported mu of gapped systems at low T, by tens of meV up to the order of the gap. It matters when mu(T) is read for level alignment or a gap estimate. Metals are unaffected.

### GCTA-5: Tests do not constrain the GCTA structure factors, double occupancy or spin bond correlations

- Status: **confirmed**, misleading_verification
- Location: tests/test_open_hull_defect_wannier_gcta.py:529-585; CHANGELOG.md:38
- Claim: Confirmed. The gap is wider than reported: the sign and normalisation of the GCTA pair correlators, and the connected subtraction in S_n, are also unconstrained. Only P_conn=0 at U=0 for pairs inside a 2-site cell is really tested. The changelog wording 'analytic and exact-enumeration verification for ... connected pairing and structure factors' overstates this.
- Evidence: Own mutations on a private copy (a5.py), running the pairing/structure-factor class, the GCTA U=0 test and the multi-solver FTLM test. A search of tests/ shows only two files call the GCTA function.
S_s*0.01 with S_n*50 -> OK
q -> 0.2 q -> OK
S_n without the per-twist <n><n> subtraction -> OK
double occupancy set to 0 -> OK
spin bond correlation sign flipped -> OK
pair raw and conn multiplied by -3 -> OK
negative control, one Wick term removed -> FAILED (failures=1)
cross_check.py contains no GCTA entry.
- Impact: No wrong number today: the values agree with my own ED to 1e-13 at allowed q. A later normalisation, sign or unit error would pass CI, and GCTA-1 did.

### GCTA-6: Intersite V (and J) is dropped silently when the cluster has length 1 along that bond

- Status: **confirmed**, wrong_result
- Location: src/equipoise/lattice_graph.py:2768-2782 ('if u_g != v_g'), reached from run_twist_averaged_fermion_thermodynamics
- Claim: As stated. The 'if u_g != v_g' skips are at lattice_graph.py:2786 (V) and 2792 (J) and date from commit 1dd59e1, before the audited range; the new GCTA function reaches them. Only bonds that return to the same orbital are dropped; A-B bonds in a multi-site cell at L=1 are kept.
- Evidence: a6.py: square lattice, U=400, n=1, T=300 K, V_y=0 then 150; E/site and mu:
shape (4,1): -61.0400, 200.0 then -61.0400, 200.0 (unchanged)
shape (2,2): -92.9252, 200.0 then 27.8562, 500.0
shape (1,4): -61.0400, 200.0 then 72.2170, 500.0
No warning. The (4,1) model built with V_y=150 and J_y=30 has density_bonds [] and exchange_bonds []; the (2,2) model has two density bonds of 300. The hopping on the same self-bond is kept with its twist phase (onsite -152.97 = -2t cos 0.7).
- Impact: Limited to extended-Hubbard or V/J kernels on shapes with a length-1 axis along the bond. There an interaction term disappears: about 120 to 130 meV per site in E and 300 meV in mu for V=150 meV, with no message.

### GCTA-7: n_elec_window truncates the grand-canonical sum with no documentation or edge-weight check

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:3714-3721; docstring :3569-3584
- Claim: The mechanism, missing documentation and missing edge-weight report are confirmed. For the plain chain the loss of S_n(0) with window 1 is 1 percent at 300 K, 13 percent at 600 K and 29 percent at 1000 K. The 7 and 20 percent in the report belong to that script's own model parameters.
- Evidence: a7.py: chain L=4, 4 twists, n=0.85, ratio to the full ensemble at T=100/300/600/1000 K.
U=0 window 1: C 1 .974 .925 .945; S_n(0) 1 .988 .867 .713; P_conn 0 -.0001 -.0018 -.0060 (exact 0); mu shift 0 -.1 -1.2 -2.6 meV; density .85 throughout.
U=0 window 2: S_n(0) 1 1 .994 .962. Window 3: .999 or better.
U=400 window 1: S_n(0) 1 1 .987 .936.
'n_elec_window' is absent from the docstrings of both run_twist_averaged_fermion_thermodynamics and run_fermion_ftlm_thermodynamics.
- Impact: Low. The parameter is opt-in and the default is the full ensemble. Window 1 on a weakly interacting metal underestimates charge fluctuations at high T, and U=0 Wick cancellation no longer holds.

### GCTA-8: CHANGELOG lists classes and functions for this feature that do not exist

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:12
- Claim: The entry names 12 symbols that do not exist, not 7. Two are in tpq, five in cluster_expansion, three in abinitio and two in phase_stability. Only 2 of the 14 listed names are real.
- Evidence: I imported every module named in CHANGELOG.md line 12 and tested hasattr for each listed name. MISSING, 12 names:
phase_stability: GrandPotentialHullPoint, GrandPotentialHullReport
cluster_expansion: DefectSiteEnergySpec, DefectPairInteractionSpec, DiluteDefectEquilibriumReport, build_binary_defect_lattice_gas_ce, evaluate_dilute_defect_fermi_dirac_equilibrium
abinitio: SupercellWannierShellSummary, summarize_supercell_wannier_shells, unfold_supercell_wannier_to_unit_cell
tpq: PairingBondTerm, SiteStructureFactorSpec
Only ideal_diatomic_gas_delta_mu_eV and compute_grand_potential_hull_stability exist.
- Impact: Imports copied from the changelog fail at once. No numerical effect.

### WAN-1: Projected-Wannier H(R) uses a rectangular index box, not Wigner-Seitz vectors: wrong hoppings and bands for hexagonal and body-centred cells

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:7805-7834 (_signed_axis, raw_blocks); docstring :7480
- Claim: The R set is an index box with Nyquist splitting, not the Wigner-Seitz cell the docstring names. Two corrections. (1) Odd meshes are wrong too, not only even ones. (2) "Orthogonal cells are unaffected" holds only for one atom per cell. With several atoms the minimum of |R+tau_j-tau_i| matters: tetragonal, two atoms, nkz=2 gives a 0.494 eV band error (see missed A).
- Evidence: v1.py, v3.py (own writer, own Wigner-Seitz sum).
`(4,4,1) (-1,0.3) BW=9.00 parser max err=0.9115 WS max err=2.9e-15 ... fourier_err=1.3e-15`; `t(2,1)=0.15 t(-2,1)=0.15`; C3 breaking `parser 1.465 exact 4.4e-15`.
`(6,6,1)` with 3 shells: `0.0000`; with a 4th shell of 0.02: `0.1156`, C3 breaking 0.154. 8x8 and 12x12 with 4 shells: `0.0000`.
Odd meshes also fail: `(3,3,1) 0.7887`, `(5,5,1) 0.3726`, WS about 5e-15.
QE's own ibrav=7 cell, t,t',t'': `(4,4,4) BW=3.41 max err=0.3971 WS=1.1e-15`; 6x6x6 and 8x8x8: 0.0000.
- Impact: High for 3x3 to 5x5 meshes on hexagonal cells, and for 4x4x4 on body-centred primitive cells. On 6x6 hexagonal it starts only at the 4th-neighbour hop (sqrt(7) a), so it is usually tens of meV. It is negligible from 8x8 on if hoppings decay normally.

### WAN-2: K-POINT entries in atomic_proj.xml are never read: a shifted or reordered full mesh gives a wrong model with all reported errors near 1e-15

- Status: **confirmed**, robustness
- Location: src/equipoise/abinitio.py:7717-7723 (k_cryst assumed), :7782-7790 (kz0 guard and FFT), :7867-7883 (Fourier check)
- Claim: The docstring does state the precondition (mesh from k=0, kz fastest), so this is an unchecked documented requirement, not a wrong formula. The file holds the K-POINT entries that would show the violation. kpoints_crystal is accepted but undocumented, and it corrects neither a shift nor an order. The kz0_slice guard cannot fail without it.
- Evidence: v2.py, 2-orbital square model, 6x6x3.
`shift 1 1 0 H11(1,0,0)=-0.3464-0.2000j ... max band err=0.6555 proj_err=6.7e-16 fourier_err=1.2e-15 maxIm=2.0e-01`
`shift + kpoints_crystal`: same H, `fourier_err=6.6e-01`.
`6x6x1 kx fastest H11(1,0,0)=-0.3000 (true -0.4) max band err=0.2211 fourier_err=6.7e-16 maxIm=9.2e-17`
`kz shifted 0 0 1, kz0_slice: H12(0,0,0)=(0.15+0.12j) true 0.27 no error raised`.
A file with 8 identical Gamma points is also accepted as 2x2x2.
QE kpoint_grid.f90 confirms that automatic grids run kz fastest, with offset k/2/nk.
- Impact: Shifted QE meshes are common, so silent misuse is plausible: the bands come out rigidly shifted in k. A reordered mesh is contrived, because pw.x automatic grids and usual k lists have kz fastest.

### WAN-3: Supercell unfolding of a model from a coarse k mesh assigns hops to the wrong primitive vectors, contrary to the docstring

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:8073-8098 (docstring), :8218-8243 (accumulation)
- Claim: The function transcribes its input exactly. The ambiguity is already in the coarse-mesh supercell model, whose own off-mesh bands are wrong, and the unfolded bands are exact at commensurate k. The docstring still promises to eliminate "all periodic minimum-image ambiguity for both intra-supercell and cross-boundary bonds". That is false for folded or Nyquist-split hops, and nothing warns. Both structures are passed, so the nearest image could be chosen.
- Evidence: v4.py, clean square lattice t=-430, t'=100 meV. The exact supercell model unfolds exactly.
`(2,2,1) SC kmesh (2,2,1) t(1,0,0)=-322.5 t(-3,0,0)=-107.5 max band err 787.0 std 107.5 | SC input model own off-mesh band err 494.5 | unfolded err at commensurate k 6.8e-13`
`(3,3,1) (1,1,1) t(1,0,0)=-286.7 max band err 1494.3 std 202.7`; `(3,3,1) (2,2,1) t=-358.3 std 101.4`; `(4,4,1) (1,1,1) t=-322.5`.
Same through parse_wannier90_hr with my own _hr.dat (3x3 cell): `(2,2,1) t(1,0,0)=-358.3 std 101.4`, `(1,1,1) t=-286.7 std 202.7`.
- Impact: High for typical supercell runs at Gamma or 2x2: the nearest-neighbour hop is 17-33 % too small and a perfect crystal shows about 100-430 meV of disorder. summarize_wannier_shells_and_sublattices has the same problem (Gamma-only 3x3: `(3.9,24,-430),(7.8,12,-430)`; exact is 36 bonds at 3.9 A).

### WAN-4: Reported projection quality numbers cannot fail, and kz_average reports a Fourier error of 0.0 that was never computed

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/abinitio.py:7681-7690 (max_eig_err), :7867-7883 (max_fourier_err), docstring :7481-7482
- Claim: Both eigenvalue errors are zero by construction in top_weight mode. The claim that the docstring does not say so is wrong for the grid error, because it says reproduction is guaranteed. In smooth_window mode the projection error is a real quantity. The clear defect is kz_average, which returns the initial 0.0 for a quantity never computed.
- Evidence: v2.py. Projections replaced by random unitary matrices: `mean_subspace_weight 0.9025, min_svd_singular_value 0.95, max_band_projection_eigenvalue_error_eV 8.9e-16, max_grid_fourier_eigenvalue_error_eV 1.6e-15, max_imag_hr_eV 0.045`, with H11(1,0,0) off by 0.14 eV.
`kz_average: reported 0.0 actual max err at kz=0 grid points 0.12`.
The docstring contains "guaranteeing both exact Hermiticity at all continuous k and machine-precision reproduction of the DFT grid eigenvalues": True.
- Impact: Moderate. A user can read 1e-15 as model quality, while the useful fields are min_svd_singular_value, mean_subspace_weight and max_imag_hr_eV. The kz_average value should be None or NaN.

### WAN-5: energy_window_eV is silently ignored at k points with fewer than M bands inside it

- Status: **confirmed**, robustness
- Location: src/equipoise/abinitio.py:7650-7655
- Claim: This holds for the default band_selection="top_weight" only. smooth_window refuses an empty window. The fallback to all bands is neither documented nor reported.
- Evidence: v2.py, target bands -1.304 to 1.668 eV:
`(3, 4) bands in window per k min/max 0 0 returned range -1.304 1.668 warn keys []`
`(50, 60) ... 0 0 returned range -1.304 1.668 warn keys []`
`(-0.5, 0.5) ... 0 2 returned range -1.304 1.668`
smooth_window with (50,60): `SolverRefusalError singular_atomic_projection_subspace: min SVD singular value 0.000e+00`.
- Impact: Moderate. A wrong window, unit or Fermi level has no visible effect, and the selection rule can differ between k points. For an isolated target group the result is still right.

### WAN-6: atom_indices_1based does not set the orbital sites of the returned model

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:7855
- Claim: H(R) and the bands are correct. Only the site assignment in the returned WannierTightBinding is wrong, and it falls back to range(n_orb) although the atoms were given.
- Evidence: v2.py, sites O1, Ti1, Ti2, atom_indices_1based=[2,3], no orbital_site_indices:
`orbital_site_indices [0, 1] expected [1,2]`
Shell summary of that model: `[(('O1','Ti1'), 3.656), ...] true d(Ti1-Ti2)=6.0`.
The docstring mentions neither atom_indices_1based, orbital_site_indices nor kpoints_crystal (search returned an empty list).
- Impact: Moderate. Everything that uses site indices (on-site blocks, shell summary, with_perturbation, unfolding) then acts on the wrong atoms without notice. Two orbitals on one atom are also treated as two sites.

### WAN-7: Spin-orbit projected-Wannier models are returned with spinor=False, which bypasses the guard in to_fermion_graph

- Status: **confirmed**, robustness
- Location: src/equipoise/abinitio.py:7857-7865 (no spinor argument); guard at :4674
- Claim: As stated. The one-body Hamiltonian is right. A spinor argument, as in parse_wannier90_hr, or a sentence in the docstring is missing.
- Evidence: v3.py, one spinful orbital with Rashba spin-flip hopping:
`band err 1.1e-15 spinor False`
`False accepted FermionGraphModel {'n_sites': 4, 'n_orbitals': 4, 'spinful': True, ... 'n_up': 2, 'n_down': 2}` for a 2-cell cluster that has 2 spatial orbitals
`True SolverRefusalError Spinor Wannier90 _hr.dat mixes spin up/down via complex SOC hopping`.
The only spin parameter is `spin_channel`. QE 7.3 write_proj.f90: `nspin_lsda = 1; IF ( nspin == 2 ) nspin_lsda = 2`, so the file cannot reveal a noncollinear run.
- Impact: Low to moderate: only spin-orbit users who continue to to_fermion_graph (or other code that tests .spinor) without setting wtb.spinor=True by hand.

### WAN-8: Shell averages drop bonds below min_abs_hr_meV, so mean, std and count are not shell averages

- Status: **partly confirmed**, robustness
- Location: src/equipoise/abinitio.py:7998-8010; docstring :7912-7916
- Claim: The threshold is a visible parameter and setting it to 0 gives the true average. The docstring does not say that weaker bonds are left out of mean, std and count. Ordered crystals are affected as well: when symmetry makes part of a shell zero, noise around 1e-3 meV decides whether the mean is -400 or -200 meV.
- Evidence: v5.py, 4x4 supercell, 12 of 32 nearest-neighbour bonds set to 0: `summary [(3.9, 40, -400.0, 0.0)] true mean -250.0 std 193.65`. With min_abs_hr_meV=0: `(3.9, 64, -250.0, 193.65)`, which is correct.
v8.py, ordered crystal, hop -400 meV along x and a small value along y: `0.0005 meV -> (3.9, 2, -400.0, 0.0)`; `0.002 meV -> (3.9, 4, -199.999, 200.0)`.
- Impact: Small to moderate. In disordered DFT models few first-shell hops lie below 1e-3 meV. It matters for symmetry-forbidden bonds, vacancies or a raised threshold; count shows it if the user compares it with sites times coordination number.

### WAN-9: max_spatial_std_meV omits hoppings whose average is zero

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/abinitio.py:8250-8258
- Claim: As stated. It needs every element of the R block to average below hr_cutoff_meV (1e-6 meV). R=(0,0,0) is exempt, so on-site modulation is always reported.
- Evidence: v4.py, 1x2 supercell with alternating +150/-150 meV hop along b:
`staggered +-150 along b: std 0.0 t(0,1,0) 0j (true std 150)`
Same model with a mean of 20 meV added: `std 150.0 t (20+0j)`.
- Impact: Low. Exact cancellation of a whole block is special and will not happen in DFT output. Computing the spread before the cutoff removes the case.

### WAN-10: Unfolding and shell summary pair orbitals by list position and ignore labels and species

- Status: **partly confirmed**, robustness
- Location: src/equipoise/abinitio.py:7953-7969 (summary), :8128-8147 (site map), :8172-8209 (orbital map)
- Claim: Pairing by list position is real and contradicting labels are ignored without a warning. It is not hidden, though: the reported std is large (150 and 50 meV), and sc_to_prim_orbital is the provided remedy for unfolding. In the species case H(R) is right and only the site index is wrong.
- Evidence: v5.py. Copy 2 lists its orbitals as (o1,o0) and the labels say so:
`onsite [50. 50.] labels ['o0','o1'] std 150.0 true [0,100]`
`with sc_to_prim_orbital=[0,1,1,0]: [0. 100.] std 0.0`
Shell summary: `crystal field {'Ti': {'o0': 50.0, 'o1': 50.0}} onsite std [50. 50.]`.
Origin shift: Ti supercell atoms at (1/2,1/2,1/2) `mapped to ['Sr'] disp 0.0`.
- Impact: Low. QE and usual Wannier90 projections list equal atoms in the same orbital order. The species case needs mixed perovskite origins between the two structures.

### WAN-11: Strip gauges with the default unwrap return R relative to moved atoms, contrary to the documented convention

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:7708-7715, :7741-7745; docstring :7483-7484
- Claim: As stated, with one limit: it happens only when a structure is passed. With orbital_frac_coords alone nothing is moved and the result is right. The returned model is a valid gauge with correct bands, but its R do not match the positions of the structure it is indexed to.
- Evidence: v3.py, atoms at z=0.10 and 0.85 (c=12 A), 3 A bond at R=(0,0,-1), file with position phases:
`strip_plus unwrap True structure H_AB at [(0,0,0)] summary dist [9.0]`
`strip_plus unwrap True frac only H_AB at [(0,0,-1)] summary dist [3.0]`
`strip_plus unwrap False structure H_AB at [(0,0,-1)] summary dist [3.0]`
`auto` behaves the same. No result key reports a shift.
- Impact: Low. Strip gauges are for files from other codes, and the default "none" is unaffected. The repository test builds its file with the moved positions, so it cannot show this.

### WAN-12: with_perturbation ignores site pairs that do not exist

- Status: **confirmed**, robustness
- Location: src/equipoise/abinitio.py:1148-1163, :1226-1228
- Claim: As stated.
- Evidence: v5.py, two sites 0 and 1:
`{'site_pair_hopping_scales': {(0, 7): 0.5}} accepted, change 0.0`
`{'site_pair_hopping_scales': {(1, 2): 0.5}} accepted, change 0.0`
`{'site_onsite_shifts_meV': {7: 1.0}} ValueError No Wannier orbitals assigned to site 7.`
`{'orbital_onsite_shifts_meV': {9: 1.0}} ValueError Orbital index 9 out of range [0, 2).`
- Impact: Low, but plausible: a 1-based pair gives a silently unperturbed model, and other functions of this module do use 1-based indices.

### WAN-13: The default out-of-plane tolerance of 0.001 A classifies slightly buckled in-plane bonds as out-of-plane

- Status: **partly confirmed**, robustness
- Location: src/equipoise/abinitio.py:1111, :1216
- Claim: The code does what it documents, so this is an impractical default, not a defect. A tolerance of 0.001 A turns the in-plane scale into a no-op for metal-oxygen bonds buckled by only 0.002 A, and nothing reports the classification.
- Evidence: v5.py, 1300 meV bond of 1.95 A, inplane_hopping_scale=1.1:
`dz 0 -> 1430; dz 0.0005 -> 1430; dz 0.002 -> 1300.0; dz 0.02 -> 1300.0; dz 0.27 -> 1300.0`.
The docstring states the rule: "bonds are classified as out-of-plane by |Delta r_oop| > out_of_plane_tol_angstrom".
- Impact: Affects multi-orbital models of relaxed buckled planes when the user keeps the default. A one-line parameter change avoids it.

### WAN-14: CHANGELOG names three supercell-Wannier functions that do not exist

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:12
- Claim: The same CHANGELOG line names five symbols that do not exist, not three. The other two are PairingBondTerm and SiteStructureFactorSpec, attributed to equipoise.tpq.
- Evidence: v5.py and v7.py:
`SupercellWannierShellSummary in CHANGELOG True eq False abinitio False`
`summarize_supercell_wannier_shells ... True False False`
`unfold_supercell_wannier_to_unit_cell ... True False False`
The real names are not in the CHANGELOG: `unfold_supercell_wannier_spatial_average in CHANGELOG False eq True`.
Also `PairingBondTerm in CHANGELOG True eq False abinitio False`, `SiteStructureFactorSpec` the same, and `tpq has PairingBondTerm, SiteStructureFactorSpec: False False`.
- Impact: Users following the release notes get an AttributeError or ImportError. No numerical effect.

### IO-1: projwfc parser: total DOS of a noncollinear run without spin-orbit is counted 1.5 to 2 times

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:5905-5908 (parse_qe_projwfc_output)
- Claim: Correct. The returned total is dos + pdosup. The factor is therefore 1 + pdosup/dos, between 1 (only spin-down weight at E_F) and 2 (only spin-up weight), not 1.5 to 2. It is about 1.5 for an unpolarised DOS and was 1.66 in my run. ldos_at_ef and the weights are right; only total_dos_at_ef and all fraction_at_ef are wrong.
- Evidence: Header checked in partialdos.f90 (qe-7.3.1, fetched from GitHub and GitLab, identical files): partialdos_nc without SOC writes ` E (eV) dos(E) pdosup(E) pdosdw(E)`, four columns. INPUT_PROJWFC.def documents the same layout. Own model (60 k-points, 5 d + 3 p bands per spin, own writer), verify-io-checks/v_pdos.py:
`exact: tot 2.8682 d(EF) 2.4446 frac 0.8523 occ 3.9107`
`nspin=2 tot 2.866999999999999 ... frac 0.8519009417509592`
`IO-1 nc, no SOC tot 4.767999999999997 d(EF) 2.4423999999999992 frac 0.5122483221476511`
`SOC tot 2.865999999999999 ... frac 0.8513956734124215`
- Impact: Every noncollinear run without spin-orbit coupling when pdos_dir is used. Collinear and SOC runs are correct. No warning is given.

### IO-2: PDOS results are 0.0 instead of unknown when no Fermi energy is available

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:5936-5939
- Claim: Correct. Three numeric fields (ldos_at_ef, occupied_weight, full_weight) are 0.0 where the value is unknown, and full_weight does not depend on E_F at all. The top-level fermi_energy_eV, total_dos_at_ef and fraction_at_ef are None, so an attentive user can notice it.
- Evidence: v_pdos.py, valid files, neither fermi_energy_eV nor pw_out given:
`IO-2 no E_F tot None d(EF) 0.0 frac None occ 0.0 full 0.0 sumfrac 0`, `ef None`.
The same files with E_F give `full 9.236077900685338`. Code: abinitio.py:5936-5939, the else branch returns 0.0, 0.0, None, 0.0, None. My own line trace confirms that 5939 is never executed by the tests. The headers written by projwfc.x contain no E_F, so the `EFermi =` fallback cannot apply to them.
- Impact: Affects the shortest call with pdos_dir. A script that reads only ldos_at_ef or full_weight sees an insulator or empty shells. Easy to repair with None or an error.

### IO-3: PDOS files of two calculations in one directory are silently summed

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:5892-5894 and 5913 (glob `*.pdos_atm#*`, tot_files[0])
- Claim: Correct. The docstring speaks of the files `accompanying` the given output, but the code neither checks nor reports the prefix. Stale files of the same prefix are mixed in the same way: a rerun with SOC leaves `(d)` next to `(d_j1.5)` files, which have different names (from the code, not run).
- Evidence: v_pdos.py, the same run stored under the prefixes `fe` and `fe_U4` in one directory:
`nspin=2 tot 2.867 d(EF) 2.4424 frac 0.8519 occ 3.9115`
`IO-3 two prefixes tot 2.866999999999999 d(EF) 4.8847999999999985 frac 1.7038018835019184 occ 7.8229108256789734 full 18.472155801370675 sumfrac 1.9986048133937915`
INPUT_PROJWFC.def: filpdos defaults to the prefix, so the files go to the working directory.
- Impact: Moderate: likely in directories with a U scan or several structures under different prefixes. The user can avoid it with one directory per run. The sum of fractions above 1 shows it, but nothing in the code looks at that sum.

### IO-4: k-resolved PDOS files are read with the k index as energy

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:5902-5909 and 5932-5935
- Claim: Correct. The numbers are not always implausible: when E_F lies between 1 and the number of k-points, the parser returns a finite `DOS` equal to an energy value, with fraction 1.0 and a full weight of 10 for a d shell. A test for `ik` in the header would catch it.
- Evidence: partialdos.f90 writes `# ik ` and `(i5," ")` before the energy when kresolveddos is true. v_pdos.py, 3 k-points:
`IO-4 kresolved ef=6.313 tot 0.0 d(EF) 0.0 frac None occ 10.0 full 10.0`
`IO-4 kresolved ef=2 tot 13.0 d(EF) 13.0 frac 1.0 occ 5.0 full 10.0`
The values are the k index and the energy column, integrated over each other.
- Impact: Low to moderate. Such files are meant for fat-band plots and the docstring does not say they are supported. If they are passed, everything returned from the PDOS files is meaningless and no message appears.

### IO-5: Fixed-moment runs: the two Fermi energies are averaged for both spins

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:5879-5880
- Claim: Correct. In my case the DOS at E_F is 1.9 times too large and the occupied d weight 14 % too small. The order of magnitude quoted by the auditor belongs to his more extreme band positions. The averaged value is returned as `fermi_energy_eV`, but nothing says that it is an average of two.
- Evidence: pw.x format 9041 (`the spin up/dw Fermi energies are ',2F10.4,' ev'`) read in print_ks_energies.f90. v_pdos.py with E_F(up) = 7.0, E_F(down) = 5.6:
`IO-5 two E_F tot 2.841 d(EF) 2.419 ... occ 3.879856312839487`
`used ef 6.3 per-spin exact tot(EF) 1.4922 d occ 4.5174`
- Impact: Only fixed-moment calculations (tot_magnetization) whose E_F is taken from the pw.x output. There a single averaged level is not a meaningful Fermi energy.

### IO-6: PDOS channel lost for labels such as C-h; crash on three-digit exponents

- Status: **confirmed**, robustness
- Location: src/equipoise/abinitio.py:5771 and 5915 (regular expressions), 5932 (np.loadtxt)
- Claim: Correct. Part (a) loses the channel silently. Part (b) needs an energy step much larger than the broadening (for example DeltaE = 0.1 eV, degauss = 0.0005 Ry) together with a nearly vanishing projection, and it stops with an error rather than a wrong number.
- Evidence: INPUT_PW.def (qe-7.3.1), atom label: `"X_*" or "X-*" (e.g. C1, C_h; ...)`. v_pdos.py:
`IO-6 label C-h channels 0 states 0 []`; `C_h`, `C1` and `Fe` give 1 channel and 1 state each.
`IO-6b ValueError could not convert string '0.310-103' to float64 at row 0, column 2.`
I tried to refute (b) because partialdos.f90 restricts the sum to about 5 degauss. For DeltaE >> degauss the window still spans one or two grid steps: `ie_delta 1 x 20.6 w0gauss/degauss 1.1e-85 times a symmetry-forbidden projection 1e-20: 1.1e-105`.
- Impact: Low. The hyphen form is allowed but unusual; the underscore and digit forms work. Part (b) is rare and loud.

### IO-7: CIF export of a left-handed cell writes the mirror image; a given space group gets only the identity operation

- Status: **confirmed**, robustness
- Location: src/equipoise/abinitio.py:7375-7442 (export_cif_structure)
- Claim: Correct. The inversion is inherent to the CIF cell description; the defect is only the missing warning or axis change. The symmetry list is incomplete for the named group, but since all sites are written, the re-read structure is right.
- Evidence: v_cif.py, own reader, four-atom chiral cluster:
`right-handed det 230.83 chirality in 15.2576 own reader 15.2576 package parser 15.2576`
`left-handed (a<->b) det -230.83 chirality in -15.2576 own reader 15.2576 package parser 15.2576`
With 'P m -3 m', 221: the file names that group and lists only `'x, y, z'`.
Everything else is right: 300 random right-handed triclinic cells with coordinates from -1.5 to 1.5 and 1/3, 2/3: `metric 1.37e-08, frac 4.996e-11`, `species/label errors 0`. Cells exported with 'F m -3 m' (conventional 8 sites, primitive 2 sites) are read back with the same sites and volume.
- Impact: Low: only chiral crystals given with left-handed lattice vectors. The inconsistent symmetry statement could mislead a program that expands sites from the group number instead of the listed operations.

### IO-8: Harrison helper: the exponent 3.5 is documented for d-p-d super-transfer but belongs to one p-d hop

- Status: **partly confirmed**, documentation
- Location: src/equipoise/abinitio.py:1279-1290 (harrison_distance_hopping_scale)
- Claim: The docstring is ambiguous rather than plainly wrong. 3.5 is the exponent of one p-d hop and also of the empirical perovskite bandwidth rule W ~ d^-3.5. For a downfolded hopping V_pd^2/Delta at fixed Delta the exponent is 7 (8 with the later V_pd ~ d^-4). The text should say which quantity is scaled and cite the source. Formula, sign, and the values 5 and 2 are right.
- Evidence: V_pd ~ d^-7/2 of the 1980 book is confirmed through secondary sources (arXiv:1501.06458, as quoted in a search result; repository downfolding.py:3067). A single V_pd scales as d^-3.5, V_pd^2/Delta as d^-7. But the wording of the docstring follows a common convention: arXiv:0708.1963 uses W ~ cos((pi - theta)/2)/d^3.5 for the bandwidth of Mn 3d orbitals coupled through O 2p, and cites for the radial part `W. A. Harison, The Electronic Structure and Properties of Solids (Freeman, San Fransisco, 1980), Chap. 19, p.430`. A search attributes the same expression to Radaelli et al.; I did not read that paper.
- Impact: Small. A user who applies the default to a perturbative d-p-d Wannier hopping gets half of the relative change (7.3 % instead of 15 % for a 2 % shorter bond). A user who follows the manganite bandwidth rule gets what the literature uses.

### TV-1: No cross-check suite covers fermion FTLM, twist averaging, projected Wannier, unfolding, projwfc or CIF export, but their modules count as strongly verified

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py; docs/verification_map.json; README.md:126, 142, 145
- Claim: Correct. The README sentence is true at module level, but the map cannot show that 3109 added lines (git diff --stat: 1494 + 1615) have no cross-check. No text claims a cross-check for these functions explicitly.
- Evidence: Read from docs/verification_map.json with my own script. Subject tpq: tpq_u_vs_exact_gibbs, tpq_chi_vs_exact_gibbs, tpq_realtime_sqw_vs_exact_lehmann_z (all spin models). Subject abinitio: 5 checks, 3 of them self_consistency. Word counts: projwfc 0, gcta 0, harrison 0, cif 0, fermion_tpq 0; unfold 10, all in the SDW suite. README:126: `Of 85 modules, 85 are under a strong check`. crossover_ok (cross_check.py:2341-2351) uses weak regimes, tj_ed and regimes_consistent; the last one comes from `hubbard_ed` for this model (fluctuation_pairing.py:3035-3042), so cluster_ftlm has no influence. README and docs do not contain the names of the new functions.
- Impact: A reader who relies on the map takes these solvers for cross-validated. The unit tests are their only safeguard.

### TV-2: Mutation test: 57 of 97 single physics errors in the new code pass all tests

- Status: **confirmed**, misleading_verification
- Location: tests/test_fermion_ftlm_gcta_and_sublattice_gap.py, test_open_hull_defect_wannier_gcta.py, test_projected_wannier_landau_and_threads.py, test_abinitio_qe_paw_enhancements.py, test_weak_strong_and_hubbard_tj_pairing.py
- Claim: Correct in substance. GCTA with an interaction is tested only through hubbard_u for one orbital, and only by two inequalities. The auditor's file all.txt lists the inverted Harrison ratio (A01) as a survivor; that is wrong, it is killed by test_wannier_tight_binding_with_perturbation_and_harrison_scale. The stated total 40/57 already allows for it. Five of his survivors are equivalent mutants by his own account, so 52 of 92 is the fairer count.
- Evidence: Own mutation run (verify-io-checks/mut/vrun.py) with a larger test set that includes test_tpq_and_cpp_ftlm.py and the five-solver and Hubbard-to-tJ tests the auditor had deselected: 33 mutants, 31 survived, 2 killed (chosen mostly to re-test claimed survivors, so this is no unbiased rate). Survivors include gcta_kernel_ignored, gcta_field_ignored, gcta_density_per_orbital, gcta_site_scale_1, canon_multiplicity_1, ftlm_chi_beta_missing, ftlm_gc_C_no_fixedN, szsz_factor4, sq_phase_2pi, proj_meV_unscaled, proj_spin2_energies and unfold_transposed. Each run: `30 passed`. Recorded calls in the two test files: every GCTA call has `num_wann 1, kernel False, hz 0.0`. The present code is right in these branches: v_gcta_ed.py (own Fock-space ED, 2 orbitals, Kanamori + V kernel, two twists, field 0 and 30 meV) `max rel diff mu,E,C,S,chi 1.3e-10`.
- Impact: No present error, but later edits of the main outputs would not be noticed. One small ED test (10 s) closes most of the gap: my two ED scripts detect all 14 tpq mutants I gave them.

### TV-3: The 'multi-solver' reference for FTLM is a copy of the same Hamiltonian code; common sign errors pass

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_fermion_ftlm_gcta_and_sublattice_gap.py:292-297; src/equipoise/tpq.py:1493-1597 and 2602-2747
- Claim: The FTLM and TPQ copies share the Hamiltonian code, so the comparison tagged `# analytic` is self-consistency; confirmed. Wrong is the conclusion that t_atom.py proves the present signs or that the isolated atom is a sufficient reference: its spectrum does not depend on the sign of spin flip or pair hopping. The signs are nevertheless right: my own Fock-space ED of the open dimer agrees with E, C, S and chi to 2e-13 relative.
- Evidence: Double mutants with test_tpq_and_cpp_ftlm.py included: BOTH_Jflip_sign, BOTH_pairhop_sign, BOTH_V_half and BOTH_Jzz_dropped all `SURVIVED | 30 passed`. An error in the FTLM copy alone is killed. But the proposed atom cannot see the signs. Own ED with flipped signs (v_sens.py), T = 900 K, (E, C, S, chi):
ok, spin flip wrong and pair hop wrong all give `[6.01537771e+02 8.51863780e-01 9.33116316e+00 1.10729000e-03]`, and also agree with a crystal field.
A two-site dimer with inter-orbital hopping does see them: E = `2033.31` (ok), `2037.60` (spin flip wrong), `2034.17` (pair hop wrong).
- Impact: The sign of the Hund spin-flip and pair-hopping terms and the size of V are protected by no test. The remedy must be a cluster with inter-orbital hopping (or the C++ sector solver as second code), not the atom.

### TV-4: The only stochastic FTLM check cannot see a temperature error of 30 % (energy: 100 %)

- Status: **confirmed**, misleading_verification
- Location: tests/test_fermion_ftlm_gcta_and_sublattice_gap.py:304-306
- Claim: Correct, with one number changed: the C tolerance at 800 K is about 25 error bars, not 38 (0.670 against a mean error bar of 0.027 J/mol/K; the energy tolerance is about 1000 error bars). The weight mutants show more than the temperature test: even replacing the stochastic trace weight dim_rem/R by 1/R passes.
- Evidence: v_stoch.py, 120 seeds, same model: `false alarms 0 /120`; `T x 1.3 (True, True)`, `T x 0.8 (True, True)`, `T x 1.4 (True, False)`, `T x 2.0 (True, False)`; `constant u=u(100K): True`.
`tol u [15.1 15.1 15.3]` against `u [336.93 337.34 342.04]`.
Tolerance / seed scatter at 800 K: u 1046, C 25.9.
Error bars usable: `z(C) rms [0. 1.16 1.09]`.
Surviving mutants: flat Lanczos weights, the factor dim_rem dropped entirely, dim instead of dim_rem, no projection, error bars 0.
- Impact: The branch used for every sector above exact_dim_threshold is practically untested. In the two FTLM/GCTA test files one single stochastic sector, with real hoppings, is solved.

### TV-5: The CIF 'round trip' test checks only the number of sites and the volume

- Status: **confirmed**, misleading_verification
- Location: tests/test_projected_wannier_landau_and_threads.py:455-463
- Claim: Correct. The coverage count agrees with the auditor's 191/1572; the difference is only how statements are counted. The first synthetic projwfc text does have several lines per atom without spin; the spin-polarised one has a single shell. The exporter itself is right (see IO-7).
- Evidence: Own mutants, all `SURVIVED | 30 passed`: cif_alpha_beta (angles exchanged), cif_xz_swapped, cif_x_negated (the written structure is the mirror image), pdos_ef_nearest, pdos_ef_from_pw_ignored, spilling_first. The test (lines 460-467) asserts only file existence, len(sites) and volume. Own line trace with sys.monitoring over the 16 new functions: `total 189 / 1570` statement lines not executed; parse_qe_projwfc_output 19/166, _bisect_chemical_potential 12/30, parse_qe_atomic_proj_wannier 37/233, with_perturbation 31/102 (1251-1264, orbital_onsite_shifts_meV, never run).
- Impact: A later error in the CIF columns or in the E_F handling of the PDOS parser would pass CI. Correct today for right-handed cells.

### TV-6: CHANGELOG 0.11.0 names five functions and classes of these modules that do not exist

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:12 and 38
- Claim: Correct: 12 of the 13 names on that line do not exist. On line 38, `analytic ... verification` is true for the Wick cancellation and for the canonical density sum rule, but not for the structure factors, which are tested only for positivity and two inequalities.
- Evidence: Own name resolver v_names.py on CHANGELOG line 12:
`equipoise.abinitio missing [('SupercellWannierShellSummary', False), ('summarize_supercell_wannier_shells', False), ('unfold_supercell_wannier_to_unit_cell', False)] of 3`
`equipoise.tpq missing [('PairingBondTerm', False), ('SiteStructureFactorSpec', False)] of 2`
`equipoise.phase_stability missing [... 2] of 3`, `equipoise.cluster_expansion missing [... 5] of 5`.
The second value False means: also absent from the package namespace. A search over all .py and .md files finds the five tpq/abinitio names only in this changelog line.
- Impact: Users or agents who follow the changelog get an ImportError. Since README and docs do not describe these functions, the changelog is the only prose pointer to them.

### Found by the verifier of FTLM (one agent, not cross-checked)

Scripts are in .

M1 (robustness, silent wrong number). `compute_observables=False` returns zeros instead of None or NaN.
- Location: src/equipoise/tpq.py, `_eval_subset` arrays initialised with np.zeros, returned at about :3528-3540.
- double_occupancy, double_occupancy_err, orbital_density, spin_bond_corr and the pair arrays all come back as 0.0, and to_summary_dict exports the zero double occupancy. Only density_corr_raw and density_corr_conn become None.
- f8f9.py, 3-site chain, 2 electrons, 300 K: 'compute_observables=False: dbl [0.] err [0.] orb_density [[0. 0. 0.]] spin [[0. 0.]] dens_corr None summary dbl [0.0]'. With True: 'dbl [0.0577] orb [[0.5967 0.8067 0.5967]] spin [[-0.1922 -0.1922]]'.
- A zero double occupancy with zero error looks like a strong-coupling result, and an orbital density of 0 contradicts mean_electron_count = 2.
- Impact: low to moderate. The switch is opt-in for speed. Returning None or NaN fixes it.

M2 (misleading_verification, stronger form of FTLM-5). The only accuracy test of the stochastic branch passes with that branch deleted.
- Location: tests/test_fermion_ftlm_gcta_and_sublattice_gap.py, asserts comparing ftlm_stoch with ftlm_ex.
- f5c.py: 'stochastic branch deleted | sum rule test PASS | kanamori_ftlm test PASS'.
- m3.py: U is 337 meV per orbital, so rtol 3% + atol 5 gives a 15 meV tolerance. The full thermal variation of U is 0.4 meV at 300 K and 5.1 meV at 800 K. The four deflated states carry nearly all the weight.
- Shifting all stochastic energies by +100, +300 or +1000 meV changes U by at most 0.08 meV, and the +100 meV shift was run through the test and passes.
- A useful test would set n_deflate=0, use truncated Krylov spaces, and compare U, C, S and chi with ED in units of the jackknife error.

M3 (minor, contrived; not counted as a defect). C is computed from the variance of absolute energies without subtracting a reference. With on-site energies of -3 eV on a 4-site, 3-electron cluster, C/T shows spurious values of 0.31 mJ/mol K^2 at 0.3 K and 0.004 at 1 K (m2.py). This is negligible above 1 K.

Checked and found correct:
- Exact branch against my own ED for 2, 3 and 4 orbitals. Hamiltonian: random complex hopping (spin-independent and spin-dependent), U, on-site energies, V, exchange J, pair hopping and hz, at even and odd N. All three ensembles, T = 30 to 6000 K. U, C, S, chi, <N>, double occupancy, densities, S.S (including the same-site case), raw and connected pair and density correlations agree to 1e-9 or better. mu agrees except in a gap (FTLM-2).
- Own CHI constant 0.0323278 emu meV/mol matches.
- Units: eV, meV and K inputs give the same U, C and chi.
- U=0 against my own sums. 6-ring with flux, grand canonical, <N> = 0.001, 2.7, 6 and 11.9: mu, U, C, S and chi agree to all printed digits. <N> = 0 and 12 return a finite mu with C = S = 0. 8-ring with flux, canonical N=6, stochastic branch: |z| <= 1.7 for U, C and chi.
- Lanczos breakdown: atomic limit t=0 with only 4 distinct eigenvalues agrees with my own combinatorial sums within error bars, at U = 1 meV and at 8 eV.
- Error bars: 7-ring, 400 seeds, default 16 samples. No bias in U, C or S (|z| < 1.9). RMS reported error divided by true spread is 0.98-1.04, and 91-95% of runs fall within two error bars. With 3 samples the low-T bias of U and C is about 0.2 of the one-run spread and two-sigma coverage is about 0.8, as expected for so few samples.
- 1 and 4 BLAS threads give identical printed results for the same seed.

### Found by the verifier of GCTA (one agent, not cross-checked)

All scripts are in .

New findings, most important first:

1. hubbard_u is silently ignored when a kernel is passed (wrong_result). Location: lattice_graph.py:2632, "if kernel is None and hubbard_u is not None ... else kern = kernel"; reached from the GCTA function, which accepts both arguments. The line itself dates from commit 1dd59e1. A user with a V-only kernel who passes hubbard_u=800 gets U=0. a6.py, square 2x2, V_x=50, n=1, T=300 K: "kernel(V only)+hubbard_u=800: E -113.4302 D 0.3031 ; kernel alone E -113.4302 D 0.3031". There is no error or warning, and no docstring mentions it. Passing both should raise.

2. GCTA-1 also affects L=2 clusters when the cell has two or more sites (wrong_result). The auditor called 2x2 safe. Honeycomb (2,1), U=300, T=250 K: default bond(0,3)_(1,2) raw 0.10422; own ED with the true nearest-neighbour image -0.00133. On honeycomb 2x2, 5 of the 7 default pairs contain a boundary bond (b1.py, b2.py).

3. chemical_potential_meV and internal_energy_per_orbital_meV are measured from wtb.fermi_energy_meV by default (shift_fermi=True), and neither the docstring nor the result says so (documentation). With fermi_energy=700, n=0.8: shift_fermi=True gives mu -721.90 and E -701.41; False gives mu -21.90 and E -141.41. E therefore contains -E_F*N. C, S and chi are unaffected.

4. The on-site pair normalisation is undocumented (documentation). pair_probe_quads=(0,0,0,0) returns 0.135061 = 2*D, with D = 0.067531, because the bond-singlet formula with 1/sqrt(2) is applied to a==b. The repository test uses such on-site quads. Comparing on-site s with bond pairs needs a factor of 2.

5. Small input and reporting gaps (robustness):
- n_twist_grid=np.int64(4) raises TypeError "'numpy.int64' object is not iterable".
- With bc="open" the result reports n_twist_grid (8,) although one twist (0.0) was used.
- A pair_probe_labels list of the wrong length is accepted (3 labels for 2 quads).

6. chi_spin at hz != 0 is Var(Sz) at fixed mu, while C is corrected to fixed mean N. Against my own numerical dSz/dh at fixed N (U=0 chain, n=0.3, 100 K), the code is exact at hz=0, 0.9 percent high at hz=10 meV and 7.6 percent high at 50 meV. This is contrived, because laboratory fields correspond to about 1 meV, where the difference is below 0.1 percent.

Checked and found correct, with my own references:
- Three-orbital complex, non-symmetric Wannier model with hops up to (3,-1): shapes (2,1) with 3x5 twists and (1,2) with 4x3 twists against Bloch Fermi sums. dmu 4e-10, dE 1e-10, dC below 1e-12, S_n(0) minus Var N/N_c below 1e-12.
- Honeycomb (2,1) with U=300, 16 twists, against full Fock-space ED: dmu 8e-11, dE 1e-11, dC 3e-13, S_n at q=0 and pi, S_s(0) and chi all better than 1e-12. This covers one global mu for all twists, fixed-N C from twist-averaged variances, time-reversal folding with weights, and the chi unit constant.
- Connected pairing: the operator (c+_a,up c+_b,dn - c+_a,dn c+_b,up)/sqrt(2) and the four-term Wick subtraction from same-twist correlators match my ED at U=0 (exactly 0) and U=4t.
- S_s = S_n/4 at U=0.
- Stochastic sectors (chain L=7, U=0): P_conn noise is at most 4e-4 at 1000 K, against 0.05 to 0.16 for the interacting signal.
- decompose_gap_sublattice_weights and decompose_flex_gap_sublattice_weights: read only, formulas agree with their docstrings; not run.

Not tested: Kanamori or J kernels at finite twist against my own ED, and 3D clusters.

### Found by the verifier of WAN (one agent, not cross-checked)

Scripts are in verify-wannier/ (lib.py, v1.py to v8.py, each with a .out file). Findings the auditor missed, most important first:

A. wrong_result, abinitio.py:7805-7834. Multi-atom cells on a two-point axis are wrong even when the cell is orthogonal, contrary to WAN-1's "orthogonal cells are unaffected".
- Setup (v1.py): tetragonal cell, c=20 A, atoms at z=0.10 and 0.85, -0.5 eV pair hop at R=(0,0,-1) (5 A), structure and atom indices passed.
- Output: `(4, 4, 2) H12(0,0,-1),(0,0,0),(0,0,+1)= [-0.25, -0.0, -0.25] max band err=0.494 WS(no tau)=0.494 WS(tau)=1.8e-15 ... fourier_err=1.3e-15`. nkz=1, 3 and 4 give 0.000.
- Half of the 5 A hop is placed on the 25 A image, so the pair coupling becomes t*cos(2 pi kz) instead of t*exp(-2 pi i kz) and vanishes at kz=1/4.
- A lattice-only Wigner-Seitz fix would not cure it. The image must minimise |R+tau_j-tau_i|, which is Wannier90's use_ws_distance, .true. by default since v3.0 according to the Wannier90 interpolation notes.
- nkz=2 is common for layered compounds. project_2d_method="kz0_slice" is not affected, because it sums over Rz.

B. wrong_result / documentation, abinitio.py:7779-7792 and docstring :7497-7503. The default "kz0_slice" uses the crystal coordinate k3=0. For a body-centred primitive cell this is not the physical plane kz=0, although the docstring gives that cell as its example.
- Setup (v6.py): single-layer model in cell (a,0,0),(0,a,0),(a/2,a/2,c/2) with body-centre hop tz.
- Output: `tz -0.01 kz0_slice E(q,q)-E(q,-q) = 40.0 meV, t(1,1)=-0.01, t(1,-1)=0.0, t(1,0)=-0.41`; `tz -0.05 -> 200.0 meV`. "kz_average" gives 0.0, and the exact 3D model at physical kz=0 also gives 0.0.
- The 2D model loses its fourfold symmetry by 4*tz and in-plane t(1,0) changes by tz. This matters for d-wave or FLEX work. The formula is implemented as written; the name and the recommendation mislead.

C. robustness, abinitio.py:7650-7690. There is no check that the file has at least as many bands as requested orbitals (v6.py, 3 orbitals).
- `smooth_window nbnd 2 bands at Gamma [-2.184 -0.796 -0.] true [-2.184 -0.796 -0.42] min_svd 0.95`: a spurious band sits exactly at the Fermi level, and only max_band_projection_eigenvalue_error_eV (0.80) hints at it.
- `top_weight nbnd 2 ValueError operands could not be broadcast together with shapes (3,) (2,)`: an unhelpful crash.
- This is realistic when only occupied bands were computed.

D. robustness, abinitio.py:8178-8180. sc_to_prim_orbital given 1-based creates a phantom orbital without an error (v5.py): `num_wann 2 sites [-1, 0] labels ['', 'x'] bands at Gamma [[-1600. 0.]]`. The true model has one orbital; the extra one is a flat band at 0 meV on site -1. Any gap in the index list does the same.

E. documentation, abinitio.py:7731 and :7850. With energy_unit="eV" the returned WannierTightBinding holds eV in h_r_meV, although the class documents meV (v6.py): `eV h_r_meV(1,0,0) -0.4 hopping_block_meV 0.4 band_energies_meV -0.8`, versus -400, 400, -800 by default. The docstring never mentions energy_unit. Methods named *_meV, with_perturbation shifts and to_fermion_graph are then off by a factor 1000. The option must be chosen explicitly.

F. documentation, abinitio.py:1286-1288 (harrison_distance_hopping_scale, commit 83b37e3). The docstring gives exponent 3.5 for "d-p-d super-transfer". Harrison's 7/2 is the law for one p-d hop. The effective d-p-d hop t_pd^2/Delta scales as d^-7 at fixed Delta (v7.py, bond shortened 4 %): function 1.154, exact three-level model 1.329. A user scaling an effective one-band d-d hop gets less than half of the change.

G. weak test, tests/test_open_hull_defect_wannier_gcta.py:454-460. The unfolding test says "across a 3D k-grid" but uses only kz=0, so a wrong Rz assignment of the interlayer hop could not fail it. My 3D checks found no such error.

Checked and correct:
- Bra-ket order, direction of R and Fourier sign: complex and real hops on gamma-centred meshes recovered to 1e-15, including through parse_wannier90_hr with my own _hr.dat.
- Rydberg units, Fermi level and both LSDA spin channels, against the format in QE write_proj.f90 (6.8 to 7.3).
- Unfolding of random complex 3-site models for (2,3,1) and (3,1,2) supercells with permuted, wrapped, origin-shifted atoms and ndegen=3: max |H-H0| 2.3e-13 meV. Non-diagonal cells are refused explicitly.
- with_perturbation on a random complex model with ndegen=2, matrix on-site shift, pair, uniform and intrasite scales: max deviation 0.0, original unchanged, Hermitian, missing R=0 block created correctly.

### Found by the verifier of IO and TV (one agent, not cross-checked)

Scripts: verify-io-checks/

M-1 (misleading_verification / robustness): run_twist_averaged_fermion_thermodynamics gives no sign that a result is stochastic.
- TwistAveragedThermodynamicsResult has no error-bar, method, sample or Krylov field, and neither the docstring nor to_summary_dict mentions it. v_extra.py: `GCTA result fields with err/method/sample: []`. FermionFTLMResult has all of these.
- Any cluster with a sector above exact_dim_threshold=512 uses random vectors (n_samples=12). Examples are 8 orbitals, i.e. 2x2 cells with 2 orbitals.
- Scatter on a 2x2 Hubbard cluster (U=600 meV, t=100 meV, threshold lowered to 4, 4 samples, 12 seeds): `exact C [0.62129485 3.19499004] ... seed sd [0.08764568 0.13350025]`. That is 14 % at 200 K, with nothing reported. The mean is unbiased (|z| < 0.4). I did not measure the scatter at default settings: one 2x4 run took about 3 minutes, so I stopped it.
- No test runs a stochastic sector inside GCTA. In the two FTLM/GCTA test files, all 156 complex (twisted) sectors are exact and the only stochastic sector is real (v_strike.py). This may overlap with the GCTA auditor.

M-2 (correction to the proposed remedy of TV-3): the isolated two-orbital atom cannot detect a wrong sign of spin flip or pair hopping.
- E, C, S and chi are identical for both signs, also with a crystal field (v_sens.py).
- A test must use at least a dimer with inter-orbital hopping. Two short ED scripts written without package code (v_atom.py, v_gcta_ed.py, about 10 s together) detect all 14 tpq mutants I gave them that the current suite passes. Examples: dropped kernel, dropped field, per-orbital density, sector multiplicity, missing beta in chi, both J and pair-hopping signs, halved V, structure-factor phase and factor.

M-3 (robustness, low): an E_F outside the energy window of the PDOS files is not reported.
- v_extra.py, constant DOS of 2 on 0 to 5 eV: `window 0..5, E_F 5.5 -> 0.0 {'ldos_at_ef': 0.0, 'fraction_at_ef': None, 'occupied_weight': 10.0}`.
- total_dos_at_ef is 0.0, like in an insulator. This happens when Emax in the projwfc input is below E_F, or when E_F comes from a different run. Same cause as IO-2: 0.0 stands for unknown.

Checked and found correct (reference in brackets):
- GCTA with 2 orbitals per site, Kanamori + intersite V kernel, two complex twists, field 0 and 30 meV: mu, E, C, S, chi to 1.3e-10 relative; S_n(q), S_s(q), S_i.S_j (including the on-site case) and raw pair correlators (including quads that share an orbital) to 4e-12 [own Jordan-Wigner Fock-space ED].
- Canonical FTLM (exact sectors) of the Kanamori atom and the open two-orbital dimer with V, N = 3 and 4: E, C, S, chi to 2e-13 relative [own ED; closed-form atom levels U-3J, U-J, U+J].
- Stochastic FTLM: unbiased (|bias|/SEM < 1.4 over 120 seeds), jackknife error of C consistent with the scatter (z rms 1.09 to 1.16).
- projwfc PDOS for nspin=2 and SOC layouts: E_F interpolation and occupied weight to about 0.1 % on a 0.02 eV grid with three-digit columns [known band model]. E_F from `highest occupied level`, `highest occupied, lowest unoccupied level` and `the Fermi energy is` is read correctly.
- CIF export for 300 random right-handed triclinic cells, including negative and >1 coordinates, 1/3 and repeated labels [own reader].

## F. SSE quantum Monte Carlo, analytic continuation, ED-DMFT and their tests

SSE: `sse_qmc.py` core. SSD: quantities derived from it (1/T1, reconstruction, T_BKT, T_N, maps). ANC: `analytic_continuation.py`. DMFT: `dmft.py`, `cpp/dmft_eigen.hpp`. QS, QD: test quality (mutation tests). SSE-1 and SSD-1 describe the same defect.

### SSE-1: Honeycomb families use site positions that do not match their bonds: S(q), chi(q) and the J3 stiffness are wrong

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:586-640 (_extract_raw_spin_half_bonds_and_geometry, jkgamma_j3 / kitaev_heisenberg / kitaev_honeycomb branch)
- Claim: Correct as stated, in both backends. In addition, f_sum_c2_zz uses the right bond vectors while chi_zz_matsubara uses the wrong positions. The two inputs handed to MaxEnt therefore contradict each other at M2 (39 percent), which could serve as an automatic check.
- Original description: JKGammaJ3Honeycomb connects A(r1,r2) to B(r1+1,r2) by delta_x and to B(r1,r2+1) by delta_y, so its cell vectors in this frame are -a2 and a1-a2. SSE places the cells at r1*a1+r2*a2 with B at +tau. Two of the three nearest-neighbour bonds then have length 1.155 or 1.528 instead of 0.577. Everything that uses site_positions is affected: equal_time_sq_zz, chi_zz_matsubara, chi_perp_static_q, and the J3 bond vectors (so rho_s for J3 != 0 at every L). Nearest-neighbour bond_dr itself is right. No test looks at S(q) of this family at a non-Gamma, non-reciprocal-vector q against a reference.
- Evidence: Own ED with a site embedding rebuilt from the class topology (v1_geom.py, v1_sq.py). Open 5x5: |r_v-r_u| = 0.577 (25), 1.155 (20), 1.528 (20), while |bond_dr| = 0.577 for all 65.
2x2 torus, J=1 meV, T=3 K:
M2: ED S=0.1449 chi=0.1320 | SSE cpp S=0.2071(3) chi=0.1907(5) chi_perp=0.1898(7) | py S=0.2056(15)
M1: SSE S=0.1450(2), correct.
J-J3 2x2: ED axes (0.1605, 0.1605), family (0.0772, 0.0611), equal u. 6x6: family rho2d 0.3136(17), same graph with own positions 0.2107(22).
Extra (m7.py): Omega^2*chi at m=23 is 0.920 at M2 against f_sum_c2=0.661; at M1 0.653 against 0.657.
- Impact: High for S(q), chi(q) and continued S(q,w) of the built-in honeycomb families at any q off the b1 line. The J3 stiffness is wrong at every size. Energy, specific heat, M, chi and the nearest-neighbour stiffness are not affected.

### SSE-2: spin_stiffness is exactly 0 +- 0 for triangular_2d, kagome_2d and shastry_sutherland_2d on a periodic torus

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:551-572 (is_frustrated_2d_spin branch, dr_3 = pos[v]-pos[u]; area float(n_sites))
- Claim: Correct for the three built-in families. For a CrystalSpinGraph without unit-cell information the code sets periodic_axes=False, so the stiffness is not computed rather than wrong. It should then return NaN or a flag instead of 0 +- 0.
- Original description: Bond vectors are plain differences of site positions, with no minimum image across the periodic boundary. The hop vectors of any closed worldline configuration then sum to zero, so the winding vanishes identically at every size. These families pass the sign audit whenever the XY part is unfrustrated (ferromagnetic or easy-plane FM, or J_dimer=0, which is the square lattice), and the result reports periodic axes, rho=0 and error 0. The area is also set to n_sites instead of the geometric area. A CrystalSpinGraph ring or torus built without from_unit_cell has the same silent zero.
- Evidence: v234_rho.py, T=3 K, XY ferromagnet, triangular 3x3 (reference: own ED with an explicit twist, finite difference of F):
'triangular_2d family SSE u=-0.8371 rho2d=0.00000(0.00000) err_rep=2.2e-35' (Python backend the same)
'own unit cell SSE u=-0.8371(0.0019) axes=[0.4245 0.4143 0.] rho2d=0.48428(0.00252)'
'own ED u=-0.8373 axes=[0.4183 0.4183] rho2d=0.48304'
kagome_2d 4x4 and shastry_sutherland_2d with J_dimer=0 also give 0 +- 0.
CrystalSpinGraph ring of 8 without cell information: 0 +- 0.
- Impact: Moderate. It affects only sign-free members of these families (ferromagnetic or easy-plane ferromagnetic XY part), but there the result is a silent zero with zero error at every temperature.

### SSE-3: Winding stiffness is wrong, often exactly 0, for multi-sublattice supercells two cells wide

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:520-541 (dc_choices / dc_min in the unit_cell_info branch)
- Claim: Correct. The affected cases are inter-cell bonds of multi-sublattice cells along a periodic axis of length 2 (or 1), and bonds of range L/2 or more. Energy and the other thermodynamics stay right.
- Original description: The cell shift is rebuilt from cell coordinates. For L_k=2 an inter-cell bond with raw shift +1 is always mapped to -1 unless the graph has merged multi-edges, and then every such bond is split into +-1 halves even if it is a single bond. Bond vectors come out a full supercell too long and the winding cancels. Merged bonds of range exactly L/2 (J2 on L=4, J3 on L=6) also get only one of their two directions, and range-2 bonds at L=3 get the wrong image. The true shift is known in from_unit_cell but is not stored.
- Evidence: v234_rho.py, T=3 K, own ED with explicit twist:
honeycomb cell 2x2: ED rho2d 0.13691, SSE 0.00000(0.00000) in both backends; the kitaev_heisenberg family gives 0.13761(102)
ring4 as two 2-site cells: ED 0.3018, SSE 0; as four 1-site cells 0.2991(32)
J1-J3 ring6: ED 1.4712, SSE 0.6479(82)
J1-J2(FM) ring4: ED 0.6502, SSE 0.5332(42)
range-2 bond at L=3: ED 0.4998, SSE 0.2492(24)
honeycomb cell 3x3: 0.0981(11), family 0.0982(8).
m2.py: 2-site ring with bonds 1 and 0.4 (one cell): ED 0.2807, SSE 0. The 1-site-cell 2x4 torus is right (ED 0.4788, SSE 0.4825(30)).
- Impact: Moderate. 2x2 supercells of multi-site cells are the natural size for a comparison with ED, and the result is often an exact zero with no error bar. Lattices at least 3 cells wide with nearest-neighbour bonds are right.

### SSE-4: spin_stiffness_2d picks the Cartesian component by lattice-axis index: 0.75x or 0.25x on honeycomb cylinders, 0 for a chain along y

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:1675 (active_p_axes) and :1730-1733
- Claim: Correct. spin_stiffness_axes_per_site_meV is right; only spin_stiffness_2d_meV and the BKT ratio use the lattice-axis index as a Cartesian index.
- Original description: active_p_axes lists lattice directions that are periodic, but the list is then used to index Cartesian components of <J^2>. If only lattice direction 2 of a honeycomb is periodic, the winding vector lies along a 60-degree direction and only its y component is counted (3/4). With only direction 1 periodic, the honeycomb family counts only x (1/4). The two cylinders are equivalent by reflection, so their stiffness must be equal. A one-dimensional lattice whose Bravais vector points along y gives 0. The default boundary of SpinModelSpec (open, periodic) is such a cylinder.
- Evidence: v234_rho.py, T=2 K:
'kitaev_heisenberg 4x4 periodic,open u=-0.5133(4) axes=[0.0103 0.0309 0.] rho2d=0.02381(20)'
'kitaev_heisenberg 4x4 open,periodic u=-0.5131(4) axes=[0.0103 0.0308 0.] rho2d=0.07103(62)', and the default boundary gives the same.
The two cylinders are mirror images, yet they differ by a factor of 3.
Small strip (1,4) with own ED: axes (0.0138, 0.0413), SSE axes (0.0138, 0.0415), rho2d=0.0959, which counts only y.
chain8: along x 0.2214(25), along y 0.00000 (axes [0, 0.2214, 0]), along (1,1) 0.1107.
- Impact: Moderate. SpinModelSpec defaults to (open, periodic), so a honeycomb spec without boundary='torus' reports 3/4 of the stiffness. Full tori and square cylinders are right.

### SSE-5: At H = 0 with an anisotropic g tensor, chi is for the z axis, so dM/dH maps for H || a are wrong by (g_c/g_a)^2 in the zero-field column

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:201 (candidate axis z for zero field), :877 (g_parallel), used at :2780 (scan_sse_thermodynamic_map)
- Claim: Correct for scan_sse_thermodynamic_map. In run_sse_thermodynamics itself the zero-field chi is the one along the returned quantization_axis, which is a documented convention. The defect is that the map passes a zero field vector and loses the requested direction.
- Original description: For an SU(2) model in zero field the axis search returns z, so g_parallel = |g z| = g_c whatever direction the user asked for. scan_sse_thermodynamic_map passes field_tesla = 0*direction, which loses the direction, and stores chi as susceptibility_dMdH_muB_per_T. The H=0 column is then the c-axis susceptibility while all other columns follow the requested direction, giving an artificial jump at the first finite field. compare the quantization_axis field is the only hint in run_sse_thermodynamics; the map result carries none.
- Evidence: v56_g.py, honeycomb 2x2, J=0.421 meV, g=diag(3.68,3.68,2.44), H || (1,0,0), T=2,4,6 K, H=0,0.5,1 T. Reference: -d2F/dH2 of own ED.
SSE dM/dH [[0.05941 0.14999 0.18657],[0.08794 0.20103 0.21397],[0.08452 0.19488 0.19633]]
ED [[0.13395 0.14708 0.18152],[0.20202 0.2037 0.20834],[0.19481 0.19493 0.19525]]
ratio in the H=0 column: 0.444, 0.435, 0.434; other columns 0.987 to 1.028. (g_c/g_a)^2 = 0.4396.
- Impact: Moderate rather than high: one column (H=0) of one output array is wrong, by a factor of 2.3 for YbCl3 g values. The YbCl3 explorer generator in examples/ does not read susceptibility_dMdH_muB_per_T, so the published maps are not affected.

### SSE-6: For a tilted field with anisotropic g, magnetization and chi are not the components along the field

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:877 (g_par = ||g @ n_hat||), :1673-1726
- Claim: Correct. The code returns |M| = |g n| m. The component along the field is |b g| m, and dM/dH along the field needs |b g|^2.
- Original description: With B not along a principal axis of g, spins align along n = B.g/|B.g|. The moment along the field is |g^T b| m, but the code multiplies by |g n|, which gives |M|, the length of a moment that is not parallel to B. chi uses |g n|^2 instead of |g^T b|^2, so it equals neither dM/dH along B nor any measured component. M is then not -dF/dB of the same run, and the Maxwell comparison dS/dH = dM/dT in the map is inconsistent. Neither the result fields nor the docs say which component is returned.
- Evidence: v56_g.py, 3 T, own ED free-energy derivatives along the field direction, 10 seeds:
theta=0, T=2 K: ratios M 0.9997, chi 0.9966
theta=45, T=2 K: 'ED M.b=0.4419 chi_bb=0.11304 | SSE M=0.4745(0.0015) chi=0.13090(0.00039) | ratios 1.0738 1.1580'
theta=45, T=6 K: ratios 1.0810 1.1525
theta=90, T=2 K: ratios 1.0013 0.9987
Expected |g n|/|b g| = 1.0731 and its square 1.1515.
- Impact: Moderate. For fields tilted between principal axes of a uniaxial g tensor, M is up to 7 percent and chi up to 15 percent too large (YbCl3 values, 45 degrees). Principal-axis fields and isotropic g are exact.

### SSE-7: Van Vleck term and g tensor stored in operator_dictionary are silently ignored (wrong key name)

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:436-446 (g_phys) and :878-885 (chi_vv_emu_per_mol)
- Claim: The Van Vleck part is confirmed: the key SSE reads is written nowhere in the package, so chi_VV is always dropped. The g-tensor part affects only hand-written metadata or an explicit g=1, because to_spin_spec also writes g_tensor_override and the downfolding pipeline also sets g_ab and g_c.
- Evidence: v7.py, 6-ring J=0.6 meV, g=diag(3.2,3.2,1.8), chi_VV,zz=0.007, T=5,20,100 K:
own ED with VV [0.032379 0.019578 0.009933]; FTLM the same
SSE with key van_vleck_chi_emu_per_mol: 0.025404(71), 0.01267(8), 0.002942(10)
SSE with key chi_vv_emu_per_mol: 0.032404, 0.01967, 0.009942
Explicit g_ab=g_c=1 at 20 K: FTLM 0.003573, SSE 0.014304. g only in operator_dictionary: FTLM 0.011577, SSE 0.014304.
m5.py, real AbInitioMaterialModel.to_spin_spec: metadata also contains g_tensor_override, SSE g_par=2.3 is right, 'VV used 0.0'.
- Impact: Moderate. Chi of rare-earth specs from the CEF or ab initio route lacks the Van Vleck offset without notice. The factor 3.4 in the example follows from the chosen 0.007 emu/mol and the small g_c; typical errors are smaller below about 20 K.

### SSE-8: Zero-field chi of an easy-axis ferromagnet collapses to 0 +- 0 or jumps between runs

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:1719-1726 (chi = beta(<M^2>-<M>^2)/N also at h=0); same bins from cpp/sse_qmc_eigen.hpp
- Claim: Confirmed and wider than stated. The claim that finite fields are fine is refuted: in small fields the same frozen sector gives a magnetization of the wrong sign and a wrong energy with tiny error bars (see missed item 1). Near Tc chi is also biased low.
- Evidence: v89.py, 8x8 Jxy/Jz=0.8, T=2 K, defaults: seeds 0 and 2 give chi=11.81, seeds 1,3,4,5 give 0.0034, 0.0034, 0.0034, 0.0031 with errors near 2e-4 and m=+-0.992; beta<M2>/N is 11.81 to 11.82 for all.
ring8 Jxy/Jz=0.3, T=1 K: ED 3.000, SSE median 7.8e-5, 19/20 seeds more than 5 errors off.
m4.py, 16x16 at T=6.3 K (near Tc), 40 seeds: returned chi 5.95(64), beta<M2>/N 9.21(10), paired z=-4.9; one seed 0.18.
Finite field, m6.py, ring8, h=0.05 meV, T=1 K: ED m/ms=+0.981, u=-0.2745; 7/20 seeds give negative m, for example -0.9997+-0.0002 with u=-0.2249+-0.0005.
- Impact: High for easy-axis ferromagnets at low T, in zero and small fields. Antiferromagnets including the spin-flop region, easy-plane models and isotropic ferromagnets were fine in my runs.

### SSE-9: 'Staggered' zz structure factor and susceptibility follow the XY gauge signs, so they are uniform for Ising antiferromagnets

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:1079, :1376-1467; cpp/sse_qmc_eigen.hpp (sub_sgn in the measurement sweep); module docstring item 3
- Claim: Correct. The sign vector is exposed in sign_audit['sublattice_signs'], but neither the result fields nor the docs say that the staggered zz quantities use the XY gauge signs. By the same rule, the transverse 'staggered' susceptibility is the uniform one when Jxy < 0.
- Original description: staggered_structure_factor_zz and staggered_susceptibility_zz_per_meV use sublattice_signs, which are fixed only by the sign of Jxy. With Jxy=0 all signs are +1, and with Jxy<0, Jz>0 they are also all +1, although the zz order is Neel. The returned 'staggered longitudinal correlation' is then the uniform one. Conversely, for Jxy>0, Jz<0 the ferromagnetic zz order is reported staggered. For disconnected clusters the relative sign is arbitrary. The docs call these quantities staggered longitudinal correlations without this condition.
- Evidence: v89.py, ring8, T=4 K, own ED:
'Ising AFM: signs=[1,1,1,1,1,1,1,1] SSE S_st=0.0543 chi_st=0.1575 S(pi)=1.0297 | ED stag S=1.0207 chi=2.9612 uniform S=0.0561 chi=0.1628'
'Jxy=-.3 Jz=1: signs all +1, S_st=0.0550 chi_st=0.1595 | ED stag 0.9608, 2.6948'
'Jxy=.3 Jz=1: S_st=0.9645 chi_st=2.7060 | ED stag 0.9608, 2.6948'.
- Impact: Low to moderate. Only Ising or Jxy<0, Jz>0 models are affected, where the field is about 18 times too small. S(q) and chi(q) at the ordering vector are right and serve as a workaround.

### SSE-10: RuntimeError 'Directed-loop probability row sum violated' for nearly Ising bonds at the spin-flip field

- Status: **confirmed**, crash
- Location: src/equipoise/sse_qmc.py:340-359 (absolute 1e-13 test in _build_bond_directed_loop_table), triad at :264-268
- Claim: Correct. The same assertion also fails without any field for exchange of about 1e-5 meV or less, because of the 0.01 meV floor in the shift (see SSE-13).
- Original description: In the zero-bounce branch the small weight's transition weights are 0.5*(w0+w2-w1) with w0 close to w1 and w2=Jxy/2 small. The round-off of about 1e-16*w0 divided by w2 exceeds the fixed tolerance 1e-13 once w0/w2 is about 1000. This happens when the diagonal weights are within Jxy/2 of each other: for a uniform chain when |h-Jz| < Jxy, that is at the saturation field of an Ising-like antiferromagnet, or when one site of a weak bond carries a strong local field. The table is accurate to round-off; only the assertion is too strict.
- Evidence: v10.py: with Jz=1 and |h-Jz|<Jxy on one bond, 2000 random fields: crash fraction 0 for Jxy/Jz=0.01 and 0.005, 1.000 for 0.002, 0.001, 0.0005 and 0.0001. ring8 with Jxy/Jz=0.002, h=Jz: 'Directed-loop probability row sum violated.'
Also at zero field: 'Heisenberg ring J 1e-05 -> Directed-loop probability row sum violated.' (2e-5 is fine), and stacked honeycomb J=0.421 with Jperp/J=1e-5 crashes (3e-5 is fine).
20000 random tables with Jxy between 0.1 and 10: row-sum error at most 1.3e-14, detailed-balance error 1.9e-16, no crash.
- Impact: Low. It needs Jxy/Jz of about 0.002 or less exactly in the saturation window, or bonds below about 1e-5 meV. The failure is loud.

### SSE-11: Specific heat is clipped at zero without notice, which biases low-T values and turns NaN into 0

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:1713 (cv_out = max(0.0, cv_v)); same pattern for chi at :1726 and the q-resolved static chi at :1759
- Claim: Correct. The raw estimator is unbiased; the clip creates the bias. The input check `temps <= 0` lets NaN and inf through.
- Original description: The unbiased estimator <n^2>-<n>^2-<n> has large noise at low T and is negative in about half the runs. The code returns max(0, value) and keeps no raw value or flag, so averages over seeds or temperatures are biased upward by about 0.4 sigma. The error bar does not cover this once runs are combined. Builtin max also turns a NaN into 0.0, which the repository's own verification policy forbids for audited quantities (audit positivity on raw output before clipping).
- Evidence: v11.py, ring8 Heisenberg, defaults, 200 seeds, raw values captured at the jackknife call:
'T=0.6 ED cv=0.0130 returned 1.996 z=+10.0 zeros 0.48 | raw -0.025 z=-0.1'
'T=1.0 ED cv=0.2659 returned 1.173 z=+7.5 zeros 0.52 | raw 0.186 z=-0.4'
'T=2.0 ED cv=1.4584 returned 1.386 z=-0.9 zeros 0.17'
m9.py, C++ backend: T=nan and T=inf are accepted and return u=[nan], cv=[0.], chi=[0.]. The Python backend raises ValueError for nan.
- Impact: Low to moderate. A single run is covered by its error bar, but averages, C/T integrals and entropies built from low-T points are biased upward.

### SSE-12: No check that the expansion order hits the frozen cutoff L after thermalisation

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:1328-1337 and cpp/sse_qmc_eigen.hpp (thermalisation adaptation block)
- Claim: Correct. With fewer than about 50 thermalisation sweeps the string can fill the cutoff, and nothing is reported although n and L are both known. Aborted worms are restored and not counted in the output.
- Original description: The cutoff grows only during thermalisation. If that phase is too short, the operator string fills up, the series is truncated and every observable is biased with a small error bar. The code has n and L but neither warns nor refuses when n is close to L. Worms aborted at the length limit are likewise not counted in the output, although none occurred in any case I ran.
- Evidence: v11.py, exact u=-0.375:
'100 dimers T=0.3 therm=10: u=-0.24953(0.00001) rep.err 0.00032 n/L=0.997'
'therm=20: u=-0.24959(0.00001) n/L=0.997'; 'therm=50: u=-0.37479(0.00019) n/L=0.740'
'20 dimers T=0.1 therm=30: u=-0.29320(0.00481) n/L=0.969'; 'therm=800: u=-0.37513(0.00008) n/L=0.702'
16x16 Heisenberg, T=0.5 K: already right with therm=10 (u=-0.6690(15) against -0.6701(13)).
- Impact: Low. The default of 800 sweeps is far above what is needed; only very short test runs are at risk.

### SSE-13: Diagonal shift has an absolute floor of 0.01 meV, so results degrade when J is far below 0.1 meV

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:297 (eps_b = max(0.25|Jxy|, 0.10*max(|Jz|, |h_u|+|h_v|, 0.10))) and L_cut = 2*beta*max(1.0, C) at :1068 and in the C++ kernel
- Claim: Correct. The effect starts below about 0.05 meV and costs statistics and time, not correctness. Below about 1e-5 meV it turns into the SSE-10 crash.
- Original description: The two floors are in meV, not relative to the model's own scale, so the simulation is not invariant under rescaling J and T together. For J of a few micro-eV the expansion order is dominated by the constant shift. The specific-heat noise, which grows with the order, and the run time then increase strongly. Results stay unbiased, and the documentation does not mention it.
- Evidence: v11.py, ring8 at fixed T/J (5 K per meV), 2000 sweeps, 6 seeds, exact cv=3.063:
J=1: n=16 L=60 cv=2.76, err 0.73, 0.01 s
J=0.1: n=16 L=54, err 0.61
J=0.01: n=30 L=472, err 1.19
J=0.001: n=197 L=4649, err 5.14, 0.10 s
J=0.0001: n=1868 L=46426, err 60.18, 1.03 s
u/J agrees with ED within errors except J=0.001, where it is -0.3879(61) against -0.3686 (3 sigma, not significant alone).
- Impact: Low. It matters only for couplings of a few micro-eV or less.

### SSE-14: heisenberg_xyz_chain with g_ab, g_c set: SSE uses a different Zeeman term from every other solver

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:453 (h = mu_b * B @ g) against src/equipoise/lab.py:2313-2350 (chain Pauli table uses B_cubic without g or mu_b)
- Claim: The disagreement is real, but it is not an SSE defect. SSE follows the documented convention -mu_B B.(g S) and honours the vacancy. The fault is in lab.py:2313-2350, where the chain branch of build_pauli_hamiltonian ignores g, mu_b and vacancy_sites, so FTLM and other users of that table are wrong.
- Evidence: v14.py, 6-ring J=1 meV, B_cubic=(0,0,0.4), T=8 K; own ED: h=0.2 -0.28556, h=0.4 -0.29460, h=0.8 -0.33270.
g_ab=g_c=2: FTLM -0.29459965, SSE -0.3356(8)
mu_b=0.5: FTLM -0.29459965, SSE -0.2865(17)
defaults: FTLM -0.29459965, SSE -0.2947(8)
Honeycomb control with g=2: FTLM -0.45903, SSE -0.45894(153), agree.
Vacancy at site 5: FTLM -0.28259 (ED 6-ring -0.28259), SSE N=5 -0.23456(37) (ED open 5-chain -0.23330).
- Impact: Moderate, on the lab.py side: any chain spec with g, mu_b or a vacancy gives different physics in FTLM and SSE without a warning. With default g and mu_b they agree.

### SSD-1: Built-in honeycomb families use wrong B-site positions: every q-resolved quantity is wrong at most q

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:567-603 (_extract_raw_spin_half_bonds_and_geometry), used at :1548
- Claim: As stated, with one correction: in the YbCl3 example 3 of the 6 q points (not 4) have q.a2 not a multiple of 2 pi (q.a2/2pi = 0, 0, 0, 0.167, 0.333, 0.167). Thermodynamics, J3=0 stiffness, f_sum_c2 and the staggered q=0 channel are not affected.
- Original description: For kitaev_heisenberg / jkgamma_j3 / kitaev_honeycomb, sites are placed with a1=(1,0), a2=(1/2,sqrt3/2), tau=(0,1/sqrt3). JKGammaJ3Honeycomb connects A(r) to B(r), B(r+a1), B(r+a2), so tau must be -(a1+a2)/3. B is therefore displaced by one lattice vector a2, and bonded sites sit 0.577, 1.155 or 1.528 apart. The inter-sublattice phase is wrong by exp(-i q.a2). This corrupts S(q), chi^zz(q,i Omega_m), chi_perp_static_q, S(q,w) and 1/T1 in both backends. J3 bond vectors are built from the same positions, so rho_s with J3 != 0 is also wrong. f_sum_c2 and the J3=0 stiffness use separate, consistent bond vectors.
- Evidence: Own derivation: hc.nn_bonds connects A(r) to B(r), B(r+a1), B(r+a2), so tau must be -(a1+a2)/3. The code uses (0,1/sqrt3), which differs by exactly a2. v1_honey.py, 2x2 torus, own ED, chi(q,m=0/1): ED 0.3384/0.149 at M1, M2 and M3. C++ (8 seeds): M1 0.3375(8), M2 0.4744(14)/0.2115, M3 0.4737(15)/0.2126. Python: M2 0.482, M3 0.457. chi_perp M2 0.475. S(q) 0.207 vs 0.147. from_unit_cell with the right tau: 0.338, 0.338, 0.341. f_sum_c2 is right (0.267 against my double commutator 0.2667). v1b.py, 6x6: 72 of 108 NN bonds are inconsistent with the positions; J3 bond lengths are 0.577, 1.528, 2.082 instead of 1.155. rho_s for J3=0.5J at 1, 3, 5 K: family 0.1547, 0.1127, 0.0352; unit cell 0.1052, 0.0591, 0.0033. For J3=0 they agree.
- Impact: High. chi(q), S(q), S(q,w) and 1/T1 of the honeycomb families are wrong by up to 40% at symmetry-equivalent q, in both backends. rho_s is wrong by 1.5x to 10x when J3 is not zero.

### SSD-2: A frequency grid with only w>=0, as in the package's own MCP example, gives garbage S(q,w) and 1/T1 with a clean audit

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:1824-2012; src/equipoise/analytic_continuation.py:295-326; src/equipoise/mcp_server.py:102
- Claim: As stated. The failure needs a grid with (almost) no negative side; a moderately asymmetric grid works. The f-sum residual in the outer audit (0.03 to 0.63) is the only visible hint.
- Original description: The bosonic kernel includes Im = w W/(w^2+W^2), which cancels only on a grid symmetric in w. On a w>=0 grid the fit is forced to Im=0 and piles all weight at w=0. The inner continue_maxent does warn (chi^2/dof ~ 5800), but continue_sse_dynamical_structure_factor drops maxent_chi2_per_dof and warnings and reports only its own audit. The static sum rule in that audit is imposed, so it always passes. Neither the docstring nor the audit says that a symmetric grid is required. mcp_server.py tells agents to use omegas_meV=np.linspace(0.0, 6.0, 121).
- Evidence: v2_grid.py, 8-site chain, J=1 meV, kT=0.5: grid -6..6 gives S(pi,0)=1.249, 1/T1=567.8; grid 0..6 gives 75.1 and 4.81e4, with static error 0.0, f-sum error 0.19, strictly_nonnegative True. A grid starting at 0.05 also fails (64.7); -2..6 is fine (1.384). Own ED broadened by 0.2/0.3/0.5 J: 0.39/0.82/1.12. m6.py: inner continue_maxent chi2/dof is 0.02 (symmetric) and 1454 (w>=0) with a warning that the outer function drops. m5.py, MCP example (4x4, J=0.421, T=4 K): 0..6 gives S(Q,0)=199, 1/T1=1.80e5; -6..6 gives 4.74 and 4289; f-sum error 0.63 vs 0.015.
- Impact: High. The package's own MCP instruction uses the failing grid, and 1/T1 is 40 to 85 times too large without a warning.

### SSD-3: High-T sum rules switch on at an absolute 12 K, so curves and maps are wrong for J of about 100 K or more

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:2559, 2640-2656 (reconstruct_sse_thermodynamic_curves); :2715, 2757, 2794-2801 (scan_sse_thermodynamic_map)
- Claim: As stated, except that the map has a workaround: high_t_anchors_K is a user argument, and anchors well above J remove the error. The sum rules themselves still cannot be switched off in the map, and nothing tells the user that the 12 K threshold and the 48 K anchors assume J of a few kelvin. The reconstruct docstring does state the 12 K condition, but not its dependence on J.
- Original description: U(inf)=0 and S(inf)=R ln2 are imposed with an assumed C~1/T^2 tail beyond T_max whenever T_max >= 12 K, whatever J is. The weights are very stiff (sigma 0.01-0.02 J/mol). If T_max is not much larger than J, the missing entropy and energy are pushed into the last grid point and the rest is lowered. scan_sse_thermodynamic_map hard-codes enforce_spin_half_sum_rules=True, adds anchors only up to 48 K, gives no way to disable this, and does not return energy_chi2_per_dof.
- Evidence: v3_recon.py, 8-site chain, own ED. J=10 meV, T=5..60 K, 10 seeds: C(60 K) exact 2.992, raw SSE 2.946, reconstructed 5.323 (z=+134), sum rules off 3.002; S(20.7 K) exact 0.664, reconstructed 0.275. Exact ED input through the function gives 5.37, so the bias is deterministic. J=100 meV, T=20..300 K: C exact up to 2.329, reconstructed [0,0,0,0,0,0,11.81], energy chi2 1648. J=10 meV with T up to 300 K is fine. m4.py, scan map with default anchors: C(60 K)=5.36; with high_t_anchors_K=(90,130,200,300,500): 3.16.
- Impact: High for magnets with J above about 50 K scanned below a few J with default arguments; none for YbCl3-like J.

### SSD-4: Entropy missing below the lowest grid temperature is turned into a false C(T) at the first points

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:2602-2613, 2640-2656
- Claim: As stated. It is not limited to residual entropy: any system with S(T_0) larger than C(T_0)/2 is affected, for example a gapless chain with C linear in T, where S(T_0)=C(T_0).
- Original description: The quadrature assumes gamma(T)=C/T rises linearly from zero at T=0 to the first grid point. Combined with the stiff S(inf)=R ln2 row, any entropy below T_0 that this triangle cannot hold is forced into C(T_0), against the measured C and u. This happens when T_0 lies above the maximum of C/T, or when the system has residual or low-lying entropy (a ferromagnetic cluster at H=0, free spins). No warning is given; energy_chi2_per_dof is mildly raised (median 1.72 against 0.83 without the sum rules).
- Evidence: v3_recon.py, 10 seeds, default map anchors. J=0.421 meV chain, T from 2 K: C(2 K) exact 3.046, raw 3.128, reconstructed 4.697 (z=+40), sum rules off 3.156; exact ED input gives 4.651. S(2 K) exact 2.643, reconstructed 2.349. Ferromagnetic chain, H=0, T from 0.3 K: C(0.3) exact 0.343, reconstructed 2.414 (z=+79); C(0.5) 0.973 vs 2.466; C(1.2) 1.292 vs 0.640. Median energy chi2 1.05 and 5.2. The quadrature assigns only C(T_0)/2 to the entropy below T_0.
- Impact: Medium. C at the first one to three temperatures is wrong by 50% or more when the scan starts near or above the C/T maximum, although the raw SSE value is right. Adding lower temperatures cures it.

### SSD-5: The map smooths C and S across neighbouring fields and replaces dM/dT by a coarse-grid average with dS/dH

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:2805-2823 (scan_sse_thermodynamic_map)
- Claim: As stated, but the bias does not disappear at a 0.5 T step: near saturation at 0.4 K it is still 9% in S and 20% in dM/dT. About 0.2 T is needed there (2% and 4%).
- Original description: With 5 or more fields, C, C/T and S are convolved with [1/6,2/3,1/6] over field index, whatever the field step. The returned dMdT_muB_per_K is not the measured slope: it is 0.5*(dM/dT + dS/dH), with dS/dH a finite difference on the field grid. Both are biased near saturation unless the field step is very fine. Neither is mentioned in the docstring; code comments call them 'gentle' and 'exact Maxwell-consistent'. The smoothing also ignores the order of an unsorted field list.
- Evidence: v5_maxwell.py, J=0.421 chain (saturation 7.27 T), fields 0,3,6,9,12 T, 8 seeds, own ED. H=6 T, T=0.8 K: S exact 1.5337, map 1.201 (z=-15); 4 fields (no smoothing) 1.516(18). dM/dT(0.4 K, 6 T): exact 0.1213, map 0.0408 (z=-62). dM/dT(0.8 K, 3 T): exact -0.0219, map -0.0005, and +0.0113(10) with 4 fields (wrong sign). m5.py, exact data through the same formulas at 0.4 K and 6 T, blend for field steps 3/1/0.5/0.2 T: 0.0594/0.0726/0.0967/0.1164 (exact 0.1213); smoothed S 0.4104/0.6868/0.6266/0.5849 (exact 0.5747).
- Impact: Medium to high near a critical field at low temperature, which is the purpose of the map. The docstring mentions neither the smoothing nor the blending; maxwell_rms_residual is returned without explanation.

### SSD-6: estimate_quasi2d_neel_temperature returns T_N = 0, 'disordered_gapped_paramagnet', for easy-axis antiferromagnets

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:2183-2465 (decision at :2342-2400)
- Claim: As stated. The docstring describes only the SU(2), XY and field-polarised cases and does not say that easy-axis models are out of scope.
- Original description: The function looks only at the transverse staggered susceptibility and the XY stiffness. For Jz > Jxy at H=0 the order is along z, with a finite-temperature Ising transition even in a single layer. The transverse channel is then gapped and saturates, tbkt=0 and is_su2=False, so the code concludes a gapped paramagnet. The input object already carries staggered_structure_factor_zz and staggered_susceptibility_zz, which show the order. There is no refusal, warning or documentation of the easy-plane/isotropic restriction.
- Evidence: v6_quasi.py, square lattice, Jz=1, Jxy=0.5, own runs. S_zz(Q)/N at T/J=0.2,0.3,0.4,0.5,0.6,0.8,1.0: L=8 [0.2228 0.221 0.209 0.1695 0.098 0.0267 0.0161]; L=16 [0.2218 0.22 0.208 0.1622 0.0404 0.007 0.004]. This is size-independent long-range order up to about 0.5 J. The function returns T_N=0.0 +- 0.0, 'disordered_gapped_paramagnet', for Jp=0.01, 0.1 and 0.3, and T_N=0 'strict_2d_limit' for Jp=0. The code uses only the transverse staggered chi, rho_s and the SU(2) flag; no anisotropy check exists.
- Impact: Medium. The verdict is qualitatively wrong with a zero error bar for an ordinary class of layered antiferromagnets that SSE accepts.

### SSD-7: T_BKT is an artefact of the temperature grid when the crossing is not bracketed, and is biased +6-10% when it is; neither is flagged

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:2155-2180, 2250-2275
- Claim: As stated. The tail rule T_0*rho_ratio(T_0) is described in the private helper's docstring only. The bracketed bias (+6% at L=16) is the usual finite-size overestimate of the uncorrected jump criterion.
- Original description: If the grid starts above T_BKT, the code returns T_0*rho_ratio(T_0), which has no theoretical basis. If the whole grid is below T_BKT, it returns the highest grid temperature. For a bracketed crossing it uses the raw single-size jump without the log correction. In all cases the regime, the audit and the error (0.0 for J_perp=0) say nothing. The public docstring does not mention any of it. The bias of the bracketed case is known to the authors, but only in a slow-test docstring.
- Evidence: v6_quasi.py, S=1/2 square XY, L=16, 8000 sweeps, literature T_KT=0.343 J. T_BKT/J by grid: 0.20-0.70: 0.3648; from 0.38: 0.3463; from 0.40: 0.3230; from 0.45: 0.2058; 0.20-0.30: 0.3000; 0.20-0.25: 0.2500. All have error 0.0 and regime 'strict_2d_limit'. With Jp=1e-3 J: T_N 0.424(10) on the full grid, 0.2608(82) on the grid from 0.45 ('kosterlitz_bkt_rg_continuation'), i.e. below T_KT, which is impossible. With Jp=0.05 J and grid 0.20-0.30: T_N=1.275 J +- 0.0 ('above_grid_extrapolation') vs 0.539 on the full grid.
- Impact: Medium. T_BKT and T_N can be 25 to 40% off with a quoted error of 0 to 3%; bracketing the crossing or passing t_bkt_K avoids it.

### SSD-8: The 14 December 1/T1 refusal also rejects cases that S^nn fully determines, and breaks the YbCl3 35Cl example

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:1938-1951; examples/generate_ybcl3_qcp_explorer_data.py:505-575
- Claim: As stated. The refusal is right for scalar or diagonal hyperfine tensors; it should depend on whether A(q)^dag P_perp A(q) has weight outside n n^T.
- Original description: The fix sets 1/T1=None whenever the model is not SU(2) isotropic, including an isotropic magnet in a field. The refusal is right for a scalar or diagonal hyperfine coupling. For an off-diagonal tensor the needed contraction Tr[P_perp A S A^T] may involve only S^nn. That is the YbCl3 35Cl case (A = a_off |b><a|, H || a). The comment that the old formula gave exactly 0 for every anisotropic model is false there. A correct test is whether A^T P_perp A has weight only on n n^T.
- Evidence: v8_nmr.py: for A = 0.085 |b><a| and H || a, A^T P_perp A = diag(0.00723,0,0), so the rate depends only on S_aa = S_nn. For the isotropic honeycomb in 4.8 T || a at 1.1 K: axis [1,0,0], is_su2_isotropic False, nmr_inv_t1_s_inv None with the 'transverse correlations required' note. The same formula with S_nn alone gives 1.4145 /s for my q point. The example makes this same call and then asserts 'c0.nmr_inv_t1_s_inv is not None', so it must fail. I did not run the full generator.
- Impact: Medium. A valid use of the package (35Cl 1/T1 with an off-diagonal coupling near saturation) is refused, and the script that generates the published explorer data stops with AssertionError.

### SSD-9: Absolute-kelvin constants in the reconstruction over-smooth low-J models and misplace the short-range-order peak

- Status: **confirmed**, wrong_result
- Location: src/equipoise/sse_qmc.py:2657-2670 (T<=4.5 K, reg_cot=0.32), :2712-2716 (T<=4.0 K)
- Claim: As stated. For J=0.02 meV the last point below the gap to the 1.65 K anchor is also badly wrong (0.21 vs 1.02), because the default anchors start at 1.65 K.
- Original description: The curvature penalty on C/T has a fixed strength in kelvin units, tuned for YbCl3 (J~5 K). For J below about 1 K the same dimensionless curve has a much larger second derivative, so it is flattened. Separately, sro_peak_T_K / sro_ridge_T_K is searched only at T <= 4.0 K whenever any grid point lies below 4 K, so for larger J it returns a value near the bottom of the grid. Neither limit is in the docstrings or result fields.
- Evidence: v3_recon.py, 10 seeds, default anchors. J=0.02 meV, T=0.02..0.30 K: C exact [0.266 1.928 2.875 2.992 2.499 1.943 1.397 1.023], raw [1.228 1.862 3.252 2.900 2.426 2.004 1.451 1.047], reconstructed [0.700 1.559 2.190 2.679 2.771 2.478 1.599 0.209]. Exact ED input gives the same curve, so it is pure smoothing bias. J=0.1 meV: C(0.3 K) exact 2.329, raw 2.475, reconstructed 1.831 (z=-84); C(0.45 K) 3.009 vs 2.530. m5.py, J=10 meV, T=2..300 K: sro_peak_T_K=3.0 while argmax of the reconstructed C/T is 18 K.
- Impact: Medium. C around its peak is 15 to 25% off for J of 0.2 to 1 K, although the raw data are right; reg_cot=0 avoids it. The peak temperature is meaningless for larger J when the grid includes a point below 4 K.

### SSD-10: 1/T1 on a multi-sublattice lattice depends on the choice of Brillouin zone; the required extended-zone q set is not documented

- Status: **confirmed**, documentation
- Location: src/equipoise/sse_qmc.py:1824-1845, 1951-1975
- Claim: As stated. The function averages what it is given correctly; the requirement (a q set for which the inter-sublattice terms cancel) is not documented, and the available equal-time check is not made.
- Original description: S(q) is defined with the full site phases and 1/N_sites. The on-site correlation needed for a nucleus coupled to one spin is the q average only if the inter-sublattice terms cancel, which needs several Brillouin zones for a basis with non-integer positions. Averaging over one zone, the natural choice, leaves inter-sublattice terms whose value depends on which zone is used. The docstring only says '1/T1'. The equal-time sum rule mean_q S(q) = 1/4 would detect it, and equal_time_sq_zz is available, but it is not checked.
- Evidence: v8_nmr.py, 18-site honeycomb with correct geometry, J=0.421 meV, T=4 K, scalar on-site hyperfine: first-zone mesh k,l=0..2: mean S(q) 0.1932, 1/T1 1167.8 /s; k,l=-1..1: 0.1457, 932.8 /s; 3x3 zones (81 q): 0.2500, 1644.8 /s. The audit is identical in the three cases (C2 error 0.0179). Only the last one satisfies mean_q S(q) = 1/4, the exact on-site value.
- Impact: Medium. 1/T1 is 29 to 43% low for a complete first-zone mesh on a non-Bravais lattice.

### SSD-11: Documented Nevanlinna continuation always raises, and the documented MCP call has a keyword that does not exist

- Status: **confirmed**, documentation
- Location: src/equipoise/sse_qmc.py:27-30, 1838-1841; docs/physics_validation.md:190; src/equipoise/mcp_server.py:102; src/equipoise/analytic_continuation.py:1321-1323
- Claim: As stated.
- Original description: The module docstring, the function docstring, physics_validation.md and the MCP server instructions say that SSE Matsubara data can be continued with method='nevanlinna'. SSE data are bosonic and continue_matsubara rejects Nevanlinna for bosonic statistics, so the option can never work. The MCP example also passes hyperfine_T_per_muB=1.2, which the function does not accept (the argument is hyperfine_bonds).
- Evidence: v13_misc.py: the call written in mcp_server.py:102 raises TypeError: continue_sse_dynamical_structure_factor() got an unexpected keyword argument 'hyperfine_T_per_muB'. method='nevanlinna' raises ValueError: Nevanlinna-Schur interpolation applies to fermionic Herglotz functions; use 'maxent' or 'pade' for bosonic data. The option is advertised in the module docstring, the function docstring, physics_validation.md:190 and the MCP text.
- Impact: Low to medium. Both fail loudly, but the MCP text is meant to be copied by agents.

### SSD-12: Error bar of the 3D winding crossing is too small on fine temperature grids

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:2126-2142 (estimate_3d_sse_winding_crossing)
- Claim: As stated; I also see a mild underestimate at dT=0.03 J (rms z 1.65). The central value agrees with 0.946 J.
- Original description: T_N is taken from the first adjacent pair with a sign change, and its error is divided by the local difference of that same pair. When the grid step is smaller than the noise-equivalent width, a sign change selects pairs with an upward-fluctuated local slope, so the error is underestimated; several sign changes can also occur. The central value is not biased, and the <W^2> error bars themselves are right. A fit through all points near the crossing would remove the effect.
- Evidence: v12_cross.py, own simple cubic L=4 and 6, 6000 sweeps, 24 seeds. dT=0.03 J: mean 0.9460(18), spread 0.0090, reported median 0.0057, rms z 1.65, no multiple crossings. dT=0.01 J: mean 0.9468(18), spread 0.0087, reported median 0.0041, rms z 3.61, 5 of 24 runs with several crossings. A straight-line fit through all points has a spread of 0.0035 to 0.0045.
- Impact: Low to medium. The error bar is typically 2 to 3 times too small on a grid finer than the noise; a fit would also halve the real uncertainty.

### SSD-13: With a Van Vleck term, dM/dH contains it but M(H) does not

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:1708-1718; :2794-2803
- Claim: As stated.
- Original description: When the spec carries operator_dictionary.chi_vv_emu_per_mol, run_sse_thermodynamics adds chi_VV to chi_parallel, and scan_sse_thermodynamic_map returns it in susceptibility_dMdH_muB_per_T. The magnetization (magnetization_per_site_muB, magnetization_muB_per_ion) does not contain chi_VV*H. The two returned fields therefore violate dM/dH = chi, and neither docstring says so.
- Evidence: v13b.py, 8-site chain, J=0.421 meV, chi_VV=0.02 emu/mol, T=4 K, H=0,2,4,6 T: dM/dH from map [0.1139 0.1155 0.1193 0.115]; finite differences of map M(H) [0.0773 0.0861 0.0767]; chi_VV = 0.0358 muB/T, which accounts for the gap. By inspection chi_vv_parallel enters only chi_out (:1687, :1717), never m_out.
- Impact: Low to medium. It matters only for CEF-downfolded specs that carry chi_VV; the missing moment is chi_VV*H (0.36 muB at 10 T here).

### SSD-14: Default alpha_rpa = 0.80 is attributed to Yasuda et al., whose constant is 0.65

- Status: **confirmed**, documentation
- Location: src/equipoise/sse_qmc.py:2189, 2196-2202
- Claim: As stated, with the nuance that the docstring does list alpha_rpa among the empirical constants without a source; it does not say that the cited paper gives a different value.
- Original description: The docstring presents the criterion with a citation of Yasuda et al., PRL 94, 217201 (2005), but does not say that the default 0.80 is not their value. The paper gives k2 = 0.65 for quasi-2D. With the default, T_N of a weakly coupled layered square lattice is 4-5% too high while the returned error is 0.1%. The authors record this in a test docstring; the caveats in the function only mention 'the caller's alpha_rpa'.
- Evidence: Read from the PDF of arXiv:cond-mat/0312392: 'k2 = 0.65' for quasi-2D, constant for quantum and classical models. v14.py, square lattice L=16/32: J'=0.1: default T_N/J 0.5167(4), alpha 0.65 0.4931(5), Yasuda QMC 0.4915; J'=0.05: default 0.4452(6), alpha 0.65 0.4272(4), QMC 0.4267. Ratios 1.051 and 1.043 vs 1.003 and 1.001. The docstring contains neither 0.65 nor 0.80.
- Impact: Low to medium: a 4 to 5% overestimate with default settings and an error bar about 40 times smaller than the bias.

### SSD-15: Default frequency window has an absolute floor of 4 meV, so spectra of low-J magnets are not resolved

- Status: **confirmed**, robustness
- Location: src/equipoise/sse_qmc.py:1868-1871
- Claim: As stated.
- Original description: If omegas_meV is not given, the grid is 241 points on +-max(4.0 meV, ...). For J well below 0.1 meV the step becomes comparable to or larger than J, and the whole spectrum falls on a few points. The static, equal-time and f-sum checks still pass, so nothing in the audit reveals it. With an explicit grid scaled with J the result is scale invariant within noise.
- Evidence: v13_misc.py, 8-site chain, kT=0.5 J, default grid. J=0.02 meV: grid +-200 J, step 1.667 J, chi'' maximum at 1.67 J (the first grid point), static error 0.0, f-sum error 0.011. J=1 meV: grid +-4 J, step 0.033 J, chi'' maximum at 1.0 J. The audit gives no sign that the spectrum is unresolved.
- Impact: Low. Only for J of about 0.05 meV or less with default arguments, and visible in a plot.

### SSD-16: The elastic q=0 (conserved) response is omitted from S(q,w) but reported as measured

- Status: **confirmed**, documentation
- Location: src/equipoise/sse_qmc.py:1886-1890
- Claim: As stated.
- Original description: For a conserved mode (C2=0: q=0, or every q of an Ising model) the function leaves S, chi'' and B at zero on the whole grid and sets static_chi_measured = static_chi_target. The delta peak 2 pi (chi/beta) delta(w) appears only in a code comment; neither the docstring nor the audit says that weight was left out. The spectrum then violates its own sum rule, while the 'measured' value says it is satisfied.
- Evidence: v13_misc.py, J=1 meV chain, q=0: static target 0.14603, static 'measured' 0.14603, max S(0,w)=0.0, int S dw/2pi=0.0, equal-time S(0)=0.0730. Audit: num_q_points 2, inelastic_q_points 1, max static error about 1e-16. In the code st_meas is simply assigned from the target (:1889), and the delta peak is mentioned only in a comment.
- Impact: Low. The elastic weight at conserved q is silently absent from S(q,w), while the 'measured' static value says it is there; the point also enters the 1/T1 average as zero.

### ANC-1: continue_nevanlinna discards the terminating Schur parameter: exact few-pole data give a wrong spectrum with pick_causal=True and no warning

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:559-562 (break) and :598 (theta_M = 0)
- Claim: As stated. The failure is probabilistic (rounding decides whether |phi_n| >= 1-1e-16) and fades above about 6 poles.
- Original description: For a rational G with n poles, the n-th Schur function is a unimodular constant. The code breaks when |phi_k| >= 1-1e-16 but still starts the backward recursion from theta_M=0. It must start from phi_k/|phi_k|. Whether the break is hit depends on float rounding, so results are right or badly wrong at random. The cross-check case nevanlinna_and_pade_exact_3pole_lehmann passes only because of rounding for its particular pole positions. continue_matsubara(method='auto') selects this solver for causal data. Fix: keep the terminal unimodular phi.
- Evidence: Derivation: with n real poles and correct m0, theta is a degree-n Blaschke product, so the n-th Schur parameter is unimodular; the code breaks there and restarts from theta_M=0. v1_nev.py (own exact spectra): "G=1/(z-0.7): int A 2.038 exact 0.979, A(.7) 0.170 exact 1.592 nodes 1 warnings [] pick True"; "auto method: nevanlinna L1 2.25". 20 random pole sets each: "1 poles: bad 13/20 max L1 11.1", "2: 10/20", "3: 11/20 max 0.748", "5: 9/20", "6: 1/20", "8: 4/20 max 0.126", "12: 0/20". In the 1-pole runs the bad cases are those with exactly n nodes; when rounding lets one extra node through, the result is exact. Hubbard atom 4/z: "int 48.6 exact 3.92 []".
- Impact: High for non-interacting G(k), atomic-limit self-energies and small ED clusters, also through method='auto'. A continuum input is not affected by this item.

### ANC-2: continue_pade interleaves +i w_n and -i w_n nodes, so the approximant is real on the real axis: a continuum becomes a comb of delta peaks

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1133-1155
- Claim: As stated. Exact finite-pole data are still reproduced exactly; the failure concerns branch cuts and damped poles. It is large whenever eta is below the comb spacing, even at eta > pi*T when T is low.
- Original description: Vidberg-Serene uses nodes in the upper half plane only. With conjugate nodes the rational function obeys R(z*)=R(z)*, so Im R vanishes on the real axis except at poles, and the branch cut (or the resonance pole below the axis) cannot be represented. A(w+i eta) is then a sum of Lorentzians of width eta, and the error goes to 100% as eta -> 0. This applies to fermions and bosons. It also causes the weak Pade score in the package's own benchmark. 'pade' is the default of flex_real_frequency_arpes. Fix: use upper-half-plane nodes only.
- Evidence: Conjugate nodes force R(z*)=R(z)*, so Im R=0 on the real axis apart from poles. v2_pade.py, relative L1 at w+i eta, code vs own upper-half-plane Thiele Pade, 24 points: "semicircle T=0.05 eta=0.1: 0.2194 / 0.0006", "eta=0.02: 0.9728 / 0.0028"; low T: "T=0.01 eta=0.05: 0.6458 / 0.0085"; damped oscillator "eta=0.05: 0.7515 / 0.0000". Default eta: "0.65 / 0.0019". "eta=1e-4: median |Im R| code 0.00076, exact 0.661". Noise 1e-3: 0.71 / 0.10. All rows have causal=True and no warning. FLEX mock with known Sigma (v6b.py): "eta=8: own sigma_DC 1092.4, pade 1576.7"; "eta=32: own 936.7, pade 937.5". Package benchmark: code ratio 0.898, own upper-half-plane Pade 0.227.
- Impact: High: 'pade' is the default of flex_real_frequency_arpes, and with default eta=8 meV sigma_DC is 44% too large in my test. At eta near 30 meV the conductivity is right within about 1%, while Im Sigma is still about 30% off.

### ANC-3: continue_maxent uses a wrong gradient for the sum-rule constraint: Newton stalls, does not reach the MaxEnt solution, and reports nothing

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:872-875 (also :928), loop :856-910
- Claim: Correct. The noise-free result is erratic, not only biased, and often has a tiny chi^2/dof (2e-9 with L1rel 0.14), so a chi^2 warning alone would not reveal it. The gradient fix does not make all alphas converge.
- Original description: The stationarity condition projected on the basis U needs the constraint term (sum-m0)/s^2 * U^T 1. The code uses U^T dw. The Newton root therefore differs from the minimum of the objective used in the line search, steps shrink to 1e-4, and all 45 iterations are spent. Convergence is never recorded. Changing c_vec to U^T 1 removes most of the error. The 2026-12-14 change (wider penalty) treated the symptom, not this cause. Even with the corrected gradient some alphas still use all 45 iterations, so a convergence flag is needed.
- Evidence: Derivation: dividing the penalty gradient by dw and projecting on U gives (sum-m0)/s^2 * U^T 1, not U^T dw. Reference: own full-grid primal Newton in scaled variables (v3_maxent.py). Noise-free semicircle, T=0.05: "L1rel code 0.640 fixed 0.058; #alpha hitting 45 its code 55 fixed 56/56 warn []"; at alpha=811 "Q-Qown code 219 fixed 4.27"; T=0.2: "Q-Qown code 2.68e+04 fixed 15.5". Fifteen (T, window) cases (v3b.py): code L1rel scatters over 0.036-0.589, fixed-gradient 0.052-0.059, warnings []. With declared sigma=1e-3: Q excess 0.004-0.7 near the selected alpha, L1 0.349 against 0.351.
- Impact: High for noise-free input, the default of the DMFT, FLEX, RPA and comparison wrappers. Small with realistic declared noise.

### ANC-4: MaxEnt retarded function is a trapezoid Hilbert sum at eta below the grid spacing: Im Sigma is too large by coth(pi eta/dw), 34x in the default DMFT call at D=500 meV

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:216-221, 1013; used by :1549-1559 and :1954-1964 (default eta 0.08 meV, 301 points)
- Claim: As stated, with one correction: the damage is visible in two returned fields (sum_rule_dyson=0.42 instead of 1, dyson_vs_direct_l1_diff=0.76), although no warning or flag is raised.
- Original description: _hilbert_retarded_from_density evaluates sum dw A/(w_i+i eta-w_l) on the same grid. For eta < dw the l=i term dominates and gives dw*A/eta instead of pi*A. dmft_real_frequency_spectrum has fixed defaults eta=0.08 meV and method='maxent' on a grid of width 5D/300, so eta/dw falls as 1/D. No check or warning exists. A piecewise-linear analytic Hilbert transform or eta >= dw is needed.
- Evidence: The grid sum of eta/((w-w_l)^2+eta^2)*dw equals pi*coth(pi*eta/dw). v4_dmft.py, all defaults: "U=500 t=250 T=300 conv=True dw=8.667 eta=0.08: int-ImS/pi / Sigma1 = 34.493 coth=34.493 | sumDyson 0.4232 ... l1diff 0.762 ... self warn []"; "U=20 t=10: 1.611, coth=1.613, sumDyson 0.9455"; "U=2 t=1: 0.976". Bare function: "hilbert dw=.1 eta=.005 ratio at 0 6.416 coth 6.418".
- Impact: High for default DMFT calls with half-bandwidth above about 10 meV. The scale D of about 2 meV used in the tests is unaffected.

### ANC-5: flex_real_frequency_arpes crashes with its default arguments (FlexState has no attribute kT)

- Status: **confirmed**, crash
- Location: src/equipoise/analytic_continuation.py:1650-1654
- Claim: As stated.
- Original description: When omegas_meV is None the default window uses st.kT, but the temperature is stored as st.grid.kT. Both flex_real_frequency_arpes(res) and the convenience method FlexResult.real_frequency_arpes() fail for every input. The tests always pass omegas_meV.
- Evidence: v5_flex.py on a converged run_flex result (square lattice, nk=8, n_freq=48): "AttributeError 'FlexState' object has no attribute 'kT'" for flex_real_frequency_arpes(res), res.real_frequency_arpes() and res.real_frequency_arpes(compute_optical_conductivity=True, wtb=w). The FlexState dataclass has only grid.kT.
- Impact: Every call without omegas_meV fails. The error is loud and passing omegas_meV avoids it.

### ANC-6: Optical conductivity ignores atomic positions: the velocity omits (tau_b - tau_a), so sigma is wrong and anisotropic for unit cells with several in-plane sites

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1562-1607 (docstrings call it the exact Wannier Bloch velocity)
- Claim: As stated. The intraband DC part is almost right here (0.3%); the interband part is wrong by 7% to a factor 4.4.
- Original description: dH/dk is taken with phases exp(ik.R) only. For orbitals at different positions the current operator needs i(R+tau_b-tau_a)H_ab(R), otherwise off-diagonal elements are wrong. WannierTightBinding stores no centres, the function accepts none, and nothing is warned. For a honeycomb lattice sigma_xx must equal sigma_yy by C3 symmetry; the code violates this. Single-site cells and vertical stacks are correct.
- Evidence: Own honeycomb model (t=1000 meV, nk=24, U=0, eta=60) with own Kubo bubble (v7_honey.py), Omega=0,500,...,3000: code xx "[2200.6 380.4 914.6 1385.8 2397.4 1280.8 993.8]", code yy "[2196.1 364.5 812.7 1119. 1787.8 766.8 481.]"; own with i(R+tau_b-tau_a)H_ab: xx = yy = "[2193.4 356.6 761.7 985.6 1483. 509.7 224.6]", as C3 symmetry requires. Own R-only version agrees with the code. Unit returned: S/cm.
- Impact: Any cell with several in-plane sites (honeycomb, kagome, p-d models, supercells) gets wrong, anisotropic interband conductivity in S/cm. One-site cells and vertical stacks are correct.

### ANC-7: Conductivity and DOS are averaged over whatever k-points are passed, including a high-symmetry path, with no warning

- Status: **partly confirmed**, robustness
- Location: src/equipoise/analytic_continuation.py:1660-1668, 1767, 1829-1868
- Claim: The average over the supplied k-points is indeed labelled S/cm and DOS without a warning, and it breaks C4. In my runs the error is a factor 1.4-2.8, not 30-500, which depends on filling and path. It is a missing guard for a questionable argument combination, not a wrong formula.
- Evidence: m6.py, U=0 square lattice t=180, nk=16, eta=8: "mesh [8662.5 8662.5] path [5991.0 3140.0]"; eta=30: "mesh [3279.4 3279.4] path [2165.6 1285.2] DOS0 0.000865 / 0.000711". v5_flex.py, converged FLEX nk=8: "full [3432.6 3432.6] S/cm | path [2476.3 2026.3] S/cm". The path audit gives only num_k_points=13 as a hint; strictly_nonnegative=True, window_capture_ratio=0.96.
- Impact: Moderate: only when compute_optical_conductivity=True is combined with a k-path. The package's own scripts do not do this.

### ANC-8: Off-diagonal band self-energy is transposed: Sigma^R_ij and Sigma^R_ji are exchanged for complex off-diagonals

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1723-1728 (im_part = 0.5*(p_ym - p_yp))
- Claim: The bug is real, but the claim that PT-symmetric models are unaffected is wrong. When inversion exchanges the orbitals (honeycomb), the band-basis off-diagonal Sigma is purely antisymmetric and its sign is flipped. Total and band-resolved spectra stay exact.
- Evidence: Algebra: p_yp contains (-i S_ij + i S_ji)/2, so 0.5*(p_ym-p_yp) = -(S_ij-S_ji)/(2i). v8_off.py, exact 3-pole matrix Sigma, Pade: "n=3 complex=True: max|S-exact| 116, max|S-band-transposed| 1.78e-11; L1 orbital [0. 0.3115 0.3115] total 0.0000". PT-symmetric honeycomb with real hoppings and nn plus third-neighbour Sigma (v8b.py): "max|S_code-S_exact| 120.7 max|S| 211.0", "max|S_code - band-transposed exact| 8.2e-11", sigma_xx at 300 meV "code 0.1745 own 0.1763".
- Impact: The returned Sigma^R and G^R off-diagonals are wrong also for graphene-like FLEX. In that case the conductivity changes by only about 0.1-1%. Orbital-resolved ARPES changes for 3 or more orbitals with complex H(k).

### ANC-9: FLEX self-energy tail: Sigma_inf and Sigma_1 are plain means of the last 4 points, then imposed on MaxEnt as exact, which spoils the fit

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1541-1557
- Claim: As stated.
- Original description: The means keep the O(1/w_max^2) corrections of the tail, but MaxEnt then enforces Sigma_1 exactly and assumes data errors of 1.5e-6 relative. A 2% error in Sigma_1 is therefore incompatible with the data. The resulting huge chi^2/dof is not reported by flex_real_frequency_arpes. A two-term tail fit, as already used in _first_moment_from_matsubara_tail, would remove it. Pade and Nevanlinna are insensitive.
- Evidence: v9_tail.py, Sigma=30+150^2*semicircle(centre 200, half-width 700), T=15, eta=20: "N=32 wmax/700=4.24 S1 est/true 0.9805 Sinf err -0.54 | maxent L1rel ImS 0.296 ... chi2/dof 4.36e+06 warn [] | exact tail: code 0.016 (chi2 2.87)"; "N=64: 0.9953, maxent 0.158, exact tail 0.055"; "N=256: maxent 0.100, exact tail 0.060". Gradient-fixed MaxEnt with the mean tail is worse (0.593 at N=32), so the cause is separate from ANC-3. In real FLEX runs (m6.py) the last-four -w*ImSigma is 45.2e3 at n_freq=32 against 46.9e3 at 128.
- Impact: Applies to flex_real_frequency_arpes(method='maxent') with n_freq of 32-64: Im Sigma off by 15-30%. The default method 'pade' is not affected by this item.

### ANC-10: MaxEnt gives no warning when the solution does not fit the data unless sigma_err was passed; a window that misses the spectrum is silent too

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:1042-1046
- Claim: The warning is suppressed when sigma_err is None, and the causality flag and sum rule hold by construction. But chi^2 is not the only symptom: matsubara_max_abs_residual (0.45 and 1.11 for |G| of order 1) and pick_causal=False are also in the audit.
- Evidence: v10_misc.py, noise 1e-2: "undeclared chi2/dof 2.38e+09 L1 0.773 [] True sum 0.0 resid 0.447 pick False"; "declared chi2/dof 0.892 L1 0.261". Window +-1 for a D=2 semicircle: "continue_maxent A0 1.429 exact .318; chi2/dof 7.2e9 sum err 0.000 resid 1.11 []"; Nevanlinna "sum err 0.370 []", Pade "0.442 []".
- Impact: This is the mode used by the DMFT, FLEX, RPA and comparison wrappers, so bad fits pass without a message. A user who reads the residual can see them.

### ANC-11: continue_dynamic_susceptibility: all_dissipative_causal cannot be False and the MaxEnt static sum-rule audit is imposed by construction; inner warnings are dropped

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:2151-2168
- Claim: As stated. For method='pade' the static sum-rule error is a genuine check (it gave 1.0 here); only all_dissipative_causal is always True for both methods.
- Original description: all_dissipative_causal tests b_rel_out, which is d*exp(u)>0 for MaxEnt and np.maximum(0,B) for Pade, so it is always True. static_chi_measured is normalised to static_chi_target in MaxEnt, so max_static_sum_rule_rel_error is about 1e-16 for any input. The solver's chi^2, residual, raw minimum and warnings are not passed on. The docstring presents these as audits. The SSE caller was corrected on 2026-12-14 (raw minimum, constraint flag); this function was missed. The C_2 comparison is a real check when a tail is supplied.
- Evidence: v10_misc.py, impossible input chi(iW) rising from 1 to 3: maxent audit "{'num_q_points': 1, 'max_static_sum_rule_rel_error': 0.0, 'all_dissipative_causal': True}", inner solver "chi2/dof 9.3e10, residual 2.96, warnings []"; pade audit "{... 'max_static_sum_rule_rel_error': 1.0, 'all_dissipative_causal': True}". Code: b_rel_out is d*exp(u) for MaxEnt and np.maximum(0,B) for Pade; the solver's audit is never copied.
- Impact: The audit certifies causality and the static sum rule for data that violate both. The C_2 comparison, when a tail is supplied, is the only check that can fail for MaxEnt.

### ANC-12: DMFT square-lattice Dyson route uses a fixed 64x64 k-sum: wrong DOS when eta is below the level spacing, which includes the default eta for t above a few meV

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1971-1974
- Claim: As stated. sum_rule_dyson, which is returned, deviates visibly only in the worst cases (2.21 at t=250, 1.04 at t=25).
- Original description: The docstring promises the exact thermodynamic-limit 2D-square Hilbert transform. The code averages 1/(zeta-eps) over nk_quarter=64 points per direction. With the fixed default eta=0.08 meV the discrete levels are resolved as spikes as soon as t is tens of meV and Im Sigma is small. The exact result is a one-dimensional integral or an elliptic function. The Bethe branch is exact.
- Evidence: v4_dmft.py, run_ed_dmft at U=0, default eta 0.08, reference = 1D chain Green function integrated over 4e5 to 2e6 ky points: "square t=1.0 max|dA|/maxA=0.00245 L1rel 0.00071"; "t=25.0 max|dA|/maxA=2.77 L1rel 0.306 sum 1.0393 exact 1.0054"; "t=250.0 max|dA|/maxA=27.4 L1rel 2.06 sum 2.2105 exact 1.0161".
- Impact: Affects lattice='square_2d' when eta - Im Sigma is well below 0.1 t, which includes default eta at electronic scales. Bethe lattice and strongly damped cases are fine.

### ANC-13: Bosonic MaxEnt without the W=0 point normalises int B to chi(iW_1) instead of chi(0)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:779-784 (same default in continue_pade :1110-1114)
- Claim: As stated. norm_m0 is the available workaround, but the function does not mention that it is needed.
- Original description: If norm_m0 is not given, m0 = Re chi at the first supplied frequency, whatever that frequency is; both branches of the if statement are identical. int B dw equals chi(0), which is larger than chi(iW_1). The wrong value is imposed as an exact constraint. A warning appears only if sigma_err was given and the fit is bad (see ANC-10). It should refuse, or turn enforce_sum_rule off.
- Evidence: v10_misc.py, damped oscillator with chi(0)=2, T=0.1: "without int B 1.1703 (exact 2) target 1.1703 L1rel B 1.170 chi2/dof 2.08e+09 []"; "with W=0 int B 2.0000 L1rel 0.094"; "without, no sum rule int B 1.9044 L1rel 0.175". T=0.5: "without int B 0.1608". With sigma_err=1e-3 the chi^2 warning appears (614). Both branches of the if statement assign Re gv[0].
- Impact: Low frequency of use: only direct calls with W=0 removed. In that case the result is wrong by order 1 and silent unless sigma_err is given.

### ANC-14: Method comparison mixes A(w+i eta) with the unbroadened MaxEnt A(w); the documented statement that noise-free MaxEnt cannot resolve a 20% change in U comes from this and ANC-3

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:1395-1402 (consensus), 1418-1438, 1469-1472 (benchmark docstring); cross_check.py maxent_one_minus_cosine_vs_exact
- Claim: As stated. The sentence in the benchmark docstring and the 'MaxEnt resolution-limited, 1.6x' entry in docs/cross_verification_matrix.md compare an unbroadened with a broadened spectrum.
- Original description: Nevanlinna and Pade return A at w+i eta; MaxEnt returns the deconvolved A(w), and eta only enters its retarded_function. The comparator averages and subtracts them directly, and the benchmark compares the MaxEnt A(w) with an exact spectrum broadened by eta. Three correct results therefore disagree. Broadened with the same eta, MaxEnt is the best method in the benchmark. That spectral_density differs in meaning between methods is not documented.
- Evidence: v10_misc.py, two poles, eta=0.4: peak heights "nevanlinna 0.502, maxent 19.996, pade 0.413", MaxEnt broadened with the same eta 0.413, "pairwise 3.45". m3.py, package benchmark: "maxent raw A(w) 1.5997 same broadened by eta 0.3163 | gradfix raw 0.952 broadened 0.498"; other methods: nevanlinna 0.783, pade 0.898. So on equal footing MaxEnt has ratio 0.32 < 1, the best of the three.
- Impact: consensus_spectral_mean, consensus_spectral_spread and max_pairwise_l1_distance are not meaningful for sharp spectra, and the documentation understates MaxEnt.

### ANC-15: The posterior 1-sigma of MaxEnt is not a calibrated error bar: 93-99% coverage, about 2-5 times the true error, and set by numerical cut-offs

- Status: **confirmed**, documentation
- Location: src/equipoise/analytic_continuation.py:938-954, 998-1000; docs/physics_validation.md:181; README.md:92
- Claim: As stated: the pointwise bar is 3-6 times the true error and changes by up to a factor 9 with grid spacing and SVD cut-off. The docs and README should say that it is not a calibrated 1-sigma.
- Original description: The pointwise variance is the posterior restricted to the retained singular vectors. A pointwise MaxEnt variance diverges with grid resolution in unresolved directions, so the number depends on rank and grid, and it is capped at 2A. Literature (Jarrell and Gubernatis 1996) assigns errors only to integrals over finite frequency windows. The docs and README quote it as posterior 1-sigma error bars without a caveat.
- Evidence: v15_cov.py, 24 noise draws per case: "semi s=0.01: coverage 0.991+-0.006 (nominal .683), median reported 0.293, rms true err 0.078"; "semi s=0.001: 1.000, 0.264 / 0.048"; "gauss2 s=0.01: 0.972+-0.009, 0.301 / 0.087"; "gauss2 s=0.001: 1.000, 0.279 / 0.043". Same data, varied numerics: "N_w 41 rank 31 A0 0.315 +- 0.033", "N_w 161 rank 32 +- 0.287", "svd_tol 0.0001 rank 15 +- 0.150", "svd_tol 0.01 rank 9 +- 0.088".
- Impact: Usually conservative, but on coarse grids the bar shrinks for no physical reason. It cannot be used to judge a feature.

### ANC-16: Bryan average counts the 1/alpha Jeffreys prior twice

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:936, 988-991
- Claim: As stated. The formula is wrong, with alpha 20-30% too low, but the change in spectral L1 error is at most about 5%.
- Original description: log_p contains -ln(alpha). The weights are then multiplied by d ln(alpha), i.e. d alpha/alpha again, so the effective prior is 1/alpha^2. With P(alpha)=1/alpha the weight on a logarithmic grid has no extra factor. The code's own classic criterion (-2 alpha S = N_g) is the maximum of the correct weight, so the two criteria are inconsistent. Drop the -math.log(al) term.
- Evidence: P(alpha|y) d alpha with prior 1/alpha equals exp(alpha S - chi^2/2) * prod sqrt(alpha/(alpha+lambda)) d ln alpha; the code multiplies by 1/alpha once more (log_p has -ln alpha and the weight is d ln alpha). v15_cov.py, geometric-mean alpha over 24 seeds: semi s=0.01 "classic 16.04, code 9.58, extra term removed 13.78", mean L1 0.306 / 0.324 / 0.309; gauss2 s=0.01 "8.89 / 5.76 / 8.27", L1 0.288 / 0.305 / 0.289. At s=0.001 the L1 values are equal within 0.003.
- Impact: Very small: a slight extra overfitting in all default (bryan) results.

### ANC-17: project_noisy=True is silently skipped for weak noise: Nevanlinna interpolates non-causal data without projection or warning

- Status: **confirmed**, robustness
- Location: src/equipoise/analytic_continuation.py:501-520
- Claim: As stated: projecting always would give L1 of about 0.06 for all noise levels from 1e-8 to 1e-3. The rule 'prefix < 6' is not documented.
- Original description: The projection, and the warning for non-causal input, run only if the causal prefix is shorter than 6. For noise of about 1e-8 to 1e-4 the prefix is 6-10, so the raw noisy points are interpolated and truncated with warnings=[]; only pick_causal=False shows it. The docstring says the projection pre-filters noise whenever P >= 0 is violated. Accuracy is therefore worse at noise 1e-4 than at 1e-3.
- Evidence: v17_proj.py, two Gaussians, 40 frequencies, eta=0.15, 10 seeds: "noise 0.0001: L1 med 0.221 max 0.342 | always-project 0.062 | projected 0/10 warned 0/10 pick_causal 0/10 nodes [6 x10]"; "noise 1e-06: 0.145 | always-project 0.056 | projected 0/10 warned 0/10"; "noise 0.001: 0.069 | projected 10/10 warned 10/10". Code: the condition also requires max_causal_prefix < 6.
- Impact: Data with relative noise between 1e-8 and 1e-4 give 2-4 times larger errors than noisier data, without a warning (only pick_causal=False).

### ANC-18: DC conductivity uses an unresolved -df/dv when kT is below about 0.4 of the frequency step

- Status: **confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1823-1837, 1856-1868
- Claim: As stated. The sampled -f' can also be too small when no grid point lies near v=0. The error is below 1% once kT exceeds about 0.4 of the step.
- Original description: sigma_DC multiplies -f'(v) sampled on the user's grid by dw. If the grid step is larger than about 2.5 kT, the sum of dw*(-f') is no longer 1, and sigma_DC is scaled by that factor. The weight can be computed exactly from differences of f at cell edges. There is no check or warning, although the docstring announces the exact omega -> 0 DC limit.
- Evidence: v6b.py, U=0 square lattice t=180, eta=30, step 10 meV, own Kubo integral with exact Fermi cell weights: "kT 1.0 code 7710.6 own 3090.5 ratio dc 2.495 sum dw(-f) 2.501"; "kT 2.0 ratio 1.309, 1.317"; "kT 4.0 ratio 1.010"; "kT 15.0 ratio 1.000". The finite-frequency value at 50 meV agrees within 0.3%.
- Impact: Low-temperature runs on coarse grids only. Typical FLEX runs (kT 10-30 meV, step 10-13 meV) are exact.

### ANC-19: quasiparticle_weight_z_real_freq silently returns the Matsubara Z when the real-axis slope is unphysical, and clamps Z to at most 1

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:1990-1993
- Claim: As stated: fallback for slope >= 0.95, clamp to 1 for slope between 0 and 0.95. At high T a positive slope is physical (no Fermi liquid), so NaN plus the raw slope would be the honest output.
- Original description: If 1 - dReSigma/dw <= 0.05 the function returns dmft_result.quasiparticle_weight_z under the name of a real-frequency result, so agreement between the two is guaranteed in exactly the cases where continuation failed or the state is an insulator. For a slope between 0 and 0.95 it returns 1.0. No audit entry records either replacement.
- Evidence: v4_dmft.py: "U=6 t=1 T=6 ... Zrf 0.2820 Zmats 0.2820 slope 41.120" (the real-axis slope gives 1/(1-41.1)=-0.025, replaced by the Matsubara value); "U=2 t=1 T=6 ... Zrf 1.0000 Zmats 0.8392 slope 0.086" (clamped to 1). No audit key records either replacement; both are visible only by recomputing the slope from sigma_retarded_meV.
- Impact: Agreement of the real-frequency and Matsubara Z means nothing in insulating or thermally incoherent cases.

### ANC-20: Unconverged FLEX input is continued without any sign in the result

- Status: **confirmed**, robustness
- Location: src/equipoise/analytic_continuation.py:1636-1648, 1871-1885
- Claim: As stated, now also reproduced for the DMFT wrapper, not only read from the code.
- Original description: The docstring says 'a converged FlexResult', but flex_result.converged is neither checked nor copied into the audit, so spectra and sigma_DC from an unconverged self-energy look valid. dmft_real_frequency_spectrum has the same gap by code reading: dmft_result.converged is never used.
- Evidence: v5_flex.py, run_flex with max_iter=1: "unconverged flag False audit has converged: [] fields []". m6.py, run_ed_dmft with max_iter=2: "ANC-20 dmft converged False any flag: [] []". Neither result object nor its audit carries the state; spectra and sigma_DC are returned normally.
- Impact: Moderate: matters when the real-frequency result is stored or passed on without the parent FLEX or DMFT object, whose 'converged' field is correct.

### ANC-21: sigma_err shapes are inconsistent between solvers; the documented length 1 is rejected

- Status: **partly confirmed**, crash
- Location: src/equipoise/analytic_continuation.py:684-697, 370-374, 1331, 1353
- Claim: The shape inconsistencies are real. The claim that a dropped scalar only changes the projection weighting is wrong for bosonic Pade: there a scalar sigma_err switches the noise projection off completely, although project_noisy=True, and the error grows 2.6-fold without a warning.
- Evidence: v10_misc.py: "len1 ValueError sigma_err length must be 1, 64, or 128 (got 1)."; "cmp 2N ValueError operands could not be broadcast together with shapes (256,1) (128,161)"; "cmp N ok"; "cmp scalar ok". m1.py, bosonic Pade with noise 1e-3 via continue_matsubara: "scalar projected [False x8] median L1rel 0.435"; "array projected [True x8] median L1rel 0.166".
- Impact: The crashes are loud and easy to avoid. The silently disabled bosonic projection is the more harmful part.

### ANC-22: Absolute energy scales in unit-free routines: the default projection window is capped at 40 meV, and Pade warning thresholds assume A of order 1 per meV

- Status: **confirmed**, robustness
- Location: src/equipoise/analytic_continuation.py:360-362, 1212, 1237, 1258
- Claim: As stated, and wider: the boolean strictly_causal_spectrum also changed with the energy unit (2 against 1), and the absolute Pick tolerance 1e-11 makes the causality verdict unit-dependent.
- Original description: project_onto_causal_cone without omegas_aux_meV uses a window of at most +-40 meV, so exactly causal data with a wider band are changed. In continue_pade the thresholds are -1e-3*(max A + 1) and -1e-5*(max|spec| + 1); for bandwidths of hundreds of meV the +1 dominates and the negative-spectrum warning can no longer fire. Internal callers of the projection pass their own grid.
- Evidence: v10_misc.py: "default aux -40.0 40.0 max rel change 0.3237; 2D aux 0.000194" for an exactly causal D=500 semicircle. Pade on identical dimensionless noisy data, 12 seeds, counts [min<-1% of max, flagged non-causal, warned]: "unit x1: [1, 2, 2]; unit x1000: [1, 1, 0]". Same type of defect in the Pick audit (m3.py): relative noise 1e-9 to 1e-8, "causal verdicts /20: unit x1 0, x1000 20".
- Impact: Affects direct calls on electronic-scale data: changed input in the public projection and missing warnings. Internal callers pass their own grid.

### ANC-23: Documentation: the Pick matrix quoted in physics_validation section 13 ignores Re G, and the lattice unit of the conductivity is stated as e^2/h but returned in e^2/hbar

- Status: **confirmed**, documentation
- Location: docs/physics_validation.md:181; src/equipoise/analytic_continuation.py:1574-1575 against :1607, 1815
- Claim: As stated. The code is right in both cases; the English physics_validation formula and the velocity docstring ('e^2 / h per layer') are wrong.
- Original description: P_mn = [-Im G_m - Im G_n]/(w_m+w_n) is the Pick matrix only if all Re G are equal. The correct numerator is i(G_m - G_n*), which contains i(Re G_m - Re G_n). The code uses the correct disk form (in float64 with an absolute tolerance), not the quoted formula. The velocity docstring gives lattice units of e^2/h per layer, while the prefactor 2 pi and the unit label give e^2/hbar, a factor 2 pi apart.
- Evidence: Pick matrix for h=-G on the upper half plane is i(G_m - G_n*)/(w_m+w_n). v10_misc.py, one pole at 1, 8 frequencies, Re G flipped at n=3: "docs min eig -4.72e-16 true Pick min eig -0.694 code False"; unflipped: docs and true about -4e-16, code True. Units (m6.py): "e^2_over_hbar_lattice 1.68409 from S/cm: sigma*c/(e2/hbar)= 1.68409 /(e2/h)= 10.5814".
- Impact: Low: misleads only readers who implement the quoted formula or take the unit from the docstring instead of the returned label.

### DMFT-1: C++ (default) backend returns half the rung pair susceptibility at low temperature

- Status: **confirmed**, wrong_result
- Location: cpp/dmft_eigen.hpp:1599 (rung-observable loop); returned as run_bilayer_rung_cdmft().chi_interlayer_pair_kubo_per_meV
- Claim: The C++ backend drops the whole pair-addition part of chi_interlayer_pair once the pair-added sectors have weight below 1e-20 (gap above about 46 kT). The loss is exactly one half at particle-hole symmetry and about 20 % in the doped case tested, so it is not always a factor 2. The Python backend is right.
- Evidence: cpp/dmft_eigen.hpp:1599 `if (max_p <= 1.0e-20) continue;` skips the source sector although the pair Kubo term is weighted by the larger of both populations. Own sector ED (checked against brute-force Jordan-Wigner to 1e-16), v1.py and v19.py:
U=6,t_perp=1,J=.5,n_bath=2,T=0.5: cpp 0.138394 py 0.276788 own 0.276788 ratio 0.5000
Defaults (n_bath=4) T=0.5 and 0.4: ratio 0.5000; T=1.5: 1.0000
Ratio versus T (n_bath=2, J=.5): 0.6-1.0 K 0.5000; 1.1-1.4 K 1.0000
t=300,U=1800,t_perp=450,J=150 meV, T=300 K: cpp 4.006938e-04 own 8.013875e-04 ratio 0.5000 (n_bath=4 also 0.5000); T=1000 K 1.0000
Off half filling (U=5,mu=1.1,t_perp=.7,J=.6): ratio 0.8029 at 1 K, 0.7989 at 0.2 K.
G00, G01 and <S0.S1> agree with own ED to 1e-12.
- Impact: High. At electron-scale parameters the default backend is a factor 2 low at room temperature, and a temperature scan shows a sudden artificial step of a factor 2 (between 1.0 and 1.1 K for U=6 meV).

### DMFT-2: chi_spin_per_site of the bilayer CDMFT contains the bath spins

- Status: **confirmed**, wrong_result
- Location: src/equipoise/dmft.py:2202 (Python) and :2454 (C++ branch); field at :2034
- Claim: chi_spin_per_site_emu_per_mol is the total susceptibility of the cluster plus the fictitious bath orbitals, divided by 2. It is not a lattice, impurity or cluster-local susceptibility and depends strongly on n_bath. The field name and summary do not say so. In a gapped rung-singlet state at low temperature the bath part vanishes and the number is reasonable.
- Evidence: dmft.py:2202 and :2454: total chi_zz of cluster plus bath divided by 2. v1.py, U=4,t_perp=.7,n_bath=4,T=2: package 0.10124; own total/2 0.10124; own (total-bath)/2 0.079507; own cluster Kubo/2 0.073029.
v11.py, U=0, exact lattice from own DOS and k-sum:
bethe t_perp=.8 mu=.6 T=1: nb2 0.0920, nb4 0.1370, exact 0.0175
square_2d t'=-.2 t_perp=1.2 mu=-.9 T=2: nb2 0.0478, nb4 0.0629, exact 0.0095
U=12, t_perp=0, T=5: chi*T 0.5522 (nb2), 0.3751 (nb4); single-site chi_loc*T 0.3700; free spin 0.3751.
The internal key says chi_total_per_rung_site; the public field and the summary say only chi_spin_per_site.
- Impact: High for a comparison with a measured susceptibility in the metallic regime: 5 to 8 times too large in the U=0 cases. Small in the singlet insulator.

### DMFT-3: chi_imp_incremental silently returns the local susceptibility when U_bath is not zero

- Status: **confirmed**, wrong_result
- Location: src/equipoise/dmft.py:1115 (`chi_imp_inc = chi_f_loc.copy()`)
- Claim: For U_bath != 0 the field chi_imp_incremental silently returns the local f-orbital Kubo susceptibility instead of total minus bath. Size and even sign can be wrong. It is correct for U_bath = 0.
- Evidence: dmft.py:1115 `chi_imp_inc = chi_f_loc.copy()` when U_bath is not zero; the field comment says `chi_tot^zz(T) - chi_bath^{(0)}(T)`. Own ED of the full system and of the isolated bath, v2.py, chain n_bath=3, U_f=4, V=.5, mu=.3, mu_bath=.2, identical in both backends:
U_bath=1, open, T=1: package 0.247461, own total-bath -0.153821, own local 0.247461
U_bath=1, open, T=10: package 0.032480, own 0.030544
U_bath=1, periodic, T=1: package 0.357868, own 0.374620
U_bath=0 (open and periodic, star in a field): package equals own total-bath to all printed digits.
- Impact: Low to medium. It affects only the chain geometry with an interacting bath, an optional setting, but there the documented quantity is not returned and nothing says so.

### DMFT-4: The coexistence flag did not fire at any coexistence point tested

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:1965 (audit_ed_dmft_bath_sensitivity, threshold 0.15)
- Claim: The 0.15 threshold misses the coexistence region for n_bath=3-4 and for n_bath=2 with p=1. It fires only for n_bath=2, p=0.5 near U/D=2.2. The flag also ignores convergence, so with the default max_iter=35 it reports hysteresis at U/D=2.1 where only one solution exists. consistent_phase_across_runs is likewise spoiled by unconverged runs.
- Evidence: v5.py, n_bath=4, max_iter=400, all converged; own DMFT loop gives the same Z:
U/D=2.4 kT/D=.01: hyst False, 0.1123 against 0.0027
U/D=2.5 kT/D=.005: hyst False, 0.0857 against 0.0004
Over 108 points (n_bath 2-4, U/D 1.6-2.8, kT/D .002-.015, p=1) the largest converged dZ is 0.119, below the 0.15 threshold.
But with p=0.5 and n_bath=2 at U/D=2.2, kT/D=.01, both branches converge to 0.1623 and 0.0029, and the default audit does flag it. So 'cannot be met' and 'single solution at 2.2' are too strong.
The flag also fires falsely, v11.py, U/D=2.1, kT/D=.01, default max_iter=35: hyst True from (nb2, p.5) 0.1967 converged against 0.0055 unconverged; with 600 iterations all pairs agree to 3.5e-5 and hyst False.
- Impact: High for this function: near the Mott transition its main verdict gives both false negatives and false positives. The per-run list shows the truth if it is read.

### DMFT-5: With default settings Z and double occupancy collapse at low temperature, reported as converged without a warning

- Status: **confirmed**, robustness
- Location: src/equipoise/dmft.py:1459 (n_fit_matsubara=32 fixed), 2228, 2832; cpp run_ed_dmft_cpp
- Claim: The default fit window (32 frequencies at any temperature) starves the bath at low temperature and Z falls spuriously on cooling, without a warning. The error in Z is only 0.6 % at 30 K, 6 % at 10 K and about 30 % at 3 K for t=300 meV, so it matters below roughly kT/D of 2e-3, not 5e-3. The window is a user parameter and the general bath-discretization caveat covers it in principle.
- Evidence: v6.py, t=300 meV, U/D=1, n_bath=4, default window, then window extended to 4D:
T=100: Z 0.7253 d 0.1663 sumV2/t2 0.875 | 0.7254
T=30: 0.7207 d 0.1628 0.638 | 0.7254 d 0.1655
T=10: 0.6748 d 0.1462 0.356 | 0.7182 d 0.1608
T=3: 0.5081 d 0.1066 0.137 | 0.6883 d 0.1500
T=1: 0.2887 d 0.0617 0.049 | 0.6304
All conv=True, warnings=[]. Own DMFT loop with the same window at T=10: Z 0.6748 d 0.1462, so the loop itself is correct.
At 3 K self_consistency_delta_diff_meV is 48.3 meV, visible but untested. The recommended n_bath audit at 3 K gives Z from 0.159 to 0.531 and still consistent_phase True.
- Impact: Medium. A false mass enhancement appears below about 10 K at electron scale. A user who looks at the residual or runs the n_bath audit can see it, but the converged flag, the phase label and the warnings do not show it.

### DMFT-6: scan_ed_dmft_stm returns a different Mott branch depending on thread count and value order

- Status: **confirmed**, wrong_result
- Location: cpp/dmft_eigen.hpp:2830 (neighbour warm start in scan_ed_dmft_stm_cpp); src/equipoise/dmft.py:2964 (warm_started flag in the Python fallback)
- Claim: Confirmed, and slightly worse than reported: with 2 threads the same scan call can return a different Mott branch at the same U from one call to the next. The docstring announces warm starts from neighbours, but not that initial_guess is overridden or that the result depends on thread timing.
- Evidence: v12.py, U=4.0,4.4,4.8,4.9,5.0, kT/D=.01, n_bath=4, initial_guess='insulating', all converged; Z at 4.8, 4.9, 5.0:
1 thread: 0.1123w 0.0931w 0.0710w (metallic)
3 and 4 threads: 0.0027c 0.0020c 0.0017 (insulating)
2 threads, same call repeated in one process: first 0.1123w 0.0020c 0.0017c, then 0.0027c 0.0020c 0.0017c
v7.py, 1 thread, 'metallic', values 5.4 to 4.0: 0.0017w at 5.0 and 0.0027w at 4.8 (insulating); 4 threads: 0.0710c, 0.1123c.
Cold runs: metallic 0.1123 0.0931 0.0710; insulating 0.0027 0.0020 0.0017.
Python fallback flag, values [3,0], max_iter=4: (3.0, unconverged, cold), (0.0, converged, flagged warm) although no converged bath existed.
- Impact: High near the Mott transition (scan results are not reproducible); none away from coexistence.

### DMFT-7: bath_fit_cost is the misfit multiplied by mixing squared

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:1765 and :1586, cpp/dmft_eigen.hpp:2610; bilayer bath_fit_cost_bonding/antibonding likewise
- Claim: bath_fit_cost (and the bilayer costs) is the misfit against the mixed target, i.e. mixing^2 times the documented cost J against the lattice Delta at the fixed point: 4 times too small at the default mixing (2 times in amplitude), 100 times at 0.1.
- Evidence: v6.py, U=2.5; J is recomputed from the returned bath and delta_target with the documented formula:
nb 3 mixing 1.0: cost 2.7569e-06 J 2.7569e-06 ratio 1.00
mixing 0.5: cost 6.8923e-07 J 2.7569e-06 ratio 4.00
mixing 0.1: cost 2.7571e-08 J 2.7578e-06 ratio 100.02
Same in Python and C++; nb 4 gives 1.00, 4.00, 102.21. Bilayer at mixing 0.5 (v18.py): reported 3.4386e-05, own J 1.3754e-04. J at the package bath equals my own 60-start global minimum, so the fit itself is right.
- Impact: Medium to low. Values taken at different mixing are not comparable and look better than they are. self_consistency_delta_diff_meV reports the true misfit.

### DMFT-8: Mott insulators are labelled correlated_fermi_liquid above kT of about U/17

- Status: **confirmed**, wrong_result
- Location: src/equipoise/dmft.py:1611 and :1827 (`z_fin < 0.12`)
- Claim: The phase label switches from mott_insulator to correlated_fermi_liquid at kT of about U/17 because the first-Matsubara Z estimate rises with temperature, not because the state changes. For the lattice cases a generic crossover warning is present; for t=0 there is no warning.
- Evidence: The threshold follows from 1/(1+U^2/(4 w0^2)) = 0.12, i.e. kT = U/17.0. v10.py, insulating start, converged:
U=12 T=8.6 kT/D 0.371 Z 0.140 (atom 0.131) d 0.0039 S0/S1 2.88 T*chi 0.370 dn/dmu 0.0008 -> correlated_fermi_liquid
U=7.2 T=5.5 kT/D 0.237 Z 0.176 S0/S1 2.63 dn/dmu 0.0050 -> correlated_fermi_liquid
U=7.2 T=3.5 Z 0.082 -> mott_insulator; U=12 T=5 Z 0.052 -> mott_insulator
Isolated atom t=0, U=2, T=1.5 (default T): Z 0.142, S0/S1 3.00 -> correlated_fermi_liquid, warnings []
The two lattice cases carry the generic 'smooth crossover' warning; the atom case carries none.
- Impact: Low to medium. It needs kT/D above about 0.15 to 0.35, i.e. very high temperature for electron bands. The numerical fields are right; only the label is wrong.

### DMFT-9: Undoped band insulator is labelled doped_rung_singlet_correlated_metal

- Status: **confirmed**, wrong_result
- Location: src/equipoise/dmft.py:2648-2656 (regime_diagnosis)
- Claim: The label 'doped_rung_singlet_correlated_metal' is given to half-filled systems, including a nearly free band insulator, because neither the filling nor a gap is checked. At U=0 a band insulator is called 'noninteracting_bilayer_metal'.
- Evidence: dmft.py:2648-2656: the last test is `s0s1 < -0.25` with no filling or gap condition. v10.py, Bethe D=2, T=1, n_bath=4, half filling:
U=0.1 t_perp=3: occ 1.000000 SS -0.3782 Z 1.000 -ImG00 [0.045 0.117 0.156] (gapped) -> doped_rung_singlet_correlated_metal
U=1 t_perp=3: SS -0.4070 Z 0.997 -> doped_rung_singlet_correlated_metal
U=1 t_perp=1.5: SS -0.3307 Z 0.972 -> doped_rung_singlet_correlated_metal
U=0 t_perp=3: SS -0.3750, gapped -> noninteracting_bilayer_metal
Also the interacting run U=6,t_perp=1,J=.5,n_bath=2,T=6 at occupancy 1 gets the doped label (SS -0.3673).
- Impact: Medium. The text label is wrong for strongly split or warm half-filled bilayers. The numerical fields (occupancy, Z, <S0.S1>) are correct.

### DMFT-10: compare_bilayer_cdmft_and_clusters compares half filling with 25 % doping

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:2749-2775
- Claim: As stated: with default arguments a half-filled CDMFT at 2 K is set beside a 25 % hole-doped cluster at T=0. The agreement at J_perp=0 to 2e-4 is accidental, and hole_doping never reaches the CDMFT.
- Original description: The docstring says the function cross-validates the CDMFT against doped finite clusters. The CDMFT call passes no mu, so it always runs at half filling, while the clusters are filled according to hole_doping=0.25. The temperatures also differ (T=2 K versus T=0). hole_doping never reaches the CDMFT, and the returned dictionary contains no note about the mismatch. With default arguments the two rung correlators agree to 2e-4 at J_perp=0 by accident; at equal filling they differ by almost a factor 2.
- Evidence: dmft.py:2749-2775: no mu is passed to the CDMFT, and hole_doping is used only for the cluster. v14.py, defaults:
J 0.0: CDMFT occ 1.0000 SS -0.1718 T 2.0 | cluster filling 0.75 SS -0.1720
J 0.8: CDMFT occ 1.0000 SS -0.6636 | cluster filling 0.75 SS -0.3577
Cluster with hole_doping=0: SS -0.2932 (J 0) and -0.5519 (J .8), CDMFT unchanged.
CDMFT with mu tuned by own bisection to the cluster filling: J 0: mu 0.864 occ 0.7500 SS -0.0939; J .8: mu 0.625 occ 0.7500 SS -0.2185.
Top-level keys contain no note on filling or on T=0 against T=2 K (the docstring does say T=0 for the clusters).
- Impact: High for this function, which exists only for that comparison. The nested occupancy and cluster filling reveal the mismatch to a careful reader.

### DMFT-11: n_bath=7 returns chi_local = 0.0 as if it were a result

- Status: **confirmed**, wrong_result
- Location: src/equipoise/dmft.py:1602 and cpp/dmft_eigen.hpp:2201
- Claim: For n_bath=7 (opt-in) the local susceptibility is never computed but is returned as 0.0 without a message. The refusal text still says the option goes up to n_bath=6.
- Evidence: v13.py, U=2.5, n_bath=7, allow_large_bath=True, max_iter=1:
`nb7 conv False chi 0.0 imp chi [0.] [0.] sector_ftlm False Z 0.6266 d 0.1393`; the three warnings concern convergence, crossover and runtime only. chi_imp_incremental is also [0.].
Code: compute_susceptibility=(nb <= 6) at dmft.py:1602 leaves chi at np.zeros, and the C++ FTLM branch sets chi_orb0 to Zero(n_t). Any call of solve_finite_t_anderson_impurity with compute_susceptibility=False also returns 0.0 and not NaN or None.
- Impact: Low. It is an opt-in setting that takes of the order of a minute per iteration here. An exact zero is suspicious to most readers but would spoil an automatic n_bath convergence table.

### DMFT-12: The raw particle-hole audit added in ea8e1fc is missing on the default backend

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:1360-1363 (field) and the C++ return branch of run_ed_dmft ending at about :1665
- Claim: As stated: the raw particle-hole audit added in ea8e1fc is filled only with use_cpp=False. On the default C++ backend it is always None, although symmetry was enforced, which contradicts its own documentation.
- Original description: ea8e1fc added ph_raw_re_sigma_max_dev_meV, the deviation of the raw Re Sigma from U/2 before it is overwritten, documented as None 'when no symmetry was enforced'. Only the Python branch fills it. The default C++ branch overwrites Re Sigma in the same way but returns None, so the documented reading is false there. If a user forces the symmetry off half filling, the C++ route hides a deviation of about 1 meV that the Python route reports.
- Evidence: v10.py, n_bath=3:
cpp, half filling, default: enforce_ph_symmetry True, ph_raw None; python: True, 1.2101430968414206e-14
cpp forced, U=4, mu=1: Z 0.3584 n 0.8686 ph_raw None; python forced: Z 0.3584 n 0.8686 ph_raw 0.9813157416619451; not forced: Z 0.4002 n 0.8565
The C++ core overwrites Re Sigma (`if (ph_sym) sig = cd(0.5 * U_meV, imag(sig))`), the C++ return branch of run_ed_dmft does not pass the field, and the dataclass comment says '`None` when no symmetry was enforced'. CHANGELOG.md:152 announces the field without restriction.
- Impact: Low to medium. No wrong physics at half filling (raw deviation about 1e-14), but the audit is absent on the backend people use, and a wrongly forced symmetry goes unnoticed there.

### DMFT-13: A NaN parameter crashes the Python process in the C++ bath fit

- Status: **confirmed**, crash
- Location: cpp/dmft_eigen.hpp:1068 (best_th used although never assigned)
- Claim: NaN or infinite U, mu, t or t_perp ends the Python process with a segmentation fault in the C++ bath fit. J_perp=NaN is silently treated as J_perp=0 and returned as converged with a regime label.
- Evidence: v8.sh, exit code 139 = SIGSEGV:
exit 139 <- run_ed_dmft(U_meV=nan), (mu_meV=nan), (t_meV=nan), (U_meV=float('inf')), n_bath=2
exit 139 <- scan_ed_dmft_stm('U_meV',[2.0,nan],n_bath=2)
exit 139 <- run_bilayer_rung_cdmft(U_meV=nan) and (t_perp_meV=nan)
exit 1 AssertionError <- run_ed_dmft(U_meV=nan,use_cpp=False)
exit 0 <- run_bilayer_rung_cdmft(J_perp_meV=nan): (True, 'interlayer_rung_singlet_dimer_insulator')
Cause: `if (cost < best_cost)` is never true, best_th stays empty and is then indexed (dmft_eigen.hpp:1060-1090).
- Impact: Low to medium. The input must already be broken, but the whole process is lost, including the good points of a scan. No finite input I tried triggered it.

### DMFT-14: sector_greens.thermodynamics holds placeholders and wrong transverse susceptibility on the C++ route

- Status: **confirmed**, wrong_result
- Location: src/equipoise/dmft.py:111-157; cpp/dmft_eigen.hpp:1286
- Claim: On the C++ route, sector_greens.thermodynamics contains placeholders (zero sector weights and energies, constant audit values), copies chi_zz into chi_xx, chi_yy and chi_iso (wrong when hz_imp is not zero), and gives an absolute ln Z where the dataclass and the Python route use the ground-state reference. At hz_imp=0 the susceptibility copies are correct by spin symmetry.
- Evidence: v11.py, U=4, two bath sites, hz_imp=2, T=1; own brute-force Jordan-Wigner ED: chi_xx/site 0.01212, chi_zz/site 0.00028, lnZ 52.7107
cpp: spin xx 0.00028, zz 0.00028, kubo xx 0.00028, iso 0.00028, lnZ 52.7107, sum of sector weights 0.000, min sector E0 0.0000
py: spin xx 0.01212, zz 0.00028, kubo xx 0.01212, iso 0.00817, lnZ 0.0023, sum of weights 1.000, E0 -4.5421
v2.py: energy (1e-12), entropy (1e-10) and chi_zz agree with own ED in both backends.
- Impact: Low. These are deeply nested fields, not used by the main results. Anyone who reads the powder average in a field gets a value 29 times too small in this example.

### DMFT-15: Bilayer CDMFT with n_bath=0 ignores finite in-plane hopping and reports convergence

- Status: **confirmed**, robustness
- Location: src/equipoise/dmft.py:2524
- Claim: As stated: n_bath=0 with t != 0 solves the isolated dimer, ignores the lattice and returns converged=True with a residual of 0.0 that was never evaluated.
- Original description: The refusal message allows n_bath=0 only 'in the t=0 isolated-dimer limit', but the code does not check t. With t != 0 it solves the isolated dimer, discards the lattice, and returns converged=True with self_consistency_delta_diff_meV=0.0, a residual that was never computed. No warning is given and the result still carries t_meV=1.
- Evidence: dmft.py:2524 `if mb == 0 or (abs(t_val) <= 1e-15 ...)`. v10.py, U=6, t_perp=1, T=1.5:
t=1, n_bath=0: conv True, t_meV 1.0, resid 0.0, d 0.04085552, SS -0.66175856
t=0, n_bath=0: conv True, resid 0.0, d 0.04085552, SS -0.66175856 (identical)
t=1, n_bath=4: resid 0.00833, d 0.04382148, SS -0.58602919
The refusal text allows n_bath=0 only 'in the t=0 isolated-dimer limit'. The result class has no warnings field.
- Impact: Low. It needs an explicit n_bath=0. n_total_orbitals=2 in the result is the only hint.

### DMFT-16: Misspelled initial_guess or fit_target silently falls back to the default

- Status: **confirmed**, robustness
- Location: src/equipoise/dmft.py:1692 (initial_guess), :448 (fit_target) and the C++ equivalents
- Claim: Unknown strings for initial_guess and fit_target fall back silently to the default, and unknown strings for method are accepted silently on the C++ route only.
- Evidence: v10.py, U/D=2.5, kT/D=.01, n_bath=4:
insulating 0.0017 mott_insulator []
insulator 0.071 correlated_fermi_liquid []
typo 0.071 correlated_fermi_liquid []
metallic 0.071 correlated_fermi_liquid []
fit_target='weis' returns fit_target 'weis' with exactly the hybridization result (0.7317671685970374), not the Weiss one (0.7317666485746759).
Same fault, one more argument (v19.py): solve_finite_t_anderson_impurity(method='foo') returns exact_sector_lehmann on the default C++ route and method='sector_lanczos' with n_bath=6 returns sector_ftlm; use_cpp=False raises ValueError "Unknown method 'foo'".
- Impact: Low to medium. 'insulator' instead of 'insulating' gives the wrong Mott branch without a message.

### DMFT-17: Zero-temperature comparison reports a large mismatch when the ground state has another particle number

- Status: **confirmed**, robustness
- Location: src/equipoise/dmft.py:1217-1300 (n_up = L // 2 at :1245)
- Claim: As stated: when the grand-canonical ground state is not in the N = n_sites sector, the function compares two different states and reports order-one differences without saying why. Both solvers are right for their own ensemble.
- Original description: compare_finite_t_impurity_with_zero_t_lanczos accepts any eps_f_meV. The finite-temperature side is grand canonical, but the Lanczos side is fixed to N = n_sites. When the grand-canonical ground state has a different N the function compares two different states and returns differences of order one, without checking or reporting the particle numbers. The user would read this as a solver error. Near particle-hole symmetry the comparison is valid.
- Evidence: v11.py, defaults with eps_f=0.5; own grand-canonical ED at T=0.05 K:
L 3: dn 0.703247 dA 1.120121, own <N> 2.000, canonical N 3
L 5: dn 0.441494 dA 0.676626, own <N> 4.000, canonical N 5
L 4: 0.000000 0.000000, own <N> 4.000, canonical N 4
L 3 eps_f=-1, L 5 eps_f=-2, L 4 eps_f=-4.5: all 0.000000, with <N> = L.
The returned dictionary has no particle-number key.
- Impact: Low. It is a false alarm, never a false pass, and only for an asymmetric level on odd chains in the cases tried. The cross-check suite uses the symmetric case.

### QS-1: Thermodynamic map C, M, dM/dT, dM/dH and both ridges have no value check; 9 of 11 mutants survive

- Status: **confirmed**, misleading_verification
- Location: tests/test_sse_qmc.py:303-335; src/equipoise/sse_qmc.py scan_sse_thermodynamic_map, reconstruct_sse_thermodynamic_curves
- Claim: Only S(T,H) is really compared; C, C/T, M, dM/dT, dM/dH and the ridges are returned unchecked although the ED reference in the same test holds them. The 0.15 Maxwell limit is 1.5 times the exact rms dM/dT (0.103 muB/K); the auditor's 2.6 uses the module's own damped output (0.058). The Maxwell line prefers a zero dM/dT to the exact one.
- Evidence: tests/test_sse_qmc.py:303-335. Own mutants on a copy: 11 of 12 pass the only test of these functions (C quadrature, dM/dT sign, dM/dT blend, M x0.5, dM/dH x10, molar factor of dS/dH, C/T map x2, both ridges, smoothing, C ignored); control R ln3 fails. Own 12-site ED at the test's settings: rms error/signal by field is C 0.11-0.22, C/T 0.23-0.35, dM/dT 0.54/0.62/0.30 (H>0), dM/dH at H=0 0.56 (returned/exact 0.41-0.48; (2.44/3.68)^2=0.44). S max diff 0.119, limit 0.16, rms signal 0.62. Exact ED S and M on the same grid give a Maxwell residual 0.096; setting dM/dT=0 gives 0.027, flipping its sign 0.115; all pass the 0.15 limit.
- Impact: The YbCl3 explorer maps of C/T and dM/dT come from this function. Errors of tens of percent, or a factor 2 in the C/T map, would not be noticed.

### QS-2: Interlayer-RPA versus direct-3D T_N test still passes when the 3D reference has J_perp divided by 2, 4 or 10

- Status: **confirmed**, misleading_verification
- Location: tests/test_sse_qmc.py:285-294; README.md:67
- Claim: Stronger than reported: the comparison passes even with no interlayer coupling, so it is no evidence for T_N(3D) or its J_perp dependence. The RPA path has separate support: the layered-square test against Yasuda et al. fails when worm chi_perp is 10 percent off. The slow 3D variant never runs in CI.
- Evidence: tests/test_sse_qmc.py:285-294. Own runs with the test's seeds: RPA T_N 1.3525(70) K. Direct 3D crossing at J_perp x1/0.5/0.25/0.1/0.01 gives 1.368/1.289/1.288/1.250/1.245 K, all inside |diff|<0.12 K; x2 (1.530) fails. With J_perp=0 (decoupled layers, no 3D order) the crossing still returns 1.263(17) K and passes. Over 8 seeds J_perp=0 passes 8/8 (1.246-1.274), the correct J_perp 8/8 (1.293-1.382). RPA itself moves to 1.201/1.106/1.023 K at x0.5/0.25/0.1. Own mutants of T_N/T_BKT/crossing: 10 of 12 survive quasi2d and layered tests (interlayer J halved, z channel using x, crossing at lower grid T, 1/x law, errors /10); controls (z_perp dropped, W^2 x L) fail.
- Impact: README.md:67 says T_N(H) is validated against direct 3D SSE up to N=432. In CI that check cannot see a wrong or missing interlayer coupling.

### QS-3: No test checks a value of S(q,w), chi'' or NMR 1/T1; all 9 mutants survive

- Status: **confirmed**, misleading_verification
- Location: tests/test_sse_qmc.py:115-126; tests/test_verification_audit_fixes.py:69; src/equipoise/cross_check.py:3123
- Claim: No test or suite record compares a value of S(q,w), chi'' or 1/T1 with an independent number. The static sum rule record is imposed as a constraint, so it cannot fail. The present code is right on my 4-ring.
- Evidence: tests:115-126, test_verification_audit_fixes.py:69, cross_check.py:3123. Ten own mutants all pass suite, exact_ed_parity and the relaxation test: S(q,w) halved, S(-w)=S(w), chi'' without pi, gamma, I=0 nuclei, form factor, g factor, 1/T1 vs T, C2 audit against itself, default width x5. Own check on a 4-ring (J=1.5 meV, 9 K, own ED) passes on the original: int S/2pi / S_ED = 0.995, 0.994; KMS 1.5e-3; FDT 5e-11; 1/T1 ratio 0.995. It fails 8 of the first 9 clearly (0.497, 23.8, 2.14, 0.008, 0, 2.38, 0.21, 81); the C2-audit mutant still passes it, and the width mutant was not run on it.
- Impact: A factor-of-2, KMS, gamma, g or form-factor regression in S(q,w) or 1/T1 would be released with all checks green. No current wrong number was found here.

### QS-4: S(q), chi_zz(q,0) away from q=pi, C2(q), staggered chi and site-dependent fields are never compared, though the docs say they match ED

- Status: **confirmed**, misleading_verification
- Location: docs/physics_validation.md:190; tests/test_sse_qmc.py:5-13,109-112; src/equipoise/cross_check.py:2985-3140
- Claim: S(q), C2(q), the staggered susceptibility and unequal site fields have no value check in anything CI runs; chi_zz(q,iOm) is compared only by the one suite record at q=pi, otherwise by ordering or zero checks. The slow honeycomb test would see S(Q) but never runs. The code is right on my cluster.
- Evidence: docs/physics_validation.md:190. Nine own mutants pass 14 selections (suite, cpp record, ED parity, worm, 12-site, 18-site, dimers, chain, 20x20, large-scale, quasi2d, map...): staggered S x2, staggered chi x2, S(q) x2, <M_q>^2 not subtracted, C2 halved, C2 with wrong cosine sign, staggered-field term sign, h divided by mean coordination, local-field sign. Own 5-site XXZ tree with unequal fields against own ED passes on the original (max z 2.1, C2 ratio 1.003-1.005) and fails on staggered S (z 137), staggered chi (86), S(q) (182), connected part (59), C2 (0.50), staggered field (13), coordination (35). The local-field sign mutant is equivalent on that cluster because it has no uniform field.
- Impact: The docs say chi_zz(q,0), chi_zz(q,iOm) and C2 match exact ED within statistical error. For C2 and general q no such comparison is in the repository.

### QS-5: Lattice builders and unit paths: 12 geometry mutants survive, and the q-resolved YbCl3 family builder fails a new ED check on the original code

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/sse_qmc.py _extract_raw_spin_half_bonds_and_geometry; tests/test_sse_qmc.py
- Claim: As stated. The defect in the original is limited to q-resolved output (S(q), chi(q), worm chi_perp(q), C2) of the honeycomb family spec. The winding stiffness uses the bond vectors consistently and the auditor's honeycomb stiffness check passes; T_N uses the staggered estimator, not positions.
- Original description: No test compares an independent value for: rho_s on hexagonal cells, jkgamma_j3 with J3, energy_unit other than meV, the triangular/kagome/Shastry-Sutherland families, vacancies, L=2 wraps, 3D energies, or q-resolved data of the honeycomb family. Fix: small-cluster ED with an own bond list (nc6, nc7, nc8, nc10, nc12).
- Evidence: All 13 own geometry/unit mutants pass 14 selections: energy_unit ignored, L=2 wrap doubled, custom and honeycomb area, J3 sign, delta_x, B position, chain length x2, J_z replaced by J_xy, isolated site, Van Vleck sign, 1-spin energy, field_tesla sign. On the unmutated code the honeycomb family spec 2x2 gives S(q)=[0.15,0.209,0.21,0.674,0.674], own ED [0.15,0.15,0.15,0.673,0.673]; the custom-lattice route gives [0.151,0.15,0.15,0.675,0.675]. The 3x2 cluster shows the same (0.208, 0.232 vs 0.155, 0.131). Cause: jkgamma.py:395-403 joins x bonds to B(r1+1,r2), y to B(r1,r2+1), while sse_qmc places sites with x: tau-a2, y: tau+a1-a2.
- Impact: A user asking for S(q) or chi(q) on the YbCl3 honeycomb family away from Gamma and the ordering vector gets wrong values with small error bars (40 percent on 2x2, up to 77 percent on 3x2) and no test notices.

### QS-6: Sign-problem guardrails untested for DM, off-axis exchange, non-collinear fields and frustrated Ising, although the test header claims Ising

- Status: **confirmed**, misleading_verification
- Location: tests/test_sse_qmc.py:5-8,36-83; src/equipoise/sse_qmc.py audit_sse_sign_problem
- Claim: Only the odd-cycle, Kitaev and XY-anisotropy refusals are tested. DM, J_xz and non-collinear-field refusals and the frustrated-Ising acceptance are untested although the last is claimed. The present audit behaves correctly in the cases I ran.
- Evidence: tests:5-8,36-83. Own mutants pass suite, guardrails, ED parity, worm, relaxation and dimer tests: DM accepted, non-collinear fields accepted, J_xz accepted, frustrated Ising refused; control Jx!=Jy accepted fails. Effect of the DM mutant on a 6-ring (J=1, D=0.6 meV, 4 K): SSE u=-0.4118 vs exact -0.4366 meV, silently. The header (line 7) promises a frustrated-Ising acceptance check; the file has no such test. The original is right: it refuses DM and gives the 4x4 triangular Ising in a field u=-0.20302(86) vs enumeration -0.20323, m=0.1108(19) vs 0.1122.
- Impact: A regression in one of three refusals would return energies of a different Hamiltonian (6 percent in the DM example) without any warning or failed test.

### QS-7: The BKT 'literature' record uses an uncited constant, tolerates about +-5 % and fails when given more statistics

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:3090-3122
- Claim: As stated. The record compares with an asymptotic form evaluated at L=8 that is 0.8 percent below the published L=8 number, so it would fail if the statistics were improved, and at present statistics a 5 percent stiffness error passes 60-75 percent of the time. The sum of false alarms is small (0.7 percent).
- Original description: The reference is 1+1/(2(ln 8+1.27)) = 1.1493, an asymptotic formula with an uncited 1.27, not a published 8x8 value. Harada-Kawashima eq. 44 gives L0 = 0.29(2), i.e. -ln L0 = 1.24. Their Table II lists <W^2> for L=8 directly (1.480(1) at T=0.342, 1.4727(9) at 0.343), giving 1.1584(8) at 0.3427. SSE agrees with that value, not with the one used. Fix: use the Table II values.
- Evidence: cross_check.py:3090-3122. The reference 1+1/(2(ln8+1.27))=1.14928 uses 1.27 without a source. Harada-Kawashima (cond-mat/9803090) eq. 44 gives L0=0.29(2), i.e. 1.1507; their Table II L=8 values 1.480(1) at 0.342 and 1.4727(9) at 0.343 give 1.1584(8) at 0.3427. Own 150 seeds at the suite's 6400 sweeps: mean 1.1592(15), z mean +0.56, P(|z|>4)=0.007. Pass probability with rho_s scaled 0.90/0.93/0.95/1.05/1.10: 0.05/0.43/0.75/0.62/0.03. Four 300000-sweep runs: z=3.4, 2.0, 2.4, 5.3 against the formula, 0.2, -1.3, -2.0, 1.2 against Table II. BKT line x0.5 also survives.
- Impact: The map labels it a literature check of rho_s. It bounds rho_s only to about 10 percent, and more sweeps would make correct code fail.

### QS-8: Error bars are never calibrated; the pure-Python SSE checks pass with all errors 10 times too large

- Status: **partly confirmed**, robustness
- Location: src/equipoise/cross_check.py (Z_TOL_JACKKNIFE10); tests/test_sse_qmc.py
- Claim: Pure-Python checks miss inflated errors of C, chi and rho_s, but inflation of the linear jackknife (u, M) by 3 is caught, by accident, through the fit weights of the map test (12 seeds: x3 passes 2/12, x10 0/12, original 10/12). No check calibrates error bars directly.
- Evidence: Own mutants without the extension: suite, cpp record, ED parity and guardrails pass with all errors x10. The auditor left out test_thermodynamic_curve_and_map_reconstruction, which the pure-Python CI job runs: it fails for all errors x10 (S diff 0.216 > 0.16), x3 (0.164), linear errors x3 (0.174) and x10 (0.379). Errors of C and chi x3 or x10, and rho_s 2D error x3, survive everything there. With the extension only rho_s error x3 survives; the others fail in the Bethe, 12-site or identities tests. Errors /3 or 0 are caught by the suite. Present errors are sound: scatter/quoted over 80 seeds u 1.04/0.92, C 0.90/0.96, chi 0.97/0.99.
- Impact: Small. Too-small errors are caught. Too-large errors would weaken the z-checks unnoticed mainly in the pure-Python job. The delivered error bars are correct.

### QS-9: The Python kernel's specific heat and low-temperature diagonal update are not covered by any CI job

- Status: **partly confirmed**, misleading_verification
- Location: .github/workflows/ci.yml:30-46; tests/test_sse_qmc.py:543; src/equipoise/sse_qmc.py _run_single_temp_sse_py
- Claim: The Python kernel's C and diagonal update are covered in CI only indirectly, by S from the map test in the pure-Python job. The direct Python-vs-ED test compares u alone. A 0.5 percent energy offset or a 10 percent error in C is invisible in that job, because TestSSEQuantitativeValidation needs the extension.
- Evidence: The headline is refuted. Without the extension the map test uses the Python kernel and the linux-pure-python job runs it: n(n+1) for n^2 fails with S diff 0.61 and removal weight L-n with 0.37 (limit 0.16; the original passes). The auditor never ran that test without the extension. Confirmed: with the extension both survive the suite and the three tests that call the Python kernel. Without it c_tot +0.5 percent, C x1.03, C x1.10 and the BKT line x0.5 survive everything. EQUIPOISE_SLOW_TESTS is not set in ci.yml, so six slow tests never run. The L-n bias is real but small: 10-ring, 24 seeds, SSE-ED = -0.0028(8) vs +0.0015(9) for the original. The original Python C agrees with ED (|z|<1.3).
- Impact: Moderate for shared Python post-processing seen only without the extension; the C++ jobs catch the energy offset and C x1.10. The six slow tests act only when someone runs them by hand.

### QS-10: Docs and test header promise a Nevanlinna SSE continuation; it always raises ValueError

- Status: **confirmed**, documentation
- Location: src/equipoise/sse_qmc.py:34,1837; docs/physics_validation.md:190; tests/test_sse_qmc.py:9-11
- Claim: As stated. Nevanlinna is documented as a method but always refused for this bosonic function. Pade runs, loses about half of the spectral weight in this case, reports the error in the audit, but also reports a constraint that it does not apply.
- Original description: The function docstring offers method="nevanlinna". The docs say the Matsubara data 'feed directly into MaxEnt/Nevanlinna/Pade', and the test header lists 'MaxEnt / Nevanlinna'. No test calls either alternative. Nevanlinna raises. Pade runs but misses the ED sum rule by about half while its audit still says the rule was imposed. The same header also claims twisted-boundary rho_s, C2 and fields 2.0/5.93/7.0 T; the file has no twisted-boundary or C2 value check and uses 3.0 and 7.2 T.
- Evidence: sse_qmc.py:34,1837; docs/physics_validation.md:190; tests:9-11. Own 6-ring (J=1.2 meV, 8 K, 20000 sweeps): method='nevanlinna' raises ValueError 'Nevanlinna-Schur interpolation applies to fermionic Herglotz functions; use maxent or pade'. method='pade' returns int S dw/2pi / S_ED = [0.52, 0.55, 0.43] with max_static_sum_rule_rel_error 0.647 while the same audit says static_sum_rule_imposed_as_constraint True. maxent gives [1.000, 1.006, 0.990]. The test header lists fields 2.0, 5.93, 7.0 T, a twisted-boundary stiffness and a C2 check; the file uses 3.0 and 7.2 T, has no twisted-boundary comparison (it is in the suite) and no C2 value.
- Impact: Nevanlinna fails loudly, so it is only a documentation error. A pade user who does not read the audit gets S(q,w) with half the weight.

### QS-11: The 18-site reference table is untagged stored output of the package

- Status: **confirmed**, documentation
- Location: tests/test_sse_qmc.py:502-509,590-625,851
- Claim: As stated, but minor. The origin is openly described, and cTPQ is a different algorithm from SSE, so the comparison is a real cross-method check, not a regression against the code under test. The missing tag and the wrong test name are bookkeeping; the useful point is that the lint cannot see reference tables.
- Original description: _HONEYCOMB18_CTPQ_REF holds u, C, Sz and chi from the package's own cTPQ solver on the same CrystalSpinGraph cluster. A comment says so, but the '# snapshot:' tag required by docs/verification_policy.md is missing; the file contains no policy tag at all. An error in the shared bond builder or units would sit in both sides. Only one entry is regenerated, in a slow test that CI never runs. The comment names that test with the suffix '_and_24_sites', which does not exist.
- Evidence: tests:502-509, 851. The file contains none of the policy tags. The 18-site reference is output of the package's own run_tpq_thermodynamics; the comment says so in words but has no '# snapshot:' tag. The comment names test_slow_honeycomb_ctpq_reference_regeneration_and_24_sites; the real name has no '_and_24_sites' and no 24-site run exists. The regeneration test is slow-gated, so CI never runs it. tools/check_verification_rules.py --paths tests/test_sse_qmc.py reports 0 violations, because rule V1 sees only literals inside an assertion and these sit in a module-level dict.
- Impact: Little. A reader looks for a 24-site check that does not exist. An error common to the package's spin Hamiltonian builders would be shared by reference and test.

### QS-12: C errors of +3 % or -6 % pass, and lattices of N >= 200 are checked only by wide windows

- Status: **partly confirmed**, robustness
- Location: tests/test_sse_qmc.py:135-183; cpp/test_cpp.py SSE large-lattice test; README.md:86
- Claim: The small-cluster sensitivities are right. That N>=200 has only wide windows is not: u is held to 0.3 percent by the E0 extrapolation, and worm chi_perp to better than 10 percent by the layered-square T_N, both in the extension CI jobs. What is loose at large N is C (50 percent passes), chi_parallel (20), rho_s (30) and M (3).
- Evidence: 17 selections with the extension, all sizes: C x1.03, x0.97, x0.94, chi x0.99, rho_axis x1.03, rho_2d x0.95 and worm uniform x1.02 survive; C x1.06, x1.10, u offset 0.5 percent, rho_axis x1.06, rho_2d x1.05 and x0.90 fail. Errors applied only for N>=200 (tests honeycomb E0, layered, large-scale, quasi2d, 20x20): survive C x1.5, chi_parallel x1.2, rho_2d x1.3, M x1.03. Fail: u x0.997 (honeycomb E0 extrapolation, 0.00197 > 0.00096), worm staggered chi x1.1 (Yasuda T_N at J'=0.1: 0.504 vs 0.4915), rho_2d x0.7.
- Impact: Low to moderate. The kernel is the same at all sizes, so a size-dependent error is somewhat contrived. README claims for N=288 C and stiffness maps rest on small-cluster checks and u.

### QD-1: Mutation result: 91 of 134 single errors pass every relevant test and suite, 10 more are stopped only by Python-vs-C++ parity

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_analytic_continuation_and_mps_dynamics.py:39-215; tests/test_fermion_sectors_impurity_and_dmft.py:186-330; src/equipoise/cross_check.py:1650, 2544
- Claim: 43 killed by Python tests or suites, 90 survive everything, 11 (not 10) are stopped only by the C++ parity tests. The mutants were hand-picked, so the ratio describes this list and is not a general miss probability.
- Evidence: I read all 134 edits (sound single errors) and re-ran a subset with my own harness and mutants. In analytic_continuation, 29 of the auditor's survivors that I re-ran also survive, on the units I judged relevant (C1/C2/C3/XC/Q1/S1/S2): O1,O2,O15,O4,O5,O8,F4-F7,R1-R6,K3,H1-H3,B2,B4,P6,U1,U0,M5,M7,T1,N5. M3, N1 and P2 are killed in both studies. In dmft, my own I3,I7,I9,I10,I12,I14 survive D2,XI,C2,D3,G1. Counting error: Y6 (chi_spin not per site) was only run on stage 4. On the bilayer parity assertions of cpp/test_cpp.py it is killed: difference 0.00237 > tolerance 5e-4. I stopped my dmft run early, so W, L and S mutants rest on the auditor's matrix, which I inspected but did not re-run.
- Impact: Real-frequency magnitudes, bosonic spectra, fields, doping and the square lattice have almost no regression protection. The unmutated code was right in nearly all of these places, so this is a coverage gap, not a set of wrong results.

### QD-2: Optical conductivity: a factor 100, 2, 4 or 1/15 passes; no check compares its magnitude with anything

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:1610 (Kubo part); tests/test_analytic_continuation_and_mps_dynamics.py:190-201; cross_check.py record flex_optical_c4
- Claim: As stated. The present magnitude is correct for one band at U=0. No existing check would notice a change by any constant factor that keeps sigma_dc above 50 S/cm.
- Original description: The assertions are: unit string is 'S/cm', sigma_dc > 50, sigma_xx = sigma_yy, and roll-off by a factor 2. For this input sigma_dc is about 3.5e3 S/cm, so the lower bound is 70 times too low. The C4 record is tagged 'analytic' with tolerance 1e-9, but it compares two components of the same formula, so every prefactor cancels. Seven of eight optical mutants survive: no spin factor 2, S/m labelled S/cm, extra pi, velocity x2, finite-frequency factor /2, lattice-unit prefactor /2, and the DC term without 1/kT.
- Evidence: Own bubble quadrature at U=0 (v2_opt.py): original sigma_dc 18491 S/cm vs reference 18491, ratio 1.0000, and sigma(20 meV) ratio 1.0000. Mutant ratios: no spin factor 0.500, S/m labelled S/cm 100, lattice prefactor 0.0667, velocity x2 4.0, finite-frequency /2 0.5, no 1/kT 15.0 (dc). All six, plus my own mutant with |v| in the vertex, pass both the FLEX/optics unit test and the continuation suite. The only magnitude assertion is sigma_dc > 50. flex_optical_c4 compares sigma_xx with sigma_yy of one formula, so prefactors cancel, although it is tagged 'analytic'.
- Impact: Conductivity in S/cm is meant for direct comparison with experiment. A later regression in prefactor, unit or velocity would ship unnoticed; today's one-band value is right.

### QD-3: ARPES, DOS and DMFT real-frequency spectra: normalisation, chemical potential and the self-energy itself are not checked

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:1610, 1911; tests/test_analytic_continuation_and_mps_dynamics.py:139-189
- Claim: Correct, except that the sentence 'cannot tell U=0 from U=4.8' is too strong: U=4.8 fails the A(0) > 0.20 assertion. The assertions cannot tell U=0 from U=3.6.
- Original description: The FLEX test asks only for A >= 0 and a one-sided window_capture_ratio > 0.94. The DMFT test asks for a sum rule near 1, symmetry and A(0) > 0.20. These survive: ARPES x2, DOS summed instead of averaged over k, wrong sign of mu, FLEX self-energy left out of the Dyson equation, DMFT self-energy left out, Hartree term U*n instead of U*n/2, Sigma_1 x4, Bethe half bandwidth halved, direct spectrum x2, real-axis Z not inverted, and t' dropped on the square lattice. The DMFT method default is 'maxent'; the tests use only 'pade'.
- Evidence: Own back-transform with eta = 2 pi kT. FLEX: original error 0.0016; self-energy omitted 0.263, mu sign 0.611, ARPES x2 0.997, DOS k-sum 1.995. DMFT with Pade: original <5e-5; D/2 0.105, self-energy omitted 0.133, direct spectrum x2 1.00. F4-F7 pass C3 and XC; R1-R6 pass C3. DMFT assertions on original code, as sum/A(0): U=0 0.987/0.303 passes, U=1.6 0.298 passes, 2.4 0.289 passes, 3.6 0.258 passes, 4.8 0.128 fails A(0)>0.20.
- Impact: A spectrum computed without the self-energy passes as a correlated one. The original spectra are correct in my checks for real or single-orbital self-energies.

### QD-4: Bosonic continuation (chi'', chi', slope, matrix traces) is never compared with a known spectrum

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:2030; tests/test_analytic_continuation_and_mps_dynamics.py:203-215; cross_check.py record maxent_static_sum_rule
- Claim: As stated. The f-sum assertion (25 percent) is a real check, but too loose and insensitive to these errors.
- Original description: The test checks positivity, a static sum rule imposed as a constraint, slope > 0, and the f-sum within 25 percent. No test reads chi_imag or chi_real. These survive: kernel w^2/(w^2+(2 Omega)^2), wrong kernel imaginary sign, chi'' without pi, wrong sign of chi', both bosonic Pade normalisation and sign errors, slope x2, total trace restricted to the diagonal, and 'leading_eigenmode' returning the lowest mode. Bosonic Pade, multi-orbital pair traces and pair_trace_mode are never run by a test that looks at a value.
- Evidence: Own two-Gaussian relaxation density with direct quadrature: original chi'' L1 error 0.036, chi' 0.041. Mutants: wrong kernel 2.17 (chi'') and 1.57 (chi'), chi' sign 2.02, chi'' without pi 0.68, slope x2 doubles the slope. Two-orbital case: original leading mode static value 1.0000 with peak at 3.00; mutant returning the lowest mode gives 0.300 and 1.00. Bosonic Pade sign mutant gives zero spectral weight for w>0. K3,H2,H3,B2,B4,P6 all survive the susceptibility test and the full SSE test unit.
- Impact: chi''(q,w) from RPA, FLEX and SSE is compared with neutron and NMR data. The original scale and sign are right in my test, but nothing protects them.

### QD-5: MaxEnt posterior and the advertised 1-sigma bars are untested; a variance or zeros reported as sigma pass

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/analytic_continuation.py:729-960; tests/test_analytic_continuation_and_mps_dynamics.py:78-117
- Claim: As stated. The bar is about 9 times the seed-to-seed scatter and about 100 percent of A pointwise. It is a conservative pointwise posterior width, not a 1-sigma error of the shown curve. This is a convention that should be documented, not a proven bug.
- Original description: The only test of spectral_uncertainty is assertIsNotNone. The criteria 'bryan', 'classic' and 'chi2kink' are tested only through chi2/dof <= 3 and peak positions, which hardly depend on alpha. These survive: uncertainty without the square root, uncertainty 0, posterior chi2 not halved, log-determinant sign reversed, classic condition N_good = -alpha S, minimum instead of maximum curvature, entropy weight x10 in the Newton step, first-moment sign, and default width /4. The benchmark verdict control multiplied by 10 also survives.
- Evidence: The only assertion on spectral_uncertainty is assertIsNotNone. 'Variance as sigma' (U1) and 'zeros' (U0) survive C1,C2,C3,XC,Q1, as do the log-determinant sign (M5), classic condition (M7) and first-moment sign (T1). My covariance test under rescaling of G, sigma, m0 by 5: uncertainty ratio 1.00 on the original, 5 with the variance, 0 with zeros. My 12 noise seeds on a smooth two-Gaussian spectrum: median reported bar / scatter 9.11, bar / rms error 6.37, coverage 1.00, median relative bar 0.99. The auditor's 9.20 is therefore reproduced by an independent script.
- Impact: Users who plot the bars as error bars get very wide, conservative bands. Nothing in tests or documentation supports their size.

### QD-6: Finite-T impurity: field, chi_imp, S^2, bath U and periodic bath are unchecked, and four audit numbers may be hard-wired to 0

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:1040-1201; tests/test_fermion_sectors_impurity_and_dmft.py:186-225; cpp/test_cpp.py:1695-1735
- Claim: As stated. The original implementation is correct for every quantity listed.
- Original description: All physics tests use zero field. The C++ parity test has hz_imp=0.25, but both backends receive the same Python-built onsite energies, so a wrong field sign or factor cancels. These survive: field sign, field x2, retarded Sigma sign, occupancy = 2 n_spin in a field, S^2 prefactor, sign in Z, chi_imp with half or none of the bath term, Hartree tail using the same spin, U_bath ignored, and periodic bond sign. Replacing the causality, U=0, moment or particle-hole audit by the constant 0 also passes, because the tests only require 'smaller than'.
- Evidence: Own 256-state ED, star and periodic Hubbard-chain bath, field 0.4, both spins. Original: all relative errors below 1e-7. Largest mutant errors: field sign 1.4, field x2 2.0, S^2 0.67, Z sign up to 2, chi_imp 0.9, Hartree with same spin 0.58, retarded Sigma 0.8, periodic bond up to 1.4, occupancy = 2 n_spin 0.25. I3,I7,I9,I10,I12,I14 survive D2, the impurity suite, C2, D3 and G1 in my runs. I did not test the claim that audits replaced by a constant 0 pass; it follows from the one-sided 'less than' assertions I read.
- Impact: Studies in a magnetic field, chi_imp (Kondo) and interacting or periodic baths have no regression protection. Current results are right.

### QD-7: DMFT loop: square lattice, doping, bath fit, hysteresis flag and phase labels are uncovered; the parity-test comment claims a square-lattice case that is not run

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:379, 1676, 1950-1966; tests/test_fermion_sectors_impurity_and_dmft.py:227-258; cpp/test_cpp.py:1769
- Claim: As stated, with one nuance: compare_bilayer_cdmft_and_clusters does execute the half-filled square dispersion in stage 4, but no assertion depends on it. The untested C++/Python combinations agree in my runs, so the gap hides no present discrepancy.
- Original description: No test calls run_ed_dmft(lattice='square_2d') or uses mu != U/2, t', initial_bath or fit_target='weiss_g0'. test_cpp.py line 1769 says 'Bethe & doped 2D square', but only half-filled Bethe is run. These survive: dispersion -t instead of -2t, t' sign, Delta = t^2 G on the square lattice, forced particle-hole symmetry when doped, weiss_g0 sign, dV Jacobian /2, tolerance x1000, Mott threshold 0.12 -> 0.55, slope test dropped, hysteresis never flagged, insulating seed equal to the metallic one, and the Python scan not at half filling. The stage-3 audit runs the metallic seed only.
- Evidence: Own k quadrature for the square lattice, U=6, t'=-0.3, mu=1.8, T=6 K. Original n 0.9050, Z 0.5227, loop closure 2.5e-16 / 5.8e-14. Mutants: -t dispersion 0.9445/0.3878, t' sign 0.8494/0.6377, Delta=t^2G 0.9593/0.3724, forced particle-hole symmetry 0.8916/0.5354; all 'converged correlated_fermi_liquid'. Documented fit cost: the general-Jacobian and weiss_g0 errors change it strongly (2.4e-10 vs 9.2e-12, 1.43e-2 vs 4.56e-3). cpp/test_cpp.py:1769 says 'Bethe & doped 2D square'; only half-filled Bethe is run. I ran that missing comparison: doped square, doped Bethe, weiss_g0, insulating seed and initial_bath all agree between C++ and Python (max |dSigma| < 1e-9).
- Impact: Doped square-lattice DMFT is a natural use. Its formulas are correct now but unprotected, and the parity-test comment claims coverage that does not exist.

### QD-8: Bilayer CDMFT: a wrong t_perp sign in the lattice equation passes everything, and the 'exact 16-state dimer' test compares the code with itself

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/dmft.py:2341, 2636; tests/test_fermion_sectors_impurity_and_dmft.py:260-330; docs/physics_validation.md:86
- Claim: As stated. The original code is correct in the checked limits.
- Original description: The 't=0 16-state dimer' test compares n_bath=2 (with V=0) against n_bath=0 of the same solver. The 'exact U=0' test asserts only Sigma < 1e-11 and n_bonding > n_antibonding. The documentation says the code reproduces the exact U=0 bilayer DOS and the 16-state dimer. Survivors: t_perp sign in the lattice Green function, Sigma_- = Sigma_+ at half filling, regime threshold, converged always True, and chi_spin not per site. Wrong S0.S1, J_perp flip and pair operators are stopped only by Python-vs-C++ parity. The decoupling test is good: it kills Delta = 2t^2 G.
- Evidence: Own 16-state ED matches the original for S0.S1, nB, pair, chi_pair, G+ (1e-12) and chi per site. Own U=0 semicircle, N_b=4: original G+ error 0.0042, n_bonding 1.3707 vs exact 1.3711. With the wrong t_perp sign: G+ error 0.2895, n_bonding 1.5084. At U=3, T=3, t_perp=0.6 the mutant gives nB 1.299 -> 1.397 and S0.S1 -0.104 -> -0.167, still converged=True. The mutant also passes C++ parity (differences about 1e-10), because the lattice step is Python code shared by both backends. The '16-state dimer' test compares n_bath=2, V=0 with n_bath=0 of the same solver.
- Impact: A wrong interlayer sign shifts occupancy by about 0.1 and rung correlation by about 60 percent without any warning. The documented 'exact' tests would not notice.

### QD-9: Several assertions cannot fail by construction: random numbers pass them

- Status: **confirmed**, misleading_verification
- Location: tests/test_analytic_continuation_and_mps_dynamics.py:72-117, 155-215; tests/test_sse_qmc.py (MaxEnt part); cross_check.py record maxent_static_sum_rule
- Claim: As stated. Two assertions in the same tests are genuine: chi2/dof <= 3 (fermionic) and the bosonic f-sum within 25 percent, which is not imposed.
- Original description: MaxEnt returns a positive, normalised density for any input. Therefore min(A) >= 0, strictly_causal_spectrum, zero_moment_measured near 1, all_dissipative_causal, the static sum rule and slope > 0 say nothing about the continuation. np.all(A >= 0) for DMFT is tested on clipped output. FLEX 'strictly_nonnegative' is evaluated after the self-energy was projected to be causal. The test of project_onto_causal_cone checks only that the projected function is causal, never that it stays near the data. The verification policy asks for such audits on raw output. Only maxent_static_sum_rule declares this weakness.
- Evidence: v9.py: random, zero and sign-flipped input all give min A>=0 True, strictly_causal True, m0=1.000000 and uncertainty not None, with chi2/dof 3.73e5, 85.2 and 488. Bosonic random and constant input: static sum-rule error 0.0, all causal True, slope>0 True. DMFT with conjugated Sigma: A>=0 True, sum 0.951, A(0) 0.302.
- Impact: Positivity, normalisation and static-sum assertions add no evidence. Only peak positions, weights, chi2 and the loose f-sum test the MaxEnt result.

### QD-10: 'impurity' suite: the 'analytic' U=0 reference shares the tested code's Hamiltonian, and no record declares a signal scale

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:1650-1692; src/equipoise/dmft.py:1058-1122; README.md:137
- Claim: As stated. The u0 record does test the many-body Lehmann machinery against a one-body resolvent; it cannot test the one-body matrix. The DMFT residual record is flagged weak in the map, the other two are not.
- Original description: u0_greens_vs_resolvent is labelled 'analytic', but its value is computed inside solve_finite_t_anderson_impurity from the same one-body matrix h1p that builds the many-body Hamiltonian. Errors in h1p (field, mu, bath energies) are common to both sides. All three records use an absolute 5e-3 without signal_scale, so tolerance_to_signal is null and the automatic weakness rule cannot act. The two exact limits agree to 1e-14, so the tolerance is 11 orders looser than needed. The README's 'weakest 0.13' is therefore a ratio to an arbitrary tolerance.
- Evidence: The U=0 reference in dmft.py is a resolvent of the same h1p, built in the same function that builds the many-body Hamiltonian. All three records have "signal_scale": null, "tolerance_to_signal": null in verification_map.json; measured 1.3e-14, 2.7e-14 and 6.6e-4 against 5e-3 (0.13). My run: 8.99e-15, 1.84e-14, 6.61e-4. The field-sign mutant I3 passes the impurity suite. Lanczos record sensitivity: max A 1.062, max|dA| 2.08e-2 for U+0.1 percent, 2.34e-3 for V+0.1 percent. I did not re-run the 'star bath sees mu' mutant.
- Impact: The table overstates independence for one record. The underlying results are right by my independent ED.

### QD-11: Three proposed checks fail on the unmodified code: transposed off-diagonal Sigma^R, missed metal-insulator coexistence, and MaxEnt alpha selection

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/analytic_continuation.py:1723, 872, 928, 936; src/equipoise/dmft.py:1965
- Claim: (1) Total and band-resolved ARPES are exactly right. Wrong are Sigma_ij^R, off-diagonal G^R, optical conductivity and, from 3 orbitals on, orbital-resolved ARPES. (2) True, but consistent_phase_across_runs=False does reveal the two branches. (3) True for the sum-rule vector; the effect can exceed 1-2 percent (chi2 130.0 vs 118.7 at alpha 24 on the 3 K test data).
- Evidence: (1) Exchanging the sign removes the error (1e-13). My 3-orbital complex model, original code: Sigma^R 0.631, G^R 0.111, sigma_dc 1.138 times the reference, orbital-resolved ARPES 0.039; total ARPES 4.6e-14 and band-resolved 4.4e-14, i.e. unaffected. For 2 orbitals the orbital-resolved ARPES is also exact. (2) T=0.25, N_b=4, max_iter 200: U=4.8 Z 0.1104 / 0.0031, U=4.9 0.0904 / 0.0024, U=5.0 0.0652 / 0.0020, all converged, metal vs Mott, flag False; consistent_phase_across_runs is False. (3) Replacing u_basis.T@dw by u_basis.T@1 gives exactly my full-grid optimum where Newton converges. I did not test the claimed double Jeffreys factor.
- Impact: (1) matters for optics and orbital-resolved output with complex off-diagonal self-energies, not for ordinary ARPES intensity. (2) Users reading only the hysteresis flag miss coexistence. (3) is moderate.

### QD-12: Smallest check set I found: 21 short checks stop 76 of the 101 uncovered mutants; how sharp the present stochastic and ED-based checks are

- Status: **partly confirmed**, none
- Location: proposed; for tests/test_analytic_continuation_and_mps_dynamics.py and tests/test_fermion_sectors_impurity_and_dmft.py
- Claim: This is a proposal, not a defect. Y6 is not open: the parity test kills it. '0 false alarms' holds only for the auditor's 16 seeds; with mine it is 1 of 27, a spurious MaxEnt peak at the grid boundary without a warning. The U +-20 percent acceptance holds for the symmetric wrong models.
- Evidence: My own ED, quadrature and back-transform references separate original from mutant for the classes I built (QD-2 to QD-8), so such checks are feasible and short. I did not re-run the set of 21 or its '76 of 101' count. Existing checks: exact spectra of wrong models have MaxEnt-test cosine 0.920 (U x0.8), 0.898 (U x1.2), 0.945 (U x0.8, particle-hole symmetric), 0.931 (U x1.2, symmetric), 0.955 (eps_f +0.3) against threshold 0.92. FTLM check, 8 seeds: right 8/8, U-3 percent 6/8, U-10 percent 0/8, V+10 percent 8/8, V-20 percent 8/8. Noisy MaxEnt test: 1 of my 11 seeds fails (seed 200, 3 K, bryan and classic: positive peak at the grid edge 6.00, chi2/dof 1.43, warnings []).
- Impact: The tests use fixed seeds, so CI does not flake. Several proposed tolerances were set after seeing the original value and need held-out inputs, as the auditor says.

### QD-13: Documentation says more than the code or checks give: Pick formula, Nevanlinna for chi^zz, MCP call signatures, backend-dependent Pade number

- Status: **confirmed**, documentation
- Location: docs/physics_validation.md:85, 181, 190; src/equipoise/mcp_server.py:99; docs/verification_map.json; src/equipoise/cross_check.py:2590-2600
- Claim: As stated, plus the C++ Nevanlinna number in the same comment is not reproduced (0.783 here); the comment itself allows 0.18-0.78 from rounding. The section 5 point is soft: the text describes what the audit function can do, not what the tests run.
- Original description: The Pick matrix printed in section 13 uses only Im G. It is necessary but not sufficient, and it accepts data the code correctly rejects. Section 13 says SSE chi^zz feeds into Nevanlinna, but the bosonic call raises ValueError. The MCP guide shows flex_real_frequency_arpes(..., compute_optical=True) with a Z_k result and continue_dynamic_susceptibility(chi_iw); neither call works for a plain array, and there is no Z_k. The comment 'Pade stays at 0.84-0.87' is too narrow. Section 5 describes audits with metallic and insulating seeds across the Mott crossover; the tests run one metallic seed at U=2.
- Evidence: Pick, Re G x3 on 32 nodes: documented formula min eigenvalue -9.3e-20, true Pick -2.18e-07, code is_pick_causal False. The documented formula does not contain Re G at all. 'TypeError flex_real_frequency_arpes() got an unexpected keyword argument compute_optical'; 'ValueError matsubara_omegas_meV must be provided when susceptibility is a raw ndarray.'; 'ValueError Nevanlinna-Schur interpolation applies to fermionic Herglotz functions'. No Z_k in analytic_continuation.py. Pade ratio: 0.7227 in the map, 0.869 pure Python, 0.898 with C++, versus the comment 'Pade stays at 0.84-0.87'. The same comment gives Nevanlinna 0.20 for C++; I get 0.783 and the map has 0.648.
- Impact: An agent following the MCP guide gets a TypeError or ValueError at once, which is loud. A reader who implements the printed Pick matrix accepts non-causal data.

### Found by the verifier of SSE (one agent, not cross-checked)

Scripts are in .
MISSED-1 (wrong_result, high): easy-axis ferromagnet in a small field returns the wrong SIGN of the magnetization and a wrong energy with tiny error bars. The auditor's SSE-8 says finite fields are fine; they are not. Location: directed-loop kernel in both backends (random start state, no global flip move, no warning), src/equipoise/sse_qmc.py:1022ff and cpp/sse_qmc_eigen.hpp.
Evidence, m6.py, ring8, Jxy/Jz=0.3, |Jz|=1 meV, h=0.05 meV, T=1 K, own ED m/ms=0.9808, u=-0.27448:
- 2400 sweeps (default): 7/20 seeds negative, 19/20 more than 5 reported errors off; first wrong seed m=-0.99969+-0.00016, u=-0.22492+-0.00045.
- 20000 sweeps: 3/20 negative, most seeds at 0.2 or 0.6 (sub-chains stuck in opposite sectors). 100000 sweeps: 1/20 negative, still scattered between 0 and 1.
8x8 square, T=2 K, B=0.1 T with g=2, default settings, 12 seeds: Jxy/Jz=0.9 gives m/ms=[0.97 0.97 0.97 -0.97 0.97 0 0 0.97 0 0 0 -0.97], error 0.001 for the polarised seeds; Jxy/Jz=0.8 similar. The exact value is close to +0.95 (two-sector estimate, beta*h*N/2=2.15). Jxy/Jz=0.95 is acceptable (0.85 to 0.94). m1.py: at Jxy/Jz=0.8 the 8x8 problem persists up to h=0.1 meV and is gone at 0.2 meV. The Python backend shows the same.
Impact: M(H) and dM/dH of any easy-axis ferromagnet at low field and low T.
MISSED-2 (wrong_result, moderate to high): spin_stiffness_2d_meV and the BKT ratio are wrong by the in-plane area per site when a layer is given as a 3D cell. Location: sse_qmc.py:512-513 (area_2d = n_sites for dim_lat == 3), used at :1732. The numerator is in length^2, so the result is in meV*A^2 per site, not meV.
Evidence, m2.py, 4x4 square Heisenberg, T=3 K, identical u=-0.6931:
- 'a=1 2D cell rho2d=0.1803(0.0012) BKT ratio=1.096'
- 'a=5 2D cell rho2d=0.1803(0.0012) BKT ratio=1.096 area=400.0'
- 'a=5 3D cell, one layer rho2d=4.5085(0.0294) BKT ratio=27.394 area=16.0'
m5.py, through AbInitioMaterialModel.to_spin_spec(supercell=(4,4,1)), whose default bc is (periodic, periodic, open), with a=4 A: rho2d=2.885(19), ratio 17.5, that is 16 times too large.
Impact: every layered material that comes from the ab initio route (always 3D cells in Angstrom). A ratio far above 1 would wrongly be read as a superfluid or quasi-ordered phase. If all three axes are periodic, the average also includes z.
MISSED-3 (robustness, part of SSE-8): near Tc of an Ising-like ferromagnet the reported errors of m and chi are 2 to 3 times too small. m3.py, 16x16, default settings, 30 seeds: spread/reported error for Jxy/Jz=0.3, T=6.3 K: m 2.09, chi 3.27; for Jxy/Jz=0.8, T=5 K: m 2.37, chi 1.57. For Heisenberg, XY and easy-axis antiferromagnets most ratios are 0.5 to 1.3.
MISSED-4 (robustness, addition to SSE-1): f_sum_c2_zz and chi_zz_matsubara of the honeycomb families use different geometries, so at M2 Omega^2*chi tends to 0.920 while C2 is 0.661 (m7.py). Nothing compares them.
CHECKED AND FOUND CORRECT (own full-space ED unless noted):
- Random-graph fuzz, N=3 to 7, random tilted axis, random XXZ bonds of mixed sign, zero-strength XY bonds, site-dependent collinear fields, T=4, 10, 25 K. Quantities: u, cv, m, chi, staggered S and chi, transverse staggered and uniform Kubo chi. C++ 120 mixed, 60 Ising (including frustrated) and 60 XX cases, 8 seeds each: mean z between -0.16 and +0.24 for every quantity, rms z 0.9 to 1.4 (about 1.18 expected for 7 degrees of freedom). Python 40 cases: rms 1.4 to 1.95 (1.73 expected); its largest mean z is -0.66 (sem 0.21) for chi. The one outlier I repeated with 60 seeds gave z=-1.4.
- Stiffness against an explicit twist by ED: ring8 (Heisenberg, XX in a field, h=1.8, easy axis at h=1.4), 2x4 easy-plane torus, triangular 3x3, honeycomb family 2x2: |z| at most 1.6 for the ring8 and 2x4 cases with 60 seeds, the others within about 2 standard errors. Pull of rho 0.85 to 1.22, of u, m and chi 0.96 to 1.35.
- Loop table: 20000 random bonds including 13856 with bounce: weights, row sums and detailed balance to round-off.
- Spin-flop region, 8x8, Jxy/Jz=0.6, T=0.8 K, h=1.0 to 2.2 meV: 8 seeds agree at every field, no hysteresis.
- Sign audit: antiferromagnetic triangle, frustrated 4-cycle, XYZ, Kitaev x+y, Gamma, Dz, non-collinear fields and XXZ with in-plane field are refused; ferromagnetic triangle, Ising triangle, Jxy<0 with Jz>0, z-only Kitaev and Heisenberg with in-plane field are accepted. No false acceptance found. Refusal of a gauge-removable Dz on an open chain is documented behaviour.
- C++ results are bit-identical for 1 and 4 threads.
- Site positions of triangular_2d, kagome_2d and shastry_sutherland_2d match their bonds with open boundaries.

### Found by the verifier of SSD (one agent, not cross-checked)

Scripts are in . I did not read the reports of the parallel sse-core and continuation auditors, so M1 and M2 may overlap with theirs.
M1 (wrong_result). method="pade" in continue_sse_dynamical_structure_factor loses most of the low-frequency weight, and the audit still says the static sum rule was imposed.
- Location: sse_qmc.py:1927-1936 and :2003-2004 (flag hard-coded True); analytic_continuation.py, continue_pade, bosonic branch.
- Cause: the default eta = max(1.5 dw, 0.25*Omega_1) = 0.25*2*pi*kT, about 1.6 kT. B(w) is formed as Im X(w+i eta)/(pi w), which suppresses all structure with |w| below eta.
- m3b.py, smooth Gaussian B(w) of width 0.6/1/1.5/2 meV, kT=0.5 meV, noise 1e-3. Pade: static ratio [0.22 0.31 0.38 0.47], S(q,0)/exact [0.10 0.12 0.12 0.15]. MaxEnt on the same data: 1.000 for both.
- m4.py, noise-free input, width 1: default eta 0.785 gives int B = 0.43 and B(0)/exact = 0.36, with an empty warnings list. Smaller eta raises int B but not B(0).
- m3_pade.py, real SSE data, 8-site chain, 3 seeds: 1/T1 = 160, 172, 188 with Pade against 860, 860, 862 with MaxEnt.
- The outer audit has static_sum_rule_imposed_as_constraint=True next to max_static_sum_rule_rel_error of about 0.78 (m3b.py).
- Impact: Pade is a documented option for S(q,w) and 1/T1. 1/T1 comes out about 5 times too small; only the residual in the audit shows it.
M2 (wrong_result). rho_s is identically zero for the triangular_2d / kagome_2d / shastry_sutherland_2d families, so BKT and quasi-2D T_N results are wrong.
- Location: sse_qmc.py:560-563. dr is pos_v - pos_u without a minimum image, so the net winding of every closed worldline is zero. The families are declared periodic, and area_2d is set to the number of sites instead of the cell area.
- m1_frust.py, sign-free triangular model, Jxy=-1, Jz=0.5, 6x6, T/J=0.2,0.4,0.6,1.0. triangular_2d: rho_2d [0 0 0 0] +- [0 0 0 0]; bond lengths 1 (85 bonds), 5 (13), 5.57 (10).
- The same lattice from from_unit_cell: rho_2d [0.459 0.463 0.426 0.174]; energies agree within noise.
- estimate_quasi2d_neel_temperature, Jp=0.05: T_BKT=0, T_N=0.308 J against T_BKT=0.655, T_N=0.789 J.
- Impact: easy-plane ferromagnets and hard-core bosons on the triangular lattice are accepted by the sign audit and reported as having no superfluid stiffness, with error 0. I ran only triangular_2d; the other two share the same branch by inspection.
M3 (robustness). 'above_grid_extrapolation' in estimate_quasi2d_neel_temperature returns neel_temperature_err_K = 0.0 (:2283-2303). In v6_quasi.py (XY, Jp=0.05 J, grid 0.20-0.30 J) it gives T_N=1.275 J +- 0; grid 0.20-0.25 J gives 1.777 J +- 0; the full grid gives 0.539 J. The regime name says extrapolation, but the value is 2 to 3 times too high with a zero error.
M4 (minor, wrong_result, contrived). For a single site, run_sse_thermodynamics returns equal_time_sq_zz = 0 and chi_zz_matsubara = 0 (the analytic branch at :1679-1693 skips them). The exact values are 0.25 and beta/4 = 1.45 /meV at 2 K (m4.py).
Checked and found correct (own ED):
- chi^zz(q, i Omega_m) at m=0,1,2,5,15, S(q) and chi_perp(q) for an XXZ chain with two different sites per cell, non-integer basis positions, a longitudinal field, and q outside the first zone and of both signs. C++: 24 seeds with tau_samples 1 and with 4, all |z| < 2. Python: 30 seeds, all |z| < 2.6. So there is no visible bias from matsubara_tau_samples.
- Reported error bars of chi(q, i Omega_m): spread/reported is 0.6 to 1.3 over 24 to 30 seeds.
- f_sum_c2 against a double commutator for the same model: exact [0, 0.2276, 0.0659, 0.4304], SSE [0, 0.2287(5), 0.0663(2), 0.431(1)].
- The Moriya prefactor (gamma^2 hbar/2) g^2 with S normalised by int dw/2pi, from my own derivation: it reproduces the returned 1/T1 within the 0.2% difference in the 35Cl gamma I used.
- Bond geometry of build_stacked_honeycomb_3d_graph (by inspection), and T_N = 0.946-0.947 J for the simple cubic lattice from the winding crossing.

### Found by the verifier of ANC (one agent, not cross-checked)

Scripts: verify-continuation/ (m1-m6.py, v10_misc.py).
NEW FINDINGS
M1 (wrong_result) continue_dynamic_susceptibility, analytic_continuation.py:2071-2073: the default window is capped at +-600 meV, narrower than the particle-hole continuum (8t) of the package's own test model t=180 meV. MaxEnt still forces int B = chi(0), so weight piles up at the edge. m2.py, q=(pi,pi): "window -600 600 audit {max_static_sum_rule_rel_error 0.0, all_dissipative_causal True, max_f_sum_c2_rel_diff 0.624} chi'' peak at 600, exact peak 232"; explicit +-1800: C2 diff 1.2e-05, peak 210. No warning; only the C2 number shows it. The tests pass an explicit grid.
M2 (wrong_result) flex_real_frequency_arpes(continuation_target="greens_function"), :1744-1756: static_hf_self_energy_meV only selects the basis and is otherwise ignored. m2.py: "self_energy HF 0 peak -190; HF 150 peak -50; greens_function HF 0 peak -190; HF 150 peak -190". Off-diagonal band elements of G are also dropped: orbital-resolved L1 error 0.160 for a two-orbital model (0.000 in self_energy mode; total spectrum exact; m4.py). Neither is documented.
M3 (wrong_result/robustness) continue_maxent uses a fixed alpha range 1e-8..1e4, but the optimal alpha scales as 1/m0, so results depend on units. Same data scaled by m0, sigma/m0=1e-3 (m3.py): m0=1 L1 0.247; m0=1e-3 L1 0.283, chi2/dof 3.38; m0=3e-4 L1 0.518, chi2/dof 1.4e3. With the ANC-3 gradient fixed: m0=3e-4 L1 0.320 without a warning, m0=1e-4 0.507 without a warning; with the range also scaled by 1/m0 it is 0.265 for every m0. Relevant for chi in 1/meV at electronic scales (X0 is about 1.7e-3 for t=180 meV).
M4 (misleading_verification) FLEX audit "strictly_nonnegative" cannot be False in self_energy mode: G^R is built after the PSD projection of Sigma, although the comment at :1699 says it is audited on raw quantities. m2.py: noisy Sigma True 20/20. A Sigma with flipped sign (acausal) has sig_1<=0, and _continue_scalar_self_energy (:1546) silently replaces it by a constant: "max|Sigma^R-Sigma_inf| 0.0, strictly_nonnegative True, sigma_causal_projection_applied False" for all three methods. The unit test and the cross_check drude_ok verdict use this flag.
M5 (wrong_result) Bosonic MaxEnt: spectral_density is chi''=pi*w*B, but spectral_uncertainty is the error of B, and this is not documented. m1.py at w=4: "chi''=0.0460 B=0.00366 unc=0.00734, pi*w*unc=0.0922". An error bar drawn on chi'' is 12.6 times too small there, and at w=0 it is 0.48 where chi''=0.
M6 (robustness) A scalar sigma_err switches off the bosonic Pade noise projection (see ANC-21): median L1 0.435 against 0.166.
M7 (misleading_verification) matsubara_max_abs_residual and rms_residual of Nevanlinna and Pade back-transform A(w+i eta) and compare with G(i w_n), whereas the correct counterpart is G(i(w_n+eta)). A perfect result therefore reports a large residual. m4.py, two poles, eta=0.4: "Pade L1 4.3e-16, reported residual 0.272, vs G(i(wn+eta)) 0.0000". The number cannot separate good from bad results.
M8 (documentation) mcp_server.py:99 tells agents to call flex_real_frequency_arpes(flex_res, wannier, k_path, compute_optical=True) and promises Z_k. The call raises "TypeError ... unexpected keyword argument 'compute_optical'"; the other arguments are keyword-only (wtb=, k_grid_indices=), and no Z_k is returned.
M9 (minor) chi^2/dof divides by 2N also for real bosonic data, whose imaginary half is fitted exactly: with the correct sigma the mean is 0.394 over 12 seeds, so the ">3" warning really triggers near 6.
M10 (minor) The Pick tolerance 1e-11 is absolute: relative noise 1e-8 is called causal 0/20 in meV and 20/20 after scaling energies by 1000.
CHECKED AND CORRECT
- Kubo prefactor 2 pi e^2/(hbar V), including spin: sigma_DC 13915 against own Boltzmann value 13920 S/cm at eta=10; the f-sum rule is 2% low at eta=10 and 8% low at eta=40, i.e. finite broadening and window.
- Conductivity with known Sigma agrees with my integral within 1% for MaxEnt and for all methods at eta near 30.
- X0 sign convention and C_2=lim W^2 X0 (576.332 against own 576.332); C_2 moment of B reproduced to 1.2e-05 with a sufficient window.
- Fermionic and bosonic kernels, dn/dE signs and the Cayley/Pick form in the code.
- Total ARPES exact (1e-14) with an exact pole Sigma.
- 2026-12-14 fixes: the tail-moment sign and fit are right (centre 0.9996 for exact 1.0 with 64 frequencies). It is biased when the data do not reach the tail (0.68 with 16 frequencies at T=0.02), which only shifts the default model. The widened sum-rule penalty treats a symptom of ANC-3.
- Documented benchmark ratios reproduced: Nevanlinna 0.78 (0.19-0.78 under 1e-16 input noise), MaxEnt 1.60, Pade 0.90 (0.79-0.88 under noise; docs say 0.87).
Not tested: a direct RPA real-axis comparison in the thermodynamic limit, and 3D meshes.

### Found by the verifier of DMFT (one agent, not cross-checked)

Own scripts are in verify-dmft/ (vlib.py = own ED, vdmft.py = own DMFT loop and fit).
MISSED-1 (wrong_result, medium). Fixed 64x64 k-grid on lattice='square_2d'.
- Location: dmft.py:379 with the hard-coded call nk_quarter=64 in run_ed_dmft and run_bilayer_rung_cdmft; cpp/dmft_eigen.hpp run_ed_dmft_cpp `const int nk = 64`. It is not exposed to the user and there is no warning.
- The local Green's function is wrong once pi*kT falls to the level spacing.
- v15b.py, U=0, t=1, G_loc(i w0) against a converged grid (3000 and 4000 agree to 1e-14):
  half filling: kT/D=3.2e-2 error 1.4e-12; kT/D=3.2e-3 -0.9885j versus -0.9511j (3.9 %); kT/D=8.6e-4 -1.8635j versus -1.1615j (60 %).
  mu=-1: 9.4 % at 8.6e-4. t'=-0.25, mu=-0.9: 5.9 %.
- Effect on converged DMFT (v17.py, t=300, U=600 meV, n_bath=3, Python grid changed in memory only):
  T=12 K: nk64 Z 0.7550, G_loc(w0)*D 6.210; nk400 Z 0.7770, 4.490. C++ gives Z 0.7550, warnings [].
  T=45 K: Z 0.8444 versus 0.8461, G_loc 3.779 versus 3.698. T=150 K: identical to 4 digits.
- Impact: for t about 300 meV below about 50 K, g_loc_matsubara and the gloc_gimp residual are wrong at low frequency (38 % at 12 K); Z changes by 3 %. Bethe runs are not affected.
MISSED-2 (misleading_verification). coexistence_hysteresis_detected gives false positives (details under DMFT-4).
- dmft.py:1965 compares Z values without checking convergence. With the default max_iter=35 at U/D=2.1, kT/D=0.01 it returns True because the insulating n_bath=2, p=0.5 run is unconverged (Z 0.0055 against 0.1967).
- With 600 iterations every pair agrees to 3.5e-5 and the flag is False.
MISSED-3 (robustness, low). Unconverged bilayer runs are not marked.
- run_ed_dmft prefixes the label with 'unconverged_' and adds a warning. run_bilayer_rung_cdmft does neither and has no warnings field; only converged=False tells.
- v14.py, default settings, U=5, t_perp=0.3: converged False after 40 iterations, regime 'correlated_bilayer_mott_regime'.
- v19.py: the bath-size audit of the converged n_bath=2 run compares with an unconverged n_bath=4 run (conv False, 40 iterations), and the audit dictionary has no key that says so.
MISSED-4 (robustness, low). method='foo' is accepted silently by solve_finite_t_anderson_impurity on the default C++ route (returns exact_sector_lehmann); the Python route raises ValueError.
MISSED-5 (wrong label, contrived). Attractive U: run_ed_dmft(U_meV=-12, initial_guess='insulating') is labelled 'mott_insulator' with double occupancy 0.496 and T*chi 0.0001, i.e. a paired state without local moments (v15b.py).
Checked and found correct, with my own references:
- Impurity solver, both backends: G(iw), Sigma, occupation, double occupancy, energy, entropy, local Kubo chi, total chi_zz, and chi_imp for U_bath=0. Cases: asymmetric star bath off half filling in a field, both spins; open and periodic chains with U_bath 0 and 1; T from 0.3 to 20 K. G and Sigma agree to 1e-10 or better, chi to 5e-8 (constants).
- C++ FTLM route, 24 seeds: bias at or below 0.75 standard errors for G, n and d; reported errors 1.1 to 1.4 times the observed spread (slightly conservative). I did not finish the same test for the Python FTLM route.
- Bethe Hilbert transform against sqrt(z-D)*sqrt(z+D), through the DMFT loop.
- Single-site fixed points: own DMFT loop at U/D=1.25, 2.4 and 2.5, both branches, Z and d to 1e-5. Doped square lattice with t'=-0.25, 0.3 and 0: Sigma and Delta to 1e-11, bath at the global minimum of my 60-start fit, occupation to 6 digits.
- Bilayer: bonding and antibonding convention, J_perp S.S term, G00, G01, <S0.S1>, Sigma+ and Sigma- against own ED, and the bath fit at its global minimum, with and without doping, Bethe and square lattice.
- Coexistence window for n_bath=4: about U/D 2.3-2.4 to 2.6-2.8 at kT/D=0.002. I did not look up literature values for it.
- Python warm-start seed sorts |V| and |eps| separately (C++ pairs them correctly); harmless in the 8 runs compared, both backends gave the same Z and iteration count.
- n_bath=7 solver noise: two seeds differ by 2.7e-6 meV in Delta, below the 1e-5 tolerance, so the stochastic loop is not prevented from converging at T=1.5 K.

### Found by the verifier of QS (one agent, not cross-checked)

All from my own runs on a copy of the sources (scripts in verify-tests-sse/).
1. Map test passes only for a favourable seed (robustness). tests/test_sse_qmc.py:303-335 asserts max|S_SSE - S_ED| < 0.16 J/mol/K with seed 931 (0.119). With 41 other seeds and unchanged code, 9 fail (0.161 to 0.256), a 22 percent false-alarm rate. The limit is neither in units of an error bar nor tagged '# tuned:'. Any change of the random stream (kernel edit, new RNG) can make correct code fail.
2. The returned dM/dT of scan_sse_thermodynamic_map is far from ED and this is not noise (wrong number that the test could see). sse_qmc.py:2801 returns 0.5*(dM/dT + dS/dH), with dS/dH by finite differences on the user's field grid. On the test's own grid the rms error/signal is 0.54/0.62/0.30 at 2.4/4.8/6.4 T; with 10 times more sweeps 0.52/0.62/0.32. Feeding exact ED S and M through the same 50/50 blend gives 0.53/0.61/0.32, so the blend explains it. The direct temperature derivative of exact M on this grid has only 0.07/0.50/0.06. The test computes the ED map but never compares dM/dT. A finer field grid reduces the error; I did not measure it on the explorer's grid.
3. The Maxwell assertion in that test is uninformative (cannot fail usefully). Exact ED data on the 4-field grid give a residual 0.096, the code 0.092, dM/dT set to zero 0.027, sign flipped 0.115; the limit is 0.15.
4. The 3D T_N check passes 8 of 8 seeds with J_perp = 0. For decoupled layers estimate_3d_sse_winding_crossing still returns 1.25-1.27 K with a small error and no warning, because the L=4/6 curves cross anyway. The function has no guard and no test for 'no 3D order'.
5. Worm record counts one number twice. In cross_check.py the record sse_worm_chi_perp_vs_lehmann is described as worm and q-resolved estimators, '2 points'. On the 4-ring transverse_staggered_susceptibility and chi_perp_static_q(pi) are bit-identical (1.1766191891564508, difference 0.0), and docs/verification_map.json stores the same z = 1.317835249302635 twice. It is one point, not two.
6. The auditor's no-extension baseline omitted the map test, which the linux-pure-python CI job runs. This reverses the 'survives without ext' entries for the two Python-kernel mutants (QS-9) and for inflated linear errors (QS-8).
7. The default MaxEnt width of continue_sse_dynamical_structure_factor (sse_qmc.py:1891) can be multiplied by 5 with every check green; nothing pins the line shape or its dependence on the default model.
8. Stale numbers in docs/physics_validation.md:194-195: '75/75 modules' and '172 checks'; README.md:126 says 85 modules and 192 checks, and docs/verification_map.json holds 192.
Checked and found correct (reference in brackets): u, C, M, chi of the Python kernel on a 6-ring XXZ in a field (own ED, |z| <= 3.6, the largest one chi point); S(q), chi(q), C2, site moments on a 5-site tree with unequal fields (own ED); S(q,w) weight, KMS, FDT and 1/T1 on a 4-ring (own ED); triangular Ising in a field (enumeration of 2^16 states); DM refusal; rho_s at L=8 (Harada-Kawashima Table II, 1.1592(15) vs 1.1584(8)); jackknife errors of u, C, chi (scatter over 80 seeds). False alarms of the sse suite: 2 of 60 seeds fail (one Matsubara record, one BKT record); the C++ ED parity limits had 0 of 60.

### Found by the verifier of QD (one agent, not cross-checked)

All scripts are in . The checkout was not modified.
1. MISLEADING VERIFICATION: the MaxEnt record compares two different quantities (record maxent_one_minus_cosine_vs_exact in src/equipoise/cross_check.py around 2568-2600; test_anderson_impurity_exact_lehmann_benchmark; benchmark_analytic_continuation_on_impurity at analytic_continuation.py:1418). continue_maxent returns an unbroadened density, but the reference A_f is broadened with eta (0.25 or 0.32 meV).
- Suite parameters (v_mebench.py): the EXACT line spectrum has 1-cos 0.297 and L1 ratio 2.50, so a perfect solver FAILS the tolerance 0.10. After eta-broadening it gives 0.0001 and 0.03. Package MaxEnt: 1-cos 0.0766, L1 ratio 1.60; after the same broadening 0.0091 and 0.31.
- Unit-test parameters (v_mebench2.py): exact line spectrum 1-cos 0.378, ratio 3.16. Package 0.0393 and 1.42; after broadening 0.0022 and 0.19.
- So the statement in cross_check.py, the test comment and the map that noise-free MaxEnt 'does NOT resolve' a 20 percent change of U is an artefact. MaxEnt resolves it (ratio 0.19-0.31, below 1), and README's weak rating (0.77) measures the broadening mismatch. Fix: broaden the MaxEnt density with eta before comparing.
2. UNREPORTED NON-CONVERGENCE on the tests' own inputs (continue_maxent, 'for _it in range(45)', no convergence flag; v_kkt.py, v_kkt_fix.py).
- 3 K, 64 frequencies, sigma 1.5e-3 (part 4 of the noisy test): for alpha <= 24 all 45 Newton steps are used, gradient norm about 1e4, chi2 frozen at 119.35 while the true optimum reaches 103.4. The spectrum no longer changes with alpha: L1 distance to the optimum 0.17 at alpha 24, 0.58 at alpha 3.2. The selected alpha is 1.26, inside the stalled region.
- The noise-free impurity benchmark is worse: at alpha >= 180 the code has chi2 2.2e8 to 7e6 against 417 to 0.19 for my solver.
- The audit still returns warnings [] and chi2/dof 0.933, and all tests pass. No test or audit field reports the Newton residual. The posterior over alpha and the alpha criteria are therefore evaluated on unconverged spectra. My reference solver has KKT residuals of about 1e-11.
- Correcting the sum-rule vector (QD-11.3) restores agreement for larger alpha only; the stall at small alpha remains.
3. MISLEADING VERIFICATION: 'C++ vs Python parity' for the bilayer covers only solve_rung_greens and fit_channel_bath. eval_mirror_gloc_and_delta, build_cluster_params, the loop and the regime logic are Python code used by both backends. The mutants Y7, Y8, Y9 and Y12 change nothing in the parity test (differences about 1e-10). In the impurity solver, Sigma, S^2, Z, chi_imp and the Hartree term are also shared post-processing. Parity is therefore not a second implementation of the DMFT equations.
4. TOLERANCE TOO LOOSE for the signal in cpp/test_cpp.py: chi_spin_per_site tolerance 5e-4 against a signal of 0.00356 is 14 percent, above the repository's own 10 percent weak limit. The FTLM impurity check has an absolute floor of 3e-3; I found that a 20 percent error of all bath hybridisations is accepted by 8 of 8 seeds (max |dG| 0.0030).
5. ROBUSTNESS: with noisy 3 K data of the test's own model (seed 200, bryan and classic), MaxEnt puts its largest positive-frequency value at the grid edge (+6.00 instead of +2.1) with chi2/dof 1.43 and warnings []. No audit field checks for weight piling up at the window boundary.
6. LIMITS OF THIS AUDIT that the auditor did not state clearly: cpp/dmft_eigen.hpp was never mutated, because building was not allowed. The mutation counts therefore say nothing about errors in the C++ code, which is compared with Python only at one half-filled Bethe point, one bilayer point and one impurity setup. My extra C++/Python runs on uncovered inputs (doped and half-filled square lattice, doped Bethe, weiss_g0, insulating seed, initial_bath, scan off half filling; v_miss1.py) agree to better than 1e-9 in Sigma where compared, so I found no hidden discrepancy there.

## G. Raman and RIXS, zero-temperature MPS dynamics, t-J model

RM: `compute_magnetic_raman` and helpers in `rixs_raman.py`, `cpp/rixs_raman_eigen.hpp`. RX: `compute_rixs_spectrum` and helpers. MD: `mps_dynamics.py`, `cpp/mps_dynamics_eigen.hpp`. TJ: `tj_model.py` ground states. TT: `tj_model.py` thermodynamics and dynamics. The same defect can appear under several IDs: RM-1 = RX-11; RX-1 = MD-1, with TT-5 as its t-J form; RX-2 = MD-2; RX-12 = MD-10; RM-9 = MD-4. Line numbers refer to `6c83ea9`; of the files cited, only `cross_check.py` changed in v0.12.0.

### RM-1: Periodic triangular, kagome and Shastry-Sutherland clusters use wrong directions for bonds that wrap the boundary

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:506-526 (_extract_spin_half_bonds_and_positions, branch 4)
- Claim: As stated. Peak errors in my runs are 17-62 %. The poles and E0 are right; the matrix elements are wrong.
- Original description: The wrap uses `fm2.supercell_vectors` and `b.bond_vector`. Neither attribute exists anywhere in the package, so `sup_vecs` stays empty and `_minimum_image_displacement` returns the raw position difference. Wrapping bonds get a direction that is not a lattice bond direction. (e_in.d)(e_out.d) is then wrong, C3 is broken, a false elastic line appears in xy, and pole weights change. Both backends and exact_lehmann are affected because they share the operator. H and the poles are right. The docstring and CHANGELOG promise minimum-image wrapping. No test or cross-check runs Raman on these families.
- Evidence: v1.py, own ED with own geometry and site numbering.
Bonds with a wrong direction: tri 3x3 4/27, 4x3 6/36, 4x4 6/48, bernu_12 12/36; kagome 2x2 2/24, 2x3 4/36, 3x3 4/54; Shastry-Sutherland 2x2 2/40.
Package/own: `tri3x3 xy el 0.456314/0.000000 inel 0.426020/0.468750 dI/max 3.92e-01`; `tri4x3 xy inel 0.727049/0.947930 dI/max 6.17e-01`; `kag2x2 xy inel 0.750512/0.587302 dI/max 4.75e-01`. The C++ and Python backends give the same wrong numbers. E0 agrees.
`supercell_vectors` and `bond_vector` occur nowhere else as geometry attributes (grep).
- Impact: High. Every periodic triangular, kagome and Shastry-Sutherland cluster gives wrong polarisation-resolved Raman with no warning. No published number uses these families.

### RM-2: jkgamma_j3 and kitaev_heisenberg with Kx, Ky, Kz: Raman operator uses them, Hamiltonian uses K (default 1)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:383-404 vs src/equipoise/lab.py:2215-2231
- Claim: As stated. The root cause is build_pauli_hamiltonian in lab.py, which drops Kx/Ky/Kz for these two families. The Raman operator is right and the Hamiltonian is wrong, so every module using that table is affected.
- Original description: The bond extractor calls `resolved_kitaev_couplings()` and builds R from Kx, Ky, Kz. `build_pauli_hamiltonian` passes only `spec.K` for these two families, so H is isotropic with the default K=1. R and H then describe different models. The A1g operator, which must commute with H, acquires inelastic weight. No warning is given.
- Evidence: v3.py, 2x2 torus, J=-0.4, K=(-2.8,-3.2,-5.2), package/own ED:
`jkgamma_j3 xx E0 -2.25111/-7.49933 el 4.49312/5.22660 inel 2.13282/3.25583 peak 1.20/7.55 dI/max 1.00`. kitaev_heisenberg gives the same.
The package's own `rendered_hamiltonian_formula()` prints `(-2.8000,-3.2000,-5.2000)_gamma S_i^gamma S_j^gamma` for this spec, so the user is told that Kx, Ky, Kz are in H. lab.py:2218-2230 passes only spec.K.
- Impact: Medium. Bond-anisotropic J-K-Gamma input is realistic. The result is a different model: the peak is at 1.2 instead of 7.55 meV, with no warning.

### RM-3: Complex polarisation vectors: the imaginary (anti-Hermitian) part of the Raman operator is dropped

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:587-593 and :655-660; comment at :263
- Claim: As stated. An inline comment does say `Symmetrized Hermitian ... Re[...]`, but the module docstring gives the full complex formula and complex vectors are accepted without a warning. It is reached only with explicit complex e_in/e_out, because the 'RL' preset raises.
- Original description: The bond weight is `Re[(e_in*.d)(e_out.d)]`. For circular, elliptic or mixed polarisation the true operator is complex, R1 - iR2, and the intensity includes R2. The code comment says 'we handle complex weights cleanly in Raman builder', and the solver kernel already accepts an imaginary part (`op_im`), but it is never passed. All methods share the defect, so `compare_raman_solvers` cannot see it. RL and LR are also forced to be equal, so magnetic circular dichroism in a field cannot appear.
- Evidence: v3.py, package/own Lehmann ED:
`kit2x2 RL inel 3.00000/6.00000 dI/max 0.5` for exact_lanczos_ed, free_majorana and exact_lehmann alike.
`R->y el 0/6 inel 1.5/3.0`.
`sq3x3 J2=.3 RL el 0/0.10785 inel 0.64379/0.79136`; `R->y el 0.05393/1.74516 inel 0.07378/0.39568`.
RR agrees. In a field the true RL and LR differ (5.3801 vs 5.4173); the package makes them equal by construction.
- Impact: Medium to high. Cross-circular Raman is a standard experiment. On C3-symmetric honeycomb it is exactly a factor 2 too small. On square lattices the B2g part is lost.

### RM-4: 'Exact' free-Majorana Raman at T > 0 uses only the vortex-free sector, without parity projection or thermal fluxes

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:672-676, 772-850 (exact_kitaev_majorana_raman)
- Claim: The defect is real, but the onset is overstated. For K=-4 meV thermal fluxes matter from about 0.5 K; at 0.3 K the true error on 4x3 is 1 % and the flux weight on 6x6 is 1.4 %, not a 48 % effect. On 2x2 the error starts at any T>0, because the true ground state is outside the sector used.
- Evidence: v4.py, isotropic 2x2: `T=0 E0 -6.92820 inel 3.0 peak 6.95`, `T=0.001 K E0 -6.47214 inel 2.4 peak 4.00, dI/max 0.99`; exact_lehmann agrees with my ED.
v10.py, own parity-projected sum over all 2^13 flux sectors, 4x3 torus, K=-4, eta 0.5. The method matches full ED on 2x2 to 5e-3. dI/max = 0.005 (0.1 K), 0.011 (0.3 K), 1.03 (1 K), 1.89 (2 K), 1.98 (10 K), 1.57 (40 K).
v13.py, 6x6: weight of two-flux sectors relative to vortex-free is 0.014 at 0.3 K, 1.56 at 0.6 K, 12 at 1 K.
parity_projection=True at T=3 K gives audit `cotree_parity_projected: False`.
- Impact: High for finite-T Kitaev Raman above roughly 0.01 |K|: the line shape is wrong by 100-200 % of the peak on small tori. It is labelled exact and other solvers' errors recommend it.

### RM-5: For P >= 10 a degenerate ground state gives a random, seed-dependent spectrum labelled gs_degeneracy = 1

- Status: **confirmed**, wrong_result
- Location: cpp/rixs_raman_eigen.hpp:302-376; src/equipoise/rixs_raman.py:930-1005
- Claim: As stated. The free-Majorana route is the correct one here; the 'exact' ED route is the one that is wrong. A header comment in the C++ file says that degeneracy is handled only for P<=9, but the result reports gs_degeneracy=1 as if it had been determined.
- Original description: For P<=9 the solver averages over the ground manifold. For P>=10 the Lanczos route takes the single vector reached from the random start and writes gs_degeneracy=1 without testing for degeneracy. Whenever the degenerate states have different Raman matrix elements (Kitaev tori, spatially degenerate clusters) the 'exact' spectrum depends on `seed`. The claim 'matching full 2^P spin ED to < 1e-13' is tested only on the 2x2 torus and fails for the isotropic 3x2 and 2x3 tori.
- Evidence: v5.py, own block Lanczos, isotropic K=4, 3x2 torus: `E0 -9.800283 deg 4`, xx inel 3.862784. The free_majorana route agrees (dI/max 1.3e-6).
exact_lanczos_ed, all with `deg=1`: seed 1 `inel 3.714569 dI/max 1.229`, seed 2 `3.893673 / 0.256`, seed 3 `3.772394 / 0.749`, default seed 42 `3.795668 / 0.557`; Python backend seed 1 `3.696197 / 1.381`.
2x3 torus: 0.016 to 0.355, depending on the seed.
- Impact: Medium. The isotropic 12-site Kitaev torus is a natural benchmark. The peak is off by 2-140 % and changes with the seed. Clusters with a unique ground state are fine.

### RM-6: camps_chebyshev, the automatic choice for P > 18, returns an unconverged spectrum with a small audit error and no flag

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:1272-1278, 1465-1562; cpp/rixs_raman_eigen.hpp (max_trunc_weight, gs_half_cut_entropy, max_dyn_entropy)
- Claim: As stated. It holds with an equal broadening kernel too. At P=12 the doubling error is 0.06, so the audit value is misleadingly small mainly at P=24.
- Original description: The only reported convergence figure is the Chebyshev doubling error. It tests the recursion, not the ground state. C++ returns truncation weight and entropies, but Python drops them, and there is no converged field or warning. On an isotropic Kitaev 4x3 torus (P=24), where the exact answer is known, the default run is qualitatively wrong. `eta_broadening_meV` is also ignored by this method (only the reported value changes to pi*a/n_cheb).
- Evidence: v6.py, defaults, isotropic 4x3 torus: `P=24 auto-> camps_chebyshev E0 -18.767626 inel 6.655655 peak 7.10, doubling error 0.00835`. Exact, checked over all 2^13 flux sectors: E0 -19.091785, inel 5.563187, peak 4.0.
v12.py, exact poles broadened with the same Jackson kernel: exact peak 4.0 (height 1.806), CAMPS peak 7.1 (height 1.032), dI/max 0.64.
P=12 J-K-Gamma: dI/max 0.094 (seed 42) and 0.148 (seed 1).
eta 0.1 and 1.0 give identical curves; both report eta 0.3239.
The C++ dict holds max_trunc_weight, gs_half_cut_entropy and max_dyn_entropy; Python never reads them.
- Impact: High for P>18, where auto selects this method. For a gapless Kitaev cluster the peak position is wrong by 3 meV with no flag.

### RM-7: hyperhoneycomb_3d: one fixed direction per bond type is not the (10,3)b lattice

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:439-453
- Claim: As stated. Only the sign of the z component on one of the two chain types is missing, so channels even in that sign (xx, yy, zz, xy) are right, while xz, yz and polarisations along the crystal axes are wrong.
- Original description: The code assigns x=(0,1,1), y=(1,0,1), z=(1,1,0) to all bonds and calls them canonical. In the ideal hyperhoneycomb each vertex is planar, so the three outward vectors sum to zero. These three have determinant 0.71 and never do. The lattice has five bond directions: x=(0,1,1) goes with y=(1,0,-1) on one chain, and x=(0,1,-1) with y=(1,0,1) on the other. xx, yy, zz and xy survive because they are even in the sign. xz, yz and polarisations along the crystal axes are wrong. Site positions for this family are also a 1D chain (0,1,2,...).
- Evidence: v7.py, own (10,3)b lattice from the conventional primitive vectors (2,4,0),(3,3,2),(-1,1,2) and four-site basis. The bonds found are z=(1,1,0), x=(0,1,1) and (0,1,-1), y=(1,0,1) and (1,0,-1). The package has only three directions (P=32).
Own flux-free two-Majorana integral, inel per site, package directions / physical: xx 0.11198/0.11198, xy 0.11258/0.11258, xz 0.11196/0.09432, ab 0.16765/0.02099 (max|dI|/max 2.39), cb 0.05629/0.16765.
- Impact: Medium. Nothing published here uses it. The ab and cb channels are the ones used for beta-Li2IrO3. P>=32, so only the CAMPS route can run it.

### RM-8: J3 (and J2) bonds on tori of length 2: several physical directions are replaced by one arbitrary image

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:413-428 (J3), :470-497 (CrystalSpinGraph)
- Claim: As stated for honeycomb J3 on tori with a side of length 2. The error on 3x2 can reach 19 %, more than the 7 % quoted. It is a small-torus effect: the exchange itself is already multiplied by the wrap, and sides of 3 or more are correct.
- Original description: On L=2 honeycomb tori the J3 displacement has several images of equal length, and `_minimum_image_displacement` keeps the first one. The generators (+1,+1), (-1,+1), (+1,-1) already fix the directions as -2dz, -2dx, -2dy, but that information is discarded. C3 is broken: I_xx differs from I_xy on an isotropic 2x2 cluster. CrystalSpinGraph merges the (1,1) and (1,-1) bonds of an L=2 square cluster into one bond with a single direction, with the same effect.
- Evidence: Own ED with all J3 images kept (v3.py, v9.py), package/own:
2x2, J=-0.4 K=1.5 Gamma=0.3 J3=0.3: `xx inel 0.34792/0.28398 dI/max 0.225`, `xy el 0.03093/0.00000 inel 0.36913/0.28398 dI/max 0.277`.
The same model without J3 agrees to 8e-14.
3x2 and 2x3 (J=-0.4 K=1.5 J3=0.3, Gamma=0): xx 0.42849/0.37676, dI/max 0.138; xy 0.41628/0.36597, dI/max 0.191.
- Impact: Medium-low. 2x2, 2x3 and 3x2 are the usual quick ED tori for J-K-Gamma-J3. Isotropic clusters show a false difference between xx and xy.

### RM-9: Model objects lose bonds and g tensor: custom graph gives an all-zero spectrum, g is reset to 1

- Status: **confirmed**, wrong_result
- Location: src/equipoise/mps_dynamics.py:199-237 (_coerce_spin_half_spec), used by rixs_raman.py:332
- Claim: As stated. `_coerce_spin_half_spec` drops bonds, g_tensor and mu_b.
- Original description: `FrustratedSpin2DModel` and `JKGammaJ3Honeycomb` are accepted input types. The conversion to a spec omits `bonds` for models built with `from_bonds`, so the Raman call returns a zero spectrum with E0=0 and no error. It also omits `g_tensor` and `mu_b` for both classes, so a Zeeman field is applied with g=1. The same helper feeds the MPS dynamics.
- Evidence: v8.py: 4-site square from `from_bonds`, channel xx: `backend exact_zero_operator, E0 0.0, inel 0.0`; own ED: E0 -2.0, el 1.0, inel 0.75.
JKGammaJ3Honeycomb with g=2, |B|=0.5 along [111]: package `E0 -9.090215 inel 3.312188`; own ED g=1 -9.090215 / 3.312188, g=2 -9.612078 / 3.456629. The equivalent SpinModelSpec with g_ab=g_c=2 gives the right values.
Triangular object, Bz=0.5: g=1 and g=2 both give E0 -5.5; the spec with g=2 gives -5.75.
- Impact: Medium. Any model object with g != 1 gets the wrong field strength silently. Models built with from_bonds get an empty spectrum.

### RM-10: Vacancies: ignored in H but not in R (chain), crash (triangular), ignored everywhere (Kitaev)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:499-526, 536-560, 383-408; src/equipoise/lab.py build_pauli_hamiltonian
- Claim: As stated. The chain part originates in build_pauli_hamiltonian (lab.py), which ignores vacancy_sites. For Kitaev the field is ignored rather than refused.
- Original description: For heisenberg_xyz_chain, `build_pauli_hamiltonian` ignores `vacancy_sites`, but the Raman operator drops the bonds of the vacancy. H and R then differ and a pure Heisenberg chain shows false inelastic weight. For the frustrated families, sites are renumbered to P-1 while H keeps P qubits, which crashes with an unrelated message. For kitaev_honeycomb the vacancy is ignored by both routes and the clean-lattice spectrum is returned, including by free_majorana, which should refuse it.
- Evidence: v8.py:
Ring of 6 with vacancy 0: `E0 -2.802776 el 3.491356 inel 0.073297` (E0 of the clean ring; an open 5-site Heisenberg chain has zero inelastic xx weight).
Triangular 3x3 with a vacancy: `ValueError: x_bits and z_bits must have shape (M, num_qubits)`.
Kitaev 2x2 with vacancy_sites=(0,): E0 -6.928203, inel 3.0 for both exact_lanczos_ed and free_majorana, identical to the clean torus.
- Impact: Low to medium: only users who set vacancy_sites. The chain and Kitaev cases are silent; the triangular case crashes.

### RM-11: Zero-operator shortcut returns E0 = 0.0, accepts misspelled methods, and makes compare_raman_solvers report all_consistent

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/rixs_raman.py:1292-1313, 1700-1755
- Claim: As stated. The zero spectrum itself is correct for that polarisation. What is wrong is E0=0.0, the unvalidated method name, and the positive verdicts computed from nothing.
- Original description: If the polarisation gives no coupling, the function returns before the method is validated or anything is solved, with ground_energy_meV=0.0. This is the default case for a chain, because the default channel is 'xy' and chain bonds lie along x. A misspelled method is echoed back as method_used, and size limits are skipped. compare_raman_solvers then compares 0 with 0 and returns all_consistent=True. scan returns is_angle_isotropic=True with ratio 0. The audit key `identically_zero_raman_operator` is the only hint.
- Evidence: v8.py, 8-site Heisenberg ring:
Default call: `exact_zero_operator, 'xy', E0 0.0`; true E0 -3.651093 (channel xx).
`method='exact_lanzcos'` returns method_used 'exact_lanzcos', E0 0.0; with channel xx it raises ValueError.
compare_raman_solvers(chain): `lineshape_compared False, all_consistent True, max_ground_energy_per_site_diff_meV 0.0`.
scan (default angles): intensities all 0, `is_angle_isotropic True`.
P=100 chain: method_used 'camps_chebyshev', no size refusal.
- Impact: Medium. It is the default call for every chain. The energy is wrong and the comparison says 'consistent' without running a solver.

### RM-12: KMS audit reports 0.0 when it was not evaluated

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/rixs_raman.py:1372-1392, property detailed_balance_max_rel_error
- Claim: As stated, except that the 'KMS-audited' Raman wording is in CHANGELOG.md only. In mcp_server.py 'KMS' refers to the cTPQ dynamics, not to Raman.
- Original description: `kms_err` starts at 0.0 and is computed only if T>0 and the frequency grid begins below -0.1 meV. With a positive-frequency grid, the usual Stokes range, the result says `kms_pole_max_rel_error: 0.0`, a perfect pass for a check that never ran. The same happens at T=0. When it does run, it is an identity of Boltzmann weights with a Hermitian R (the code says so), so it cannot fail either. The mcp_server and CHANGELOG advertise 'KMS-audited' Lehmann.
- Evidence: v8.py, J-K-Gamma 2x2:
`T=20 pos grid exact_lehmann {'kms_pole_max_rel_error': 0.0, ...} detailed_balance_max_rel_error 0.0`.
`T=20 sym grid {'kms_pole_max_rel_error': 2.44e-17, ...}`.
`T=0 {'kms_pole_max_rel_error': 0.0, ...}`.
The checked relation follows from a Hermitian operator and Boltzmann weights, which the code comment itself states.
- Impact: Low for numbers. It reports a perfect check that did not run. The real detailed-balance problem, chi'' at negative frequency, is not detected (see missed).

### RM-13: Published 12x12 Kitaev 'Majorana continuum' is dominated by finite-size shells, up to 68 % off the bulk curve

- Status: **confirmed**, documentation
- Location: docs/spectroscopy_arpes_rixs_results.json tab3.kitaev288_by_angle; examples/generate_spectroscopy_explorer_data.py:306; docs/spectroscopy_arpes_rixs_explorer.html
- Claim: The numbers are right for the 12x12 torus, and the explorer states P = 288. The sharp peaks at 3, 4 and 7 meV are finite-size shells. The peak at 5 meV is not spurious: it is the bulk maximum at 5.08 meV, sharpened by a factor 1.7. The generator comment 'bulk continuum' is wrong at eta 0.18.
- Evidence: v7.py and v7b.py, own Brillouin-zone integral (N=900 vs 500 agree to 1.4e-4), eta=0.18:
Bulk maximum 0.0311 at 5.08 meV, a single broad maximum. Published maximum 0.0522 at 5.0; largest deviation 0.680 of the bulk maximum; L1 difference 22 %.
Published local maxima include 3.0 (0.0362), 4.0 (0.0343), 5.0 (0.0522), 5.92, 7.0 (0.0381).
Integrated 0-10 meV: 0.2002 published, 0.2007 bulk.
- Impact: Low to medium. A plotted line shape can be misread as a continuum with structure. Total weight, isotropy and band edge are right.

### RM-14: CrystalSpinGraph without cell information: wrapped bonds unwrapped, missing positions replaced by a line along x, no warning

- Status: **confirmed**, robustness
- Location: src/equipoise/rixs_raman.py:456-497; src/equipoise/lattice_graph.py:352-355
- Claim: As stated. The raw differences come from missing cell information that the call neither asks for nor reports.
- Original description: Only graphs from `from_unit_cell` carry the supercell. A graph typed as a bond list with positions gets raw differences for periodic bonds. A graph without positions gets sites at (i,0,0), so every bond points along x and xy is exactly zero. Raman intensities are meaningless without geometry, so the call should refuse or warn. The code looks for a per-bond `displacement`, but the graph stores bonds as tuples, so a user cannot supply one.
- Evidence: v8.py, triangular 3x3 torus entered as a bond list, channel xy; own ED gives inel 0.46875, el 0:
`with positions: el 0.456314 inel 0.42602 {'gs_degeneracy': 4}`.
`no positions: exact_zero_operator, E0 0.0, inel 0.0`.
No warning in either case. CrystalSpinGraph stores bonds as (u, v, J, kind) tuples, so the `displacement` branch is unreachable. Presets built from unit cells have only lattice directions (v16.py: maple leaf, breathing kagome, pyrochlore).
- Impact: Medium. A hand-typed or imported periodic bond list is a natural input and gives wrong polarisation dependence silently.

### RM-15: B1g preset is a factor 2 larger than the measured x'y' geometry, while B2g and Eg are not

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:254-262
- Claim: The B1g:B2g ratio from the presets is twice the ratio measured in the standard geometries and twice what scan_raman_polarization_angle returns. The absolute scale is arbitrary; the inconsistency between presets is not documented.
- Evidence: v9.py, square 3x3 J2/J1=0.3, presets: `xx 0.643791, B1g 1.287583, B2g 0.147566, Eg_1 0.643791, Eg_2 0.147566`.
Same call with e_in=(1,1)/sqrt2, e_out=(1,-1)/sqrt2: 0.643791; own ED for that geometry: 0.643791; own xy: 0.147566.
B1g and Eg_1 are the same operator in the preset table, up to a factor sqrt2.
- Impact: Low to medium. Only relative channel intensities taken from presets are affected. Line shapes and the published square16 scan are not.

### RM-16: Default frequency grid and fixed eta = 0.15 meV miss the peaks for large exchange

- Status: **confirmed**, robustness
- Location: src/equipoise/rixs_raman.py:1262-1270
- Claim: As stated. Whether the peak position is also wrong depends on where the poles fall between grid points. The loss of weight at large J is systematic.
- Original description: The default grid has 241 points and scales with J, but eta does not. For cuprate-scale J the step is about 40 times eta, so Lorentzians fall between points and the returned curve and its integral are garbage. For J well below 1 meV the 1 meV floor and eta exceed the whole spectrum. Nothing compares inelastic_integrated_weight with inelastic_static_sum_rule, although both are in the result.
- Evidence: v9.py, square 3x3 J2/J1=0.3, B1g, defaults:
`J=120: grid -93.6..1404 step 6.24 eta 0.15, strongest pole 391.03, integral 4606.4, sum rule 18541.2, peak at 149.76`.
`J=1: integral 1.2651, sum rule 1.2876, peak 3.276, pole 3.2586`.
`J=0.05: grid -0.4..6.0 step 0.027 eta 0.15, pole 0.163`.
With J2=0 at J=120 the peak position is right (556.8 vs 558.6) but only 11 % of the weight is on the grid.
- Impact: Medium-low. It affects default calls with cuprate-scale J. A user grid with matching eta avoids it, and the mismatch with the returned sum rule could be flagged.

### RM-17: Documented options that do not exist: RL channel, tpq method, P <= 20 at finite T, free_majorana in auto

- Status: **confirmed**, documentation
- Location: src/equipoise/rixs_raman.py:21, :32, :245-268, :1272-1278, :1315; src/equipoise/mcp_server.py:100; CHANGELOG.md:277
- Claim: As stated. mcp_server.py lists free_majorana among the methods next to `method="auto"`; it does not say in words that auto picks it, but a reader will take it so.
- Original description: The module docstring and CHANGELOG list an 'RL' channel, which raises ValueError. The docstring lists a 'tpq' method for T>0 up to P=20; it does not exist, and exact_lehmann stops at P=11. mcp_server.py describes method='auto' as using free_majorana up to P<=2048 on Kitaev tori, but auto never selects it: a 12x12 torus fails, and a 4x3 torus goes to the unconverged CAMPS route (RM-6). If only e_in or only e_out is given, it is silently ignored and the xy channel is used.
- Evidence: v8.py:
`RL -> ValueError: Unknown Raman polarization channel 'RL'`.
`tpq -> ValueError: Raman method 'tpq' is a T = 0 solver`.
`T auto P=12 -> ValueError: Finite-T exact_lehmann ... requires P <= 11`.
`auto 12x12 -> ValueError: BitPackedPauliSumCpp supports num_qubits in [1, 256]`.
`only e_in=z -> 'xy', el 0.107853, inel 0.147566`, no warning.
v6.py: auto on the 4x3 Kitaev torus uses camps_chebyshev.
Docstring lines 21 and 32, CHANGELOG line 277 and mcp_server line 100 make the claims.
- Impact: Low to medium. Most cases raise. The ignored single polarisation vector is silent and wrong.

### RM-18: exact_lehmann needs memory proportional to grid points x 4^P

- Status: **confirmed**, robustness
- Location: src/equipoise/rixs_raman.py:1354-1363
- Claim: As stated. For models without symmetry the need at P=11 is nearer 16 GB than 8 GB.
- Original description: The broadening builds dense arrays of shape (N_omega, N_poles), several at once. N_poles grows as 4^P. P=11 is allowed and is the automatic finite-T choice, but it needs about four times the memory of P=10. The error is a raw MemoryError or an out-of-memory kill. Accumulating the poles in blocks removes the problem.
- Evidence: v11.py, XYZ+DM chain in a field, T=5 K, peak RSS: P=8 with 241 points 0.30 GB; P=9 with 241 points 1.03 GB; P=9 with 1301 points 5.16 GB (25.7 s).
The scaling is grid x 4^P: P=11 with 241 points needs 4^11 x 241 x 8 B = 8.1 GB for one temporary array, and several are alive at once (1.03 GB x 16 = 16 GB from the P=9 run). I did not run P=10 or P=11.
- Impact: Low to medium. P=11, the automatic finite-T limit, does not fit on a 16 GB machine for low-symmetry models, and P=10 fails with fine grids. It crashes; it does not give wrong numbers.

### RX-1: UCL spin-flip channel uses 1D positions (site index) for every 2D/3D built-in family except jkgamma_j3

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:102-193 (_extract_lattice_geometry fallback), used by mps_dynamics.py:1198 and rixs_raman.py:436, 1889, 2044
- Claim: Correct as stated. For hyperhoneycomb_3d the smallest accepted torus has P=32, so only ucl_camps_chebyshev can run there and the KH route never applies. At q=0 the result is unaffected.
- Original description: compute_rixs_spectrum takes the spin-flip (NSC) UCL channel from run_zero_t_mps_dynamical_structure_factor. For kitaev_honeycomb, kitaev_heisenberg, triangular_2d, kagome_2d, shastry_sutherland_2d and hyperhoneycomb_3d, that function places the sites at x = 0,1,2,... and drops q_y. The Kramers-Heisenberg (KH) solver and the UCL spin-conserving channel use correct 2D positions, so UCL SC and NSC are evaluated on different lattices. For hyperhoneycomb_3d the RIXS module itself also uses the index positions. The default q_vectors of these families are 1D too: 0, pi/4, pi/2 on the 2x2 honeycomb. S(q,omega) from mps_dynamics has the same defect.
- Evidence: v1.py: own dense KH and UCL ED, using positions that I checked against the bond vectors.
kitaev_honeycomb 2x2 (-2.8,-3.2,-6.4), Gamma=200, G^2*int NSC over the loss window:
q=(3.628,0): package KH 0.43452, UCL 0.06306.
q=(0,2.094): KH 0.13880, UCL 0.43456.
Package KH equals my ED to 7e-13.
triangular_2d 2x3 cylinder (non-degenerate, so independent of RX-4), q=(0,2.094): KH 0.23567, UCL 0.00000.
Geometry returned by _extract_lattice_geometry is (P,1) for kitaev_honeycomb, kitaev_heisenberg, triangular_2d, kagome_2d and shastry_sutherland_2d. It is correct for jkgamma_j3.
hyperhoneycomb_3d in the RIXS module: bbox [31, 0, 0].
Default compare function on the README Kitaev model: spin_flip_rel_l2_diff 0.3015, all_consistent False, q = 0, pi/4, pi/2 (1D).
- Impact: High. Every q-dependent UCL spin-flip result and every S(q,omega) on these built-in families is wrong at q != 0, by up to a factor of 7 or a spurious zero. There is no warning. method='auto' uses this route from P=13.

### RX-2: Published P=24 Kitaev S(q,omega) curves at M and K were computed with 1D positions

- Status: **confirmed**, wrong_result
- Location: docs/spectroscopy_arpes_rixs_results.json tab3.camps24_by_h (sqw_M, sqw_K); examples/generate_spectroscopy_explorer_data.py; docs/spectroscopy_arpes_rixs_explorer.html
- Claim: Correct for h=0. For h111=0.15 and 0.45 I checked only that they use the same geometry code. I did not compute exact curves for them. I did not test the minimum-image variant of M.
- Original description: This is the effect of RX-1 on published data. I solved the h=0 cylinder exactly: matter Majoranas in a 2^12 Fock space, flux flipped by the probe, same Jackson kernel (a=17.01, N=72). The published M and K curves agree with the 1D-index geometry and not with the honeycomb. The Gamma curve is unaffected. M is also not commensurate with the 3-cell periodic direction: exp(i q.L2 A2) = -1. The M value therefore depends on which periodic image is used, and M should be replaced by an allowed momentum. The h111 = 0.15 and 0.45 curves use the same geometry code.
- Evidence: Own brute force in spin language, no Majoranas (cyl.cpp): 2^24 statevector, Lanczos ground state, 72 Chebyshev moments of S_q|0>, Jackson kernel, a=17.0103, b=8.9472. E0/P=-0.3727987 (published -0.3728).
Gamma: own peak 0.5497@0.40, published 0.5569@0.45, L1 0.025.
K with 1D index positions: 0.2548@0.45, L1 0.029.
K with honeycomb positions: 0.3147@0.35, area 0.6254, L1 0.113. Published: 0.2598@0.50, area 0.5725.
M 1D: 0.2684@0.55, L1 0.029.
M honeycomb (raw positions): 0.2992@0.35, area 0.6099, L1 0.088. Published: 0.2666@0.60, area 0.5726.
exp(i q_M.3A2) = -1, so M is not an allowed momentum.
My rerun of the published h=0 settings reproduces the JSON to 8e-4.
- Impact: Published h=0 K curve: peak 0.260 -> 0.315 (+21%), area 0.573 -> 0.625 (+9%), position 0.50 -> 0.35 meV. M curve: peak +12% and position 0.60 -> 0.35 with raw positions, but M should be replaced by a commensurate momentum. The Gamma curve stands.

### RX-3: C++ Kramers-Heisenberg solver for P >= 10 uses one random state of a degenerate ground manifold and reports degeneracy 1

- Status: **confirmed**, wrong_result
- Location: cpp/rixs_raman_eigen.hpp:718-763
- Claim: Correct. Spread against the degenerate average in my runs: -31% to +38% for the spin-flip channel at P=11, and -4% to +38% for the spin-conserving channel at P=10. The documentation gives the range P <= 14; I did not find the word 'exact' attached to this solver there.
- Original description: For P <= 9 the C++ code diagonalises H and averages over the ground manifold. For 10 <= P <= 14 it runs one Lanczos from a random start, so it returns a seed-dependent superposition of the degenerate ground states. It sets gs_degeneracy = 1 and gives no warning. The Python fallback at P = 10 averages correctly, so the backends disagree. The final-state projection also removes only that one vector. The docs call this solver exact up to P = 14.
- Evidence: v3.py, Heisenberg ring P=11, crossed polarisation, Gamma=2, q=10pi/11.
Own ED: 'deg 4', G^2*int NSC 0.37387, elastic 0.19116.
C++ seeds 42/1/7/123: 0.25743, 0.51516, 0.38422, 0.30124; elastic 0.31618, 0.03932, 0.17998, 0.26912; 'deg rep 1' each time.
At P=9 C++ gives 0.32828 for all seeds (own 0.32833, deg 4).
v3b.py, Majumdar-Ghosh ring P=10 (deg 2), q=0.8pi, Gamma=5, SC*G^4:
own 0.03783; Python backend 0.03782 with deg 2;
C++ seeds 42/1/2: 0.04402, 0.03617, 0.05218 with deg 1.
- Impact: Seed-dependent intensities and a false gs_degeneracy=1 for odd rings, dimerised chains, ferromagnets and frustrated clusters with 10 to 14 sites. Non-degenerate clusters are unaffected.

### RX-4: UCL solvers use a single eigenvector when the ground state is degenerate, and put intra-manifold transitions into the inelastic spectrum

- Status: **confirmed**, wrong_result
- Location: src/equipoise/mps_dynamics.py:404 (psi0 = ev[:, 0]), consumed at rixs_raman.py:2044-2068
- Claim: Correct, and wider than stated. For 10 <= P <= 18 the UCL spin-conserving channel also uses one random ground state. Majumdar-Ghosh ring P=10, q=0.8pi, SC*G^4: own average 0.04128; package seeds 42/1/2 give 0.05391, 0.04183, 0.03689.
- Original description: The UCL spin-flip channel uses _exact_lanczos_zero_t_sqw, which takes the first LAPACK eigenvector and subtracts only its own mean. With a degenerate ground state this is an arbitrary member of the manifold, while KH and the UCL spin-conserving channel (P <= 9) average over it. Transitions inside the manifold, which are elastic, appear as a broadened peak at zero loss. No degeneracy is reported in the UCL audit. This is separate from RX-1: it occurs with correct positions.
- Evidence: v4.py, Gamma=40, G^2*int NSC, correct positions in all cases:
breathing_kagome 2x1 (deg 6), q=(2.3,-1.2): own UCL 0.0535, package KH 0.0535, package UCL 0.0974, of which 0.0112 at |loss|<0.2.
breathing_pyrochlore 1x1x2 (deg 4), q=(2,0,0): own 0.0232, package UCL 0.0272.
jkgamma_j3 2x2 J=1 K=-2 (deg 9), q=(3.628,0): own 0.0000, KH 0.0000, UCL 0.1615, almost all of it at zero loss.
Ferromagnet J=-1 (deg 9): own 0.1667, UCL 0.2678.
Ring P=9: own UCL 0.43228, package 0.52945.
Control, square 2x4 (deg 1): 0.6752 against 0.6751.
- Impact: Errors of 17-80% in the integrated UCL spin-flip weight on degenerate clusters, and spurious zero-loss peaks. UCL results carry no degeneracy entry in the audit.

### RX-5: BiCGSTAB core-hole resolvent can diverge for Gamma_c/J below about 0.1; the result is returned without any flag

- Status: **confirmed**, wrong_result
- Location: cpp/rixs_raman_eigen.hpp:551-615
- Claim: Correct, and worse for larger clusters. At P=8 only a few resonant energies fail at Gamma/J=0.1. At P=12, where no Python fallback exists, 40% of a scan is wrong at Gamma/J=0.1 and errors above 1% start at Gamma/J=0.25.
- Original description: solve_core_hole_resolvent_bicgstab stops after 160 iterations or on breakdown and returns the last iterate. It returns no residual or iteration count, does not keep the best iterate and has no fallback. The audit contains nothing about convergence. Near a resonance with small Gamma_c, the iterate grows by many orders of magnitude and the XAS intensity turns negative. The Python backend is exact in all these cases (1e-15 against my dense inversion).
- Evidence: v5b.py (C++ against the Python backend, which equals my dense solve to 1e-12), ring P=8, J=1, 81 incident energies:
Gamma=0.25: 0/81 points wrong by >1%.
Gamma=0.1: 1/81, worst 1.7e-1.
Gamma=0.05, alpha=-0.85: 8/81, worst 2.1e27.
J=130 with default Gamma=5: 2/91, worst 4.4e45; another grid gives 'min XAS C++ -1.661e-02'.
JKGJ3 2x2, Gamma=0.5: 2/53, worst 2.9e4.
v5c.py, P=12 against my own Sz=0 sector resolvent, 41 incident energies:
Gamma/J=0.5: error 1.5e-9.
Gamma/J=0.25: 1/41 wrong by >1% (1.5%).
Gamma/J=0.1: 16/41 wrong by >1%, worst factor 6, min XAS -1.6e-3 (own +1.2e-3).
Audit keys contain nothing about convergence.
- Impact: Safe for Gamma/J >= 0.5 (published data and typical Cu L3 widths). Resonance scans at Gamma/J <= 0.1-0.25 are unreliable without any flag. This includes the default Gamma=5 meV with J around 130 meV.

### RX-6: core_hole_potential_meV is used as a dimensionless multiplier

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:1915 and 2235 (alpha_c = -float(core_hole_potential_meV))
- Claim: Correct. The argument is a dimensionless factor with a misleading _meV name: alpha = -value, so 1.0 removes the bonds and larger values reverse their sign. The numerics for the resulting alpha are right. This is an interface and unit defect.
- Original description: The argument is named in meV, but the code sets alpha_c = -core_hole_potential_meV and multiplies every bond at the core-hole site by (1 + alpha_c). The physics therefore changes when all energies are rescaled together. A value of 5 (meV) turns a coupling J into -4J. The argument silently overrides core_exchange_mod_alpha and is not documented. The cross_check suite uses 1.2 and 1.5, which reverse the sign of the bonds instead of removing them.
- Evidence: v_misc.py, ring P=8, all energies multiplied by lam, lam^2 * integral must be constant:
'lam 1.0 core_hole_potential_meV alpha -0.5 lam^2*int 0.001421'
'lam 10.0 core_hole_potential_meV alpha -5.0 lam^2*int 0.026430'
With core_exchange_mod_alpha=-0.5 both give 0.001421.
Own ED: alpha=-0.5 gives 0.001422, alpha=-5 gives 0.026436.
The code at 1915 and 2235 is alpha_c = -float(core_hole_potential_meV). The docstring does not mention the argument. Only cross_check.py uses it, with 1.2 and 1.5.
- Impact: Wrong only for users who take the name literally and pass a potential in meV. The default route (core_exchange_mod_alpha) and all published data are unaffected.

### RX-7: UCL total omits the SC-NSC interference and the magnetic elastic line, so it does not converge quadratically to KH

- Status: **partly confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:2186 (r_tot = r_sc + r_nsc), 2083-2089 (elastic); claim in module docstring
- Claim: The missing cross term matters when time reversal is broken (magnetic field), not for every model without SU(2) symmetry. Zero-field Kitaev-type models converge quadratically as documented. In a field the total converges only as 1/Gamma. The missing magnetic elastic weight is confirmed.
- Evidence: v7.py, relative L2 of the total against own KH, Gamma=5/20/80:
JKGamma 2x2 in field (.15,-.1,.2): package 0.1357/0.0298/0.0072 (linear); own UCL with interference 0.0082/0.0020/0.0006.
Same model at zero field: package 0.0169/0.0011/0.0001 (quadratic); with and without interference identical.
Circular polarisation at zero field: also quadratic.
Elastic*G^2, polarised ring: KH 1.9998, own 1.9998, ucl_ed 0.
In the JKGamma field case at Gamma=80: KH 2.917, UCL 2.880.
- Impact: About 14% error in rixs_total at the default Gamma=5 meV for a 1 meV model in a field with oblique polarisation. The separate SC and NSC channels are fine. Zero-field and published results are not affected.

### RX-8: ucl_camps_chebyshev ignores eta_broadening_meV, reports it as applied, and drops the convergence audit

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:2138-2211; mps_dynamics.py (Chebyshev branch)
- Claim: Correct as stated. The integrated weight is not affected, only width, peak height and the reported resolution.
- Original description: In the Chebyshev route the line width is set only by the Jackson kernel, that is by n_cheb and the Weyl bandwidth. eta_broadening_meV is never used, yet the result object returns it as the broadening. The truncation weight and the Chebyshev doubling error of the underlying MPS run are discarded, so an unconverged beyond-ED spectrum carries no sign of it. The audit holds only ucl_asymptotic_regime=True (a constant) and values fixed by construction.
- Evidence: v_misc.py, ring P=8, q=pi, FWHM and peak of the spin-flip line:
ucl_ed: eta 0.05 -> FWHM 0.100, eta 0.30 -> 0.602.
ucl_camps_chebyshev, n_cheb=100: eta 0.05 -> 0.293, eta 0.30 -> 0.293, peak 0.10222 both times, reported eta 0.05 and 0.3.
n_cheb=200: 0.148 for both.
Audit keys: nsc_polarization_norm, positivity_min_value, sc_polarization_amplitude, ucl_asymptotic_regime.
The code never passes eta to the reconstruction and discards max_trunc_weight and the doubling error.
- Impact: Peak heights and widths of all P > 18 spectra do not match the reported eta_broadening_meV, and truncation problems are not visible to the user.

### RX-9: KH-versus-UCL check is declared independent but cannot detect errors in the core-hole operator, polarisation weights or alpha sign

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/rixs_raman.py:2215-2280; src/equipoise/cross_check.py:2745-2778; README.md:147
- Claim: The check does detect a 5% prefactor error on one side, so it is a real test of the 1/z expansion and its normalisation. It cannot detect errors in the shared inputs (V_c, polarisation weights, positions), the sign of alpha, or the sign of q (only q=0 and pi are used). By the policy's wording ('different algorithm or code path') the label independent_implementation is defensible, but the shared inputs should be stated.
- Evidence: v9.py, own mutations on the cross_check ring, tolerance 1.8%:
unmodified: sc 0.0084, nsc 0.0004.
UCL side only: alpha x1.05 -> sc 0.0925 FAIL; spin-flip prefactor x1.05 -> nsc 0.0933 FAIL; alpha x(-1) -> pass; q -> -q -> pass.
Both sides: half of the core-hole bonds missing -> sc 0.0011 pass; DM term missing from V_c -> pass; polarisation cross product x(-3) -> pass.
- Impact: The core-hole operator, polarisation weights and geometry have no independent check in the repository, and no 2D family is compared, which hid RX-1. My ED shows that the KH side is correct.

### RX-10: vacancy_sites: crash on triangular/kagome/Shastry-Sutherland, and an inconsistent Hamiltonian on the spin-1/2 chain

- Status: **confirmed**, crash
- Location: src/equipoise/rixs_raman.py:501-535, 538-560, 1880-1887 (same construction at 1253 for Raman)
- Claim: Correct. The 2D case is a crash (no wrong number). The chain case is a silent wrong result, since the package treats the vacancy as an ordinary spin in H.
- Original description: For the frustrated 2D families the extractor renumbers the active sites (P = n - n_vac), but build_pauli_hamiltonian keeps all sites, so the PauliSumTable constructor raises a shape error for every method. For heisenberg_xyz_chain, V_c omits the bonds to the vacancy while H keeps them. The result is a spectrum of the full ring with a wrong core-hole term, returned without a warning. The package's own ED path (lab.py:4411) does remove the vacancy.
- Evidence: v10.py: triangular_2d 3x3 with vacancy (4,) (RIXS P 8) and kagome_2d with vacancy (1,) (P 5): kramers_heisenberg and ucl_ed, use_cpp True and False, and Raman exact_lanczos_ed all raise 'ValueError x_bits and z_bits must have shape (M, num_qubits)'.
Chain n=7, vacancy (3,): 'pkg E0 -2.85518 P 7; full 7-ring -2.85518; 6 open chain -2.49358'. The package's own SpinHalfXXZChain.exact_sector_ed with the same vacancy gives -2.49358.
Spin-flip weight P*G^2*int at q=pi/2, Gamma=5: package 1.338, own diluted chain 1.108, own full ring 1.351.
- Impact: Moderate to low. Diluted built-in 2D lattices cannot be used. Diluted chains give a spectrum off by about 20% in weight without a warning.

### RX-11: Wrapped bonds of triangular_2d, kagome_2d and shastry_sutherland_2d get wrong directions; Raman shows a false polarisation anisotropy

- Status: **confirmed**, wrong_result
- Location: src/equipoise/rixs_raman.py:507-524 (hasattr(fm2, 'supercell_vectors'))
- Claim: Correct. It affects only Raman (bond directions). RIXS uses bond connectivity and site positions, which are right for these families in the KH route.
- Original description: The minimum-image step needs fm2.supercell_vectors, but FrustratedSpin2DModel has no such attribute and the bonds have no bond_vector. The hasattr test silently skips the step, so a bond across the boundary gets the direction of the raw vector between opposite edges of the cluster. RIXS uses only which sites a bond connects and is unaffected. Loudon-Fleury Raman uses the directions and is wrong. CrystalSpinGraph lattices are correct.
- Evidence: v10.py, triangular_2d 3x3 torus:
'has supercell_vectors False bond_vector attr False'
'angles {60.0: 9, 0.0: 9, 120.0: 5, 40.9: 2, 19.1: 2}', minimum image gives 9/9/9.
Inelastic Loudon-Fleury weight, own ED with correct directions: xx 0.46875, xy 0.46875.
Own ED with the package's directions: xx 0.49362, xy 0.42602.
Package: xx 0.49362, xy 0.42602.
Sum of the bond terms equals H for all families (0.0e+00), so the RIXS core-hole operator is not affected.
- Impact: False 16% parallel/crossed anisotropy on the 3x3 triangular torus. The same code path gives wrong directions to all wrapped bonds of kagome_2d and shastry_sutherland_2d.

### RX-12: Published 'doubling drift 0.0' for the P=24 S(q,omega) was never read: wrong audit key

- Status: **confirmed**, documentation
- Location: examples/generate_spectroscopy_explorer_data.py:356; docs/spectroscopy_arpes_rixs_results.json camps24_by_h.*.doubling_drift; explorer HTML method line
- Claim: Correct. The real audit value of the published h=0 run is 0.094 (the 0.115 quoted by the auditor belongs to a different run). It exceeds the 2.5e-2 that the package's own suite requires on small systems.
- Original description: The generator reads audit.get('chebyshev_doubling_max_rel_error', 0.0), but the audit key is 'chebyshev_doubling_audit_rel_error'. The default 0.0 is therefore always written, and the page prints 'doubling drift 0.0e+0' for all three fields as if the Chebyshev recursion were exact. This is the known 'not computed returned as 0.0' defect, here in published data.
- Evidence: Generator line 356 reads 'chebyshev_doubling_max_rel_error' with default 0.0. mps_dynamics.py:1366 writes 'chebyshev_doubling_audit_rel_error'. No code writes the first name.
My rerun of the published h=0 run (same parameters, 410 s, curves within 8e-4 of the JSON) prints:
'doubling 0.09378340039546396 generator key -> 0.0 trunc 0.0089256'.
The JSON has doubling_drift 0.0 for all three fields, and the explorer page prints it as 'doubling drift'.
- Impact: The page states zero drift where the audit says 9%. Against my exact solution the curves with matching geometry are still within 3% in L1, so the published line shapes are usable once the geometry is fixed.

### RX-13: Negative gamma_core_meV is silently replaced by 1e-4, and a flat q list on a 2D model is read as several 1D momenta

- Status: **confirmed**, robustness
- Location: src/equipoise/rixs_raman.py:1785, 1913, 1891-1894
- Claim: Correct. The accepted 'KH' is a documented alias in the code ('kh'), so option names are validated properly here.
- Original description: gam = max(1e-4, gamma) accepts zero or negative core widths and runs in the regime where the C++ solver diverges (RX-5). The same floor is applied to eta. q_vectors=[qx, qy] on a 2D lattice is turned into two momenta (qx,0) and (qy,0) without a warning. Momenta not commensurate with the cluster are also accepted without a check; this module inherits that known defect.
- Evidence: v_misc.py: 'gamma -2 -> 0.0001 2.1666' against a maximum of 0.2985 at gamma +2; C++ gives the same.
'flat q -> [[3.6276], [1.2]]' for q_vectors=[3.6276,1.2] on jkgamma_j3.
The floor max(1e-4, ...) is at 1785 and 1913 and in C++ for gamma and eta.
Method names 'ucl', 'kramers-heisenberg' and 'xx' raise ValueError. A misspelled gs_mode raises in the ucl_camps route.
- Impact: Low. Invalid input is replaced instead of refused, but the returned gamma_core_meV and q_vectors show it.

### MD-1: Kitaev, triangular, kagome and Shastry-Sutherland families get 1D-chain positions, so S(q,w) is wrong for every nonzero q

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:_extract_lattice_geometry (102-193), used at src/equipoise/mps_dynamics.py:1198-1211
- Claim: As stated. Not every nonzero q is wrong: where the chain phase happens to coincide (triangular q=(pi, pi/sqrt3), and always q=0) the value is right. Bond lengths computed from the code positions are 1, 2, 3, 5, ... instead of one value.
- Original description: The geometry helper only knows jkgamma_j3 and custom_spin_lattice. Every other spin-1/2 family falls through to positions = arange(P) in one dimension. I confirmed this for kitaev_honeycomb, kitaev_heisenberg, triangular_2d, kagome_2d and shastry_sutherland_2d. By reading, toric_code_2d and hyperhoneycomb_3d take the same path. A 2D q-vector is then silently cut to its first component and multiplied by the MPS site index. All three methods and both backends share the error, so compare_zero_t_dynamics_solvers cannot see it. The module docstring names these families as supported. FrustratedSpin2DModel objects lose their site_positions the same way. thermo_dynamics.py, tpq.py and symmetry.py call the same helper.
- Evidence: v1_geom.py, v1b_geom.py, v1c.py. Own ED with explicit Kronecker matrices; honeycomb positions rebuilt by walking the x/y/z bonds, which match JKGammaJ3Honeycomb.positions.
kitaev_honeycomb and kitaev_heisenberg, 2x2 open, field: "code pos shape (8, 1)"; "exact_lanczos_ed ... S(q) [0.5403 0.539 0.5223 0.5403] ED [0.5403 0.5222 0.4996 0.4996] max dS/peak [0. 0.587 0.474 0.718]"; chebyshev_mps gives the same static values. Control jkgamma_j3 with the same H: S(q) = ED, dS/peak 0.
triangular_2d 3x3 open: "S edcode [0.0556 0.8773 0.0556 2.0674] S ED [0.0556 1.3739 0.6056 2.0674]".
kagome_2d: "[0.1667 0.1667 0.1667]" vs ED "[0.1667 0.7697 0.4682]".
shastry_sutherland_2d: "[0.25 1.0475 1.0475 0.25]" vs ED "[0.25 0.8373 0.3388 1.0475]".
toric_code_2d also gets shape (8,1). hyperhoneycomb_3d was checked by reading only.
- Impact: High. The main 2D families named in the module docstring return plausible but wrong S(q,w), and all solvers agree with each other. rixs_raman.py calls this function for its UCL spin-flip channel. jkgamma_j3 and CrystalSpinGraph inputs have correct positions.

### MD-2: Published 24-spin Kitaev S(q,w) at M and K was computed with chain positions; peaks change by up to 17 %

- Status: **confirmed**, wrong_result
- Location: examples/generate_spectroscopy_explorer_data.py:333-360; docs/spectroscopy_arpes_rixs_results.json tab3.camps24_by_h (sqw_M, sqw_K)
- Claim: As stated for h=0.15, which I recomputed in full. For h=0 I verified the static S(q) exactly: the published M and K correspond to 0.680 and 0.696 instead of 0.769 and 0.784 (-12 % and -11 %). I did not rerun the h=0 and h=0.45 dynamic curves.
- Original description: The generator uses family=kitaev_honeycomb, so it inherits MD-1. The published M and K curves are at the wrong wavevectors for all three fields; the Gamma curves are correct. I reran the same Hamiltonian, parameters and seed as family jkgamma_j3 (J=Gamma=J3=0), which has true 2D positions. The page also says the method lets Chebyshev-MPS 'resolve the evolution from the fractionalized zero-field continuum to field-polarized magnon peaks'. The kernel width pi*a/N is 0.74-0.99 meV for K=2 meV, and at h=0 about 21 % of the weight falls outside the plotted window.
- Evidence: v2_pub.py 0.15 (family jkgamma_j3, published parameters, 937 s): "E0/site -0.41045 pub -0.41045 static [0.7198 0.6176 0.6618]"; "sqw_gamma pub 0.2963@0.55 new 0.2964@0.55 maxdiff 0.0001"; "sqw_M pub 0.2302@0.90 new 0.2102@0.80 maxdiff 0.0213 L1/area 0.072"; "sqw_K pub 0.2190@0.85 new 0.2487@0.70 maxdiff 0.0375 L1/area 0.099".
Independent check at h=0 (v2_deg.py, own Majorana solution of the 4x3 cylinder, E0/site -0.3727987): "EXACT T->0 S(q) Gamma,M,K: [1.1228 0.7689 0.7839]"; "same with chain positions (published): [1.1228 0.68 0.6956]". The code with 2D positions gives [1.1052 0.7578 0.7674].
- Impact: Published M and K curves of the 24-spin panel are at wrong wavevectors. At h=0.15 the order M > K is reversed. Peak changes are of order 10-17 % and up to 0.2 meV, smaller than the 0.8 meV kernel width, so the qualitative picture survives. The Gamma curves and energies are right.

### MD-3: tdvp2 loses couplings between non-adjacent MPS sites: magnons freeze or cannot hop, truncation is reported as 0, result depends on the seed

- Status: **confirmed**, wrong_result
- Location: cpp/mps_dynamics_eigen.hpp tdvp2_step_pauli_mps (~836-1157) and run_camps_tdvp2_spacetime_impl; src/equipoise/mps_dynamics.py:1048-1107
- Claim: The failure needs an exactly unentangled (fully polarised eigenstate) ground state combined with non-adjacent terms in the working frame: 2D snake order, or a Clifford frame from camps modes. A plain nearest-neighbour ring in gs_mode='mps' is correct at the default dt; with dt=0.02 an error of 0.020 appears. Weakly entangled polarised states (Kitaev in a 1 meV field) are correct. The sum-rule audit is not always clean: it was 0.2 in the saturated-ring run.
- Evidence: v3b.py, own ED of C_ab(j,r0;t), P=8, B>0, unique ground state, max|dC|/C0:
"FM ring src0 mps seed42/3/5 ... 0.000"; "camps_flux seed42 0.000, seed3 1.397, seed5 1.397 ... trunc=0.0e+00".
"AFM sat ring src0 camps_flux seed42 0.799, seed3 0.799, seed5 0.000".
"Honeycomb FM J=-1 B=.5 mps 1.147; camps_flux seed42 1.505, seed3 1.092 ... trunc=0.0e+00".
p3.py, saturated AFM ring (J=1, B=2.5), all options at default: "tdvp2 q 3.14 exact magnon energy 0.50 code peak 0.80"; "q 0.00 exact 2.50 code peak 2.20"; chebyshev_mps gives 0.50 and 2.50.
No failure: AFM ring at B=0 or 0.8, Kitaev K=-1 in a 1 meV [111] field (S_gs=0.051): all 0.000.
- Impact: Saturated Heisenberg/XXZ magnets, the standard case for fitting exchange, give shifted magnon energies at default options with truncation reported as 0. chebyshev_mps (the default method) is exact on the same models.

### MD-4: Passing a model object runs a different Hamiltonian: from_bonds bonds are dropped, and g_tensor and mu_b are discarded

- Status: **confirmed**, wrong_result
- Location: src/equipoise/mps_dynamics.py:199-237 (_coerce_spin_half_spec)
- Claim: As stated. By reading, site-resolved local_hz of a FrustratedSpin2DModel and its site_positions are dropped too.
- Original description: The function accepts FrustratedSpin2DModel and JKGammaJ3Honeycomb objects and rebuilds a SpinModelSpec from a few attributes. g_tensor and mu_b are not copied, so the Zeeman term uses the raw B_field as an energy with g=1. A FrustratedSpin2DModel made with from_bonds has family custom_spin_lattice; its bond list is not copied, so the solver runs with H=0. No warning is given in either case. The ground energy, spectrum and static structure factor are then those of another model.
- Evidence: v4_misc.py. from_bonds 4-site chain: "exact_lanczos_ed E0 0.0 S [0.5] ED -1.6160254037844388 1.8660254037844393"; chebyshev_mps gives the same.
B=4 T, g=diag(2,2,3.5), mu_b=0.05788:
"FrustratedSpin2DModel field per site of the object [0. 0. 0.8104] E0 ED -1.83148 E0 run_zero_t -10.875 S(0) [0.5] ED 0.3333 used field [0. 0. 4.]"
"JKGammaJ3Honeycomb field per site of the object [0. 0. 0.8104] E0 ED -3.37632 E0 run_zero_t -16.03031 S(0) [0.5014] ED 0.5261 used field [0. 0. 4.]"
Code at 199-237 copies neither g_tensor, mu_b, bonds, site_positions nor local_hz.
- Impact: Both object types are in the function signature. A field given in tesla is used as meV (factor 4.9 in my example) and saturates the magnet; a from_bonds model runs with H=0. No warning. SpinModelSpec and CrystalSpinGraph inputs are not affected by this function.

### MD-5: observable='magnetic_moment' ignores the g tensor of a CrystalSpinGraph and uses g=2

- Status: **confirmed**, wrong_result
- Location: src/equipoise/mps_dynamics.py:278-302 with src/equipoise/ftlm.py:274-299 (_resolve_spin_g_tensor); src/equipoise/lattice_graph.py to_spec
- Claim: As stated. Passing g_tensor= explicitly gives the exact result.
- Original description: CrystalSpinGraph.to_spec stores the tensor under metadata['g_tensor_override']. _resolve_spin_g_tensor looks only at metadata['operator_dictionary'] and at g_ab/g_c, so it falls back to 2 times the identity. The Hamiltonian does use the graph's g in the Zeeman term. One run therefore mixes two g tensors: the right one in H and the wrong one in the magnetic-moment structure factor. Passing g_tensor= explicitly to run_zero_t_mps_dynamical_structure_factor avoids it, because the override is read first.
- Evidence: v4_misc.py, 4-site chain as CrystalSpinGraph, g=diag(1.4,1.4,3.2), B=(0,0,0.3), q=pi, own ED:
"exact_lanczos_ed dE0 0.0e+00 moment S diag code [2.2071 2.2071 1.] ED [1.0815 1.0815 2.56] with g_tensor= [1.0815 1.0815 2.56]"
"chebyshev_mps dE0 4.4e-16 moment S diag code [2.2071 2.2071 1.] ED [1.0815 1.0815 2.56]"
The energy proves that the graph's g is in H. to_spec writes metadata['g_tensor_override'], and _resolve_spin_g_tensor reads only operator_dictionary, g_ab and g_c.
- Impact: Component ratios are inverted for an Ising-like g (code xx > zz, truth zz > xx). It only matters for observable='magnetic_moment' on a graph with its own g; the default 'spin' is correct.

### MD-6: tdvp2 default source_sites='auto' averages over two sites, not the unit cell, for lattices with three or more sublattices

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:170-172 (custom_spin_lattice sources); src/equipoise/mps_dynamics.py:1244-1249, 1465-1478
- Claim: The scope is wider than reported. For the built-in families other than jkgamma_j3 the geometry helper treats bc_x='periodic' as a 1D ring and takes the single source site 0. On an x-periodic cylinder this is one edge site: S(q=0) is 15 times too small for Shastry-Sutherland and negative for the triangular lattice.
- Evidence: v10_src.py, breathing kagome 3x1, P=9, B=0.7, deg 1: "ED [0.1667 0.2633 0.2976]"; "auto [3, 4] ... [0.2084 0.2741 0.3518] max err/peak [0.23 0.177 0.289] min/peak [-0.011 -0.073 -0.033] nonherm 0.059"; unit_cell identical; "all ... [0.1667 0.2633 0.2976] max err/peak [0.016 0.013 0.012]".
p5.py, x-periodic built-in families at q=0, where positions do not matter:
"shastry_sutherland_2d P 8 deg 1 auto [0] S(q=0) [0.0172] ED 0.25"
"triangular_2d P 9 deg 2 auto [0] S(q=0) [-0.1239] ED 0.0556"
"kitaev_honeycomb P 8 deg 1 auto [0] 0.5194 ED 0.5135"
source_sites='all' equals ED in every case.
- Impact: Every tdvp2 run with default sources on a lattice that is not jkgamma_j3 or a uniform chain returns a partial sum, not the documented S(q). The result can be negative and nothing is flagged. source_sites='all' is correct.

### MD-7: Chebyshev results ignore eta_broadening_meV and never report their resolution, which at the advertised sizes is comparable to the bandwidth

- Status: **confirmed**, robustness
- Location: src/equipoise/mps_dynamics.py:1132-1156, 1271-1398 (chebyshev branch and audit); cpp/mps_dynamics_eigen.hpp run_camps_chebyshev_moments_impl
- Claim: As stated, but pi*a/N is the kernel width at the centre of the window. At energy w it is (pi*a/N)*sqrt(1-x^2), x=(w-b)/a, so near w=0 for the 48-site XX chain it is about 0.8 times that value. The width can be computed from the reported a_scale and n_cheb, but the package neither does so nor says that eta is ignored.
- Original description: For method='chebyshev_mps' the eta_broadening_meV argument has no effect and nothing says so. The real width comes from the Jackson kernel, sigma of about pi*a_scale/n_cheb, where a_scale is half of the two-sided Weyl window and grows with the number of bonds. The audit gives a_scale but no resolution. With the default n_cheb=120, sigma is 0.31 J for a 24-site chain and 0.63 J for 48 sites. By the same formula I estimate 0.85 J for a 64-site chain. The window also has a floor of 1 meV, so clusters with very small J are smeared further.
- Evidence: v4_misc.py: eta 0.01 versus 3.0 with chebyshev_mps: "0.0"; audit keys contain a_scale and b_shift but no width and no note about eta.
v8_static.py (XX chain, J=1): "N=24 ... a 11.86" and "N=48 ... a 24.23", hence pi*a/120 = 0.310 and 0.634 meV.
v2_pub.py: "pi a/N 0.8231836420488717" for the published h=0.15 run with |K| = 2 meV.
Reading: w_hi = max(1.0, ...) gives the 1 meV floor.
- Impact: A user asking for eta=0.05 meV on 24-64 spins gets a curve about ten times broader and may read it as a continuum. The moments are accurate (error 4e-15 against my ED).

### MD-8: static_sq_tensor is documented as exact but is the truncated chi_dyn fit; the lost weight is not reported anywhere

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/mps_dynamics.py:160, 1349-1360 and the unused function at 305-356; cpp/mps_dynamics_eigen.hpp fit_mps_linear_combination (dummy_tr)
- Claim: The field documented as exact is moment 0 of the compressed state, the lost weight is discarded, and no audit value can reveal it. The size is overstated: -7.3 % needs chi_dyn=16, half the default. At the default 24/32 the loss is 0.26 % for the 48-site XX chain, and 1.4-2.1 % in the published 24-spin Kitaev run.
- Evidence: v8_static.py, open XX chain, exact free fermions:
"N=48 camps_flux chi 24/16: dE0 2.0e-08 S_zz(pi) 0.46348 exact 0.50000" (-7.3 %)
"N=48 mps chi 24/16: dE0 1.3e-05 S_zz(pi) 0.49501" (-1.0 %)
"N=48 camps_flux chi 24/32: dE0 2.0e-08 S_zz(pi) 0.49870 exact 0.50000" (-0.26 %, default bond dimensions)
"N=24 camps_flux chi 16/8: S_zz(pi) 0.49249"
Published Kitaev run, exact [1.1228 0.7689 0.7839] vs code [1.1052 0.7578 0.7674] (-1.4 to -2.1 %, chi_dyn=24).
Reading: dummy_tr is discarded, and grep finds only the definition of the exact static function.
- Impact: Small at default bond dimensions in 1D, 1-2 % in 2D examples, several percent if chi_dyn is reduced to save time. The main problem is that the error is invisible and the field comment says 'exact'.

### MD-9: compare_zero_t_dynamics_solvers: all_consistent uses absolute meV thresholds and passes a spectrum with doubled energies at J=0.1 meV

- Status: **partly confirmed**, misleading_verification
- Location: src/equipoise/mps_dynamics.py:1601-1629
- Claim: The absolute first-moment limit (0.35 meV) cannot fail for J of about 0.3 meV or less, so an error confined to the dynamics passes (the auditor's doubled energies). The ground-energy limit (5e-3 meV per site) still reacts at J=0.1 meV and catches a wrong Hamiltonian there; it becomes blind only near J=0.02 meV. A single method returning True follows from the code.
- Evidence: v9_verdict.py, 6-site chain. My negative control: chebyshev_mps is given 1.5 J while Lanczos gets J.
"NEG J=1.0 False dE0/site 2.1e-01 dM1 0.642"
"NEG J=0.3 False dE0/site 6.2e-02 dM1 0.089"
"NEG J=0.1 False dE0/site 2.1e-02 dM1 0.180"
"NEG J=0.02 True dE0/site 4.2e-03 dM1 0.232"
Correct models: "J=0.1 True ... dM1 0.240 {'exact_lanczos_ed': [0.363, 0.31], 'chebyshev_mps': [0.144, 0.071]}"; "J=0.02 ... [0.271, 0.261] vs [0.034, 0.007] True".
The docstring promises 'spectral peak / first-moment positions'; no peak is compared.
- Impact: For sub-meV magnets the verdict says nothing about the spectrum: at J=0.1 meV correct runs differ by a factor 2-4 in first moment and still pass. At J of about 1 meV it works.

### MD-10: Published 'doubling drift 0.0' is a misspelled dictionary key; the true values are 1.7 % to 11.5 %

- Status: **confirmed**, misleading_verification
- Location: examples/generate_spectroscopy_explorer_data.py:356; examples/build_spectroscopy_explorer_html.py:765; docs/spectroscopy_arpes_rixs_results.json tab3.camps24_by_h.*.doubling_drift
- Claim: As stated. I reproduced the value for h=0.15 (3.06e-2 with correct positions), above the 2.5e-2 limit of the package's own cross-check. The h=0 (7.4e-2 to 1.15e-1) and h=0.45 (1.7e-2) values are the auditor's; I did not rerun them.
- Original description: The generator reads audit.get('chebyshev_doubling_max_rel_error', 0.0), but the key in the audit is 'chebyshev_doubling_audit_rel_error'. The default 0.0 is always written, and the explorer page shows it as the convergence figure of the 24-site calculation ('doubling drift 0.0e+0'). The real value exceeds, for two of the three fields, the 2.5e-2 limit that the package's own cross-check applies to this quantity.
- Evidence: grep: examples/generate_spectroscopy_explorer_data.py:356 reads 'chebyshev_doubling_max_rel_error' with default 0.0; the only key written by the solver is 'chebyshev_doubling_audit_rel_error' (mps_dynamics.py:1366). Published JSON: "{'0.00': 0.0, '0.15': 0.0, '0.45': 0.0}". build_spectroscopy_explorer_html.py:765 prints it as 'doubling drift'.
v2_pub.py 0.15: "doubling 0.030553696497325793 pub 0.0".
- Impact: The page shows a perfect convergence figure for calculations whose moments drift by 2-11 % of mu_0, and it can never show anything else.

### MD-11: tdvp2 default time step and duration are fixed in 1/meV: large exchange aliases and returns a wrong spectrum

- Status: **confirmed**, wrong_result
- Location: src/equipoise/mps_dynamics.py:1144-1145, 1214-1216, 1461-1495
- Claim: Aliasing starts at J of about 30 meV and doubles the integrated weight at 60 meV. The remedy is not just choosing dt: if t_max is scaled down with it and eta is left at its default, a second fault appears (floor of 0.5 in the default eta, see missed item 1). dt, t_max and eta must all be given.
- Evidence: v11_big.py, 6-site Heisenberg chain, q=pi, default grid, dt and t_max, own ED with the same Gaussian window:
"J=20.0: grid -6..56 ... err/peak vs exact 0.014"
"J=30.0: grid -9..84 ... period 78.5; err/peak vs exact 0.055; vs exact+period copies 0.016"
"J=60.0: grid -19..169 ... err/peak vs exact 0.916; vs exact+period copies 0.018; sum audit 1.004"
"J=130.0: grid -41..366 ... err/peak vs exact 4.220; code peak 299.6 true 63.9; sum audit 3.988 trunc 0e+00"
Adding copies at multiples of 2pi/dt to my ED reproduces the code, which proves the aliasing.
- Impact: Cuprate and iridate exchange values with default options give copies as strong as the true peak. The audit's sum-rule error of 1-4 is the only sign. chebyshev_mps is not affected.

### MD-12: Degenerate ground states: one arbitrary state is used, so S(q,w) depends on seed and solver, and nothing flags it

- Status: **confirmed**, robustness
- Location: src/equipoise/mps_dynamics.py:385-437 (Lanczos and dense ED), 706-741; cpp/mps_dynamics_eigen.hpp prepare_camps_ground_state
- Claim: As stated. Part of the gap to the average is the subtraction of each state's own <O>, so even the total is low for a doublet (1.91 against 2.15). exact_lanczos_ed takes one eigenvector and is seed-independent up to 512 states. The published zero-field Kitaev cylinder has six dangling end spins, but its static S(q) varied by only 1-2 % over three seeds.
- Original description: Odd rings, ferromagnets, open Kitaev cylinders and level crossings have degenerate ground states. The T=0 limit is an equal-weight average over the manifold. The code uses whichever vector the solver returns and subtracts only its own <O>, so components of S_ab differ between seeds and between methods although E0 agrees to 1e-15. Transitions inside the manifold stay in the spectrum as a peak at zero energy. Neither the docstring nor the result mentions degeneracy, and compare_zero_t_dynamics_solvers would report a disagreement without giving the reason.
- Evidence: v12_deg.py, own ED:
"FM open 8 deg 9 T->0 average <O O+> total 2.5000"; exact_lanczos_ed "total 2.0017" for all seeds; chebyshev_mps seeds 1-3 "1.2775", "0.5080", "0.5247".
"AFM ring 9 deg 4 average 1.8804"; exact_lanczos_ed 1.7831; chebyshev_mps 1.7862, 1.7953, 1.6941.
"AFM open 7 deg 2 average 2.1525"; both methods 1.9095 in total, but the diagonal components are permuted between seeds ("[0.7175 0.7175 0.4745]" vs "[0.7175 0.4745 0.7175]").
dE0 below 1e-14 everywhere.
- Impact: Odd clusters, zero-field ferromagnets and level crossings give seed- and solver-dependent components without warning, by 5-10 % for odd antiferromagnets and up to a factor of 5 for the ferromagnet at q=0.

### MD-13: Option handling: misspelled tdvp_window gives a Gaussian, a flat q-vector becomes several q-points, one omega crashes, a low energy ceiling returns 1e39

- Status: **confirmed**, robustness
- Location: src/equipoise/mps_dynamics.py:1200-1201, 1219, 1263, 1483-1486; cpp has_ceil branch
- Claim: As stated for (a), (b), (c). For (d), a ceiling slightly below Emax is harmless because of the margins (1.0 against 1.25); it diverges when clearly below, and a ceiling not above E0+0.1 is silently ignored.
- Original description: (a) Any tdvp_window other than 'lorentzian' silently selects the Gaussian, while the audit repeats the user's spelling. (b) q_vectors=[qx,qy] on a 2D lattice is read as the two points (qx,0) and (qy,0). (c) A single energy, as for a constant-energy map, crashes in np.gradient. (d) energy_ceiling_meV is an absolute energy, not measured from E0, and is undocumented. If it is below the true maximum energy, the Chebyshev recursion diverges and huge values are returned without an error, although the doubling audit is also huge.
- Evidence: v4_misc.py:
(a) "Lorentz vs gaussian 0.0 audit Lorentz", "exponential vs gaussian 0.0 audit exponential", "lorentzian vs gaussian 0.4923".
(b) "flat q -> [[3.141592653589793, 0.0], [1.0, 0.0]]".
(c) exact_lanczos_ed and chebyshev_mps: "ValueError('Shape of array too small to calculate a numerical gradient ...')".
(d) E0=-2.494, Emax=1.25: "ceiling 1.0 ... int [2.1156129]" fine; "ceiling 0.0 ... int [9.80617685e+15] ... dbl 211997.66"; "ceiling -1.0 ... int [2.08155001e+30]"; "ceiling -3.0" silently ignored, normal result.
- Impact: (a) and (b) return plausible wrong curves after a slip. (c) blocks constant-energy maps with one energy. (d) needs an undocumented option and the output is visibly absurd.

### MD-14: Documented live progress fields for the zero-temperature run are never filled

- Status: **confirmed**, documentation
- Location: src/equipoise/mcp_server.py:144; plugins/equipoise-spin-lab/skills/equipoise_spin_lab/SKILL.md:16; src/equipoise/mps_dynamics.py:1266-1270
- Claim: As stated. Chebyshev runs publish nothing either (by reading).
- Original description: The MCP instructions and the skill file say that run_zero_t_mps_dynamical_structure_factor populates a shot of kind 'finite_temperature_dynamics' with times_meV_inv, completed_time_steps, total_time_steps, local_autocorr_re, half_cut_entropies and max_bond_dims. The code only opens a run handle. The ground-state sweeps publish their own 'variational_sweeps' shot; the time evolution publishes nothing, and cpp/mps_dynamics_eigen.hpp contains no publish call.
- Evidence: v14.py, polling Snapshot(Root()['active']) every 5 ms during a 50.6 s tdvp2 run (P=12): only three states seen, "('idle', 'none', ...)", "('idle', 'zero_t_tdvp2', ...)" and "('variational_sweeps', 'zero_t_tdvp2', ...) last seen at 50.54". The kind never becomes 'finite_temperature_dynamics'.
grep for publish in cpp/mps_dynamics_eigen.hpp and src/equipoise/mps_dynamics.py: no match. mcp_server.py:144 says these fields are 'populated live by ... run_zero_t_mps_dynamical_structure_factor'.
- Impact: Low. No progress is visible after the ground state; a 24-spin run took 937 s here. No physics is affected.

### TJ-1: run_dmrg with hx != 0 converges to the wrong electron number and reports zero leakage

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:2243-2249 (penalty set to 0), :2299-2300 (leakage forced to 0.0)
- Claim: With hx != 0 nothing fixes N, so DMRG returns the lowest energy over all N and hard-codes the leakage to 0. The answer is right only when the requested N happens to be the global minimum (5 sites, hx=0.15, 2 holes is such a case). An explicit penalty_weight gives a different wrong answer.
- Evidence: Own Fock-space ED, v1/v9/v13.py. 6-site chain, J=0.4, 2 holes (N=4): hx=0.02/0.1/0.5 give measured N=3; for hx=0.1 E=-3.741154 against my N=4 value -3.572416.
run_experiment(5 sites, n_holes=3, hx=0.2, 'mps'): {'n_elec': 2, 'measured_n_elec': 3.0, 'charge_sector_leakage': 0.0, 'energy': -3.1079105} and certificate 'high (sigma_H^2 / P^2 < 1e-4)'; my N=2 energy is -2.932051.
Pair binding, 5 sites, hx=0.15: returned -7e-15 with N=[3,3,3]; exact +0.546744.
penalty_weight=8 gives E=-3.008262 against exact -3.082911, because 2Sz is pinned too.
Python and C++ backends agree.
- Impact: Any t-J ground state or pair binding in a transverse field. ED refuses hx and points to this route. Only measured_n_elec reveals the error; the run certificate says 'high' quality.

### TJ-2: half_cut_entropy from run_dmrg is ln(bond dimension), not the entanglement entropy

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:2574-2591 (_evaluate_mps_observables_real)
- Claim: As stated. The value is ln of the bond dimension at the middle cut, which is not always the global maximum bond dimension.
- Original description: The DMRG state is returned right-canonical with its centre on site 0. The code sweeps from the right and takes the SVD of the middle tensor without first left-canonicalising the sites to its left. That tensor is already an isometry, so all its singular values are 1 and the 'entropy' is always ln(chi). The routine is shared by the C++ and Python DMRG paths. ED half_cut_entropy is correct. No test or cross-check compares the two.
- Evidence: v1.py, own entropy from my own eigenvector, against run_dmrg in both backends:
5-site chain, 1 hole: 1.03553 vs 2.079442 (exp S = 8.0)
3x2, 2 holes, chi 24: 1.689001 vs 2.995732 (exp S = 20.0)
3x2, 2 holes, chi 8: 1.689001 vs 2.079442 (exp S = 8.0)
6-site half filling: 0.711373 vs 2.079442 (exp S = 8.0)
Energies agree to 1e-14 where chi is sufficient. ED entropy agrees with mine to 1e-12 on 7 random clusters.
Code: the loop at :2580-2591 takes the SVD of an already right-orthonormal tensor before the centre has been moved there.
- Impact: Every half_cut_entropy from the T=0 t-J MPS solver is wrong. No example, published result file or test reads it.

### TJ-3: Custom-graph DMRG uses a penalty of 8 regardless of the hopping scale and lands in the wrong sector

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:2243 (e_scale) and :571-592 (from_custom_graph never sets t, J)
- Claim: The penalty scale uses only the scalars t, t_perp, J, J_perp. It ignores custom bond amplitudes, and on built-in lattices also mu and V, so 'built-in lattices are not affected' is not true for mu or V above roughly 10-20 t. The leakage field does show the failure, but compute_tj_pair_binding does not check it.
- Evidence: v2.py, 6-site graph, J=0.35t, N=4, E/t by own ED = -3.504496. t=1, 10, 50: correct. t=100 and 350: -3.664576, N=3.0, leak 1.0, both backends. With penalty 8*350: -3.504496, N=4.
Pair binding at t=350: 'ed' +145.7555; 'mps' -1.8e-12 with N=[3,3,3].
Built-in lattices are affected too (t=1, J=0.4): 3x2 with mu=20 gives E=-121.95, N=6 against my -84.245; 3x2 with V_intra=12 gives E=-0.526, N=3 against my 21.081. mu=12 and V=8 are still correct.
- Impact: Custom graphs in meV or K, and built-in models carrying a large mu. A constant mu should not matter at all at fixed N. Models in units of t with moderate mu and V are fine.

### TJ-4: compute_tj_pair_binding drops site_potentials and can flip the bound/unbound verdict

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:2926-2976 (_clone_with_holes)
- Claim: As stated. The custom-graph mu part needs the raw constructor, because from_custom_graph has no mu argument, and it cancels in the pair binding.
- Original description: For built-in lattices the clones for 0, 1 and 2 holes copy the layer potentials but not the user's site_potentials, so an impurity or superlattice potential is silently ignored. The returned energies and is_bound_pair belong to the clean system. For custom graphs built with mu != 0, the clone adds mu back and does not pass it on, so the returned total and single-hole energies are shifted; the pair binding itself is unaffected there.
- Evidence: v2.py, 3x2 ladder, J=0.4, site_potentials=[0,1.2,0,0,0,0]: 'returned -0.0549647604 True'. Own ED with the potential: E0,E1,E2 = -0.751754, -2.369007, -3.561835, so pair binding = +0.424424. Own clean value = -0.0549647604, identical to the returned one.
Custom graph with mu=1.5: energy_1_hole returned -2.017925, own -6.517925.
_clone_with_holes (:2949-2975) passes layer_potentials but not site_potentials for built-in lattices.
- Impact: Pair binding with impurities or site disorder is silently that of the clean cluster, and the sign can be wrong.

### TJ-5: 2-leg ladder with t_perp=0 and J_perp>0 silently gets rung hopping t

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:760-769 (use_ladder_y_perp)
- Claim: As stated, and the same rule replaces V_perp=0 by V_intra. V_perp alone (t_perp=J_perp=0) is ignored on the rungs.
- Original description: For n_layers=1, ly=2, rung couplings are replaced by the leg values when they are zero: t_perp=0 with J_perp != 0 gives rung hopping t, and J_perp=0 with t_perp != 0 gives rung exchange J. An explicit zero cannot be expressed. The result dict still reports t_perp = 0.0. The mixed-dimensional ladder (hopping only along the legs, strong rung exchange), a standard pairing model, is exactly this case. The rule is only in a code comment.
- Evidence: v3.py, 4x2, t=1, t_perp=0, J=0.3, J_perp=1. Own ED energies for 0, 1, 2 holes:
rung t=0: -4.565028, -4.600527, -5.714816, pair binding -1.078790
rung t=1: -4.565028, -5.392470, -6.373380, pair binding -0.153468
Package, ly=2: E=-6.373380, 't_perp 0.0' in the result, pair binding -0.153468.
Package with n_layers=2, ly=1: -5.714816 and -1.078790, correct.
Reverse case t_perp=0.5, J_perp=0: rung J=0.3. V_perp=0 with V_intra=0.7: rung V=0.7.
- Impact: Mixed-dimensional 2-leg ladders written with ly=2: pair binding 7 times too small in my case, with metadata that looks right.

### TJ-6: hubbard_to_tj puts a rung exchange J=0.4 on single-layer 2-leg clusters by default

- Status: **confirmed**, wrong_result
- Location: src/equipoise/effective_models.py:580 (hubbard_to_tj) and :1776 (compare_hubbard_and_tj_strong_coupling)
- Claim: As stated.
- Original description: J_perp_bare (default 0.4) is added to J_perp even when n_layers=1. TJLatticeModel then uses J_perp on the y rungs of any ly=2 cluster. The parent Hubbard model has no such term, and parent_description prints J_perp_bare=0. The effective t-J model is therefore not the strong-coupling limit of the parent. The docstring advertises 1D and 2D use.
- Evidence: v4.py, 2x2x1, own dense Hubbard ED for 0, 1, 2 holes:
U=48: 0.842984 (own, equal to package Hubbard); t-J default 0.428323; with J_perp_bare=0: 0.837012
U=96: 1.005961; t-J default 0.454751; with J_perp_bare=0: 1.004599
Energy order -0.11 / -0.06 by default, 2.00 with J_perp_bare=0.
3x2x1 certify_limit: False by default, True with J_perp_bare=0. parent_description prints 'J_perp_bare=0'.
6x1x1, 2x1x2 and 2x1x3 pass.
- Impact: Default arguments on any single-layer cluster with ly=2. The certificate fails, but the stored model and pair binding are wrong by about a factor 2. The package's own tests and cross-check use n_layers=2 only.

### TJ-7: Three-site hopping on custom graphs without U_parent uses U_eff=10 from class defaults

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:431-433, reached from from_custom_graph :539
- Claim: As stated.
- Original description: With include_three_site=True and no U_parent, U_eff = 4t^2/J is computed from the scalar attributes, which from_custom_graph leaves at t=1, J=0.4. The result is always U_eff = 10, unrelated to the supplied bonds. The code has a refusal meant for the case where U_eff is not uniquely defined, but it never triggers because the defaults satisfy it.
- Evidence: v3.py, 5-site chain, 2 holes. Own reference is P T P - P T Q T P/U in Fock space:
t=1, J=0.25: graph U_eff 10, E -3.062526; lattice U_eff 16, -3.000058; own -3.000058
t=2, J=0.5: graph -6.474796; own -6.000117
t=400, J=120: graph -45444.87; lattice -1223.1440335; own -1223.1440335
Only t=1, J=0.4 agrees (-3.177451).
- Impact: Any custom graph with three-site terms and no U_parent, unless 4t^2/J = 10. The refusal written for this case never triggers. Passing U_parent avoids it.

### TJ-8: SpinModelSpec(J=0.0) or SpinModelSpec(U=...) silently becomes J=0.4 in to_tj_model

- Status: **confirmed**, wrong_result
- Location: src/equipoise/lab.py:1027-1035
- Claim: As stated. The class default is J=0.0, so the constructor cannot tell 'unset' from zero. An undocumented metadata key allow_zero_J=True is the only way to get J=0 through it.
- Original description: When a t-J spec is built with the constructor, 'explicit_keys' is not recorded, so J=0.0 is treated as 'not given' and replaced by 0.4. Likewise U=20 without J is ignored: J=0.4 instead of 4t^2/U=0.2, and U_eff is None or 10 instead of 20. SpinModelSpec.from_dict handles both correctly, so the same input gives two different models. The constructor is the form shown in the MCP help text.
- Evidence: v3.py, 2x2, 1 hole:
J=0.0: constructor J 0.4, E -2.143560; from_dict J 0.0, E -2.0; own J=0: -2.0
U=20: constructor J 0.4, U_eff None; from_dict J 0.2, U_eff 20
U=20 with three-site: constructor U_eff 10, E -2.277639; from_dict -2.000000
Two further constructor/from_dict differences are listed under 'missed'.
- Impact: J=0 (Nagaoka) and U-specified models built with SpinModelSpec(...) are solved at J=0.4. from_dict and TJLatticeModel are correct.

### TJ-9: compare_weak_and_strong_pairing builds its t-J reference without V and layer potentials

- Status: **confirmed**, wrong_result
- Location: src/equipoise/fluctuation_pairing.py:2995-3012
- Claim: As stated, including the trilayer offset (rung spin correlation 22 % too small against the t-J model with the offset). I rebuilt the model from the source, not through the full function call.
- Original description: The t-J model that is meant to be the strong-coupling partner of mh_ref_model copies t, t', t_perp, U and J_perp only. V_intra, V_perp, layer potentials and delta_eps_inner of the parent are dropped without notice, so the 'tj_ed' block is for a different Hamiltonian than the 'hubbard_ed' block beside it, although the docstring says 'identical Hamiltonian convention'.
- Evidence: v9.py, 2x1x2, U=12, t_perp=0.6, J_perp=0.3, V_intra=1, V_perp=1.5 (Hubbard / t-J as coded / t-J with V):
pair BA -0.06324 / -0.09765 / -0.06643
rung spin -0.09851 / -0.14647 / -0.09964
energy -1.937 / -2.608 / -1.960
I ran the trilayer case the auditor only read (v13.py, 2x1x3, delta_eps_inner=1):
rung spin -0.05544 / -0.04484 / -0.05757
in-plane spin -0.30198 / -0.28178 / -0.31181
The constructor call at :2995-3012 has no V_intra, parent V_perp or layer potentials.
- Impact: Only with include_tj=True (default False) and a parent that has V or layer potentials. The packaged cross-check and tests use neither.

### TJ-10: TJLatticeModel.to_spec loses site potentials, layer fields, J=0 and all custom exchange bonds

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:821-874 with lab.py:969-1068
- Claim: As stated.
- Original description: to_spec does not write site_potentials or layer_fields. For custom graphs it stores exchange and density bonds under metadata keys (custom_exchange_bonds, custom_density_bonds) that to_tj_model never reads. A model converted to a spec and back is a different Hamiltonian, with no error. J=0 comes back as 0.4 (same cause as TJ-8).
- Evidence: v5.py, own ED energy before / after to_spec().to_tj_model():
site potentials -1.521479 / -2.017925
layer fields -2.398066 / -1.758013
J=0 -1.618034 / -2.017925
custom graph (J=0.4) -2.017925 / -1.618034, exchange bonds 3 -> 0
same graph, J=2, half filling -4.732051 / 0.0
with a density bond -1.639853 / -1.618034
Plain, 2-leg ladder and bilayer (t_perp=0) cases round-trip.
- Impact: Using a TJLatticeModel with run_experiment needs this conversion. Custom graphs lose all exchange, so a half-filled one returns energy 0. No internal caller uses it.

### TJ-11: staggered_afm_structure_factor uses site-index parity on custom graphs

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:2813-2818 (_finalize_result_dict)
- Claim: As stated.
- Original description: The staggering sign is (-1)^(x+y+l) from site_coords. In custom mode site_coords returns x = site index, so the sign is just the parity of the index, even when site_positions are supplied. The returned value is then not S(pi,pi), and for triangular or kagome graphs it has no defined meaning. No flag is given.
- Evidence: v3.py, 3x2 at half filling, same bonds and positions: 'lattice 2.3424131932 graph 0.6718485340 recomputed (pi,pi) from graph 2.3424131932', same energy.
v8.py, 3x2, 2 holes: 0.658854 against 0.891401.
- Impact: The returned number is meaningless on custom graphs unless the site index alternates sublattices. spin_corr_matrix is correct, so it can be recomputed.

### TJ-12: Result key 'gap' is the spin gap even when a lower excitation was found

- Status: **partly confirmed**, documentation
- Location: src/equipoise/tj_model.py:2839
- Claim: 'gap' is E0(Sz=1)-E0(Sz=0) whenever that was computed. It overstates the lowest excitation when a singlet lies below the triplet. If the ground state itself has S >= 1 it is zero up to roundoff (possibly slightly negative) and smaller than the intra-sector gap. The claim that the intra-sector gap is never larger is false.
- Evidence: v5.py, 3x1x2, t_perp=0.3, J_perp=2, 2 holes: 'gap 1.336345 intra 0.929409 spin 1.336345'; own intra 0.929409, own spin 1.336345. For 4x1, 3x2 and 4x2 the two coincide.
Counter-example to 'never larger' (v10.py): 6-site ring, 2 holes, J=0.4 has a triplet ground state: gap -2.5e-14, intra 0.221969, own levels [0, 0.22197, 0.24982].
- Impact: Spin-gapped doped bilayers and ladders: 'gap' is about 1.4 times the true lowest excitation here. Both correct gaps are returned next to it.

### TJ-13: Misspelled or unsupported boundary and solver names are silently replaced

- Status: **partly confirmed**, robustness
- Location: src/equipoise/tj_model.py:401-402 and :2985-3010
- Claim: True for the direct TJLatticeModel constructor and for the solver argument of compute_tj_pair_binding. SpinModelSpec validates the boundary names, so specs, run_experiment and MCP dictionaries are not affected by the boundary part.
- Evidence: v5.py, 4x3 TJLatticeModel, bond counts: periodic 24; ring 20 (y open); cylinder 21 (x open); peridoic, twisted, antiperiodic, apbc all open, 17.
compute_tj_pair_binding: 'exact', 'lanczos', 'foo' all return method 'mps'.
The spec route refuses: SpinModelSpec(bc_x='cylinder' | 'peridoic' | 'twisted') -> "ValueError bc_x and bc_y must be 'periodic' or 'open'".
- Impact: Python users of TJLatticeModel only. The result dict shows the boundary and method actually used.

### TJ-14: No convergence flag or truncation error in DMRG; energy_variance is 0.0 when not computed

- Status: **confirmed**, robustness
- Location: src/equipoise/tj_model.py:2559, 2223-2320; cpp/tj_eigen.hpp (run_real_fsa_dmrg_impl)
- Claim: As stated. The variance is a reliable indicator when computed, and default runs are good.
- Original description: run_dmrg returns no 'converged' key and no discarded weight; the variance is the only quality indicator. With compute_variance=False it is returned as 0.0, the value of an exact eigenstate. compute_tj_pair_binding turns the energies into an is_bound_pair verdict with a fixed -1e-8 threshold and does not use the variances. This is the 'not computed returned as 0.0' pattern from the previous stage.
- Evidence: v5.py, 5-site chain, chi 3: compute_variance=True gives 0.0199099, False gives 0.0, with an energy error of 0.0305. No key contains conv, trunc or discard.
Default settings against ED (v9.py): 8-site chains and 4x2, dE 5e-13 to 4e-7; 2x2x2 with J_perp=2, t_perp=0.1: dE 7.3e-4, var 7.4e-3, N correct.
Long chains at J=0 against free holes: 40 sites, dE -2.5e-12; 64 sites, 8 holes, chi 24: dE 3.2e-7, var 6.7e-7.
- Impact: A hazard only with compute_variance=False or when the variance is not read. compute_tj_pair_binding always computes it but never uses it in the verdict.

### TJ-15: Hubbard and t-J use different t' bonds on 4-site rings and on bilayers with ly=1

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:668-690 (intralayer_nnn_bonds) against fermion.py:502-520 and multilayer_hubbard.py:437-460
- Claim: As stated, plus the 3-site periodic chain. On the 4-ring the doubled bond reproduces -2t'cos(2k), so either count is a convention; the defect is that the two models are paired as parent and effective. On the 3-ring the Hubbard side breaks translation symmetry.
- Original description: On a 4-site periodic chain hubbard_1d counts each range-2 bond twice, while TJLatticeModel keeps one. For ly=1 with n_layers>=2 TJLatticeModel puts t' on range-2 bonds along x, while MultilayerHubbardModel has no t' bonds there at all. hubbard_to_tj and compare_hubbard_and_tj_strong_coupling pair these models, so the parent and effective Hamiltonians differ. Separately, a chain laid along y (lx=1) ignores t' entirely.
- Evidence: v4.py/v9.py, t'=-0.3, U=200, 400, error per site:
4-ring 6.50e-2, 6.41e-2 (order 0.02)
3x1x2 periodic 1.87e-1, 1.83e-1 (order 0.03)
Own Hubbard 4-ring at U=100: t' once -0.641221, twice -0.574625; package Hubbard -0.574625, t-J -0.641355.
The 2x2, 2x2x2, 2x1x2 and 2x1x3 clusters give order 2.0 with t'.
New case (v14.py): 3-site ring, hubbard_1d has one range-2 bond [(0,2)], t-J all three; error 0.1355 per site, order -0.001.
TJLatticeModel(1,4,1,t_prime=-.3) has no t' bond.
- Impact: Only t' != 0 on 3- or 4-site rings and on ly=1 multilayers with lx >= 3. certify_limit fails there and points to the wrong cause.

### TJ-16: estimate_resources understates t-J ED memory about 13 times; Python ED overflows at 32 sites

- Status: **confirmed**, robustness
- Location: src/equipoise/lab.py:3657-3661; cpp/tj_eigen.hpp (V_mat dim x 200); src/equipoise/tj_model.py _gosper_bitmasks (int32)
- Claim: As stated. The memory actually touched follows the iteration count (about 90-110), so roughly 10 GB rather than 19 GB is typical at the limit.
- Original description: The Lanczos solver keeps every Krylov vector (up to 200) for full reorthogonalisation, but the memory estimate assumes 10 vectors. At the allowed limit of 12,000,000 states the basis can reach 19 GB against an estimate of about 0.9 GB, while the solver is reported as eligible. Separately, the pure-Python path raises a bare OverflowError from 32 sites, because occupation masks are int32; the C++ path refuses with a clear message.
- Evidence: v11.py, 4x2x2, 2 holes, dim 411840, ground state only: 91 iterations, peak RSS 64 -> 432 MiB (+368 MiB) against 'estimated_memory_mib': 31.421, so about 12 times more. V_mat is allocated as dim x min(max_iter, dim), max_iter 200; 12e6 x 200 x 8 bytes = 19.2 GB is an upper bound I did not run.
v5.py: 31 sites correct in both backends; 32 and 40 sites: Python 'OverflowError Python integer 2147483648 out of bounds for int32', C++ a clear ValueError.
That ED run took 9.0 s of CPU time; the documents say '< 1 s' and estimate_resources says 0.764 s.
- Impact: Sectors of several million states can exhaust 16 GB although they are reported as eligible. 4x4 and 4x2x2 are fine. The 32-site case needs a nearly empty chain without the C++ extension.

### TT-1: Purification with the default chi_max=32 is badly truncated on 4 to 6 sites; its error arrays are exactly 0.0 and nothing flags it

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:3480 (chi_max=32 default), :3450-3465 (z_err = zeros)
- Claim: With the default chi_max=32, method='purification' is badly truncated below about 12 K (t=1 meV) already on 4 and 6 sites. It returns *_err arrays of exactly 0.0 and no convergence or truncation flag. The only hint is max_bond_dims_used equal to chi_max. On 6 sites the error is of the size of an ideal rank-32 cut; on 2x2 it is about twice that.
- Evidence: Own dense Fock-space ED (kron, JW string to the right; matches exact_gibbs to 6 digits). v1_auto.py, all defaults:
`2 3 nh 2 hx 0.2 | purification canonical_n cpp20_kamestm chi [32 32 32 32]`
`u [-0.63152 -0.57235 -0.46266 -0.27255] err [0. 0. 0. 0.] | ref [-0.6714 -0.6072 -0.48608 -0.27682]`
`cv [8.17107 3.62865 1.98255 0.62701] err [0. 0. 0. 0.] | ref [2.16024 2.01564 1.78848 0.63789]`
`par [0.00657 0.00295 0.00052 -0.00022] | ref [0.01036 0.00525 0.00149 0.00008]`
Even 4 sites fail: `2 2 nh 1 hx 0.1 | cv [1.61862 1.20139 ...] | ref [0.75741 1.09488 ...]`. chi_zz at 3 K: code 0.083519 at chi=32, 0.074394 at chi=64, reference 0.0743960.
Caveat to 'true truncation': on 2x2 at 3 K the best rank-32 cut of the exact TFD gives u=-0.51786, the code -0.51368, exact -0.52165. There the code is about twice as far off as plain SVD truncation.
- Impact: Reached by default when hx != 0 or the sector exceeds the ED limit, and by explicit method='purification'. C is wrong by a factor 3.8 (6 sites) or 2.1 (4 sites) at 3 K, chi_zz by 12 % and pairing by up to 40 %. At 30 K the energy is good to 2 %. Raising chi_max cures it.

### TT-2: compare_finite_t_solvers and run_purification_thermodynamics ignore n_holes/n_elec of a t-J spec and return the grand-canonical mu=0 state without saying so

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cross_check.py:621-650 and :749-778 (ensemble='grand_canonical'); src/equipoise/purification.py:2332 with tj_model.py:1112; recommended in lab.py:2906
- Claim: As stated. The returned numbers are the correct grand-canonical averages at spec.mu (0 by default). The defect is that n_holes, n_elec, n_up and n_down of the spec are ignored silently, and neither result names the ensemble or density.
- Original description: Both entry points accept a `tj_lattice` spec with a stated filling but always sum over all particle numbers at `spec.mu` (0 by default). The density then follows from t and J, not from the requested doping. Neither report names the ensemble, and `PurificationResult` has no density field, so the user cannot notice. All solvers in the comparison share the substitution, so the verdict is still 'consistent'. `run_tj_thermodynamics` itself defaults to `canonical_n` and gives different numbers for the same spec. The grand-canonical choice is only mentioned in the docstring of `to_extracted_purification_hamiltonian`.
- Evidence: v4_gc.py, 4-site open chain, T=[8,25] K, default solver list:
`nh 0 solvers ['sector_exact','purification'] ... sector_exact [-0.39648 -0.18378], purification [-0.39622 -0.18378]`, `all_consistent: True`, `GC n [0.62369 0.66602]`, `canonical u [-0.11117 -0.0859] cv [0.46082 0.04367]`
`nh 2 ... sector_exact [-0.39648 -0.18378]`, `canonical u [-0.48426 -0.23117]`
The report dict contains none of 'grand', 'ensemble', 'density'. PurificationResult has no such field.
Own ED: GC mu=0 u=-0.39648, n=0.62369; N=4 u=-0.11117; N=2 u=-0.48426.
'grand' does not occur in purification.py or lab.py. lab.py:2906 recommends run_purification_thermodynamics for t-J at T>0.
- Impact: Realistic. A user who sets a doping and follows the package's recommendation gets the same numbers for every doping. For the undoped chain at 8 K the density is 0.62, the energy is 3.6 times and C 5.4 times too large.

### TT-3: In a transverse field hx the 'Wick-subtracted' pair correlations omit the spin-flip one-particle density matrix, so the connected part is wrong

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:3424-3435 (_eval_conn_quad), with _gu/_gd registered at :3356-3385
- Claim: As stated. The subtraction at tj_model.py:3424-3435 is correct only for hx=0. For hx != 0 it lacks the contractions with <c+_up c_dn>, so the 'connected' value is not SU(2) invariant.
- Original description: The subtraction uses only <c+_up c_up> and <c+_dn c_dn>. With hx != 0, Sz is not conserved, <c+_up c_dn> is nonzero, and four further contractions are needed. The t-J model is SU(2) symmetric and the operator is a singlet, so rotating the field from z to x must leave the connected correlation unchanged. The code gives different values. Purification is the only method that accepts hx, and `auto` selects it. Raw 4-point values and Jordan-Wigner signs are correct.
- Evidence: Own ED with all number-conserving contractions, 2x2, 1 hole, T=[3,8] K, chi_max=64 (v5_wick.py):
`h 0.1 purification code x [-0.014174 -0.011619] code z [-0.013315 -0.01153] | mine full-Wick x [-0.013315 -0.01153] z [-0.013315 -0.01153] spin-diagonal Wick x [-0.014174 -0.01162]`
`h 0.2 code x [-0.014945 -0.011709] | mine full-Wick x [-0.011676 -0.011351]`
`h 1.0 code x [-0.028496 -0.014376] | mine full-Wick x [-0.000698 -0.007123]`
Dropping the spin-flip contractions in my reference reproduces the code to 1e-6. The raw 4-point values, signs and energies are therefore right, and only the subtraction is incomplete.
- Impact: Only for hx != 0, where purification is the only allowed method. The error at 3 K is 1.6 % at h=0.05t, 6 % at 0.1t, 28 % at 0.2t and a factor 40 at h=t. At laboratory fields with cuprate t it is negligible.

### TT-4: Dynamical response uses one arbitrary vector of a degenerate ground state: spectra depend on the seed and break the lattice symmetry, with no warning

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tj_model.py:4157-4161 (num_eigs=1, no degeneracy test)
- Claim: As stated. Each returned spectrum is the exact response of one valid ground state. It is not the T->0 response (multiplet average), and for degenerate sectors with dim > 64 it depends on the RNG seed. Non-degenerate sectors are correct.
- Original description: `compute_tj_dynamical_response` takes a single Lanczos (or, for dim <= 64, LAPACK) vector as |Psi_0>. Doped square clusters often have an orbitally degenerate ground state. The T->0 response is then the average over the multiplet. The code returns the response of a random combination, so equivalent momenta differ, and for dim > 64 the result changes with `seed`. The ground-state gap is not computed and the output has no degeneracy key. Plain +-k pairs on rings are safe, because a real vector mixes them with equal weight.
- Evidence: v3_dyn.py. 2x2, 1 hole, own ED: `E0 [-2.1436 -2.1436 -2. -1.6]`. Average over the 2 states at (pi,0),(0,pi): n_up(k) [0.5642 0.5642], S^zz [0.2196 0.2196]. Code: `n(k) [0.7021 0.4263] S [0.1132 0.326] peak [1.4485 4.3936]`, same for seeds 42 and 1 (dense path).
3x3 torus, (2,1) electrons, dim 252, `lowest [-7.7435 x4, -6. -6.]`:
`seed 42 Szz [0.0784 0.0933] n_up [0.3422 0.1841]`
`seed 1 Szz [0.066 0.1016] n_up [0.4523 0.074]`
`seed 2 Szz [0.085 0.0875] n_up [0.2763 0.2501]`
Control: 3x3 (4,4), non-degenerate, gives [0.1159 0.1159] and [0.5311 0.5311] for all seeds. No output key mentions degeneracy or gap.
- Impact: Limited to orbitally degenerate sectors such as one hole on a plaquette or open-shell small tori. There, symmetry-equivalent momenta differ by a factor 3 (up to 6 in n(k)), with no warning.

### TT-5: run_finite_t_spin_dynamics treats t-J ladders, planes and bilayers as a 1D chain in site-index order; passing a TJLatticeModel crashes although its docstring promises support

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:101-184 (_extract_lattice_geometry falls through to '1D chains'); promise in src/equipoise/tj_model.py:1127
- Claim: t-J ladders, planes and bilayers are treated as a chain in site-index order. For 6 or more sites this happens silently with default arguments. For 5 or fewer sites the default method raises a refusal instead. Passing a TJLatticeModel directly crashes with AttributeError although tj_model.py:1127 promises the hook.
- Evidence: v6_dyn.py: `{'l1': 4, 'l2': 3, 'bc_x': 'periodic'} true pos [[0,0,0],[0,1,0],[0,2,0],[1,0,0],...] | dyn pos [0. 1. 2. 3. 4.] q shape (12, 1) src (0,)`
`TJLatticeModel EXC AttributeError 'TJLatticeModel' object has no attribute 'is_spin1'`
`2x2 2D q EXC ValueError matmul: Input operand 1 has a mismatch...`
v14_ladder.py, 3x2 ladder with periodic x, all-default method: `barthel_tfd src (0,) q [0. 1.0472 2.0944 3.1416 -2.0944 -1.0472]`, static C_zz `[0.5889 0.6708 0.6812 0.6643 0.6812 0.6708]`. Own ED at the true momenta (0,0),(0,pi),(2pi/3,0),(2pi/3,pi): 0.5781, 0.6248, 0.6615, 0.7097.
Correction: method='auto' on clusters with 3^N <= 256 raises ValueError. The auditor's '2x2 default call' passed method='barthel_tfd'.
- Impact: Every finite-T S(q,w) of a doped ladder, plane or bilayer has meaningless q labels at most momenta. Site-resolved correlations and chains are right (3-site chain agrees with own ED to 5 digits).

### TT-6: The canonical t-J pairing check floors its signal at 0.05, 11 times the largest real signal, and passes with the perpendicular pairing set to zero

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:3568 (tj_pair_scale = worst(0.05, ...)), :3581; tests/test_purification_2d_and_tj.py:212-213 (atol=3e-3)
- Claim: As stated. The check still fails when the parallel pairing vanishes, so it is weak rather than void. For the perpendicular pairing it cannot detect zero or a weakly reversed sign.
- Original description: The check `canonical_tj_purification_pairing_vs_exact_sector` states a tolerance of 5 % of the signal. Because of the 0.05 floor, the tolerance is 2.5e-3 in absolute terms, while the exact correlations are at most 4.5e-3 (parallel) and 2.0e-3 (perpendicular). The real tolerance is 56 % of the largest value and 126 % of the perpendicular one. The recorded `tolerance_to_signal` of 0.05 and `weak: false` are therefore wrong. The unit test has the same weakness: atol=3e-3 against an exact perpendicular signal of at most 2.27e-3.
- Evidence: Exact signals: `par [0.00449 0.00071] perp [0.00198 0.00035]` (suite); `par [0.00593 0.00138 0.00028] perp [0.00227 0.00063 0.00014]` (unit test, atol 3e-3).
Own mutation of `_suite_purification_2d_rcm_and_tj` (v16_suite.py):
`par x 1 perp x 0 -> suite passed True measured 1.978e-03 tol 2.500e-03 scale 0.05 weak False`
`par x 1 perp x -0.2 -> suite passed True measured 2.374e-03`
`par x 0.5 perp x 0 -> suite passed True measured 2.243e-03`
`par x 0 perp x 0 -> suite passed False measured 4.485e-03`
docs/verification_policy.md calls a check weak when its tolerance exceeds 0.1 x the signal. The real ratio is 0.56, and the 0.05 floor hides it. The stored measured error 8.4e-4 is 19 % of the largest real signal, not 1.7 %.
- Impact: The verification map reports the 4-point t-J pairing from purification as a strong 5 % check. In truth it is a 56 % check on the parallel part and no check on the perpendicular part, which separates d-wave from s-wave.

### TT-7: cTPQ pair correlations are returned without error bars although their sampling noise is comparable to the signal

- Status: **confirmed**, robustness
- Location: src/equipoise/tj_model.py:4083-4090 (jackknife discards the three pair outputs), :3020 (no pair error field)
- Claim: cTPQ pair correlations are unbiased within the statistics tested but carry no error bar, although the jackknife already computes them. On 6 sites the noise is 6 to 20 % of the signal at 6 K and exceeds it at 15 K.
- Evidence: v8_tpq.py, 3x2, 2 holes, method='ctpq', default n_samples=8, 12 seeds, T=[6,15] K:
`exact par [0.00556 0.00086] perp [0.00328 0.00064]`
mean par [0.00565 0.00090], std over seeds [0.00032 0.00081]; mean perp [0.00286 0.00032], std [0.00067 0.00111].
At 15 K one run therefore scatters by 94 % (parallel) and 170 % (perpendicular) of the signal. The result has no pair error field (`['pair_intralayer_parallel_conn','pair_intralayer_perp_conn','pair_interlayer_rung_conn']`).
The energy error bar is right: std [0.00182 0.00603] against mean bar [0.0019 0.00529]. tj_model.py:4086 discards the three jackknife pair outputs.
- Impact: 'auto' selects ctpq once a sector exceeds 1600 states, for example 9 sites with 3 holes. A user cannot tell that the pair signal, or its sign, is unresolved at intermediate and high T.

### TT-8: Quantities that were not computed or do not exist on the cluster are returned as 0.0; a NaN temperature gives finite numbers

- Status: **confirmed**, robustness
- Location: src/equipoise/tj_model.py:3318-3319, :3406-3409, :3696-3703, :4061; temperature check :3525
- Claim: As stated. Skipped or non-existent pair channels are returned as 0.0, exact_gibbs ignores compute_pairing, and NaN passes the temperature check at tj_model.py:3525.
- Original description: With `compute_pairing=False` the purification result contains pair arrays of 0.0 instead of None or NaN; `exact_gibbs` ignores the option and computes them. Rung pairing on a single layer and x-y pairing on a chain do not exist, but are reported as 0.0 by all methods. The test `temps <= 0` lets NaN through. Purification then returns the energy of another temperature for it, and `exact_gibbs` returns entropy 0.0 through `max(0.0, nan)`.
- Evidence: v2_misc.py, 4-site chain, 1 hole, 8 K:
`TT8 exact_gibbs False par [-0.000726] perp [0.] rung [0.]` (compute_pairing=False ignored)
`TT8 purification True par [-0.000727] perp [0.] rung [0.]`
`TT8 purification False par [0.] perp [0.] rung [0.]`
T=[nan, 20]: `NaN exact_gibbs [nan -0.236433] [0. 6.752251] ...`; `NaN purification [-0.236427 -0.236427] [nan 6.751979] [nan 0.760048]`.
The NaN row of purification gets the finite energy of the 20 K row, and exact_gibbs returns entropy 0.0 for it.
- Impact: 0.0 for a skipped or non-existent channel can be read as 'no pairing'. The NaN case is contrived, and most of its other outputs are NaN.

### TT-9: With mu != 0, 'internal_energy' is <H - mu N> and 'free_energy' is the grand potential; neither is documented

- Status: **confirmed**, documentation
- Location: src/equipoise/tj_model.py:466 (eps_site includes -mu), :3020-3045, :3503-3516
- Claim: As stated. The model Hamiltonian includes -mu N, so 'internal energy' is <H - mu N>/N and 'free energy' is Omega/N in the grand-canonical ensemble. Only analyze_model's conventions text hints at this.
- Original description: mu is folded into the site potentials, so every energy includes -mu N. In the grand-canonical ensemble `internal_energy_per_site_meV` is <H - mu N>/N and `free_energy_per_site_meV` is Omega/N, not F/N. In the canonical ensembles the same mu shifts both by -mu n, although mu has no physical effect there. The result fields, docstring and module docstring use the usual names without saying so. S, C, chi and density are consistent and correct.
- Evidence: v2_misc.py against own ED, 4-site chain, J=0.4, T=10 K:
`GC mu=1.5 code u [-1.52955] mine <H-muN>/N -1.52955 <H>/N -0.214324 code f [-2.307332] mine Omega/N -2.307332 F/N -0.992106 n [0.876817]`
`canonical mu 0 [-0.349325]`, `canonical mu 1.5 [-1.474325]`
The difference in the canonical case is exactly mu*n = 1.5 x 0.75. Mitigation: the `conventions` text of analyze_model (lab.py) lists `- mu sum_i n_i` as part of H. The docstrings and field names of run_tj_thermodynamics and TJThermodynamicsResult say nothing.
- Impact: Matters when comparing u(T) or F(T) between ensembles or with other codes at mu != 0. S, C, chi and density are unaffected. The user can convert with the returned density.

### TT-10: Momenta not allowed by the periodic cluster are accepted silently, and 'mean_*_weight_per_site' is only the mean over whatever q list was passed

- Status: **confirmed**, robustness
- Location: src/equipoise/tj_model.py:4234 (phases), :4413-4431; docstring :4131-4133
- Claim: As stated. On allowed momenta and complete meshes the function is exact. The 'per site' means are only averages over the supplied q list, and the sum rule is not checked, although the docstring says it is certified.
- Original description: On a periodic cluster exp(-iqr) is not single valued for q outside 2pi m/L, so the response depends on where the ring is cut. There is no check or note. `mean_removal_weight_per_site` and `mean_addition_weight_per_site` equal the sum rules 1-x and 2x only for the complete q mesh. The docstring says the function 'certifies' the rules, but it returns the numbers side by side without a comparison or flag.
- Evidence: v2_misc.py, 6-site ring, 2 holes, k = 0 to pi in 13 steps:
`n(k) path [1.313477 1.208136 1.012452 0.918 0.923953 0.856992 0.638201 0.406199 0.323983 0.358402 0.349348 0.252272 0.190652]`
It is non-monotonic; the allowed momenta give 1.313477, 0.923953, 0.323983, 0.190652.
Complete mesh: `mean_removal 0.666666666666667, mean_addition 0.666666666666667` (exact).
4-site chain, 1 electron, k=0.3: `'mean_removal_weight_per_site': 0.86394, 'mean_addition_weight_per_site': 0.88606, 'expected_mott_removal_weight_1_minus_x': 0.25, 'expected_mott_addition_weight_2x': 1.5`. No flag is returned.
- Impact: ARPES-like paths on small rings show an artefact of a few percent. A short k list gives an apparent violation of the sum rule. No wrong value occurs for commensurate input.

### TT-11: cross_verification_matrix.md states < 1e-3 for the purification_2d suite; the package's own record has 1.07e-2

- Status: **partly confirmed**, documentation
- Location: docs/cross_verification_matrix.md:30 against docs/verification_map.json (items[21], tj_u_err_meV)
- Claim: The hand-written entry '< 1e-3' is out of date for the t-J part: the current record is 1.07e-2 meV per site, 1.9 % of the signal, at chi_max=56. The document states that this column is not regenerated and refers readers to the generated map, which is correct.
- Evidence: docs/cross_verification_matrix.md:30 ends with `| $< 10^{-3}$ |`. docs/verification_map.json items[21]: `measured_discrepancy 0.010720953149562229, tolerance 0.015`, `spin_2d_u_err_meV 3.478611811297272e-05`, `tj_u_err_meV 0.010720953149562229`.
The auditor did not mention that line 3 of the same document warns: 'The discrepancy column was recorded by hand when each row was written; its units differ from row to row and it is not regenerated.' Line 5 points to the generated verification map for current values, and README.md:151 shows the correct 0.71 ratio.
- Impact: Low. A reader of this table alone would overestimate the accuracy of t-J purification by a factor 11. The declared primary source shows the right number.

### Found by the verifier of RM (one agent, not cross-checked)

Four further defects, each reproduced with my own scripts in .
M1 (wrong_result, high). free_majorana at T=0 on tori with more than 10 cells uses a parity-forbidden state on many sizes. rixs_raman.py:772-803 takes the vortex-free twist sector with the lowest -sum(eps) and never checks fermion parity, although the docstring calls the result exact and kitaev.py `physical_ground_state_energy` does it correctly. The returned ground energy then lies below the true one.
- v2c.py, own parity sign (equal to the package's) and all 2^17 flux sectors, isotropic K=-4, 4x4 torus: `physical E0 all fluxes -25.128174 unprojected min -25.416408`. compute_magnetic_raman(method='free_majorana') returns E0 -25.416408.
- v2b.py and v17.py, eta 0.25, package vs lowest allowed vortex-free states, max|dI|/max: 4x4 1.16 (inel 7.200 vs 6.824), 8x8 1.00, 10x10 0.88, 14x14 0.67, 16x16 0.59 (P=512). K=(-2.8,-3.2,-5.2) on 4x3: E0 -18.673179 vs -18.536370, dI/max 1.00. (Note added after a cross-check: -18.536370 is the lowest allowed vortex-free state. The ground state of this torus contains vortices and has -18.622902, from an enumeration of all flux sectors. Check RR-6 uses the latter value.)
- Affected L x L for L=4..11: K=-4: 4,7,8,10,11; K=+4: 4,5,8,9,10; K=(2.8,3.2,5.2): 5,6,7,9,11.
- The published 12x12 K=-4 data use an allowed sector (parity +1) and are not affected. For 10 cells or fewer the parity-projected route agrees with my full ED for 9 coupling sets on 2x2, including the phase boundary (-2,-2,-4), zero-mode cases (-4,-4,0) and mixed signs, to 1e-14.
- The only hint is audit `cotree_parity_projected: False`.
M2 (wrong_result, high at low T). chi'' at negative frequency is wrong by many orders of magnitude at finite T. rixs_raman.py:849-850 and :1369-1370 multiply the already broadened intensity by (1-exp(-w/kT)), so the Lorentzian tail is multiplied by exp(|w|/kT). The default finite-T grid starts at negative frequency, so a default call shows it.
- v9.py, 2x2 Kitaev (-2.8,-3.2,-5.2): `default grid T=2 K: max chi 3.814, min chi -42700108.1 at -4.2`.
- Grid -8..8: minimum chi'' is -6.1e4 at 5 K, -8.7e16 at 2 K, -1.65e214 at 0.1 K, against maxima of 1.85, 3.77 and 6.38. At 20 K the antisymmetry error is 9 %. Both exact_lehmann and free_majorana do this.
- At T=0 chi''(w<0) is minus the tail (-0.003) instead of -chi''(|w|) (-6.38).
- Fix: apply the factor per pole, or use I(w)-I(-w). The kms_pole audit reports about 1e-17 and does not see it. No test looks at chi''.
M3 (robustness, medium). exact_lanczos_ed returns an unconverged line shape for 10<=P<=18 with the default n_krylov=140 and no flag. v15.py, xx, J=-0.4 K=-4 Gamma=0.8, 140 vs 600 vectors: 4x2 torus (P=16) dI/max 0.069 at the default eta 0.15 and 0.65 at eta 0.05; 3x2 torus (P=12) 0.018 and 0.33. E0 and total weight are converged; only the resolved line shape is not. The number of recursion steps must grow like bandwidth/eta. I did not finish this test for the published square16 curves.
M4 (wrong_result, inherited from lab.py:2341-2344 and 2357-2360). For heisenberg_xyz_chain and hyperhoneycomb_3d the Zeeman term ignores g_ab, g_c and mu_b, although SpinModelSpec documents -mu_B B.(g S). v14.py, 6-site XXZ ring, Bx=1: E0 -3.5753573839 and inel 0.0575848 for g=1, for g=2 and for mu_b=0.0578838. The hyperhoneycomb case is by code reading only.
Minor: explicit e_in/e_out are labelled with the default channel (e_in=e_out=x returns channel_label 'xy'). A single-frequency grid crashes in np.gradient. A periodic 2-site chain has 1 bond in H but 2 in R (elastic 2.25 instead of 0.5625; contrived).
Checked and correct against my own references:
- Honeycomb NN operator, H and spectrum (J-K-Gamma 2x2, isotropic and anisotropic Kitaev) to 1e-13; Python and C++ backends agree wherever both were run.
- exact_lehmann at 3, 10 and 40 K to 2e-11, including the elastic line; averaging over degenerate ground states for P<=9 (triangular 3x3, degeneracy 4).
- Square J1-J2 3x3 in xx and xy; A1g vanishes; unit-cell graph bond directions.
- Fixed-sector Majorana weights, 12 J_K band edge and I_xx = I_xy on C3-symmetric tori; hyperhoneycomb xx and xy.

### Found by the verifier of RX (one agent, not cross-checked)

All scripts are in .
NEW DEFECTS
M1 (wrong_result): method="auto" switches from Kramers-Heisenberg to UCL at P=13 whatever Gamma is, and the audit flag is a constant.
- Location: rixs_raman.py:1931-1938 and :2205 ("ucl_asymptotic_regime": True is hard-coded). KH itself runs up to P=14.
- Evidence, m4.py, Heisenberg ring J=2, parallel polarisation, G^2 * SC area:
  - Gamma/J=0.6: P=12 auto (KH) 0.0214; P=14 auto (ucl_ed) 0.6718 with 'ucl_asymptotic_regime': True; P=14 KH 0.0251. This is a factor of 27.
  - Gamma/J=2: P=14 auto 0.0605, KH 0.0276. This is a factor of 2.2.
- Impact: a user who goes from 12 to 14 sites sees the bimagnon intensity jump by a factor of 2 to 27, and the audit says the asymptotic regime holds. It also hits realistic Cu L3 values (Gamma/J about 2).
- Fix: use KH up to P=14 in auto, and compute the flag from ||V_c||/|z|.
M2 (wrong_result): ucl_camps_chebyshev drops the chiral cross term of the spin-conserving channel, so it always returns I(q) = I(-q).
- Location: rixs_raman.py:2134-2184 adds I[V_cos] + I[V_sin]. The source comment at 2079-2083 admits a missing "chiral cross-term". Neither the docstring, the audit nor the docs mention it. ucl_ed passes both operators together and is correct.
- Evidence, m3.py and m1.py, ring P=6, J=1, q = +pi/3, -pi/3, SC*G^4:
  - DMz=0.5, B=(0.8,0,0.3): exact 0.3179, 0.5063; package 0.4121, 0.4121 (ratio 1.30, 0.81).
  - DMz=0.2, B=(1,0,0.5): exact 0.4119, 0.5754; package 0.4937, 0.4937.
  - Control without DM: ratio 1.000. DM with B perpendicular to D: ratio 1.000.
- Impact: up to 30% error, and the q/-q asymmetry is lost, for magnets without inversion symmetry in a field with a component along D. The spin-flip channel is correct.
M3 (extension of RX-4): for 10 <= P <= 18 the spin-conserving channel of ucl_ed also uses one random ground state, so it depends on the seed. Majumdar-Ghosh ring P=10, q=0.8pi: own average 0.04128; seeds 42, 1, 2 give 0.05391, 0.04183, 0.03689 (v3b.py).
M4 (crash, minor): UCL methods crash for a single energy loss. omega_loss_meV=[1.0] with method="ucl_ed" raises "ValueError: Shape of array too small to calculate a numerical gradient" from mps_dynamics.py:1219 (np.gradient). kramers_heisenberg accepts the same input. This affects constant-energy momentum scans.
M5 (verification gap): the only KH/UCL comparison uses q=0 and q=pi, where q and -q are equivalent. A wrong sign of q in one route passes (v9.py: 'q -> -q ... True'), although the test model has DM and a field. The SC channel of the README Kitaev model (2x2) is exactly zero in both routes and in my ED, so a comparison on that model tests nothing in the SC channel. Use a generic q on a chiral ring and one 2D family.
CHECKED AND CORRECT (reference: my own dense ED with an independent operator construction, own.py)
- Kramers-Heisenberg, Python backend and C++ backend with P <= 9 and Gamma/J >= 0.25: SC, NSC, total and elastic agree to 1e-11 or better. Tested on the Heisenberg ring, Kitaev 2x2, triangular 2x3, JKGamma with and without field, breathing kagome, breathing pyrochlore and square 2x4, with detuning and with complex polarisation.
- XAS: equals 1.25 * (-1/pi) Im<0|G|0> for the default weights. At P=12, Gamma/J=1, it agrees with my Sz=0 sector resolvent to 7e-13. The prefactor w0^2 + w_sf^2/4 is a polarisation-independent convention, so there is no dichroism in a magnetised state. This is not documented.
- UCL prefactors: 1/z for S_q and 1/z^2 for V_c(q). Deviations from KH fall as 1/Gamma^2 for each channel.
- Sum of the extracted bond terms equals the Hamiltonian for kagome, triangular, Shastry-Sutherland, JKGammaJ3, hyperhoneycomb and the DM chain (difference 0.0).
- Honeycomb positions agree with the bond vectors modulo the cluster, so the B-site defect of sse_qmc.py is not present in rixs_raman.py.
- energy_unit='K' agrees with meV input to 7e-8 (precision of the conversion constant I used).
- Published RIXS data (docs/spectroscopy_arpes_rixs_results.json, tab2): all 54 KH and UCL curve sets, the resonant map and the XAS agree with my ED to the rounding of 5e-6. No published RIXS number needs a change.
- Published S(q,omega) at Gamma, h=0: L1 difference 2.5% from my exact 2^24 statevector result.
NOT TESTED
- Exact reference curves for h111 = 0.15 and 0.45 at P=24.
- The tdvp2 route.
- Thread-count dependence.

### Found by the verifier of MD (one agent, not cross-checked)

Scripts and logs are in .
NEW FINDINGS
1. (wrong_result) The tdvp2 default eta has a floor in absolute units. mps_dynamics.py:1462-1463: t_tot = max(0.5, times[-1]), eta = 2.4/t_tot. For t_max below 0.5 meV^-1 the window no longer decays inside the simulated time, so the correlator is cut off abruptly. This is what a user with large J gets after scaling dt and t_max to cure MD-11.
p3.py, 6-site chain, dt=0.08/J, t_max=10/J: "J=130.0 eta arg None used 4.800 (2.4/t_max=31.20) err/peak vs own window 0.710 ... min/max -0.212". With eta=31.2 given explicitly: "err/peak ... 0.018". J=1 and J=10 are correct.
2. (robustness) A user eta that is small against 1/t_max is accepted and gives ringing. p2.py, 8-site chain, default t_max=10: "eta 0.1: ... min/max -0.184 err/peak 0.314 peak code 4.553 exact 6.634 sum audit 0.001"; "eta 0.05: min/max -0.249 err/peak 0.612 peak code 5.101 exact 13.163". The audit repeats eta=0.05 as if it had been reached. Only positivity_min_diagonal_value turns negative; there is no warning.
3. (wrong_result) tdvp2 with a vacancy at the source site returns an all-zero spectrum. p1.py, triangular_2d 3x3 open, vacancy_sites=(4,): "auto [4] [0. 0.]", "center [4] [0. 0.]", "all ... [0. 0.3001]" for q=(0,0),(1,0). Nothing is flagged. The combination (vacancy in the central site, default sources) is specific but documented as supported.
4. (robustness) The quality of the ground state is not reported. Neither the result nor the audit has a variance, a convergence flag or the ground-state truncation weight. m1_gs.py, all ground-state options at default, P=16, own Lanczos with residual below 1e-11:
- square 4x4 torus J2=0.5: "E0 exact -8.457923 code -8.422509 rel err 4.2e-03; S(q) exact [2.5624] code [2.639]".
- honeycomb J-K-Gamma-J3 torus: "rel err 5.7e-03; S(q) exact [0.5004] code [0.4943]".
- square 4x4 open: rel err 2.3e-4.
The doubling audit reads 1e-4 to 4e-4 in these runs, so a user sees good audit values while S(q) at (pi,pi) is off by 3 %. Larger 2D clusters at the same chi_gs should be worse (not tested).
5. (wrong_result, origin in lab.py build_pauli_hamiltonian, lines 2341-2344 and 2359-2362, inherited here) heisenberg_xyz_chain and hyperhoneycomb_3d ignore g_ab, g_c and mu_b in the Zeeman term, although SpinModelSpec documents '-mu_B B . (g S)' and the other families I checked (triangular_2d, kitaev_honeycomb) apply it. p4.py, 8-site chain, g=2.2, mu_b=0.0578838, B=8: "E0 code -30.25 ED with g mu_B B -4.000995 ED with raw B as energy, g=1 -30.25". observable='magnetic_moment' does use g_ab and g_c for the chain, so H and the observable use different g. This may already be known from another stage.
6. Extension of MD-6: see its verdict. Built-in 2D families with bc_x='periodic' use site 0 alone as source; S(q=0) is 0.0172 instead of 0.25 for Shastry-Sutherland.
CHECKED AND FOUND CORRECT (reference: my own ED unless stated)
- Full 3x3 tensor including imaginary off-diagonal parts, sign of q and of time: 6-site ladder with random 3x3 bonds, tilted field and non-diagonal g, q and -q, spin and magnetic_moment (g passed explicitly). Static error at most 1.4e-14 and S(q,w) error/peak 0.000 for the runs I read: all three methods for spin, exact_lanczos_ed and chebyshev_mps for magnetic_moment. Chebyshev moments agree to 2e-14.
- C++ and Python Chebyshev backends against exact moments, J-K-Gamma torus with field, P=8: errors 7.8e-15 and 5.3e-15.
- Jackson kernel against my closed form (same ladder test).
- energy_unit='K' conversion: -2.148798517757706 against -2.148798517721483.
- Lanczos reference near level crossings (ferromagnetic rings with B=0.02 and 0.05, saturated AFM ring just above saturation, up to 12 sites): correct ground state, S = 0.5. It still has a fixed 140 Krylov vectors and no residual test (by reading).
- Ground energy and static S(q) of the published 24-spin h=0 run, against my free-Majorana solution: E0/site exact to all digits shown, S(q) low by 1.4-2.1 % at correct positions.
NOT CHECKED: the dynamic h=0 and h=0.45 published curves, thread-count dependence, hyperhoneycomb_3d dynamics, tdvp2 beyond 12 sites.

### Found by the verifier of TJ (one agent, not cross-checked)

Scripts: verify-tj-core/ (v1.py to v14.py, own reference in myref.py).
NEW FINDINGS
1. n_up is silently dropped when n_elec or n_holes is also given (tj_model.py, sector resolution after 'Canonical (n_up, n_down) resolution'). Wrong result. TJLatticeModel(3,2,1,J=.4,n_elec=5,n_up=5): 'asked (5,0) got (3, 2) E -3.070869'; own (5,0) energy -2.414214. run_experiment with n_holes=1, n_up=5 also solves (3,2). Likewise n_up=2, n_down=2, n_holes=2 on 4 sites gives 0 holes with no error. It hits anyone asking for a polarised (Nagaoka) sector. The result shows the n_up and n_down actually used.
2. Pairing and bond summaries are wrong on custom graphs. All bonds carry the direction label 'bond', so 'parallel' is the mean over all disjoint pairs and 'perpendicular' is 0.0. 4x2 ladder, 2 holes, same bonds and energy (v13.py): pair_dwave_minus_sext_score 0.029414 (lattice) against 0.004949 (graph); d_wave_sign_reversal True against False. A graph with exchange bonds only returns mean_intralayer_nn_spin_corr 0.0 where the true mean is -0.538675, because only hopping bonds are used ('not computed returned as 0.0').
3. SpinModelSpec constructor and from_dict build different lattices from the same input, beyond TJ-8:
- n_sites=6, l1=3, l2=2 through run_experiment: constructor solves a 6-site chain (-3.572416), from_dict the 3x2 ladder (-4.244948); both match my ED for those lattices.
- l1=l2=3 without bc_y: constructor periodic in y (-5.446645), from_dict open (-4.542056).
- from_dict with family 'tj_ladder' or 'tj_2d' and only l1=6 gives a 6x1 chain.
4. With hx != 0 the Wick subtraction omits the spin-mixing contractions <c+_up c_dn>, so the 'connected' pair correlation is wrong even at the correct N. State fully polarised along x (4 sites, hx=6, mu=-2.2): raw = 0 as it must be, 'connected' row = [-0.15, 0.0155, -0.025]; the correct value is 0. <Sx> is not returned. Secondary to TJ-1.
5. Degenerate ground states are not flagged, and observables depend on the backend. 2x2 plaquette, 1 hole, J=0.4 (twofold degenerate): half_cut_entropy 1.55699 (C++) against 1.10514 (Python); site densities 0.726/0.774 against 0.7308/0.7692 on a symmetric cluster. 6-ring with 1 hole: 1.79455 against 1.8061. Only a gap of about 1e-14 hints at it, and nothing does when compute_gap=False. Robustness.
Published results: I found no t-J number in docs/multilayer_hubbard_sc_explorer.html or docs/fluctuation_sc_dmft_results.json, and no script in examples/ calls TJLatticeModel, hubbard_to_tj, compare_hubbard_and_tj_strong_coupling or compute_tj_pair_binding. No published number needs recomputing for these findings.
CHECKED AND CORRECT (own bitmask Fock-space operators)
- 7 random clusters: chains, ladder, torus, bilayers, trilayer; t, t', t_perp, J, J', J_perp, V, alpha_nn, hz, site potentials, three-site terms with random scale against own -PTQTP/U. Energy and intra-sector gap to 3e-14 in both ED backends; one-body matrices, SzSz, hole correlations, entropy, raw and connected singlet pair matrices to 4e-12; the B/A inter-band pair sum to 1e-15.
- DMRG energy to 4e-14 and pair matrices to 2e-11 on the same clusters.
- MPO against own dense H in the full 3^5 space, periodic, with hx: 3e-15 (three-site terms were not in this test; they are covered by the ED/DMRG comparison above).
- permuted_sites with three-site terms: 1e-14.
- Hubbard to t-J error order 2.0 for 2x2, 3x2, 2x3, 3x3, 2x1x2, 3x1x2, 2x2x2, 2x1x3 at t'=0, J_perp_bare=0.
- J=0 chains of 24, 40 and 64 sites against free holes.
- Zero holes, all holes and fully polarised sectors; impossible fillings are refused.
- 1 against 4 threads: identical ED and DMRG output on 4x2.
- Default DMRG on J=3, J=0.05 and attractive V=-2 chains reaches the ED energy (no local minimum found).

### Found by the verifier of TT (one agent, not cross-checked)

M1 (wrong_result), src/equipoise/thermo_dynamics.py:240-250, _build_local_observable_site_ops. run_finite_t_spin_dynamics(..., observable="spin") builds the spin operator as spin_matrices(0.5*(d-1)). A t-J site has d=3, so the code applies spin-1 matrices, Sz = diag(1,0,-1), to the basis (|0>,|up>,|dn>). A hole then counts as Sz=+1 and an up electron as Sz=0. Nothing refuses or warns; the docstring says only S=1/2 or S=1.
Evidence, v7_spin.py, 3-site chain, J=0.4, grand canonical mu=0, 10 K, against own ED (C++ and Python agree with each other):
`spin cpp20_kamestm: C_ii(t=0) for x,y,z, source 0: 0.6617, 0.6617, 0.67572, site0-1 z -0.10487`
`mine <SzSz> 0.161697, 01 -0.010799`
The autocorrelation is 4.2 times and the neighbour correlation 9.7 times too large, and x differs from z at zero field although the model is SU(2) symmetric. The default observable="magnetic_moment" is correct (0.64679 against 0.646788; -0.0432 against -0.043198). Impact: any t-J call that asks for the dimensionless spin structure factor; chains are affected too.
M2 (robustness, small), src/equipoise/tj_model.py:1233. energy_scale_typical_meV, which sets the imaginary-time step, uses only t, t_perp, J and J_perp. It ignores mu, site and layer potentials, V, hz, hx, t' and J'. With a large mu the first steps are too long, and an entropy offset survives at all T, even with the full bond dimension.
Evidence, v17_mu.py, 3 sites, grand canonical, chi_max=27, T=[3,40] K:
`mu=20: exact s [4.41571 5.84161], default [4.16607 5.59934], dbeta_max=0.01 [4.40475 5.83143], dbeta_max=0.003 [4.41464 5.84061]`
The error is -0.25 J/mol K (4 to 6 %), and C at 40 K is 4 % too high. For normal parameters it is small: mu=5 gives 0.017 J/mol K, V=10 with mu=4 gives 0.03, and hz=4 on 4 sites gives 0.014. Only large potentials or offsets matter. No flag.
M3 (robustness), TJLatticeModel.from_custom_graph without site_positions. The docstring offers triangular and kagome graphs, but positions silently default to (site index, 0, 0): a triangle gives [[0,0,0],[1,0,0],[2,0,0]]. compute_tj_dynamical_response uses these positions in its phases, so q labels have no meaning on such graphs, with no warning. I checked the positions and read the phase code; I did not quantify a spectrum.
M4 (robustness, same class as TT-8, general code). run_purification_thermodynamics(t-J spec, compute_susceptibility=False) returns a 3x3 chi tensor of 0.0 and chi_iso 0.0. The only hint is kubo_axes_methods='skipped'.
Published results: a text search found no t-J entry in docs/fluctuation_sc_dmft_results.json or docs/multilayer_hubbard_sc_explorer.html, and no example or tool script calls run_tj_thermodynamics or compute_tj_dynamical_response. Of the docs JSON files only verification_map.json contains t-J numbers. No published number needs recomputing for this scope.
Checked and correct (reference: own dense Fock-space ED unless noted):
- exact_gibbs u, C, S, F and pair correlations on the 2x2, 5-site ring and 2x3 clusters with hz: 6 digits.
- Purification at nearly full bond dimension against exact_gibbs, with forced site reordering, unequal site potentials, unequal bonds and layer fields, in the canonical, fixed-sector and grand-canonical ensembles: u within 1e-5, chi within 7e-7, pairs within 2e-6, density within 2e-6, S within 3.5e-3 J/mol K. Jordan-Wigner strings and the site mapping are right.
- run_purification chi_xx, chi_zz and M in a field hz with mu != 0, for model and spec input, C++ and Python: chi_xx 0.033009 (own Kubo sum 0.0330091), chi_zz 0.025229 (0.0252281), M 0.510538.
- chi_zz by finite field in hx at chi_max=64: 0.074394 (0.0743960).
- max_krylov=100 is sufficient on 12-site clusters (dim 16632): the largest change against 300 is 1e-4 of the maximum on the 12-site ring and 0.4 % on 4x3 (5 % locally). The Krylov length is not returned.
- cTPQ energies are unbiased with correct error bars, also at energy scales of 1e-3 and 1e-4 meV.
- Misspelled method, ensemble, gauge and evolver names all raise ValueError.

## H. Verification of the WP1-WP10 fixes in v0.12.0

Checked commit: `e4946f7` (fixes in `4374c79`). Line numbers in this section refer to `e4946f7`. Five agents tested every finding of sections A, B and C against the new code with their own references and looked for new defects; four other agents tried to refute the reports (the tests-docs report had no second check, but FT-1, 2, 3, 5 and 8 are the same defects as FS-2, 3, 7, 14 and 4, which were confirmed). Corrections by the second agent are already applied to the status lists. IDs of new findings: FH (phase_stability, FLEX), FM (melt_growth), FV (vapor_growth), FS (XRD, leaching, containers), FT (tests and documents).

| Scope | Findings | Fixed | Partly fixed | Not fixed | Other |
|---|---|---|---|---|---|
| phase_stability and the FLEX Tc search (WP1, WP4, WP9) | 77 | 37 | 14 | 25 | 1 |
| melt_growth (WP2, WP5) | 49 | 18 | 16 | 12 | 3 |
| vapor_growth (WP6, SY-4) | 38 | 13 | 10 | 15 | 0 |
| powder XRD, leaching, containers, solid-state synthesis, annealing (WP3, WP7, WP8) | 47 | 19 | 10 | 18 | 0 |
| tests, cross-checks and documents (WP10) | 55 | 26 | 15 | 13 | 1 |

Together 266 entries: 113 fixed, 65 partly fixed, 83 not fixed, 5 documented only or not tested. 30 findings about tests were judged in two scopes and are counted twice.

### Status: phase_stability and the FLEX Tc search (WP1, WP4, WP9)

Fixed: RL-1, RL-2, RL-3, RL-4, RL-5, eos-gas-1, eos-gas-2, eos-gas-3, eos-gas-4, eos-gas-6, hull-lp-1, hull-lp-2, hull-lp-3, hull-lp-4, hull-lp-5, PSV-2, PSV-3, PSV-4, PSV-5, PSV-6, PSV-10, PSV-11, RL-verifier-M1, eos-gas-verifier-1, eos-gas-verifier-2, eos-gas-verifier-3, hull-lp-verifier-M1, hull-lp-verifier-M2, hull-lp-verifier-M3, hull-lp-verifier-M4, PSV-verifier-M1, PSV-verifier-M2, PSV-verifier-M4, flexfix-1, flexfix-2, flexfix-3, flexfix-9.

- **RL-6** not fixed. The estimate_dilute_substitution_solubility docstring and the max_solubility formula are unchanged in the diff 6c83ea9..e4946f7. No dilute-limit caveat was added. Remaining: State that the value is only meaningful for x<<1.
- **RL-7** not fixed. Second cell given in a setting rotated by 30 degrees: probe volumes/V0 at five Q from 0 to 1 are 1, 0.971, 0.950, 0.933, 1. They should all be 1. Remaining: Use a polar decomposition, or reject a rotated setting.
- **RL-8** partly fixed. The new test kills the host-term mutant, and the old solubility function now fails 1 test. Dropping all probe displacements (fq = fb) still passes all 17 phase_stability, hull and Landau tests and the cross-check. Remaining: No test of the displacements in build_landau_probe_structure.
- **RL-9** not fixed. evaluate_reaction_thermodynamics docstring and total_atoms (product atoms only) are unchanged in the diff. Remaining: Document the per-product-atom normalisation.
- **RL-10** not fixed. No text or check about aliovalent substitution or charge compensation was added; the docstring is unchanged in the diff. Remaining: State the isovalent assumption.
- **RL-11** not fixed. Unbalanced MnO + Mn -> MnO2 with open O raises. Adding chemical_potential_shifts_eV={'Mn': -0.2} makes the same call accepted, returning 1.9 eV. Remaining: Conservation of a closed element is still switched off by giving it a shift.
- **eos-gas-5** partly fixed. Real As.bfgs500 output cut after each step: steps 2-11 now pair E with its own cell. Step 1 is still wrong: V 31.368 against 36.360 A^3, H error -779 meV/atom at 50 GPa, same as before. Remaining: See FH-3.
- **eos-gas-7** not fixed. Data E=0.1V (no minimum) still returns v0=17.80, b0=31.27, b0'=-3.10 without a flag. Four equal volumes return b0=8.01. Remaining: No uncertainty and no out-of-range flag.
- **eos-gas-8** partly fixed. The record now compares with an inline formula: doubled E(V) gives 0.5 and B0' shifted by 0.1 in P(V) gives 5e-3 (tolerance 1e-8). The module's own unit constant is shared, so EV_PER_GPA_ANGSTROM3 times 2 still passes with 1.0e-14. Remaining: Use an independent GPa*A^3 constant (FH-9).
- **eos-gas-9** not fixed. ideal_diatomic_gas_delta_mu_eV and its docstring are unchanged in the diff. No accuracy statement was added. Remaining: State the 4-20 meV/atom bias at 1000-1500 K.
- **eos-gas-10** partly fixed. Pc=5 exactly on a node: found on [0,2.5,5,7.5,10], [0,5,10] and [4,5,6]. An unsorted or duplicated grid raises ValueError. Remaining: Pc on the first or last node gives []. A window inside one step is still unreported and undocumented. Correction by the second check: Two transitions on adjacent nodes are still missed. Linear phases a, b, c with b stable from 10 to 20 GPa, grid [0,10,20,30]: only a at 10 and c at 20 are reported, although b is listed as stable at both nodes. Grid [0,10,15,20,30] gives all four. Contrived. A transition on the first or last node also gives [].
- **hull-lp-6** partly fixed. open_chemical_potentials_eV={'o':..} raises. chemical_potential_shifts_eV={'o':..} is still ignored (all 5 Mn-O phases stable). Delta-mu on total energies still gives ('O2','MnO2') instead of ('MnO',) with no warning. Remaining: Guard the shifts argument, and warn when a pure reservoir phase has a negative grand potential. The new guard causes FH-1.
- **hull-lp-7** partly fixed. solid_state_synthesis.py now rescales with atom_norm_scale. phase_stability.py still has no statement that open-hull distances are per total atom. Remaining: Document the normalisation in the report class.
- **PSV-1** partly fixed. The hull term now uses the signed distance: an objective shifted by 0.1 gives 0.67 (tolerance 1e-8). Unshifted reference-pressure e0 or v0 gives 1.6e-2. The unit constant is still shared with the module. Remaining: See FH-9.
- **PSV-7** partly fixed. The cross-check now kills doubled E(V), wrong B0' in P and unshifted reference energy. EV_PER_GPA_ANGSTROM3=1/150.2 and Rydberg replaced by Hartree still pass the cross-check and all 17 tests. Remaining: Assert the constants against CODATA, and test absolute QE energies.
- **PSV-8** partly fixed. Now killed: host term, iteration limit 4, reduced-cost tolerance 1e-3, Pc fallback, softening branch, polymorph margin. Still surviving: zero displacements, open reservoirs dropped in the scan, simplex cap returning 'optimal'. Remaining: Add tests for the survivors.
- **PSV-9** not fixed. The three assertions are unchanged: bm_entries at tests/test_phase_stability.py:203-208 is still there, and neither the open-hull test file nor the gas-potential assertion changed. Remaining: All three parts.
- **PSV-12** partly fixed. The new test covers polymorph margins and the softening branch. By mutation, the simplex numerical-failure exit, scf position list, unit-cell fallback, collapsed-point and unknown-open branches remain untested. Remaining: I did not repeat the line-coverage run.
- **RL-verifier-M2** not fixed. Own sextic A=0.6(P-5), B=-10, C=16, five probes: fitted B=+3.91, Pc=7.284 (A=0 at 5, first-order pressure 6.95), is_first_order=False, no warning. Remaining: No residual or goodness-of-fit field.
- **RL-verifier-M3** partly fixed. A host object with the same name but another energy now raises ValueError. The same name with only bulk_modulus_GPa different is accepted and returns -5485.19 eV at 20 GPa with host_is_on_hull=True. Remaining: See FH-6.
- **RL-verifier-M4** not fixed. Docstrings of extract_landau_distortion_mode and build_landau_probe_structure are unchanged. No caveat about strain linear in Q. Remaining: State the restriction to modes without linear strain coupling.
- **RL-verifier-M5** not fixed. evaluate_reaction_thermodynamics docstring is unchanged, so the no-op of a shift on a balanced reaction remains undocumented. Remaining: One sentence in the docstring.
- **RL-verifier-M6** not fixed. 1 meV/atom offset on all probes including Q=0, true Pc 7.3: Pc=None, B=-33.06 and first-order warnings at all four pressures. The supplied value at Q=0 is still dropped silently. Remaining: Subtract or reject a nonzero dH at Q=0.
- **RL-verifier-M7** not fixed. Two-dopant cell with default substitutions_per_entry=1 returns 0.2 eV, twice the per-dopant value, without a message. Remaining: Check against the composition.
- **eos-gas-verifier-4** not fixed. solve_birch_murnaghan_volume(P=216, B0=100, B0'=3) still raises 'Could not bracket'. It raises, so no wrong number. Remaining: Contrived.
- **eos-gas-verifier-5** not fixed. A nonexistent path still gives "No converged '! total energy'" rather than a file error. Remaining: Cosmetic.
- **PSV-verifier-M3** partly fixed. The underlying record is no longer a self-comparison. docs/physics_validation.md:195 is unchanged and still says 172 checks in 29 suites. Remaining: Update the line.
- **PSV-verifier-M5** not fixed. tests/test_projected_wannier_landau_and_threads.py is unchanged in the diff, so only a mirror (R equal to its inverse) is tested. Remaining: Add a test with a 3- or 4-fold operation.
- **flexfix-4** partly fixed. U=2.7, n=0.75, nk=8: A1g, A2g, B1g, B2g with n_eig 2 or 4 all give below_threshold_at_kT_min. Nonexistent irreps give target_irrep_not_found and a warning. At nk=16 an existing B2g mode is still missed. Remaining: See FH-2.
- **flexfix-5** not fixed. CHANGELOG.md:131 still states thread-count invariance 'to within relative 1e-12'. cpp/ is unchanged. I did not repeat the thread run. Remaining: Correct the sentence.
- **flexfix-6** documented only. U=9, half filling: C++ refusal keys are alpha_charge, alpha_spin, fraction, last_converged_fraction, reason. NumPy adds q_spin and q_charge. CHANGELOG.md:48 states the limitation.
- **flexfix-7** not fixed. By reading: the truncated Matsubara pin target in fluctuation_flex_hf.py is unchanged in the diff, and no resolution check was added. Remaining: I did not run a deep-level case.
- **flexfix-8** not fixed. tests/test_flex_occupation_pin_and_guards.py still says 'Independently compute ... noninteracting_reference', which runs the same code as the tested target. Remaining: Use a separate diagonalisation; add a C++ NaN test.
- **flexfix-10** not fixed. By reading: fluctuation_flex_gap.py has no change between the two commits. I did not repeat the seed test. Remaining: Seed dependence for degenerate blocks.
- **flexfix-11** not fixed. One NaN in the seed: NumPy raises LinAlgError 'Eigenvalues did not converge'; C++ returns converged=False, alpha -inf. Inf: NumPy alpha 0.847 with non-finite sigma, converged=False. Remaining: Reject non-finite seeds with a clear message.
- **flexfix-verifier-1** not fixed. U=8, n=0.88, target 0.495: stoner_instability_first, bracket (0.115, 0.1183), no warning. My slow continuation converges at kT=0.115 with alpha_S=0.97754. Remaining: A failed interaction ramp is still reported as magnetism.
- **flexfix-verifier-2** not fixed. PairingInstabilityPoint has no gap-convergence flag and no warning is given. The new n_eig=12 retry returns converged=False for all 12 seeds tried at 40 iterations. Remaining: See FH-2.
- **flexfix-verifier-3** not fixed. The final interpolation formula is unchanged. Injected runs return eigenvalue_at_solution exactly 0.39 (the target) although nothing was evaluated there. Remaining: See FH-5.
- **flexfix-verifier-4** partly fixed. An unconverged sweep point now has stable=False, as in the search. A Stoner-refused point still has converged=False in the sweep and True in the search. Remaining: Unify the Stoner-refused case.
- **flexfix-verifier-5** not fixed. A grep of CHANGELOG.md for min_bulk_weight, 0.55, sublattice_groups and initial_pin_shift finds nothing. Remaining: Three entries and the docstring.

### Status: melt_growth (WP2, WP5)

Fixed: MF1, MF3, MF4, MF7, MF8, MF9, MF11, MF13, MN3, MN7, MN9, CD-2, CD-5, CD-8, MF-verifier-N1, MF-verifier-N3, CD-verifier-1, CD-verifier-3.

- **MF2** partly fixed. y down to exp(-150) is now right (3.5 eV at 300 K, 6 eV at 600 K, 12 eV at 1200 K match ln y = ln(x_B/x_A)-(g+w)/kT to 1e-6). Beyond about 155 kT the solver raises again, now also at omega=0 (4 eV at 300 K: residual 9.3e-02). Remaining: FM-8: about 60 polish steps of at most 2 in ln y.
- **MF5** partly fixed. Own RK4 (ideal A-B from flux): errors at n=64 are -0.14, -0.30, +0.09 K (old code +28.7 K on the first case). But x=(0.02,0.4,0.58) gives -230 K (n=16), -185 (32), -36.5 (64), -24.2 (128), 0.000 (256), phase None. Old code at 64: +34 K, F_s. Remaining: The step budget runs out silently when a preferred minor species caps the step (FM-5). n_path_steps below 16 is raised to 16.
- **MF6** partly fixed. Mg 1.1, Fe 0.7 with Fe2/Fe3 on Fe: F=1.0 reports solid fraction 0.59293, true 0.55556. Inverse feed with Fx=0.8 requested returns Fx=0.8406 with error 1.5e-13. F=2.2 of 1.8 mol supply now raises, but as 'failed to converge (residual=inf)'. Remaining: The Scheil and inverse code is unchanged in the diff. Double counting, wrong solid fraction and the ignored feed constraint remain; only the mass creation is stopped, by an unrelated error.
- **MF10** partly fixed. Single solve at w=0.05 eV: 0.56 ms against 15.6 ms before; ternary at 0.3 eV 30 against 146 ms. A default Scheil run takes 0.4 s CPU. Across a gap at 2.5 kT, one interval takes 27.5 s and 6553 solves; its result 0.254178 agrees with my 0.25415. Remaining: Scheil across a miscibility gap completes but takes about 30 s CPU per crossed interval, because RK4 subdivides at the jump.
- **MF12** documented only. Code and docstrings are unchanged in the diff. The PeritecticPointResult docstring still says the field is the highest primary liquidus on the scanned path, and the scan still ranks by fixed-composition separation by default. Remaining: The misleading field name and the default ranking stay.
- **MF14** not fixed. omega=3 kT at equal melt fractions returns one branch (0.0707/0.9293). Result keys are site_fractions, formula_amounts, partition_coefficients, equilibrium_residual_eV. The inverse for y_B=0.2 inside the gap still ends 'did not converge within 300 iterations (err=7.598e-01)'. Remaining: No gap flag and no clear message.
- **MN1** partly fixed. SiGe, x_Si=0.3, published fusion data: single holds at 1350-1410 K and below the solidus match the lever rule to 1e-5, and mass is conserved to 4e-11. At 1320 K the code gives fs 0.695, y 0.394; exact 0.741, 0.358. At 1300 K: 0.985 against 0.988. Remaining: Single steps that solidify more than about 70 % do not converge (FM-3). A zero-mole component stops crystallisation completely (FM-1).
- **MN2** partly fixed. With one site per endmember formula, dopant and host balance to 1e-14 for k=0.2 to 60, and yields match my Rayleigh integration. With La2O3 and site_multiplicity 2, the melt loses 0.6513 mol La while the crystal holds 0.3257; the old code balanced this. Remaining: Host balance is newly broken when site_multiplicity differs from the endmember coefficient (FM-2). A k>1 dopant truncates the yield (FM-4).
- **MN4** partly fixed. The last step is now bisected: errors at n=64 are at most 0.3 K where the budget suffices. Si-Ge from Sn (0.05/0.45/0.5): exact window 594.24 K, code 550.35 K, phase None. 3 of 19 random systems return None at the default, worst error -100 K. Remaining: FM-5. Accuracy is still not monotonic in n_path_steps.
- **MN5** partly fixed. S .6 A .396 B .004, K about 6, 1500 to 900 K: two points give fu 0.31281, y_B 0.01276; own fractional limit 0.31266, 0.01279. In later steps is_saturated now tests |dG|<=1e-4. Remaining: At the first grid point is_saturated is True for any dG (FM-7). The same early stop now exists for line compounds with a sublattice (FM-4).
- **MN6** not fixed. S 10, A 2: schedule [9,9] leaves 10.0 mol S and gives fu 0. [9,10.5] raises 'would completely exhaust solvent' although 1.5 mol would be removed. The Scheil schedule [0.5,...] leaves F=1.0. No docstring defines the convention. Remaining: Unchanged in both functions.
- **MN8** partly fixed. Exact eutectic 879.9 K, cooling 1500 to 600 K: two points with the default 4 sub-steps give 825.0 K (the sub-step end), 40 sub-steps 870.0, 400 sub-steps 879.0. Previously the schedule-point end was returned. Remaining: Checked at every sub-step as documented, but without interpolation, so the value is always low by up to one sub-step.
- **MN10** not fixed. Regular liquid W=0.32 eV, x_A=0.35: 1498.28 K returned. The monotectic from the earlier audit's binodal is 1441.05 K. The result has no field for liquid instability and no docstring mentions it. Remaining: Undocumented and unflagged.
- **CD-1** partly fixed. Mutants: sign flipped, patch ignored and g doubled now fail the cross-check (9.6e-01, 4.6e-01, 2.1e-01 against 1e-11). Fidelity counting only the A-B order still passes the unit tests and the cross-check. Remaining: alternating_order_fidelity itself is not compared with anything.
- **CD-3** not fixed. 16 of my mutants on the code added by this fix (flux branches A and B, path bisection, midpoint, supersaturation audit, zero-mole exclusion, exhaustion check and others): 15 pass both the test file and cross-check section 10. Only 'polish off' is caught. Remaining: See FM-9.
- **CD-4** not fixed. Of the older-physics mutants I ran, these survive tests and cross-check: liquid delta_cp sign flipped, reservoir_offset_fn ignored, solid-solution base energy ignored, Scheil evaporation ignored. A doubled 2D critical radius is caught. Remaining: No tests were added for these terms. My list is a small sample.
- **CD-6** partly fixed. CHANGELOG 0.12.0 lists the new solid-solution, path and flux functions and the melt_growth fixes, and the version is raised. Remaining: min_bulk_weight 0.5 to 0.55 and the changed partition, Scheil and domain-length results are not listed. Line 70 still describes the removed Gibbs-Duhem and 1D Ising tests.
- **CD-7** not tested. FLEX tests, outside the melt_growth scope.
- **CD-9** partly fixed. One negative control added: 6 uses of assert_falsifiable in tests/test_melt_growth.py against 5 before. The melt_growth section of cross_check.py still has none. Remaining: Seltz lens, inverse feed, Scheil/evaporation and Wulff tests still have no control, and the new map, scan and unknown-key assertions have none.
- **MN-verifier-1** partly fixed. NaCl-KCl type (W 0.115 eV, 20 % KCl), 1030 to 1010 K: code fu 0.286, melt x_KCl 0.2480, total KCl 0.200000; own brute force 0.284, 0.2480. Old code: fu 1.0, total KCl 0.99. Ag-Cu type at 1024 K: 0.0569 against 0.0570. Remaining: Slow: 12.7 s CPU for a 5-point ramp (FM-10). Below a eutectic it returns one solid inside its own gap (FM-13). Correction by the second check: b10.py, NaCl-KCl type (W .105 eV, own minimum 959.92 K), x .2, default sub-steps. Ramp [1030,1000,964]: own fu .9136, melt x .4803; code .9971, .3306. Ramp [1030,1000,980,964]: both .87973. b9.py, Ag-Cu type, 7 K above eutectic: own .25802, code .43393 with 22 K sub-steps, correct with 11 K.
- **MN-verifier-2** not fixed. Ag-Cu type, W 0.30 eV, own eutectic 810.99 K, window 223.9 K, crystallised at most about 0.57. Default n=64: 844.6 K, 190.3 K, 0.98, phase None, 47 s CPU. n=24: co-precipitation at 1163.5 K, above the onset 1034.9 K, window 0.0. Remaining: The jump between the two solid branches is not detected, and an end temperature above the onset is not rejected.
- **MN-verifier-3** not fixed. SolidSolutionPhaseSpec still balances elements and ignores liquid_component_map. The partition and Scheil functions still exchange one endmember formula per site. The docstrings are unchanged. Remaining: The undocumented convention now also halves yields in the flux function (FM-2).
- **MN-verifier-4** not fixed. 1400 to 1000 to 1400 K: 0.681955 fu stays crystallised at 1400 K with dG=+0.18 eV; is_saturated False is the only sign. The docstring does not mention reheating.
- **MF-verifier-N2** partly fixed. Same defect as MN1. A and B are conserved to 4e-11 over 71 random flashes, and ordinary ramps from above the liquidus match an exact same-step flash to 5 digits. Remaining: FM-3 and FM-1.
- **MF-verifier-N4** not fixed. L0=-0.6 eV, 1500 K, solute fraction 1.0, target taken from the known melt 0.6/0.4: 'Inverse melt feed solver did not converge within 300 iterations (err=inf)'. Remaining: Fails loudly. Unusual input.
- **MF-verifier-N5** not fixed. Flux 1.0 mol, companion consumption 0.8 plus evaporation 0.8: 'F left 0.0', no error. Schedule [0.5,0.5,0.5]: F left 1.0. The Scheil function is unchanged.
- **CD-verifier-2** partly fixed. The final step is bisected and second order, but the loop can still run out and return None: exact 475.6 K, code 245.5 K at n=16, 439.1 K at 64. Remaining: FM-5. A call now takes about 1-3 s CPU for an ideal solution.
- **CD-verifier-4** partly fixed. Overrides ignored, map counting, J sign and patch-size mutants are killed again by a test or the cross-check. Remaining: Fidelity counting only A-B still survives.
- **CD-verifier-5** not fixed. tests/test_melt_growth.py line 352 still calls sub.excess_chemical_potentials_eV inside the 'independent' balance test.
- **CD-verifier-6** not fixed. docs/cross_verification_matrix.md still lists 'Gibbs-Duhem / Schroder-van Laar / Scheil / 1D Ising Markov'. docs/physics_validation.md has no change since 6c83ea9.
- **CD-verifier-7** not tested. C++ FLEX guards, outside the melt_growth scope.

### Status: vapor_growth (WP6, SY-4)

Fixed: GAS-1, GAS-4, GAS-5, GAS-6, VK-1, VK-2, VK-3, VK-6, VK-13, VK verifier M1, VK verifier M3, GAS verifier M4, GAS verifier M6.

- **SY-4** partly fixed. Compared with my own 60-digit total-Gibbs minimiser. Phase sets and amounts agree for GaAs MOVPE (12 points), SiC (12), AlN/Al2O3 from chlorides (14) and Ga-As-O (15). They fail for SiH4/O2/N and TMAl/O/N feeds and for all fully consumed alloys tested. Remaining: FV-1 (alloy composition), FV-2 (strongly bound solids), FV-3 (miscibility gap), FV-4 (cost).
- **GAS-2** partly fixed. SiCl4/CH4/H2, 12 random points at 1200-1900 K: all phase sets match mine. But Si 1e-3, O 2.1e-3, N 1e-3, H 4e-3 at 1148 K is truly single-phase SiO2, and the code returns SiO2 6.14e-4 + Si3N4 1.29e-4 with single=False. Remaining: False co-deposition when the limiting elements are almost fully consumed (FV-2).
- **GAS-3** partly fixed. HVPE GaCl/NH3 at 300 K: dG(GaN) -2.0691, mine -2.0692 (old -1.9213); exact at 1e-6 scale. Trace limit moved from about 1e-11 to 1e-17. SiCl4/Ar at 300 K still gives dG(Si) -0.83, true +2.18; AlCl3 at 400 K gives +0.35, true +2.02. Diagnostics read 1e-15. Remaining: Exactly stoichiometric halide feeds below about 600 K and traces below 1e-17 (x3 at 1e-18, x300-450 at 1e-20) are returned silently. No per-element error is reported.
- **GAS-7** partly fixed. The self-comparing Cl2 check is gone from cross_check; a 1e-9 mol scale test and a Fuller H2-N2 literature value were added. Kp and KKT checks still hold by construction. No check uses an independent multi-reaction equilibrium or an energy shift. Remaining: No independent reference for a multi-reaction gas or for multiphase amounts.
- **GAS-8** not fixed. from_diatomic_reference('O2') minus NIST Shomate: +8.2 meV at 1000 K, +29.9 at 1500 K, +64.1 at 2000 K, the same as before. The docstring still does not mention the constant 298 K heat capacity. Remaining: Document it or add Cp(T).
- **GAS-9** not fixed. ZnSe at 1100 K: field +28312.9 K; true d lnP/d(1/T) from the code's own pressures at 1099/1101 K is -28312.9 K. The docstring is unchanged. Remaining: The sign is opposite to the name.
- **GAS-10** not fixed. The diff has no change to the gibbs_free_energy_eV or helmholtz_free_energy_eV definitions or docstrings. The values are still mol times eV per molecule, labelled eV. Remaining: Unit label.
- **GAS-11** partly fixed. Co-deposition now gives margin 0. A point with no possible competitor still gets 0.0 and loses to a point with C(s) at margin 0.296; the map picks the latter as optimum. Single-phase points can now show a negative margin (SiO2, -1.87). Remaining: No-competitor case, undocumented meaning, negative margins from FV-2.
- **GAS-12** not fixed. Zn/Ar: range 300-600 K (always saturated) returns None; 1500-2000 K (never saturated) returns None. The docstring does not mention None. Remaining: The two cases cannot be told apart.
- **GAS-13** not fixed. Table, 1966 attribution and the silent 18.0 fallback are unchanged. SO2 gives 35.12 and SF6 111.1 from atomic increments, against 41.8 and 71.3 in my recollection of the revised molecular table (not looked up). Remaining: Attribution and fallback are undocumented.
- **VK-4** partly fixed. Schedules starting at 0 are exact, for example alpha 30: 0.005068, exact 0.005068. If the schedule starts later, the pre-integration still interpolates linearly: alpha 30 gives 0.005089, alpha 300 gives 0.000712 against 0.000498. Remaining: FV-10; only for extreme volatility ratios.
- **VK-5** partly fixed. I ran 20 mutants on a private copy. 14 survive both the unit tests and the cross-check. Matthews-Blakeslee and Grove um/h or depletion errors are now caught. BCF rate x1000, r_c/2, lambda_s x10, Hertz-Knudsen um/h /60 and CVT mol/h /60 are not. Remaining: See FV-9.
- **VK-7** not fixed. _estimate_cvt_effective_diffusivity is unchanged, and the public docstring still does not say which species pair sets D. Remaining: Documentation of the default D.
- **VK-8** not fixed. The audit still uses z2.gas_equilibrium regardless of transport_direction (no change in the diff). Read only, not re-run. Remaining: Low impact.
- **VK-9** not fixed. InAs/GaAs: h_c = 4.284 A = b, force_balance_residual_dimensionless = 0.0, sub-monolayer True, critical_monolayers 1.414. Unchanged. Remaining: The residual should be NaN or the true value.
- **VK-10** not fixed. AlGaAs-like film at 0.04% misfit is still labelled Stranski_Krastanov (h_c 4412.75 A). The rule is still not in the docstring. Remaining: Documentation.
- **VK-11** not fixed. omega 0.26 eV, 1000 K, target y_B = 0.3: no error or warning; achieved y_B 0.958, max_site_fraction_error 0.658. The docstring still promises the exact feed. Remaining: Raise or warn inside the binodal.
- **VK-12** partly fixed. ZnSe+I2 with 7 species, 2 mg/cm3, 20 cm3: 3394 gas solves in 5.1 CPU s, against 3458 solves in 13.2 s in the old code. Same pressure and flux. Remaining: The nested bisection and its solve count are unchanged.
- **VK verifier M2** not fixed. omega 0.30 eV, 1200 K, alpha (1,2), y0 0.5: vapour x_B drifts 0.6667, 0.6962, 0.7403. A two-phase source keeps 0.6667. No warning. Remaining: Low to moderate; only strongly immiscible sources.
- **VK verifier M4** not fixed. h_ml still defaults to 0.5*a_film, and the docstring does not limit this to (001) zincblende or diamond. Remaining: Documentation.
- **GAS verifier M1** partly fixed. Ga(l) from GaCl/NH3/H2 with a 1e-7 scaled feed: 1249.750 K, and my dG changes sign within 1 K. But Si(s) from SiCl4/Ar returns a false dew point at 398.6 K, where the true dG is +1.77 eV. Remaining: FV-5.
- **GAS verifier M2** not fixed. Neither constructor changed. from_diatomic_reference still adds H(298)-H(0), while from_janaf puts H(298) at zero; no warning or option exists. Checked by reading. Remaining: Documentation or a 298 K anchor option.
- **GAS verifier M3** not fixed. The solve_equilibrium_vapor_pressure code and docstring are unchanged; nothing hints at incongruent vaporisation. Checked by reading. Remaining: Documentation.
- **GAS verifier M5** partly fixed. SiCl4/Ar with only Si(s) listed now returns None instead of raising. With Zn vapour and Zn(s) added, the same call still raises 'Solid composition {Si: 1.0} cannot be balanced from active gas species'. Remaining: FV-7.
- **GAS verifier M7** not fixed. Mixed element and species keys still give 'Unknown feed keys []; valid elements=(Se, Zn), species=(Zn, Se2)'. Remaining: Cosmetic.

### Status: powder XRD, leaching, containers, solid-state synthesis, annealing (WP3, WP7, WP8)

Fixed: XRD-3, XRD-7, PBX-1, PBX-4, SAT-02, SAT-03, SAT-04, SAT-05, SAT-06, SAT-12, SAT-17, SAT-18, SAT-22, SAT-verifier-M2, SAT-verifier-M4, XRD-verifier-M1, XRD-verifier-M3, XRD-verifier-M4, XRD-verifier-M5.

- **XRD-1** partly fixed. All 85 rows compared with gemmi it92 for s=0-2. The Thomas-Fermi fallback is gone, and most rows agree within 0.005 e. Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Lu, Hf, Ta, Re, Os, Ir, Tl and Th do not (0.4-3.9 e). 50/50 wt% PbTe/Si with my own reference pattern gives 49.6 (old 41.9). Remaining: 16 rows are not ITC values (FS-4). Tc, Pm, Th and U have no atomic mass (FS-1).
- **XRD-2** partly fixed. Cu Ka Fe f'=-1.134, f''=3.197. NiO/Si true 50 gives 50.0 (old 41.0). f'' sign flip changes the powder sum by <1e-15, so Friedel averaging is right. Heavy elements are wrong: Cu Ka Pb f'' 12.995 vs 8.501 (gemmi Cromer-Liberman). Mo Ka Pt/Si gives 55.0, while the old code gave 48.7. Remaining: Heavy elements and L edges are wrong, and Mo with Pt/Au is worse than before (FS-3). The formula diverges away from Cu/Co/Mo Ka1 (FS-2).
- **XRD-4** not fixed. No occupancy handling was added: grep for 'occupanc' and 'mixed' in powder_xrd.py finds nothing, and the site model is unchanged between the two commits. By reading only; I did not rerun a mixed-site CIF. Remaining: Everything.
- **XRD-5** partly fixed. One peak and one parameter now gives sigma = NaN instead of 0. 2000 noisy quartz fits: scatter of a 5.87e-4 against quoted sigma 5.44e-4. A 0.05 deg zero shift moves a by 9.9 sigma and c by 5.5 sigma. Remaining: Zero shift and sample displacement are neither fitted nor mentioned.
- **XRD-6** not fixed. The formula itself is exact (6.9e-15 against enumeration of 3^8 stacks), but grep for 'origin' and 'boundary' in the docstring finds nothing about where block form factors must be referred. Remaining: One sentence on the origin convention.
- **XRD-8** not fixed. Missing third phase, true 40/30/30, gives 57.2/42.8 with r_wp 0.601. No docstring text on normalisation to the listed phases, amorphous content or a missing phase. Flat data now returns 23/77 with r_wp 0.000 instead of zeros. Remaining: Documentation. Flat data should give NaN or a warning, not an arbitrary 23/77.
- **PBX-2** not fixed. At the default 1e-6 M, BaSO4 and CaF2 as flux still give a selective window at every pH 0-14 (119 and 161 meV). The docstring does not state the activity convention. Remaining: Default activity or a warning for sparingly soluble salts, plus documentation.
- **PBX-3** partly fixed. T different from 298.15 K without entropies and h2o_gibbs_eV now raises ValueError. With both supplied, Zn2+/ZnO at 353 K crosses at pH 3.59 or 4.52 depending on which undocumented entropy/water convention is used; the hand value is 4.52. Remaining: find_selective_leaching_window cannot be used above 298.15 K, and the entropy convention is undocumented (FS-13).
- **PBX-5** not fixed. CaCO3, pH 10, 1e-2 M: is_thermodynamically_stable=True, energy 0.0, yet decomposition_products={'Ca2+': 1.0, 'HCO3-': 1.0} and dissolved_aqueous_products=('Ca2+','HCO3-'). Not explained in the report class. Remaining: Empty the lists for a stable phase or document them.
- **SAT-01** partly fixed. K2CO3 on quartz and BaO on Al2O3 without product phases give status 'unknown', has_reaction_product_data=False and a warning. With product data the result is 'incompatible'. Remaining: There is no way to state that no products exist, so inert pairs such as Pt or Au never reach 'safe'. Correction by the second check: cont3.py. The guard is satisfied by any one phase that shares an element with both sides. K2CO3 on quartz at 1173 K without Si phases gives 'unknown'; adding only SiC gives 'safe', has_reaction_product_data=True and no warning. BaCuO2 in Al2O3 with only CuAlO2 in the pool gives 'safe', no warning; adding BaAl2O4 gives 'incompatible', -186.2 meV/atom.
- **SAT-07** not fixed. Hoop stresses equal the closed form (6.000 and 4.891 MPa), but 1420 K/12 bar and 1470 K/10 bar in a 10/12 mm tube still return is_safe=True, and an evacuated 0.2 mm wall at 1472 K gives SF=inf, safe. Remaining: Design stress, creep and collapse are neither handled nor documented.
- **SAT-08** not fixed. V0/V+/V2+ on 3 O sites: concentrations 3.000 + 3.000 + 1.155, delta = -7.15 on 3 sites. No warning. Remaining: Shared-site occupancy, or an error when the sum exceeds the site count.
- **SAT-09** partly fixed. surface_concentration is now 1.000 for a Dirichlet surface. Uptake with the default 80 cells is unchanged against the exact series: -57.9% at Fo=1e-5, -31.4% at 3.5e-5, -12.0% at 1e-4, no warning. Remaining: Grid resolution or a warning at small Fo.
- **SAT-10** not fixed. BaCO3 + TiO2 -> BaTiO3 with CO2 in the pool still raises "cannot balance target 'BaTiO3' non-negatively", closed or with O open. The message does not mention opening C. Remaining: By-products or a better message.
- **SAT-11** not fixed. A-B-C-D test: three different non-direct precursor sets, two different first steps (-250 and -150 meV/atom), all report final_step -25.000. Docstring unchanged. Remaining: Documentation of the field as the inverse hull depth.
- **SAT-13** not fixed. ttt_kinetics.py is byte-identical in the two commits, so the docstring still calls the rate exact. Not rerun. Remaining: A caveat on the isokinetic (additivity) assumption.
- **SAT-14** not fixed. ttt_kinetics.py is byte-identical. evaluate_cct_and_critical_cooling_rate still has no site-density argument (signature printed). Not rerun. Remaining: Documentation or a site-density input.
- **SAT-15** partly fixed. Formation-energy pool at T with auto-added container: -204.63 meV/atom, hand -204.632 (old: 'safe'). DFT total-energy pool: still a false -5724.06 'incompatible'. Pool with H298 only: -801.46 instead of -204.6. Remaining: The convention is guessed from 'any entropy non-zero', stated only in an inline comment, with no warning.
- **SAT-16** not fixed. V_O 0.5 eV, 1200 K, 1e-15 bar: delta = -7.04e-5 with the default Nc=1 and -9.25e-7 with Nc=1.506e-3, a factor 76, as before. The 300 K reference is still undocumented. Remaining: Default value and documentation.
- **SAT-19** not fixed. The module header still reads 'exact Carslaw-Jaeger series) across slab, cylinder, and sphere geometries'; the exact series accepts only slab and sphere. Remaining: One phrase in the header.
- **SAT-20** not fixed. Pair reaction gives -136.400 meV/atom and lists leftover TiO2 0.0027; the exact stoichiometric optimum is -137.500. Same numbers in old and new code. Remaining: Solve for the kink instead of a 41-point grid.
- **SAT-21** not fixed. ttt_kinetics.py is byte-identical between the two commits, so no edge flag exists. Not rerun. Remaining: A flag when the nose is at the grid edge.
- **SAT-verifier-M1** partly fixed. BaTiO3 80 meV/atom above the hull in Au or MgO: attack 0, no longer blamed on the container, with a sample-instability warning. The pair-reaction function still reports ABO3 + inert C as reactive: x=0.02, -78.4 meV/atom, products AO+BO2. Remaining: evaluate_interfacial_pair_reaction still counts a precursor's own decomposition as an interface reaction.
- **SAT-verifier-M3** not fixed. V_O(2+) and O_i(2-), approaching the stoichiometric point: code Darken factor 0.130, 0.048, 0.0050, then None; my defect-normalised factor stays at 1.013. Remaining: Definition of the factor, or documentation.
- **SAT-verifier-M5** not fixed. Nc 1.5e-3, 1200 K: donor 0.05 per f.u. gives Ef-Ec = 0.148 eV, 0.2 gives 0.291 eV, identical to the original report (Fermi-Dirac 0.292 and 0.805). No text on Boltzmann statistics. Remaining: Documentation or a warning.
- **SAT-verifier-M6** not fixed. invert_spherical_diffusion_alpha(1e-15) still returns 4.768e-7 for Carter, Ginstling-Brounshtein and Jander; the right value is 9.5e-8. Remaining: No practical effect.
- **XRD-verifier-M2** partly fixed for cell mismatch, but regressed for phases that are listed and absent. MgO/Si true 50/50 with cell error +0.1 to +1.4% gives 49.9-50.2 (old 44.8 to 1.3). Lines 1.5, 2 and 4 times broader still give 44.1, 39.2 and 26.5. Remaining: Width mismatch is neither handled nor documented. Similar lattices can be swapped (FS-5), and non-uniform grids are not refined (FS-6). Correction by the second check: fs6.py, pure sample with counting noise, lines 1.2 times broader than simulated. Pure MgO, list MgO+NiO: NiO 4.8 wt% (old 0.2). Pure SrTiO3, list +LaFeO3: 6.6-7.9 (old 2.0). At 1.5 times: NiO 11.0-11.6 (old 0.5), LaFeO3 14.4-15.9 (old 5.2). See 'missed'.
- **VER-1** partly fixed. New checks: Te f0, Fe f'/f'', MgO/Si absences, Fe E0. In-memory errors that still pass the record and all unit tests: LP factor = 1, Mg form factor replaced by Ca (record only), CO3^2- off by 20 kJ/mol, 51 extended ion energies off by 2 eV, all f'/f'' set to 0 or -3x except Fe. Remaining: No comparison with a published powder pattern or tabulated ion energies. See FS-14.

### Status: tests, cross-checks and documents (WP10)

Fixed: CT-2, SAT-12, CT-3, CT-4, CT-8, CT-10, CT-13, CD-2, MF8, CD-5, CD-8, CD verifier item 1, CD verifier item 2, CD verifier item 3, PSV-1, eos-gas-8, PSV-2, PSV-3, PSV-4, PSV-5, PSV-6, PSV-10, PSV-11, PSV verifier M1, PSV verifier M2, PSV verifier M4.

- **VER-1** partly fixed. Real rocksalt MgO, unmixing and leaching-window calls are now in the record. But Lorentz factor 1/cos dropped (X05), Debye-Waller sign (X06), s x2 (X07), Cu Ka1 = 1.5450 A (X08) and dGf(CO3^2-) +20 kJ/mol (B05) still survive tests and record. Remaining: No published intensity, wavelength or ion energy is compared. Unmixing mixes patterns from the same simulator.
- **CT-1** partly fixed. 63 own mutations in the seven synthesis modules: 16 killed, 47 survive tests and record. Killed now: Matthews-Blakeslee 8pi, BCF length, Grove um/h, CNT barrier, JMAK u^3. Survive: BCF growth rate x1e4 (V11), Hertz-Knudsen um/h (V14), annealing Arrhenius sign (A06), buffer entropies (A07), ampoule fill at 298 K (C08). Remaining: Absolute growth rates, buffers, Arrhenius law, XRD intensities and ion table are unprotected.
- **CT-5** not fixed. tests/test_synthesis_suite.py still asserts |res - ht| <= 1e-12 with good = ht, the same object. Header line 9 and the inline comment still promise 'O(log N) vs direct O(N^2)'. Hendricks-Teller intensity x1.004 (X12) passes tests and record. Remaining: Move the direct sum into the unit test, or correct the comment. The record tolerance was loosened from 1e-8 to 5e-3.
- **CT-6** partly fixed. Unmixing, find_selective_leaching_window, +1/4 slope and JMAK are now evaluated in cross_check.py. Remaining: New false claim: the container record and references.md say Pt oxide pressure is compared, but evaluate_pt_volatile_oxide_pressure_bar is never called there (FT-7).
- **CT-7** partly fixed. Carter kinetics has its own ODE; Grove, MB and Ni/NiO have references. pKa and water window still compare the ion table with itself, declared analytic: CO3^2- +20 kJ/mol (B05), H2O -228.57 (B06) and wrong Bi3+/Eu3+/Ce4+ (B07) all survive. Remaining: Assert pKa2 = 10.33, E0 values and dGf(H2O) against numbers not taken from the table.
- **CT-9** not fixed. tests/test_vapor_growth.py (about lines 147-171) still uses builtin max(max_err_g, abs(...)) starting at 0.0, so NaN is dropped there. A NaN Gibbs energy (V18) is now caught, but by a different test and by two records. Remaining: Replace the accumulator with worst(). Practical exposure is small because of the other catches.
- **CT-11** partly fixed. CHANGELOG 0.12.0 lists the modules; all 92 names exist. The 12 references of section 18 match Crossref (authors, volume, pages, year, DOI). Suite title updated. Remaining: No prose documentation: physics_validation.md does not mention the new modules, README only in the generated matrix row.
- **CT-12** not fixed. The records still give no tolerance origin and no negative control, and several tolerances were loosened by merging components (1e-8 to 5e-3; 1e-10 to 1e-4; 1e-8 to 1e-4). Remaining: See FT-6.
- **CD-1** partly fixed. The record now builds the transfer matrix from Boltzmann energies. J sign (M18) gives 0.96 and patch size ignored (M19) gives 0.46 against 1e-11: killed by the record. Unit tests kill neither. Fidelity counting only AB (M20) survives both. Remaining: Fidelity is unprotected; the deleted 1602847 Ising test was not restored, although that file still passes unmodified.
- **MF9** partly fixed. A flipped Boltzmann sign (M18) no longer passes: record error 0.96 against 1e-11. Remaining: Unit tests alone still pass; fidelity (M20) unprotected.
- **CD-3** not fixed. The formulas that survived before still survive: solid-solution base energy sign (M13), mixing term x2 (M14), crystallized fraction 1-f for line compound and solid solution (M15, M16), least instead of most supersaturated competitor (M22). None is killed by tests or record. Remaining: Path window, solid-solution branch and evaporation need reference values. My own integrations agree with the present code.
- **CD-4** not fixed. 2D nucleation supersaturation x0.5 (M17) and zero-mole component handling (M23) survive. Of 22 melt_growth mutations only M02, M18 and M19 are killed. Control k_BT x1.1 (MC1) is killed by test and record. Remaining: Nucleation and most older formulas have no absolute check.
- **CD-6** partly fixed. Version is now 0.12.0 and the new functions are listed. Remaining: Behaviour changes are missing: XRD anomalous dispersion default on, lattice-strain unmixing default, CVD equilibrate default, AlO2- moved, max_iter 120 to 500, min_bulk_weight 0.5 to 0.55, changed partition/Scheil/domain numbers (FT-7).
- **CD-7** not fixed. Nine FLEX mutations against the matching tests and the suite: 8 survive, including pin target zero in mode='full' (F08), coarse scan failure labelled Stoner (F06), Stoner factor at full interaction (F01), invented stage-2 eigenvalue (F05). Only the missing-irrep status (F03) is killed. Remaining: The FLEX fixes can still be undone without a failure. I ran narrow -k selections because the full files take 230 s.
- **CD-9** partly fixed. Six assert_falsifiable calls in test_melt_growth.py; strong attraction now has one. Remaining: Inverse feed and Wulff have none. The FLEX test header still says 'Each check has a negative control', which is not true.
- **CD verifier item 4** partly fixed. Override/map tests are back; J sign and patch size are caught by the record. Remaining: Fidelity AB-only (M20) still survives. Copying the old Ising test back would cost nothing, it passes.
- **CD verifier item 5** not fixed. The inverse-feed 'independent chemical potential balance' still calls the module's own chemical_potentials_eV and excess_chemical_potentials_eV. Remaining: Write the potentials out in the test.
- **CD verifier item 6** not fixed. docs/cross_verification_matrix.md:35 and the .ja file still list Gibbs-Duhem and 1D Ising Markov; physics_validation.md:194-195 still says 75/75, 172 checks, 18 literature. Actual: 85, 194, 20. Remaining: Update both documents in both languages.
- **CD verifier item 7** not tested. C++ guards behind the Python guard; cpp/ is unchanged by the fix commit. Remaining: Not run.
- **PSV-7** not fixed. Rydberg to Hartree (P20), GPa conversion 1/150.2 (P21) and O2/N2 entropies swapped (P22) still survive tests and records. Remaining: Pin these constants to external numbers.
- **PSV-8** partly fixed. Metastable host (P11), transition filtering (P12) and upward crossing (P14) are now killed. All probe displacements dropped (P23) still survives. Remaining: LP limits (P01 to P06), displacements, open-element check (P18).
- **PSV-9** not fixed. bm_entries still asserts dH - dE - PdV = 0 (tests/test_phase_stability.py:203-213), an identity. The '# analytic: identical NIST-JANAF' tag at tests/test_vapor_growth.py:97 is unchanged. Remaining: Assert dE against an outside number and correct the tag. The Fe/FeO case uses a synthetic hull.
- **PSV-12** partly fixed. The host, transition and upward-crossing branches now have tests. Remaining: grep: no test or cross-check uses b0_prime_fixed=, refine_transitions=, .trajectory( or enthalpy_eV_per_atom(; pivot cap and tau-list branches also untested.
- **PSV verifier M3** not fixed. docs/physics_validation.md:194-195 still reports 75/75 modules, 172 checks, 18 literature; actual 85, 194, 20. Remaining: Update .md and .ja.
- **PSV verifier M5** not fixed. The Landau parity test still uses only a mirror, for which R equals its inverse. Remaining: Add an operation that is not its own inverse.
- **RL-8** partly fixed. The metastable-host bug is now caught (P11 killed). A probe builder that ignores all displacements (P23) still passes everything. Remaining: Assert displaced coordinates of a probe structure.
- **flexfix-8** not fixed. The pin test still calls noninteracting_reference, the same code as the tested target, and calls it independent. Zero pin target in mode='full' (F08) survives, also with the pin_holds selection. Remaining: Use a separate Fermi sum.
- **VK-5** partly fixed. Independent BVP, MB root, Grove factors and Rayleigh now reject V08, V12, V15 and V16. Remaining: Survive: BCF growth rate x1e4 (V11), spiral spacing (V13), Hertz-Knudsen hour/minute (V14), nm/min field x60 (V17), parasitic margin sign (V05), drift limit (V09).
- **GAS-7** partly fixed. A new scale test (1e-9 mol feed) fails on the old source, and feeds down to 1e-14 mol agree with 1 mol within 2.2e-16. NaN Gibbs energy is rejected. Remaining: Undoing the three feed-scale changes separately or together (V01, V02, V03, V19) passes all tests.

### FH-1: New unknown-open-element guard makes container and interface audits crash for oxygen-free samples

- Status: **partly confirmed**, crash; introduced by the fix: true
- Location: src/equipoise/phase_stability.py:772-778; callers src/equipoise/container_compatibility.py:308, :352 and solid_state_synthesis.py:351
- Claim: The container audit raises only when O2 gas is the only O-bearing entry in the pool. A pool with no O at all works, and so does one with any oxide. The report's text says any oxygen-free sample and container fails, which is too wide. The pair function and rank_precursor_reaction_pathways (a caller the report did not list) raise for every oxygen-free pool with an explicit open O potential.
- Evidence: v1.py, my own pool: MoS2, Mo, S, Au2S, Au, Pt, PtS at 900 K with the default p_o2_bar.
New code:
'Pt no O in pool -> safe'
'Pt pool+O2 -> ValueError open_chemical_potentials_eV specifies element(s) ['O'] absent from entries'
'Pt pool+O2, pO2=0 -> safe'
'Pt pool+O2+MoO3 -> incompatible' (no error)
Au raises in the same single case.
The old code returned a verdict in every case.
evaluate_interfacial_pair_reaction(Ni, Al, open O) raises with and without O2 in the pool. Old: (-600.0, ('NiAl',)).
rank_precursor_reaction_pathways(NiAl from Ni+Al, open O) also raises. Old: -600.0.
By reading, O is coupled only when some pool entry contains O (any_has_o), so an oxygen-free pool never reaches the guard.
- Impact: Low to moderate. It needs an oxygen-free system with O2 listed but no oxide, or an explicit open O on a metal pair. It fails loudly with a clear message. Workaround: p_o2_bar=0, or add an oxide. Callers should drop absent open elements.

### FH-2: target_irrep retry runs an unconverged Arnoldi solve without a flag and can still report an existing mode as not found

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/fluctuation_instability.py:743-776 (FLEX), :508-540 (Eliashberg); warnings at :778-783
- Claim: When the target irrep is missing, the gap is solved again with n_eig = max(3*gap_n_eig, 12) but the same gap_max_iter=40. That solve normally does not converge for 12 modes, and its converged flag is neither checked nor reported. The result can be a false target_irrep_not_found, which depends on the seed. The user is told that the mode was not found, not that the solver stopped early. Setting gap_n_eig=12 directly at 40 iterations can also give a wrong eigenvalue without a warning.
- Second check adds: As stated, and stronger. For the B2g channel at nk=16 the default retry failed for every seed in both systems I searched. If the user raises gap_n_eig to 12, the search can silently return an eigenvalue with the wrong sign. The retry's converged flag is never read.
- Evidence: f4.py, five FLEX cases of my own (nk 16 or 20) against a converged n_eig=24, max_iter=600 reference. Solves with the retry settings (n_eig=12, 40 iterations): 'retry-like solves 30 unconverged 30 with a wrong or missing irrep 13'. In one of them A1g=0.102 is missed.
f11.py, search for B2g with default gap settings, nk=16, (t2, U, n) = (0.15, 3.2, 0.85) and (0.2, 3.0, 0.8), h_ij = -t2 on second neighbours: 8 of 8 seeds return target_irrep_not_found. The reference values at kT=0.05 are 0.05206 and 0.01841.
gap_n_eig=12, max_iter=40: 6 of 8 runs report a wrong eigenvalue, e.g. -0.08115 instead of +0.05206 and -0.01895 instead of +0.01841, with 'nwarn 0'.
In two other systems the unconverged retry gave the right values (12 of 12 solves).
- Impact: Low to moderate. Only subleading channels with small eigenvalues are affected, so no false instability results. A user comparing channels gets 'not found' or a wrong value. Raising gap_max_iter for the retry and reporting gap convergence would solve most of it.

### FH-3: QE vc-relax stopped after the first step still pairs the first energy with the second cell

- Status: **confirmed**, robustness; introduced by the fix: false
- Location: src/equipoise/phase_stability.py ~:1290 (if not cell_blocks: cell_blocks = list(cell_pat.finditer(txt)))
- Claim: The fix takes the last CELL_PARAMETERS block before the final energy. After one completed step there is none before it, because the starting cell is printed only as 'crystal axes' and 'unit-cell volume'. The new fallback then takes the first block of the whole file, which is the cell of step 2. Energy and volume again belong to different cells, with no warning. The old code had the same error. The fallback should use the initial unit-cell volume instead.
- Second check adds: As stated. I rate it robustness, as the earlier audit rated eos-gas-5. The module documents 'converged' outputs only, and metadata['bfgs_converged'] is False. The new docstring sentence 'volume consistent with that final converged energy step' is wrong for this one case.
- Evidence: q1.py, my own synthetic vc-relax with cells of 60, 55, 52 and 51 A^3, written with CELL_PARAMETERS in angstrom, bohr and alat, cut after n energies.
New code: 'n 1 V 55.0 expected 60.0', 'n 2 V 55.0 expected 55.0', 'n 3 V 52.0 expected 52.0', 'n 4 V 51.0 expected 51.0'. All three units behave the same.
Old code: n=1, 2 and 3 are all wrong.
The correct 'unit-cell volume = ... (a.u.)^3' is in the text, but the fallback takes the first CELL_PARAMETERS block of the whole file.
- Impact: Narrow: a vc-relax that ended after exactly one energy. The error is then large and silent unless the metadata is checked. It is a one-line fix: use the initial unit-cell volume when no block precedes the energy.

### FH-4: Landau fit silently stopped extrapolating P_c when the grid lies below the transition, and misses softening modes with relaxed points

- Status: **partly confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/phase_stability.py:2180-2205 (fit_landau_soft_mode_pressure)
- Claim: Returning None when the grid does not bracket the transition is what the handoff asked for, so it is a deliberate change and not a coding error. The defects are that it is undocumented and comes without a warning, and that the collapsed-point extrapolation covers only modes that stiffen with pressure.
- Evidence: l1.py, exact quartic data.
Stiffening mode, true Pc=12, grid (0,4,9): new 'Pc=None ext=False nwarn=0', old 'Pc=12.0 ext=True'.
Softening mode, true Pc=30, grid (0,10,25): new None, old 0.0 (wrong).
Mirror case: softening, relaxed points (0,8,20,30), true 14, two fitted points with A=-6.6 and -17.6: None.
Stiffening relaxed (0,6,14,25), true 11: 11.0 with ext=True. Old: 14.
AUDIT_HANDOFF.md:84 (PS-6) asks for this behaviour: look for a sign change in both directions and return None if there is none. The docstring and CHANGELOG do not mention that extrapolation was removed.
- Impact: Low to moderate. No wrong number is returned, and the per-pressure A values allow extrapolation by hand. Users who relied on the flagged extrapolation lose it without notice.

### FH-5: Tc search reports instability_found although refinement failed and the bracket is far wider than kt_rel_tol

- Status: **partly confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/fluctuation_instability.py:983-1003 and the final interpolation
- Claim: The status is justified, because a converged bracket does contain the crossing. The result does expose the failure: bracket_kT shows the width and a warning names the failed refinement. What is missing is a machine-readable 'not refined to tolerance' flag. eigenvalue_at_solution is not an evaluated number, which repeats flexfix-verifier-3 and predates the fix.
- Evidence: f5.py, own case t2=0.12, U=3.4, n=0.86, target 0.45, reference kT 0.092839. Points within 3% of the root were forced unconverged.
New: 'instability_found kT=0.092846 eig=0.45 br=(0.08870, 0.09563) nev=20', plus a 'Stage 2 refinement ... failed' warning. The error is 0.01% and the bracket is 7.5% wide against kt_rel_tol 1%.
Old: kT=0.09565 (3.0% high), with a bracket that does not contain the root, 10 evaluations.
Both new bracket ends are converged points on either side of the target. By reading, eigenvalue_at_solution equals the target by construction.
- Impact: Low. The returned kT was accurate to 0.01% in my case. The cost is about twice as many FLEX solves. The failures were injected.

### FH-6: Host-conflict check ignores bulk modulus and reference pressure, so a same-name host can still give thousands of eV

- Status: **confirmed**, robustness; introduced by the fix: false
- Location: src/equipoise/phase_stability.py:1724-1740 (estimate_dilute_substitution_solubility)
- Claim: The new check raises if a host object has the same name as a hull entry but another energy or volume. It does not compare bulk_modulus_GPa, bulk_modulus_prime or reference_pressure_GPa. At nonzero pressure these change the enthalpy, so the hull and the probe use different host enthalpies, and the difference is divided by the small probe fraction. The result is absurd, but it is returned with host_is_on_hull=True.
- Second check adds: As stated. The solubility becomes 1.0, full occupation of the site, with host_is_on_hull=True. The gap was there before the fix, and the new check closes only the energy and volume part of it.
- Evidence: s1.py, LiCoO2-type host with 12 formula units per cell, equal name, composition, energy and volume. The hull entry has no bulk modulus and the host object has 150 GPa.
'FH6 P 5.0 pool noB host B -194.1738 True y 1.0'
'FH6 P 20.0 pool noB host B -2731.6327 True y 1.0'
Reference with identical entries: 1.0072 eV at 5 GPa and 1.629 eV at 20 GPa.
At P=0 all variants agree (0.8 eV). The old code gives the same wrong values. With consistent entries, 200 random cases agree with a HiGHS hull slope to 5.8e-11 eV.
- Impact: Low. It needs two versions of the same phase and P > 0. The enthalpy is visibly absurd, but the solubility value alone looks plausible. Comparing the enthalpies at the working pressure would close it.

### FH-7: Ordinary noise in probe energies makes stable hard modes 'first-order' with NaN equilibrium Q

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/phase_stability.py:2150-2180 (is_first_ord = b_val <= 0.0)
- Claim: Any fitted B <= 0 is now declared a first-order transition, and equilibrium_Q and the minimum enthalpy become NaN. For small probe amplitudes the quartic term is far below the DFT noise, so the sign of B is random. A mode that is clearly stable (A > 0, energies rising with Q) is then flagged first-order in about 40% of the points. The old code returned Q=0 there, which was right. The uncertainty of B is not considered. The critical pressure itself is not affected.
- Second check adds: As stated, but the rate depends strongly on Q and B. It is a few to 20% of the points for probes at Q of 0.3 to 1. The 40% in the report belongs mainly to small amplitudes (Q of 0.1 to 0.5). It appears when the noise-induced error of B is comparable to B.
- Evidence: l1.py, stable mode A=2+0.3P, B=+3, 300 noisy data sets at 3 pressures. Listed: fraction of points flagged first-order, and fraction of reports with a warning.
noise 0.02 meV/atom, Q (0.4,0.8): 0.002 and 0.007
noise 0.05, Q (0.4,0.8): 0.129 and 0.35
noise 0.02, Q (0.3,0.6): 0.198 and 0.483
noise 0.1, Q (0.5,1.0): 0.087 and 0.243
noise 0.1, Q (0.4,0.7,1.0,1.2): 0.041 and 0.123
Old code: no NaN and no flag. Its Pc was wrong (0.0) in all of them.
- Impact: Low to moderate. Energy differences within one cell are usually more precise than absolute DFT energies, so noise of 0.05 meV/atom is pessimistic but possible. The consequence is a false warning and NaN fields; P_c is not affected.

### FH-8: The QE parser fix and most FLEX search fixes have no regression test: the old code passes

- Status: **confirmed**, misleading_verification; introduced by the fix: false
- Location: tests/test_phase_stability.py; tests/test_flex_occupation_pin_and_guards.py; tests/test_fluctuation_streaming_and_instability.py
- Claim: The commit adds one phase_stability test (host, polymorph, reference pressure, Landau) and one FLEX test (nonexistent irrep). Nothing tests the repaired QE parser, the alpha factor of unconverged NumPy runs, the order of the convergence and Stoner checks, the stage 2 bracket or the Stoner bracket. The guards for unknown open elements, host conflicts, grid nodes, collapsed Landau points and first-order flags can also be removed without any test failing.
- Second check adds: As stated. For the NumPy Stoner bug it also holds when the two complete FLEX test files are run.
- Evidence: mutrun.py on my own copy, running four test files (29 tests) and the phase_stability check record.
'old QE parser ran [29] fails [] | CC 7.1e-15 PASS'
'no open-el guard ran [29] fails []'
'B<=0 flag off ran [29] fails []'
Control: 'host term old' fails 1 test and 'E(V) x2' fails 1 test plus the record.
fxmut.py, both complete FLEX test files with the NumPy bug restored (alpha at full U, Stoner check before convergence): "['15'] [] OK 721".
I did not finish the stage 2 mutant on the complete files. The report ran it on selected tests only.
- Impact: The present code is correct in these places. A later refactoring could bring back the false Stoner verdict or the doubled composition without CI noticing.

### FH-9: The 'independent' Birch-Murnaghan and hull record uses the module's own GPa*A^3 constant

- Status: **confirmed**, misleading_verification; introduced by the fix: false
- Location: src/equipoise/cross_check.py:4603-4672 (record at :5439)
- Claim: The rewritten record evaluates its own strain formula and a signed hull distance, which is a real improvement. But the reference uses EV_PER_GPA_ANGSTROM3 from phase_stability, so an error in that constant cancels. The P*V term, all transition pressures and the pressure hull depend on it. The new unit test also builds its expected P_c from the same constant. The Rydberg constant of the QE parser is not checked either. Comparing with e*1e21 from CODATA would close it.
- Second check adds: As stated. The record tests the E(V) and P(V) formulas, the inversion and the hull distance, but not the GPa*A^3 or Rydberg constants.
- Evidence: mutrun.py, own mutants.
'EV const x1.05 ran [29] fails [] | CC phase_stability_birch_murnaghan_and_pdv_hull 6.2e-14 PASS'
'RY 27.2 ran [29] fails [] | CC 7.1e-15 PASS'
Negative control: 'E(V) x2 ... CC 0.5000000000000008 FAIL'.
By reading cross_check.py, k0_ev_ref, h_p_exact and h_ref_ab all use ps_mod.EV_PER_GPA_ANGSTROM3, so the constant cancels.
The constant itself is right: 1/160.2176634. My scripts use 1e-21/1.602176634e-19 and agree with the module to 7e-13 eV.
- Impact: Low today, because the constants are correct. One assertion against CODATA for each constant would close it.

### FM-1: Any liquid component with 0 moles stops solid-solution crystallisation completely: 0 crystal, no error

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, simulate_flux_evaporation_and_cooling, _solve_y_at_dn (checks float(np.min(n_rem)) <= 0.0) and the below-solidus lstsq test
- Claim: The new two-phase solver requires every component of the remaining melt to be strictly positive. If any endmember of the liquid model has zero moles (undoped member of a dopant series, or an unused second flux), every trial fails, the scan stops at its first point, and the function returns no crystal at every temperature. The below-solidus test also fails, because the missing component is treated as a possible liquid. The only signs are is_saturated=False and a negative driving force. The old code handled this correctly.
- Second check adds: As stated. Only simulate_flux_evaporation_and_cooling with a SolidSolutionPhaseSpec is affected, and only for components that are exactly 0 at the start of a step.
- Evidence: a1.py: (Ni,Mg)O from KF, 2000->1500 K. Own yield for pure NiO is 0.042915.
NEW with MgO=0: 'fu 0.000000 onset None dg_end -0.0143 sat False'. With MgO=1e-10: 0.042915.
NEW with an unused KCl=0 in the liquid model, NiO .28, MgO .02: 'fu 0.000000 onset None'. With KCl=1e-9: 0.079386, which equals my sequential flash (b1.py, 0.07939).
OLD gives 0.042915 and 0.074102 for the same inputs.
The liquidus and path-window functions handle the zero correctly (1542.37 K and 1105.57 K, both equal to my values). Only the flux function is affected.
b14.py: 1e-20 mol of dopant works, and so does a strongly preferred dopant that is used up during the ramp. The failure needs an exact zero.
- Impact: High. An undoped series member or an unused flux in a shared liquid model silently gives zero yield. Passing 1e-10 mol instead of 0 avoids it.

### FM-2: Flux function with `sublattice` breaks element balance when site_multiplicity differs from the endmember coefficient: oxide yields are halved

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, simulate_flux_evaporation_and_cooling, sub_n_mat construction (nu_fixed[lc]=0, then col[lc] += site_multiplicity)
- Claim: The host amount removed from the melt is wrong in two cases: (a) an endmember holds more than one site cation and M counts cations; (b) the substituted element also sits on another site. Per-cation endmembers on a fully substituted site are right. For (a), M=1 is an undocumented workaround.
- Evidence: a2.py, Sm2O3 from PbO to 1400 K, own undoped yield 0.265976.
NEW, Sm2O3 endmember, M=2: fu 0.132988; the melt loses 0.53195 Sm while the crystal holds 0.26598; sat True. M=1 gives 0.265976. OLD with M=2: 0.265976.
Per-cation endmembers (SmO1.5, M=2): balanced, fu 0.053975, dopant removed.
Per-cation endmembers with Cr on the octahedral site of Y3Al5O12 (M=2 of 5 Al): NEW removes 'Al 1.989, Cr 0.011' per formula unit where 4.989 Al is needed, fu 0.04988 against 0.04685. OLD removes 5.0 Al.
The garnet case involves no convention question.
- Impact: High for sesquioxide endmembers (yield halved) and for partial-site doping in garnets. No warning is given and is_saturated is True.

### FM-3: Solid-solution step returns an unconverged composition and amount silently when one step solidifies most of the solute

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, _solve_y_at_dn (damp = 0.5, 45 iterations, then `return y_cur, dg`), and the 15-iteration droplet test
- Claim: The fixed point fails when one step moves more than about 75 % of any single species into the solid, including a minor preferred one. 'Negligible for ramps' holds with flux present, but not near a melting minimum or eutectic. The old code was worse at these holds, so this is an incomplete repair.
- Evidence: a3.py, own Rachford-Rice flash, published fusion data, one hold.
Cu0.6Ni0.4 at 1500 K: exact fs 0.84151, y_Cu 0.58900; code 0.88347, 0.56266, dg 9.3e-3, sat True.
Olivine Fo50 at 1700 K: exact 0.72357, y 0.64703; code 0.85831, 0.57593.
Fo50 in 50 % flux at 1300 K: exact 0.41412, 0.59125; code 0.34000, 0.72368.
b2.py shows the condition is per species, not total solute: MgO .003, NiO .297, KF .7 at 1400 K crystallises 42 % of the solute but 85 % of the Mg: y_Mg 0.01997 exact, 0.02273 code.
Ramps from flux are accurate (b1.py, worst error 1.3e-4).
Ramps near a melting minimum are not: see status_corrections, MN-verifier-1.
- Impact: Moderate to high. Yield errors of 5-20 % and composition errors up to 0.13 for a start below the liquidus. Near a melting minimum almost the whole charge is booked as solid.

### FM-4: Line compound with a k>1 dopant: a step from a supersaturated melt stops when the dopant runs out, yield up to 10 times too low

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, _equilibrate_step Branch B (dn_hi = 0.999999 * min(state/nu0), `if not bracketed: return ... dn_hi`)
- Claim: The dopant is now taken from the melt with the composition frozen at the start of the step, so the step length is limited by dopant exhaustion. For partition ratio k one step can crystallise at most about n_A/k, however small the dopant amount is. The still supersaturated melt is returned. This is the MN5 defect moved to line compounds. The old code gave the right yield here, with a wrong dopant balance. The yield recovers after about three further sub-steps, when the dopant has become negligible.
- Second check adds: As stated. The factor was 4 at a first grid point and 8 with n_substeps=1 in my runs. Default ramps that start above the liquidus end correctly.
- Evidence: a4.py, A .35, B .002, flux .648, own Rayleigh integration.
Hold at 1400 K, k=12.3: own fu 0.13054; NEW first point 0.03036 (dg -3.2e-2, sat True), second 0.05642, third 0.13055; OLD 0.12787 at once.
Hold, k=3.56: own 0.13003; NEW first point 0.10032 with sat True.
One-step ramp 1600->1300 K, n_substeps=1: own 0.21037; NEW 0.02542 (sat False); OLD 0.20794.
The default 4 sub-steps give 0.21037 at the end for 2 to 12 points, and y_B 0.009507 against own 0.00951.
The old code had the yield about right but the dopant content 10-18 times too high (0.098 to 0.174).
- Impact: Moderate. It affects the first grid point of runs that start supersaturated, and runs with one sub-step.

### FM-5: Solid-solution path window can still run out of steps and report no co-precipitating phase, also at the default 64 steps

- Status: **confirmed**, wrong_result; introduced by the fix: false
- Location: src/equipoise/melt_growth.py, compute_crystallization_path_window, solid-solution loop `for _ in range(n_steps)` with dxi capped at 0.90*max_dxi
- Claim: The step is capped at 90 % of the scarcest consumed species. A minor species that the crystal strongly prefers keeps the steps small, the fixed number of steps is used up before co-precipitation, and the last liquidus is returned as the co-precipitation temperature with phase None. The error does not fall steadily with n_path_steps. This was reported earlier (CD verifier item 2) and is only partly repaired. On my main case the old code at 64 steps still named the right phase, 34 K off.
- Second check adds: As stated, but the main Si-Ge-Sn case is a regression: the old code was within 0.3 K there and named F_s, the new code is 43.9 K too high with phase None. Other realistic systems are much better than before.
- Evidence: a5.py and a5b.py, own RK4 path, default n=64.
Si/Ge/Sn .05/.45/.5: own T_cop 503.35 K; NEW 547.26 K, phase None; OLD 503.09 K, F_s.
.01/.3/.69: NEW 508.14 K, None. .1/.2/.7: NEW 507.02 K, None. OLD gives 500.00 K, None, for both.
Six other systems at n=64 (NiO-MgO-KF three times, Cu-Ni-Bi twice, PbTe-SnTe-Te, ZnTe-CdTe-Te: seven runs in all) agree within 0.01 K with phase F_s; the old code was off by 0.4 to 13 K on the three I ran there.
n=16: NiO .295, MgO .005, KF .7 gives +20.5 K, None.
n=256 gives 503.35 K and F_s in all three Si-Ge-Sn cases.
- Impact: Moderate. Three of my ten cases at the default returned 'no competitor'. The window is too short, which is the safe side. n_path_steps=256 cured each of them.

### FM-6: Line-compound path stops at 99.9 % of the solute: refractory crystals from low-melting flux get an end temperature up to 334 K too high and 'no competitor'

- Status: **confirmed**, wrong_result; introduced by the fix: false
- Location: src/equipoise/melt_growth.py:1211, xi_max = 0.999 * min(xi_limits), and the final return with coprecipitating_phase=None
- Claim: The scan ends when 0.1 % of the initial solute is left. If the eutectic liquid holds less than that, which is normal for a refractory solute with a heat of fusion of 0.5-1 eV in a low-melting flux, no co-precipitation is found. The liquidus of that arbitrary last melt is returned as coprecipitation_temperature_K. The result does not say that the path was cut. The old code did the same, and the earlier audit missed it.
- Second check adds: As stated. It occurs when the eutectic solute content is below about 0.1 % of the starting solute.
- Evidence: a6.py, own ideal eutectic from x_A(T)+x_F(T)=1, published or typical fusion data.
Si from In, x=.1: own 429.74 K, x_E 2.8e-5; code 476.08 K, phase None, crystallised 0.0999.
Si from Ga: own 302.91 K; code 476.08 K, None.
Al2O3 from a 793 K flux (KVO3-like), x=.2: own 793.00 K; code 951.24 K, None, the same with n_path_steps=2000.
Correct where the eutectic liquid holds more than 0.1 % of the starting solute: Si-Sn at x=.05 (505.01 K), TiO2 (792.74 K), NiO (968.58 K), Al2O3-PbF2 (1101.81 K), all F_s.
The old code prints identical numbers.
- Impact: Moderate. Si from In or Ga and oxides from low-melting vanadates are normal cases. The end temperature is 46 to 173 K too high here, on the safe side, and 'no competitor' is false.

### FM-7: is_saturated is always True at the first grid point once any crystal forms, even far from equilibrium

- Status: **confirmed**, misleading_verification; introduced by the fix: false
- Location: src/equipoise/melt_growth.py, first FluxGrowthTrajectoryStep: is_saturated=bool(dn0 > 0.0 or dg0 <= 1.0e-9)
- Claim: Later steps test |dG| <= 1e-4 eV. The first step does not test dG at all once some crystal has formed, and any negative dG also passes. The first step is the one with the largest increment, where FM-3 and FM-4 occur, so the flag hides exactly those failures. This is what is left of the flag problem in MN5.
- Evidence: a3.py: olivine Fo50 at 1750 K, first point 'fu 0.68000 ... dg 9.1e-02 sat True' (exact fu 0.60312). The second point, with the same fu, gives 'sat False'.
a4.py: 'hold T 1400 k=12.34: 0.03036, dg -3.2e-02, True', then '0.05642, dg -2.5e-02, False'.
b2.py: (Sr,Ca)TiO3 at 1500 K gives 'dg -1.14e+00 sat True' at the first point.
The code line is is_saturated=bool(dn0 > 0.0 or dg0 <= 1.0e-9) for the first step, and abs(dg_end) <= 1e-4 for later steps.
- Impact: Moderate. driving_force_eV_per_fu is reported correctly and shows the problem, but the flag says the opposite at exactly the step where FM-3 and FM-4 occur.

### FM-8: Partition solver raises RuntimeError for strongly disfavoured species (more than about 155 kT), also without interaction

- Status: **confirmed**, crash; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, _minimize_sublattice_free_energy polish loop (60 iterations, step limited to 2 in ln y, start clipped at 1e-15)
- Claim: The first stage clips y at 1e-15 (ln y = -34.5) and the polish can move ln y by at most 120, so any species whose equilibrium ln y lies between about -155 and the cut-off at -680 cannot converge and the call fails. This also happens for omega=0, where the answer is a closed formula. Above the cut-off the species is dropped and the call works, so the failure is a band. The old code returned about 1e-15, which was harmless. The Scheil, inverse-feed and flux functions inherit the error.
- Second check adds: As stated, and it also affects the vapor partition function. For omega != 0 the failure has moved from about 20 kT to 155 kT, so only the omega=0 case is a regression.
- Evidence: a8.py, closed-form reference ln y = ln(x_B/x_A) - dE/kT.
At 500, 1000 and 1500 K, with w=0 and w=.05 eV: 20 to 150 kT are right to 2e-10 in ln y; 155, 160, 180, 250, 400, 600 and 680 kT all raise RuntimeError; 700 and 900 kT return 0.
At 1000 K the band is about 13.4 to 59 eV, at 500 K about 6.7 to 29 eV.
A 20 eV penalty at 1200 K makes the Scheil and flux functions raise (residual 4.258 eV). The old code ran.
The old code returned about 1e-15 for w=0. With w=.05 it raised at 20 kT, a case that now works.
vapor_growth.solve_vapor_solid_partitioning uses the same routine and also raises, at 12 eV and 800 K (b15.py).
- Impact: Low. It needs a forbidding penalty of roughly 7-60 eV. It fails loudly.

### FM-9: The new melt_growth code is almost untested: 15 of 16 mutations pass the unit tests and the cross-check

- Status: **confirmed**, misleading_verification; introduced by the fix: true
- Location: tests/test_melt_growth.py; src/equipoise/cross_check.py section 10
- Claim: The commit adds one test function, which covers the pO2 scan, the field map, one unknown reservoir key and strong-attraction partitioning. Nothing checks the rewritten flux function (mass balance, amounts, booked composition), the path bisection and midpoint step, the supersaturation audit, zero-mole exclusion, the exhaustion check or the liquidus rescan. FM-1 to FM-4 are in this untested code. The map still marks melt_growth as strongly verified.
- Second check adds: As stated. My independent count is 14 of 17 surviving. A mutant that never removes the crystal from the melt passes.
- Evidence: mut.py on a private copy, 17 mutants of my own, unit-test file plus cross-check section 10.
14 pass everything with unchanged cross-check values: crystal booked x1.5; melt not depleted at all; sublattice column doubled; full freezing always; full freezing never; supersaturation audit disabled; supersaturated-phase name dropped; path step cap 0.05; co-precipitation temperature taken at step start; is_saturated always True; KKT residual limit ignored in the partition solver; target_phase check removed; early stop on a None liquidus; follow-path ranking reversed.
Killed: Boltzmann seed only, unknown override key accepted, polish off.
Five further mutants on older physics also pass (delta_cp sign, solid-solution base energy, reservoir offset, Scheil evaporation, fidelity A-B only).
- Impact: The mass balance, amounts and refusals added by this commit are unprotected, although the map marks the module as strongly verified.

### FM-10: Solid-solution flux trajectories are 4 to 25 times slower than before, path windows about 4 times

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, _equilibrate_step Branch A (up to 19 scan points and 40 bisections, each with up to 45 inner free-energy minimisations)
- Claim: Every sub-step runs a nested scan, bisection and damped fixed point, each calling the sublattice minimiser. Runs for ideal solutions grow from under a second to several seconds, and regular solutions with a melting minimum take about 3 s of CPU per temperature interval. The old numbers were wrong in part, so some extra cost is justified, but a Newton solve of the flash equations would avoid it.
- Second check adds: As stated. Flux runs of ideal solutions were 6 to 17 times slower in my cases, path windows 3 to 7 times. Part of the extra time buys correct results.
- Evidence: b1.py, CPU time, default sub-steps.
Si-Ge from Sn, 11 points: NEW 1.7 s, OLD 0.1 s. HfO2-CeO2 from PbF2, 8 points: 2.4 against 0.2 s. NiO-MgO, 6 points: 0.6 against 0.1 s.
Path window, 64 steps: NEW 1.4-2.2 s, OLD 0.2-0.7 s. 256 steps: 3.8-4.6 against 0.9-1.3 s.
Regular solution with a solid miscibility gap (Ag-Cu type): 30 s for 3 temperature intervals with 2 sub-steps each.
The partition solver itself is much faster than before: ternary at 0.08 eV 5.5 against 135 ms, Scheil with w=.03 eV 0.32 against 8.8 s.
- Impact: Low to moderate. Seconds for ideal solutions, minutes for regular solutions with a gap.

### FM-11: Partition coefficient of an absent species is reported as 0.0 instead of its infinite-dilution value

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, solve_equilibrium_crystal_partitioning, partition_coefficients (y / max(1e-300, 0))
- Claim: 0/1e-300 is reported as K=0. Contrary to the report, this is a lost right number in part of the range: the old code returned the exact limit whenever K was at least the solute mole fraction, and a wrong value only below that.
- Evidence: a8.py, A .3, B 0, F .7, site-energy difference -0.05 eV, 1100 K. Exact infinite-dilution coefficient exp(.05/kT) = 1.694653.
NEW with x_B=0: {'B': 0.0}. NEW with x_B=1e-8: 1.694653.
OLD with x_B=0: 1.6946531632351707, which is exact.
The auditor's example returned a wrong 0.5 in the old code because of its floor y >= 1e-15. That floor acts only when K is below the solute fraction.
- Impact: Low. It matters only when K is read for the undoped member of a series. The site fraction 0 itself is right.

### FM-12: Upward temperature expansion can make an inverse-solubility phase 'primary' at thousands of kelvin above t_max_K

- Status: **partly confirmed**, robustness; introduced by the fix: false
- Location: src/equipoise/melt_growth.py, solve_phase_liquidus_temperature (auto expansion up to 25.6*t_max_K), used by compute_liquidus_and_primary_phase
- Claim: The upward expansion is documented for the single-phase solver, and its root is a true root of the supplied dG(T). The gap is that compute_liquidus_and_primary_phase neither documents it, nor lets the user switch it off, nor flags a result far above t_max_K.
- Evidence: b6.py, one line compound plus flux solid, own scan with 2 K steps.
With concave dG(T), the usual gas-release shape: 331 of 336 agree. With convex dG(T): 83 of 364 differ, for example 'own F_s 790.0, code P 3265.08, t_max 3000' and 'own F_s 790.0, code P 7489.3'.
Most listed differences are cases where P is supersaturated at t_max_K and its liquidus lies above it, e.g. t_max 1500 K, code 2140 K.
That is the documented behaviour of solve_phase_liquidus_temperature ('expanded upward if auto_expand_t_max=True'), and P really is the first solid on cooling from the model's homogeneous liquid.
- Impact: Low. It needs strongly convex dG(T) extrapolated beyond its range. Contrived in both audits.

### FM-13: Freezing below a eutectic returns one solid solution inside its own miscibility gap without notice

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, _equilibrate_step Branch A (below-solidus test compares only solid y_full with liquid)
- Claim: The complete-solidification logic compares the single solid of overall composition with the liquid only, never with two solids. For a eutectic solid solution cooled below the eutectic, nearly the whole charge is booked as one crystal at the overall composition, which lies inside the gap. The driving force stays at -0.03 to -0.06 eV. The amount and the average composition are right, but the instantaneous site fractions are not a real phase. The old code failed worse here because it did not conserve mass.
- Second check adds: As stated. The amount and mean composition are right; the reported site fractions are not a phase. This is a model limit (one solid phase) that should be flagged.
- Evidence: b8.py, Ag-Cu fusion data, W .28 eV, x_B .15, flux-free. Own common-tangent eutectic 812.68 K, solids y_B 0.0213 and 0.9787.
Code at 807.7 K: 'fu 0.98500 yB 0.149144 dg -2.48e-02 sat True'. At 752.7 K: 'fu 0.99900 yB 0.149923 dg -2.93e-02 sat True'.
The reported solid lies deep inside the gap, and the residual driving force of -0.025 to -0.029 eV shows that it is not in equilibrium.
OLD booked 'fu 0.85337 yB 0.99999' there.
- Impact: Low to moderate. It matters only below the eutectic of a demixing solid solution. The more serious case just above the eutectic is listed in 'missed'.

### FM-14: Scan lists the target phase as its own limiting competitor when it is supersaturated everywhere

- Status: **confirmed**, cosmetic; introduced by the fix: true
- Location: src/equipoise/melt_growth.py, scan_peritectic_liquidus_by_control (comp_counts over pt.primary_phase) and compute_liquidus_and_primary_phase refusal branches
- Claim: primary_phase now also names a phase that has no liquidus. The scan counts it and reports it as the limiting competitor, even when it is the target itself. The path function returns primary_phase None for the same melt, so the reason for the refusal is lost there. A phase that is supersaturated only above some temperature, and never forms on cooling, is also named primary_phase. The refusal itself is correct.
- Evidence: b7.py, target Cu2O_s from CuO-BaCl2 melt under reducing O2 (own dG(T): Cu2O supersaturated at every temperature from 500 to 3000 K).
The scan for target Cu2O_s returns [(False, 'Cu2O_s'), (False, 'Cu2O_s')] for has_primary_liquidus_window and limiting_competitor.
b6.py: the point result gives 'Cu2O_s None sec CuO_s 1409.6', while the path function returns 'None None 0.0' for the same melt.
The refusal itself is right: my scan reports 'never undersaturated'.
- Impact: Very low. Confusing label, no wrong number.

### FV-1: evaluate_cvd_deposition_point returns the wrong alloy composition when the feed is consumed, and loses or creates elements

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, _solve_multiphase_cvd_equilibrium: `for _outer_cg in range(4)` and the final aggregation by phase name
- Claim: The claim holds. The size of the error depends on how strongly the feed is consumed. It is 10-30% in composition when one alloy element is nearly exhausted (MOVPE, LPCVD). It is only 0.1-0.3% when the growth is equilibrium-limited (chloride VPE).
- Evidence: c1.py and s1.py. My species table, element balance by hand, and a scan over y with my own 80-digit NASA-CEA solver.
SiGe 70:30, 900 K, 0.01 bar: code y_Ge 0.3424, own 0.3000; gas+solid vs feed Si -6.1%, Ge +14.1%.
InGaAs 50:50, 873 K: y_In 0.3713 vs 0.5000; In -25.7%, Ga +25.7%.
AlGaAs 20:80, 973 K: y_Al 0.1730 vs 0.2000; Al -13.5%; 14.7 CPU s.
SiGe from SiCl4/GeH4/H2, 1200 K: 0.3972 vs 0.3185; Ge +28.1%.
All report single=True with no warning. Deposited alloy dG is -1.6e-2 to -1.7e-3 eV.
Equilibrium-limited cases are right: InGaAs chloride VPE 0.1723 vs 0.1720; SiGe with little H2 0.7168 vs 0.7170.
- Impact: High. III-V MOVPE and SiGe CVD of alloys give a wrong composition, and the reported solid plus gas does not conserve elements.

### FV-2: Strongly bound solids: deposited amounts, phase set and 'equilibrium' driving forces are wrong once the residual precursor falls below 1e-13 of the feed

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, _solve_multiphase_cvd_equilibrium: eps_gas = 1e-13 floor, 0.98/0.95 step limits, silent `break`
- Claim: The claim holds, but the scope is narrower for amounts. Amounts are wrong when two solids share an almost exhausted element, for example Al2O3+AlN below about 950 K. The wrong phase set needs a feed close to exact stoichiometry with little nitrogen. Driving forces and margins are wrong much more often, by up to 6.6 eV, also where the amounts are right.
- Evidence: b1.py, b2.py, o1.py, u1.py against my CEA solver.
TMAl/NH3/H2 + H2O, 0.1 bar: 850 K own Al2O3 2.666e-5, AlN 4.668e-5, code 2.276e-5, 5.449e-5; 750 K own 3.333e-5, 3.333e-5, code 2.681e-5, 4.638e-5.
Si 1e-3, O 2.02e-3, N 1e-3, H 4e-3, 1100 K: own SiO2 1.0e-3 only; code SiO2 2.54e-4 + Si3N4 2.49e-4. The auditor's 1148 K point also fails with my data.
TMAl+H2O in N2, 550 K: AlN margin code -0.869, own +0.876, single=True. SiH4+O2, 700 K: dG(SiO2) -4.06 instead of 0, 24.8 CPU s.
Amounts were right in 7 realistic SiO2, Si3N4 and SiON cases, 3 single-phase Al2O3 cases, about 50 SiC points, and AlN+O at 1112-1457 K.
- Impact: High for margins and map ranking of oxides and nitrides. Moderate for amounts: low-temperature AlN with oxygen, or near-stoichiometric Si-O-N feeds. AlN at normal MOVPE temperatures is correct.

### FV-3: An alloy inside its miscibility gap is reported as one phase with single-phase deposition True

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, _solve_multiphase_cvd_equilibrium (aggregation by name) and evaluate_cvd_deposition_point (is_single)
- Claim: The claim holds and is worse than stated. The one composition reported can be that of the minority phase, so a feed with 30% In is reported as an alloy with 92% In.
- Evidence: d1.py, regular-solution (Ga,In)As with my own binodal by bisection.
omega 0.22 eV, 873 K, binodal 0.0782/0.9218. Feed 50:50: code y_In 0.0782, single True, gas+solid vs feed In -84.4%.
Feed In 30% (lever rule: 74% Ga-rich, 26% In-rich): code y_In 0.9218, single True, In +207%, Ga -89%.
omega 0.26 eV, 1000 K, 50:50: y_In 0.0691, In -85.7%.
- Impact: Moderate to high for InGaN-like or other immiscible alloys. The function says 'single phase' exactly where phase separation occurs.

### FV-4: The new multiphase solver stalls on round-off: about 700x slower, over 1000 gas solves per point, reduced accuracy

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, _solve_multiphase_cvd_equilibrium line search (`f_try <= f_cur + 1e-4*alpha*slope`, no round-off allowance) and the 1e-7 eV/atom stopping test
- Claim: The stall is intermittent: about a third of my GaP points. Overall my map is about 80x slower, not 700x. With DFT total energies as references a single point can take 1.5 minutes. The gas solver itself became faster (250 random feeds: 0.35 s against 12.3 s), so the cost comes only from the new multiphase loop.
- Evidence: e1.py, GaP MOVPE map with Ga(l), P(s), C(s), 12 points.
Old code: total 0.185 CPU s. New code: total 14.8 s, median 0.045, max 4.06.
Four of the 12 points stall with 1284-1590 gas solves each (for example 'V/III 30, 950 K, solves 1528, cpu 4.06, max|ddG| 7.3e-04'). The other eight need 9-179 solves.
With total-energy references (Ga -4000, P -900 eV/atom), one point (V/III 5, 950 K) took 89.8 CPU s. V/III 30 at 950 K did not finish in 58 s.
Phase sets and amounts agree with my solver at every point that finished.
Oxide points take 5-25 s each.
- Impact: Moderate. Maps take minutes instead of a second, and are close to unusable with raw DFT total energies. Amounts remain right.

### FV-5: solve_condensation_temperature returns a false dew point near 400 K for halide feeds with exact stoichiometry

- Status: **confirmed**, wrong_result; introduced by the fix: false
- Location: src/equipoise/vapor_growth.py, solve_gas_phase_equilibrium (element potentials of exactly stoichiometric feeds) used by solve_condensation_temperature with t_min_K = 300
- Claim: The claim holds. The root cause is older than the fix, and the false root moved from about 524 K to 390 K. However, AlCl3/Ar with Al(l) was None before and now gives a false 300.02 K, so that case is a regression.
- Evidence: f1.py and r1.py, my data and solver.
SiCl4 1%/He, 1 bar: code 390.04 K, my dG(Si) there +1.796 eV. SiCl4 10%/Ar, 0.05 bar: 382.53 K, +1.787 eV. My dG stays positive at every temperature sampled from 383 to 3400 K, so the answer is None.
dG(Si) from SiCl4/Ar, code vs own: 350 K -0.345 vs +1.789; 400 K 0.086 vs 1.798; 500 K 0.945 vs 1.812. Conservation error is 1e-15.
AlCl3 1%/Ar with Al(l): new code 300.02 K, old code None; own dG +2.018 eV at 400 K.
t_min_K=700 gives None (right). TiCl4/Ar gives None (right).
- Impact: Moderate. It needs an exactly stoichiometric halide in inert gas and the default 300 K scan start. The value looks plausible and all diagnostics are clean.

### FV-6: Sealed ampoule with low total pressure is now refused, although the solution is found

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, simulate_cvt_ampoule_transport: `(p_hi - p_lo) <= 1.0e-11 * max(1.0, p_mid)` followed by the new 1e-5 mass check
- Claim: The claim holds. In my runs the false refusal appears between 3e-7 bar (accepted) and 3e-8 bar (refused). Cause: the absolute stop width of 1e-11 bar.
- Evidence: g1.py, monatomic vapour + Ar in 10+10 cm3 against my closed form.
600/560 K, closed P 2.86e-7 to 5.57e-6 bar: accepted, P error at most 4.8e-6.
520/500 K, fills 1.5x, 5x and 50x the threshold (closed P 1.52e-9, 3.31e-9, 2.63e-8 bar): new code raises, for example 'mass balance failed to match charged agent moles (target=1.205e-12 mol, solved=1.205e-12 mol at P=3.310e-09 bar)'.
Old code answered the same three with P errors of 3.2e-4, 2.6e-4 and -8.6e-5.
- Impact: Low. Only high-vacuum fills, where a diffusion model is not valid anyway. The failure is loud but the message is confusing.

### FV-7: One solid that cannot form from the feed still aborts the point, and the map, when another solid condenses

- Status: **confirmed**, crash; introduced by the fix: false
- Location: src/equipoise/vapor_growth.py, _solve_multiphase_cvd_equilibrium: _gas_potential_for_composition inside _eval_obj is not guarded
- Claim: The claim holds as described. The same unguarded evaluation has a second, more realistic trigger that the auditor missed: hydrogen-limited feeds (see missed, FV-12).
- Evidence: h1.py. Species SiCl4, SiH4, HCl, H2, Ar, Zn, I2, I; feed SiCl4 0.01, Zn 0.1, Ar 1; 650 K, 1 bar.
Solids Si and Zn(s): "ValueError Solid composition {'Si': 1.0} cannot be balanced from active gas species ['SiCl4', 'Ar', 'Zn'] (residual=9.412e-01)".
Zn(s) alone: ('Zn_s(s)',). Same two solids with equilibrate_gas_depletion=False: Zn(s), dG(Si) inf.
With H2 added, or with SiCl2 and Cl2 in the species list, the call works.
- Impact: Low for this trigger, because the example is constructed.

### FV-8: Conflicting ratio arguments are accepted when the new one is given explicitly as 1.0

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, evaluate_hertz_knudsen_sublimation_flux and evaluate_cvd_grove_growth_rate: `if solid_per_..._ratio != 1.0 and ...`
- Claim: The claim holds: an explicit 1.0 cannot be told apart from the default.
- Evidence: h1.py. Ga2O vapour, 3e-6 bar, 1250 K, 22.8 A3.
By hand with 2 solid units per molecule: 294.367 um/h; code 294.3666.
solid_per_vapor_stoich_ratio=1.0 with vapor_to_solid_stoich_ratio=2.0: 294.3666 and only a DeprecationWarning. The reverse (2.0 and 1.0) raises 'Conflicting ...'.
Grove with 1.0 and 0.5 is accepted in the same way (2.17189 um/h, my hand value 2.17189).
- Impact: Very low and contrived. Nobody normally passes both names.

### FV-9: Tests and cross-check records do not cover the new multiphase amounts or most kinetics outputs

- Status: **confirmed**, misleading_verification; introduced by the fix: false
- Location: tests/test_vapor_growth.py; src/equipoise/cross_check.py records vapor_growth_cvd_grove_movpe_and_rayleigh_pvt and vapor_growth_bcf_bvp_and_matthews_blakeslee
- Claim: The claim holds. No unit test or CheckRecord compares deposited moles, element balance or alloy composition with a reference. The CVD record only tests a phase name, a flag and margin > 0.05, yet it is declared 'analytic'.
- Evidence: mutate.py: 11 new mutants, different from the auditor's except for the deposited-moles idea, in my own copy. Positive control (Rayleigh volatility squared): caught by the unit tests and by XC ['cvd'].
All 11 print 'unit pass XC []': solver moles x3; reported moles x3; alloy column never added; eps_gas 1e-13 changed to 1e-4; BCF step velocity wrong by h^2; BCF residence time /10; Hertz-Knudsen um/h x10; its mass flux without the molar mass; CVT mg/h /1000; strain energy x10; BCF sigma1 without the 1/2.
- Impact: Moderate. The kinetics formulas are right today by my hand values. The untested multiphase part is the one that is wrong (FV-1 to FV-4).

### FV-10: Drift limit is still interpolated linearly when the schedule starts above 0

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, simulate_rayleigh_pvt_source_depletion, pre-integration loop
- Claim: The claim holds. The error is below 0.02% up to alpha 8, 3% at alpha 60 and 88% at alpha 400. The composition trajectories themselves are exact to 2e-11.
- Evidence: i1.py, exact n_i = n_i0 s^alpha_i with my own bisection, drift limit 0.02.
alpha 1.8: 0.1185080 vs exact 0.1185088. alpha 8: 0.019081 vs 0.019083.
alpha 60 (y0 0.005): 0.0025896 vs 0.0025104 (+3%).
alpha 400 (y0 5e-4): 0.00084757 vs 0.00044988 (+88%).
Schedules starting at 0 agree to 1e-8 or better in all six systems.
- Impact: Negligible except for trace species with a volatility ratio above about 50.

### FV-11: Meaning of the result fields changed without documentation

- Status: **partly confirmed**, documentation; introduced by the fix: true
- Location: src/equipoise/vapor_growth.py, CVDPhasePointResult and evaluate_cvd_deposition_point docstring; CHANGELOG 0.12.0
- Claim: The field documentation should say that gas_equilibrium, driving_forces_* and supersaturated_phases describe the depleted state. No released behaviour changed, so a CHANGELOG 'changed' entry is not strictly missing. Only users of the unreleased commit 6c83ea9 are affected.
- Evidence: j1.py, GaP MOVPE at 900 K. Default: driving forces GaP 0.0, Ga(l) 0.352, supersaturated_phases ('GaP(s)',), p_Ga 1.64e-12. With equilibrate_gas_depletion=False: GaP -1.1453, Ga(l) -0.7927, supersaturated_phases ('Ga_l(s)', 'GaP(s)'), p_Ga 4.20e-06.
The CVDPhasePointResult docstring does not say which gas state the fields describe.
But vapor_growth.py does not exist in tag v0.11.0 ('exists on disk, but not in v0.11.0'); 0.12.0 is its first release. inlet_supersaturated_phases still returns the inlet list by default.
- Impact: Low. New users may wonder why the deposited phase has zero driving force.

### FS-1: Th, U, Tc and Pm have scattering factors but no atomic mass; 28 amu is used silently and wt% is wrong by 30 points

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py, simulate_powder_xrd, mass_cell_amu = sum(_STANDARD_ATOMIC_MASS_AMU.get(el, 28.0))
- Claim: The fix extended the form-factor table to 85 elements, but the mass table lacks Tc, Pm, Th and U. The fallback of 28 amu gives a density 4-5 times too low, and wt% = scale x density inherits the error. The old code refused these elements with a ValueError.
- Second check adds: As stated. The error is 31-37 wt% points for a true 50/50 mixture.
- Evidence: wt1.py: 50/50 wt% mixtures built with my own hkl loop, gemmi it92 f0, gemmi Cromer-Liberman f'/f'' and gemmi masses. Cu Ka: ThO2/Si gives ThO2 19.2 wt% (density 2.273, mine 10.002), UO2/Si 18.4 (2.435 vs 10.959), UN/Si 14.5 (2.300 vs 13.802). MgO as partner gives the same. Co and Mo are similar (12.6-19.3). r_wp is 0.003-0.028. cmp1.py: elements in the form-factor table without a mass are exactly Tc, Pm, Th and U. The old checkout raises ValueError 'Unknown element symbol' for Th and U.
- Impact: Affects every thorium and uranium compound (Tc and Pm are rare). Density and wt% are wrong with a good fit and no warning. Four table entries plus an error instead of the 28 amu fallback repair it.

### FS-2: Anomalous dispersion formula diverges for any wavelength other than Cu, Co or Mo Ka1

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py, anomalous_scattering_factor_fp_fpp, fp_val += osc * x**(-2.0) * log(|x^2-1|/x^2)
- Claim: The wavelength branch has a wrong formula: an extra 1/x^2 inside the logarithm makes f' diverge below each edge. The old code was not 'right to about 20%': its summed intensities were off by 0-54% at 0.4-1.2 A and up to a factor 2.2 (CeO2) at Cr Ka. It was still far better than the new code for elements with Z of about 38 and above.
- Evidence: anom.py, code f' vs gemmi: 1.0 A Pb +331.17/-8.12, U +631.77/-4.69; 0.5 A Bi +54.77/-0.81; Cr Ka Ba +337.77/-10.99. Cu K-beta 1.3922 A: Pb +765.46/-4.32. Summed intensity over my reference (fs2.py): 1.0 A BaTiO3 3.35, CeO2 4.25, Pt 35.0, PbTe 36.6; Cr Ka BaTiO3 133, PbTe 1293. True 50/50 with Si at 1.0 A: BaTiO3 24.4, CeO2 17.1, Pt 2.9 (old code 49.7, 40.9, 43.3). No warning is raised.
Cause: the code uses ln|(x^2-1)/x^2|/x^2. The Hoenl kernel for an x^-3 absorption law is ln|x^2-1|/x^2, which tends to -1 below the edge. At x=0.1 the code's kernel is +459.5, the correct one -1.005 (ka.py).
- Impact: High for synchrotron and Cr or Ag tube patterns of anything containing 4d, 5d, lanthanide, Ba or Pb atoms. The docstring says this branch is for synchrotron wavelengths. Light-element compounds (Si, GaAs, NiO) stay within about 10-30% at 1.0-1.2 A.

### FS-3: The anomalous-dispersion table labelled Cromer-Liberman / ITC 4.2.6.8 is wrong for heavy elements and near L edges; Mo with Pt or Au is worse than before

- Status: **partly confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py, _ANOMALOUS_DISPERSION_TABLE
- Claim: The table is not the Cromer-Liberman / ITC table it is labelled as: f'' of 5d elements is about 50% too high at Cu Ka and the L edges sit at the wrong elements. The wt% effect is limited to Mo with Ir, Pt, Au (3-5 points) and Co with Eu (7 points). Co with 5d metals is good to 1-2 points. Only Mo with Pt or Au is worse than the old code.
- Evidence: anom.py. Cu Ka f'': Pb 12.99/8.50, Au 11.22/7.29, W 8.63/5.57, Gd 4.75/11.99. Mo Ka f': Pt -6.97/-1.60, Ir -7.00/-1.34. Co Ka f'': Nd 4.32/12.00. periodictable's independent f2 values agree with gemmi (Pb Cu 8.94, Gd Cu 13.24). Elements off by more than 0.3 e: Cu 37, Co 45, Mo 15.
True 50/50 with Si (wt1.py), new vs old: Mo Pt 55.0/48.7, Mo Au 53.4/48.6, Mo Ir 53.6/43.7, Co EuO 42.9/28.5 (intensity ratio 1.28-1.49), Co Pt 49.6/45.8, Co Au 49.7/46.0, Co ErN 48.2/37.9. All tested Cu cases lie within 47.7-51.1.
- Impact: Cu Ka phase fractions are good to about 2 points and much better than before. Mo tubes with Pt or Au get 3-5 points of error. The false source label matters most, because the values could be reused elsewhere.

### FS-4: Sixteen Cromer-Mann rows are not the ITC values although docstring and CHANGELOG say 'full ITC Vol. C Table 6.1.1.4'

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py, _CROMER_MANN_TABLE; CHANGELOG 0.12.0 Fixed
- Claim: Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Lu, Hf, Ta, Re, Os, Ir, Tl and Th differ from the tabulated coefficients (Ir has the right a_i but wrong b_i). f0(0) is within 0.06 of Z, so a check on Z cannot see it. This is the same defect as XRD-7, now in more rows.
- Second check adds: As stated: sixteen rows are not the ITC values although docstring and CHANGELOG say so. The H difference is not an error.
- Evidence: cmp1.py, max |df0| for s=0-2 against gemmi it92: Th 3.93, Tm 2.87, Er 2.55, Lu 2.38, Ho 2.25, Dy 1.96, Ir 1.78, Tb 1.68, Os 1.04, Hf 0.83, Eu 0.81, Gd 0.60, Re 0.48, Tl 0.45, Sm 0.43, Ta 0.41. The independent Waasmaier-Kirfel fit in periodictable agrees with gemmi within 0.08 e for all sixteen (ref2.py), so gemmi is right. At s=0.3: Th code 63.96, it92 66.95, WK 66.94.
The H row also differs from gemmi (-24% at s=0.3), but it matches the exact 1s formula within 0.0008 e, so it is a valid free-atom row.
- Impact: Small in practice: ErN/Si gives 49.9 and LuN/Si 49.4 with Cu Ka. ThO2 intensities are 3-11% low. The wrong source claim is the larger problem.

### FS-5: Lattice-strain search can swap or merge phases with similar lattices; the result depends on the order of the phase list

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py, unmix_multiphase_xrd_weights (coordinate descent, +-1.5% scan)
- Claim: Phases are refined one at a time in list order over +-1.5% in cell length. The first phase can move onto the peaks of its neighbour and stay there. There is no check for coinciding peaks, no second start and no warning.
- Second check adds: As stated. A list order that works exists in most cases, so the cause is the greedy one-phase-at-a-time search. In these cases the old code was usually wrong too, but with r_wp of 0.4-0.98, which showed it.
- Evidence: fs5.py, true 50/50, default settings. MgO/NiO both +0.2%: listed as MgO,NiO gives MgO 75.7 (scales 0.9939, 1.0102, r_wp 0.405); listed as NiO,MgO gives 50.0. MgO/CoO -0.4%: 77.1 or 50.0 by order. SrTiO3/LaFeO3 +0.6/+0.2%: 71.4 or 35.4, r_wp 0.049 and 0.046. CeO2/Si +0.4%: 9.9 in both orders, r_wp 0.222. GaAs/Ge +0.2%: 85.2 or 11.7, r_wp 0.020 and 0.023.
multi.py: 24 random mixtures of 3-4 common phases, strains within 0.6%: 2 are wrong by 14 and 35 points through a Si/CaF2 swap, r_wp 0.205 and 0.236.
- Impact: Real for mixtures of related rocksalts, perovskites, or fluorite with silicon. Well separated phases (MgO/Si, NiO/CoO, Cu/Ni, SrTiO3/BaTiO3) were recovered correctly in every case.

### FS-6: Lattice-strain refinement is silently inactive on a non-uniform 2theta grid

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py, _render_pattern_profile_on_grid (step = (tt_max-tt_min)/(n-1))
- Claim: The refinement fails silently when grid spacing departs from uniform enough to shift the computed index by more than about 2 deg: large excluded regions, a changed step, or descending order. Exclusions of 1-3 deg are tolerated. The result then equals the old unrefined one.
- Evidence: fs6.py, MgO +0.3% / Si, true 50/50. Uniform grid: 50.1, scale 1.003. With 30-40 deg removed: 19.7, scales 1.0/1.0, r_wp 0.506. Step 0.02 then 0.04 deg: 20.8. Descending angles: 19.7. Points equidistant in sin(theta): 20.1. Small gaps work: 1 deg (38-39, 60-61), 2 deg (38.5-40.5) and 3 deg (50-53) removed all give 50.1, because the drawing window is about +-2 deg wide.
- Impact: Medium to low. The large r_wp gives a hint, but a reported scale of exactly 1.0 suggests a perfect cell.

### FS-7: PtO2 vapour pressure uses an entropy of 36.2 instead of about 4 J/mol/K, so pressures are about 50 times too high and Pt in air becomes 'incompatible' above about 1650 K

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/container_compatibility.py, evaluate_pt_volatile_oxide_pressure_bar (dG = 164400 - 36.2 T)
- Claim: The entropy term is not physical for Pt + O2 -> PtO2(g), and pressures are about 48 times too high relative to the 3.9 J/mol/K form (at least 10 times against my own estimate). Pt in air is rejected above about 1640 K. The exact Alcock-Hooper coefficients are from memory; the publisher's site was not reachable from here.
- Evidence: pto2.py: reaction entropy from my partition functions of O2 and linear PtO2 with tabulated Pt. At 1700 K, singlet state: 6.7 (bend 150 cm^-1) to 13.5 (100 cm^-1). The extreme case of a triplet with a 70 cm^-1 bend gives 29.5. The code's 36.2 J/mol/K is above all of them.
p(PtO2) in air, code vs 3.9 J/mol/K: 1473 K 2.42e-5/5.01e-7 bar, 1673 K 1.20e-4/2.49e-6, 1873 K 4.25e-4/8.79e-6. cont.py, BaTiO3 in Pt, air: 1573 K caution; 1673, 1773 and 1873 K incompatible. With the smaller entropy all stay 'caution'. runmut.py: correcting the coefficient makes the unit test fail.
- Impact: High for this function: Pt crucibles in air at 1400-1600 C are standard, and the audit now calls them incompatible. The unit test p(1650 K) > 1e-5 bar locks in the wrong value.
- Literature check added by the lead auditor: a NASA report (NTRS 20050061011) quotes Alcock and Hooper as p = 1216 Torr * e^(-8585/T) in 1 atm O2. 8585 * R * ln 10 = 164.4 kJ/mol, the enthalpy used in the code, so the exponential must be base 10; 1216 Torr = 1.600 atm = exp(3.9/R). The entropy term is therefore 3.9 J/mol/K, not 36.2. The original paper could not be opened from here.

### FS-8: Container attack energy changes unit when p_O2 is positive, but the 20 and 75 meV/atom limits do not; the same reaction switches from 'caution' to 'incompatible'

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/container_compatibility.py, audit_container_compatibility (attack per conserved atom, thresholds unchanged; default p_o2_bar=0.21)
- Claim: With O open, energies are per non-oxygen atom; without, per atom. For oxides that is a factor of 2-2.5 on the same reaction. The limits were chosen for the per-atom scale. The jump occurs even for reactions that exchange no oxygen and for p_O2 = 1e-12.
- Second check adds: As stated. Dividing by non-oxygen atoms is a legitimate convention when O is open, but the fixed limits and the field name were not adapted.
- Evidence: cont2.py, oxygen-conserving reactions with dG = -300 meV per formula. SrO + Al2O3 -> SrAl2O4: p_o2_bar=0 gives -42.86, 'caution'; 1e-12, 1e-6 and 0.21 all give -100.00, 'incompatible'. CaTiO3 + Al2O3: -30.0 against -75.0, again caution against incompatible. By hand -300/7 = -42.86 and -300/3 = -100. The old code gives -42.86 at every p_O2. The docstring names no unit change, the field stays 'interfacial_attack_meV_per_atom', and the limits stay 20 and 75.
- Impact: Medium: with the default p_o2_bar=0.21 every oxide audit is judged 2-2.5 times more strictly than before, and p_O2=0 and p_O2=1e-12 give different verdicts for the same reaction.

### FS-9: A phase pool without entropies silently gets an O2 potential without entropy, giving false oxidation of Pt

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/container_compatibility.py, user_has_entropy branch
- Claim: A pool whose phases all have zero entropy is assumed to hold formation Gibbs energies at temperature T. For 0 K or 298 K formation enthalpies the O2 entropy is lost and oxidation is strongly overestimated. This shares its root cause with SAT-15.
- Evidence: cont2.py, BaTiO3 in Pt, air, PtO2(s) with dHf = -80 kJ/mol. Without entropies: 'incompatible' forming PtO2 at 900, 1200 and 1500 K (-708, -668, -627 meV). By hand dG = +0.96, +1.56 and +2.15 eV, so Pt is stable. With entropies added the attack is 0.0 at all three. The old code gives 0.0 and 'safe'. The assumption appears only in an inline comment.
- Impact: High for pools taken from DFT databases if they contain an oxide of the container metal. The error is a false alarm, not a false 'safe'.

### FS-10: AlO2- was removed from BUILTIN_AQUEOUS_IONS and other amphoteric anions are missing, so Al2O3 and ZnO look far too stable in alkali while coverage is reported as complete

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/pourbaix_leaching.py, BUILTIN_AQUEOUS_IONS, EXTENDED_AQUEOUS_IONS, _missing_aqueous_elements_for
- Claim: Removing AlO2- from BUILTIN_AQUEOUS_IONS is a regression against 6c83ea9 that widens the Al2O3 window from pH 5-8 to 5-14. The module first appears in 0.12.0, so no released version changed. The zincate gap is older; what is new is a flag that calls such a pool complete.
- Evidence: pbx.py. Al2O3 with BUILTIN ions at pH 9/11/13/14: new code 0.0 at all, coverage True; old code 70.5/188.8/307.1/366.3, equal to my hand values for AlO2-. Al2O3 washed free of KCl with BUILTIN ions: new window pH 5-14, old 5-8. include_builtin_aqueous_ions=True uses the extended table and gives 5-8. ZnO with Zn2+: 0.0 at pH 13 and 14, coverage True; with zincate added 118.7 and 237.1. ZnO/KCl window: 9-14, with zincate 9-12.
- Impact: Medium. Strong alkali is recommended for alumina when the built-in dictionary is passed by hand, and for ZnO in every case. The include_builtin option is safe for Al but not for Zn.

### FS-11: TiO2+ formation energy is about 110 kJ/mol too high, so titanates look stable in strong acid when TiO2 is not in the pool

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/pourbaix_leaching.py, EXTENDED_AQUEOUS_IONS['TiO2+'] (-467.2 kJ/mol)
- Claim: The value is about 100-130 kJ/mol too high. It only changes the answer when TiO2(s) is missing from the pool. The primary source was not opened; the size follows from published electrode potentials.
- Evidence: pbx.py. -467.2 kJ/mol implies E0(TiO2+/Ti) = -0.596 V. Web tables give -0.86 and -0.93 V, i.e. -569 to -596 kJ/mol; -577.4 gives -0.882 V. The code's value also gives log K = -32.4 for rutile + 2H+ -> TiO2+ + H2O, against -13.1 with -577.4.
BaTiO3/KCl without TiO2 in the pool: code safe at all pH 0-14, optimum pH 2; with -577.4 safe from pH 5. SrTiO3: 0-14 against 4-14. BaTiO3 at pH 1: code 0.0, with -577.4 444.2 meV per atom, by hand 444.2. With TiO2 in the pool both values give the same window.
- Impact: Medium. A pool with target, flux and include_builtin_aqueous_ions=True passes the coverage check and recommends washing BaTiO3 or SrTiO3 at pH 2.

### FS-12: Passing the recommended EXTENDED_AQUEOUS_IONS catalogue takes about 33 s per pH point

- Status: **refuted**, none; introduced by the fix: true
- Location: src/equipoise/pourbaix_leaching.py, evaluate_pourbaix_stability_point (hull solved for every species)
- Claim: No algorithmic slowdown and no regression. The reported times come from multithreaded BLAS on tiny matrices while the machine was oversubscribed. A 15-point window scan takes roughly 10-40 s with one thread.
- Evidence: pbt.py and pbt3.py. With one BLAS thread, the prescribed setting, the full 54-ion catalogue plus target and flux takes 0.5-0.9 s per point over ten pool orders and three pH values. The auditor's own pbtime.py gives 0.54-0.83 s, and pbtime2.py shows no jump at 38 species (0.24 s). The 20-27 s appear only with BLAS threads unset or 4 on this overloaded 4-core machine (load 8-12). The old checkout behaves the same with the same ions: 0.6-0.8 s with 1 thread, 3.2-3.6 s with 2, 18-19 s with 4.
- Impact: Low. Users with default BLAS threading on a busy machine may see slow calls, as they would have before the fix.

### FS-13: find_selective_leaching_window has a temperature argument that cannot be used, and the entropy convention at other temperatures is undocumented

- Status: **confirmed**, robustness; introduced by the fix: true
- Location: src/equipoise/pourbaix_leaching.py, find_selective_leaching_window and PourbaixSpeciesSpec.entropy_298_eV_per_K
- Claim: The window function works only within 0.5 K of 298.15 K. In the point functions the entropy must be the entropy of formation for all quantities to be consistent; the field name entropy_298 suggests the tabulated absolute entropy, which gives 37 mV or 0.95 pH unit of error at 80 C.
- Evidence: pbx2.py. The signature has temperature_K but no h2o_gibbs_eV. With all entropies supplied, 298.5 K runs, while 299.0, 300.0 and 333.15 K raise ValueError asking for h2o_gibbs_eV. Point functions at 353.15 K with tabulated S298: E(Zn2+/Zn) = -0.7183 V, by hand -0.7555. ZnO/Zn2+ boundary at 1e-6 M: pH 6.575 with the water formation energy at T, 7.525 with G298 - S dT, by hand 7.525; the second choice moves the O2 line to 1.2488 V (true 1.1823).
- Impact: Medium to low. Refusing is better than the old silent 298 K values, but hot-water leaching cannot be scanned.

### FS-14: The Pourbaix record divides the Fe3+/Fe2+ error by 100 before comparison, and the PXRD, Pt and ion data errors above all pass

- Status: **confirmed**, misleading_verification; introduced by the fix: true
- Location: src/equipoise/cross_check.py, section 12e 'abs(pbx_fe_e0 - 0.769) / 100.0'; records powder_xrd_... and pourbaix_leaching_...; tests/test_synthesis_suite.py
- Claim: The hidden divisor makes the stated tolerance 1e-4 V a real tolerance of 10 mV. This is the pattern that was just removed from the Barlow record. Tolerances were also loosened (Pourbaix 1e-8 to 1e-4, PXRD 1e-8 to 5e-3), so supercell and stacking terms are now tested at 5e-3. The container record cites Alcock and Hooper but never evaluates that pressure.
- Second check adds: As stated. The /100 hides a real tolerance of 10 mV for no reason. Tolerances were loosened from 1e-8 to 5e-3 (PXRD) and 1e-4 (Pourbaix). The gap in physics coverage is older (VER-1); the divisor and the looser limits are new.
- Evidence: runmut.py, mutations in a private copy, running tests/test_synthesis_suite.py plus the cross-check suite. These pass everything: polarisation factor dropped; Debye-Waller sign flipped; Co and Mo dispersion columns swapped; Zn2+, Al3+, Cu2+ and Ba2+ shifted by 40 kJ/mol; Fe3+/Fe2+ E0 off by 9 mV (record 9.05e-05 against tolerance 1e-04). Correcting the Pt coefficient fails a unit test.
The divisor is not needed: the true deviation is 2.9e-5 V, already below 1e-4. Swapping the Cu and Co columns is detected.
- Impact: The records count towards '85/85 strongly verified', yet they miss errors in the LP factor, thermal factor, heavy-element tables and ion energies. FS-1 to FS-4 and FS-11 passed for this reason.

### FS-15: Docstrings describe behaviour the code does not have

- Status: **confirmed**, documentation; introduced by the fix: true
- Location: src/equipoise/pourbaix_leaching.py find_selective_leaching_window; src/equipoise/post_growth_annealing.py header and simulate_fickian_annealing_profile
- Claim: The leaching docstring says missing ions return status='unknown'; the code raises ValueError (the CHANGELOG is right). The annealing docstring still says Crank-Nicolson with 4 Rannacher backward-Euler startup steps; the code now uses TR-BDF2 with backward-Euler half-step pairs after each jump.
- Evidence: By reading. pourbaix_leaching.py: the find_selective_leaching_window docstring says 'returns status="unknown" and has_selective_window=False'; the code raises ValueError, and status is only ever set to 'selective_window_found' or 'no_selective_window'. post_growth_annealing.py: the simulate_fickian_annealing_profile docstring says 'Crank-Nicolson time stepping (with 4 Rannacher backward-Euler startup steps)', while the loop solves TR-BDF2 stages with two pairs of backward-Euler half steps after a jump. The CHANGELOG describes the ValueError correctly.
- Impact: Low.

### FS-16: O2 potential in the enthalpy-entropy convention is offset by about 45 meV per O

- Status: **confirmed**, wrong_result; introduced by the fix: true
- Location: src/equipoise/container_compatibility.py, mu_O for pools with entropies
- Claim: With entropies, solids use H298 - T*S298, while the O2 potential is referenced to 0 K. The enthalpy of O2 between 0 and 298 K (8.7 kJ/mol) is missing, so oxides look slightly too stable.
- Second check adds: As stated: with enthalpy-entropy pools, oxides are too stable by 45 meV per O.
- Evidence: cont2.py. The code's mu_O at 298.15 K and 1 bar is -0.27197 eV; the value consistent with 298 K enthalpies is -T*S298/2 = -0.31697 eV. The difference is 0.0450 eV per O, equal to half of H298-H0 of O2 (8.68 kJ/mol). Ag2O decomposition at 1 bar O2: 518.6 K with an enthalpy-entropy pool, 467.9 K with a formation-energy pool, by hand 468.5 K.
- Impact: Low. It shifts oxide decomposition temperatures by up to about 50 K for weakly bound oxides; verdicts far from a boundary do not change.

### FT-1: Anomalous dispersion diverges near absorption edges for any wavelength other than Cu, Co or Mo Ka, and it is on by default

- Status: **not independently verified**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py ~280-300 (anomalous_scattering_factor_fp_fpp, general-wavelength branch); include_anomalous_dispersion=True default
- Claim: Outside +-0.015 A of the Cu, Co and Mo Ka lines, f' is computed from osc*x^-2*log|(x^2-1)/x^2| terms. These give f' of tens to thousands of electrons and often f'' = 0. The true values are between about -15 and +1. The option is on by default, so every synchrotron, Cr Ka or Ag Ka pattern with elements near an edge is wrong with no warning. The old code used f0 only and gave reasonable intensities, so this is a regression.
- Evidence: Code against gemmi Cromer-Liberman (f', f''). Cr Ka 2.2897 A: Ba (337.77, 0.00) against (-10.99, 10.09); Zr (51.4, 2.57) against (0.15, 4.42); Pb (2553.8, 0) against (-4.28, 15.57). 1.0 A: Pb f' 331 against -8.1; Ag 11.34 against -0.28. Ag Ka 0.5594 A: Pb 68.4 against -1.0. Patterns: BaTiO3 with Cr Ka, (100)/(110) = 97.7 in wt12, 20.4 in wt and for f0 only, absolute intensity x228. PbTiO3 at 1.0 A: (100) 88.7 against 39, absolute x57.5. SrTiO3 with Cr Ka: (100) 44.5 against 4.1. Forcing this branch to zero (X11) passes all tests and records.
- Impact: High for synchrotron, Cr Ka or Ag Ka users: relative intensities and wt% unmixing are wrong for common oxides. No effect for Cu, Co or Mo Ka.

### FT-2: The built-in f', f'' table is not the cited International Tables / Cromer-Liberman data for many heavy elements

- Status: **not independently verified**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py _ANOMALOUS_DISPERSION_TABLE; CHANGELOG 0.12.0; docs/references.md section 18
- Claim: The table is described as International Tables Vol. C / Cromer-Liberman data. Compared with gemmi's Cromer-Liberman code and Henke data (periodictable), f'' is off by more than 20 % for 23 elements at Cu Ka (Eu to Bi, Th, U), 27 at Co Ka and 6 at Mo Ka. f' is off by more than 1 electron for 6, 13 and 12 elements. Values up to about Z = 47 are mostly right. The only tested entry is Fe at Cu Ka, which is right (-1.134, 3.197).
- Evidence: Cu Ka f'', code / Cromer-Liberman / Henke: Pb 12.995 / 8.50 / 8.94; Gd 4.749 / 11.99 / 13.24; Pt 10.665 / 6.92; W 8.631 / 5.57; Bi 13.625 / 8.93; U 20.196 / 13.40. f': Ho Cu -8.13 against -14.92; Ir Mo -6.995 against -1.337. Patterns: total Cu Ka intensity of HoN x1.417; UO2 Mo Ka x1.170; PbTe Mo Ka (111) 8.76 against 10.43 with correct f', f'' and 10.93 with none, so the correction is worse than omitting it. Setting Co, Ni, Te and Sr f' to +2 (X10) passes all tests and records.
- Impact: Moderate: 5 to 40 % intensity errors for compounds of rare earths, Pt, Pb, Bi and U at standard laboratory wavelengths, which carries into wt% unmixing. Small for light-element and 3d oxides.

### FT-3: PtO2(g) pressure is about 50 times too high, so Pt crucibles in air are called incompatible from 1650 K

- Status: **not independently verified**, wrong_result; introduced by the fix: true
- Location: src/equipoise/container_compatibility.py evaluate_pt_volatile_oxide_pressure_bar (dG = 164400 - 36.2 T J/mol) and status rule in audit_container_compatibility
- Claim: The new Pt oxidation model uses an entropy term of 36.2 J/mol/K. Published free energies for Pt(s) + O2 = PtO2(g) are nearly independent of T, with an entropy of a few J/mol/K. The code therefore overestimates the pressure by a factor of 15 at 1300 K and about 50 at 1650 K. Pt in air, a standard container for oxides near 1400 C, changes from 'safe' to 'incompatible'. The unit test demands p(1650 K) > 1e-5, which the correct value would fail.
- Evidence: Code: p(PtO2, 0.21 bar O2, 1650 K) = 1.02e-4 bar. With 164.3 - 3.9 T/1000 kJ/mol (Alcock-Hooper as I remember it, not confirmed): 2.1e-6. Independent support: a search abstract of PCCP 2024, doi 10.1039/D4CP01807A, gives dG = +146.0 kJ/mol at 1300 K; the code gives 117.3. audit_container_compatibility('Pt', 'Al2O3', p_o2_bar=0.21): wt 'safe' at all T; wt12 'caution' from 1200 K and 'incompatible' at 1650, 1700 and 1773 K with 'Severe oxidative PtO2(g) volatilization'. Lowering dH by 20 kJ/mol (C03, factor ~4) and ignoring the loss in the status (C04) both pass all tests and records.
- Impact: High for users of crucible ranking: Pt is rejected in air exactly where it is the usual choice. The coefficients should be taken from the original paper.

### FT-4: Most of the fixes can be undone without any test or cross-check failing: 95 of 119 mutations survive

- Status: **not independently verified**, misleading_verification; introduced by the fix: false
- Location: tests/test_phase_stability.py, test_melt_growth.py, test_vapor_growth.py, test_synthesis_suite.py, FLEX tests; cross_check.py dfpt suite
- Claim: I undid or broke single fixes in a private copy and ran the relevant tests plus the dfpt cross-check suite. 24 of 119 mutations are killed. The LP limits, QE parser, NaN guard, Landau flags, path-window competitor search, solid-solution mass balance, feed scaling, anomalous dispersion and most FLEX status fixes have no guard. The harness can detect errors: k_BT x1.1 and half interaction are both rejected. Some of the fixes are guarded: 7 new tests fail on the old source.
- Evidence: Mutants / killed / survive: phase_stability 25/4/21; melt_growth 22/3/19; FLEX 9/1/8; vapor_growth 19/7/12; solid_state 3/1/2; annealing 9/2/7; container 8/2/6; XRD 12/1/11; Pourbaix 8/1/7; TTT 4/2/2. Effects of survivors on my inputs: P24 (original simplex) raises RuntimeError at 903 phases; P07 turns LiCoO2 into Li2Co2O4; P08 turns Fe2O2 into {'O': 1.0}; M05 misses the second phase at 5 of 11 compositions (t_min 968 K); M10 crystallizes 0.40 mol F and evaporates 0.55 of an initial 0.60, where the correct code raises ValueError. Caveats: M01, V03 and B02 changed nothing in my probes and may be equivalent; FLEX used narrow test selections; I chose the mutants after reading the tests.
- Impact: No wrong number today, but the last fix round broke repaired code, and the same could happen again unnoticed.

### FT-5: The Pourbaix record divides the Fe3+/Fe2+ potential error by 100

- Status: **not independently verified**, misleading_verification; introduced by the fix: true
- Location: src/equipoise/cross_check.py:5382
- Claim: The component is abs(pbx_fe_e0 - 0.769) / 100.0 with no explanation. The declared tolerance is 1e-4, so the effective tolerance is 10 mV. This is the same pattern as the 1e-4 factor that this commit removed for CT-3. The pKa and water-window components of the record compare the ion table with itself, although the record is declared analytic.
- Evidence: Source: 'abs(pbx_fe_e0 - 0.769) / 100.0,' inside worst(...). Actual deviation about 2.9e-5 V, so the check would pass without the factor; reported measured value 2.88e-7. dGf(CO3^2-) +20 kJ/mol (B05), dGf(H2O) = -228.57 kJ/mol (B06) and wrong Bi3+, Eu3+ and Ce4+ entries (B07) pass all tests and the record. tools/check_verification_rules.py --diff-base 6c83ea9 prints 0 violations.
- Impact: No wrong number now. The map shows a match about 100 times better than measured, and an error of a few mV would pass.

### FT-6: Tight components were merged under much looser tolerances without a stated reason

- Status: **not independently verified**, misleading_verification; introduced by the fix: true
- Location: src/equipoise/cross_check.py section 12 records (powder_xrd, BCF/MB, pourbaix, annealing, Grove/Rayleigh)
- Claim: Several algebraically exact comparisons now share one record with a coarse one and take its tolerance. Hendricks-Teller and supercell invariance went from 1e-8 to 5e-3, BCF/MB from 1e-10 to 1e-4, Pourbaix from 1e-8 to 1e-4. No record states where its tolerance comes from, as section 2 of the policy requires. For the exact components this is a loss of sensitivity against the previous commit.
- Evidence: Multiplying the Hendricks-Teller intensity by 1.004 (X12) passes all tests and the record, whose tolerance is 5e-3; the former 1e-8 would reject it. The unit test cannot catch it either because it compares ht with itself (CT-5).
- Impact: Low today. Errors below 0.5 % in diffraction scale are now invisible. Separate records per tolerance class would solve it.

### FT-7: Records, CHANGELOG and documents claim checks that are not made and omit changed defaults

- Status: **not independently verified**, documentation; introduced by the fix: true
- Location: cross_check.py:5485; docs/references.md section 18; docs/cross_verification_matrix.md:35 and .ja; docs/physics_validation.md:194-195 and .ja; CHANGELOG.md 0.12.0; pourbaix_leaching.py:356
- Claim: The container record name and references claim the Alcock-Hooper PtO2 pressure is compared; it is never computed in cross_check.py. references.md claims Cromer-Liberman values at Cu, Co and Mo Ka; only Fe at Cu Ka is used. The matrix still lists the removed Gibbs-Duhem and Ising checks. physics_validation still has old counts. The CHANGELOG calls the form-factor and dispersion tables International Tables data, which FT-2 and FT-8 contradict, and omits several changed defaults. A docstring says status 'unknown' where the code raises ValueError.
- Evidence: grep evaluate_pt_volatile_oxide_pressure_bar in cross_check.py: no call, only the citation string at line 5485. physics_validation.md: '75/75', '172 checks', '18 published-literature'; verification_map.json: 85, 194, 20. Not listed under Changed: include_anomalous_dispersion=True, refine_lattice_strain=True, equilibrate_gas_depletion=True (changes supersaturated_phases), AlO2- moved out of BUILTIN_AQUEOUS_IONS, Pt status changes, max_iter 120 to 500, and from 5ffb9e7 min_bulk_weight 0.5 to 0.55 and changed partition/Scheil/domain values. test_flex header 'Each check has a negative control' and the test_synthesis_suite header 'O(log N) vs direct O(N^2)' are also untrue.
- Impact: Readers believe the Pt model (wrong, FT-3) and dispersion table (wrong, FT-2) are verified. Users get different XRD intensities and CVD phases by default without a note.

### FT-8: Cromer-Mann entries for about 14 heavy elements differ from the International Tables by 2 to 7 %

- Status: **not independently verified**, wrong_result; introduced by the fix: true
- Location: src/equipoise/powder_xrd.py Cromer-Mann table (Tb, Dy, Ho, Er, Tm, Lu, Hf, Ta, Re, Os, Ir, Tl, Th)
- Claim: The table comment claims International Tables coefficients. Compared with the IT92 coefficients in gemmi (periodictable agrees with gemmi), about 14 of the added heavy elements deviate, with smaller deviations for Eu, Gd, Sm and Pm. The elements used in the tests (Te, Mo, W, Se, P, Yb) and the light elements are correct.
- Evidence: Maximum deviation of f0 against gemmi IT92: Th -7.2 % (s = 0.5: 50.44 against 54.33), Tm 4.1 %, Er 3.6 %, Ir 3.4 % (s = 0.4: 53.02 against 51.29), Ho 3.1 %, Dy and Lu 2.5 %. Correct ones: Te 38.70 against 38.709; Mo 30.68 against 30.679; W 58.98 against 58.963; Se 25.01 against 25.000; Yb 69.964 and 59.362 exact. A 20 % error in one Sr coefficient (X09) passes all tests and records.
- Impact: Small: a few percent up to about 14 % in high-angle intensities for these elements, none for common oxides without them.

### Found by the second check of hull-flex (one agent, not cross-checked unless a V12 check covers it)

None of these is a high-impact bug. Items 1 to 3 concern code touched by the fix; items 4 to 6 were there before.
1. Pressure scan drops a stability window whose two ends are adjacent grid nodes (new Case 2 branch of scan_convex_hull_pressure).
   - x2.py: phases a, b, c with exact pressures 10 and 20 GPa, grid [0,10,20,30]. Output: [('a', 10.0, 'destabilizes'), ('c', 20.0, 'stabilizes')], stable: ('a',), ('a','b'), ('b','c'), ('c',).
   - The run of zero margins is judged only by the signs before and after it, so + 0 0 + counts as touching.
   - Contrived, because both pressures must fall on nodes to within 1e-6 meV/atom.
2. The Tc search can say stoner_instability_first although the target crossing was never excluded.
   - f5.py: true crossing at kT 0.0928, injected Stoner refusal below 0.93 of it, unconverged points from 0.93 to 1.1 of it.
   - Result: 'stoner_instability_first', bracket (0.0830, 0.1059), which contains the crossing.
   - The bracket is honest now (old: 0.1017 to 0.1059), but 'first' is not established. Only the 'did not reach tol' warnings hint at it. Injected case.
3. rank_precursor_reaction_pathways is a third caller broken by FH-1 (evidence there).
4. A quartic B borrowed from another pressure can move P_c a lot without any flag.
   - l2.py: A=1.2(P-20), B=4+1.5P, two probes at 0 GPa and single probes at Q=1 elsewhere: 'Pc 12.307692307692307 true 20', quartic_B_assumed False at every point, warnings ().
   - The new flag covers only the default B=4. The report mentions the missing flag but not the size of the error.
5. Host and supercell with different elastic data give the wrong sign of the solubility enthalpy under pressure.
   - s1.py at 20 GPa, 12 formula units: 1.629 eV when neither has a bulk modulus, 1.394 eV when both have one, -1.114 eV (y=0.99999) when only the supercell has one.
   - The linearised H(P) is documented, but mixing it with the compressible one in a single probe is neither detected nor warned about. It is realistic when only one of the two has an EOS fit.
6. Legal QE labels that spell another element are accepted without a check.
   - q2.py: labels Cs (surface C) and Os (surface O) give {'C': 1, 'Cs': 1, 'O': 1, 'Os': 1}, and Ho (hydroxyl H) gives holmium.
   - My synthetic output included the pw.x species table (mass and pseudopotential), which contradicts these elements. The atom-count check cannot see it.
   - Also, if a run is killed after the last energy but before its stress is printed, the reference pressure comes from the previous step (20 instead of 30 GPa in my test).
Two points on the simplex, not defects today:
- The min_reduced_cost failure threshold is 1e-6 times the largest energy, which is 0.3 eV/atom for all-electron totals. The simplex exit test is much tighter, and the value itself is reported.
- For exact rescaled duplicates with total energies near 3e5 eV/atom, is_terminal_vertex can flip from rounding (inverse distance 1.5e-8 meV).

### Found by the second check of melt (one agent, not cross-checked unless a V12 check covers it)

1) Near a melting minimum or eutectic, a ramp that starts above the liquidus still freezes most of the melt, at default sub-steps. WRONG RESULT, moderate to high.
- Location: _solve_y_at_dn and the scan_fracs loop in _equilibrate_step.
- Trace (b10d.py, private instrumented copy, sub-step at 964 K, 4 K above the minimum):
  'frac 0.45 dn 0.08758 y 0.3643 dg -0.00023615 y_eq 0.3643'
  'frac 0.56 dn 0.10899 y 0.3874 dg -0.00031253 y_eq 0.3597'
  'frac 0.68 y 0.5567 dg -0.0206 y_eq 0.0454'
- Cause: the damped iteration has not converged at 0.56, so the unconverged dg is negative, the root between 0.45 and 0.56 is skipped, and the scan runs on to 0.985. The code comment 'never skipping interior roots!' is not true.
- Results (own common-tangent emulation of the same steps):
  NaCl-KCl type [990,962], x .38: own fu .82245, code .99113, melt x .4988 against .8972.
  Ag-Cu type, single hold at 827.7 K, 15 K above the eutectic: own fu .68401, y .02116; code .98500, .15214, sat True.
  Ag-Cu type, ramp 1120 to 820 K in 4 points with 2 sub-steps: own .68283, code .79868.
- Stopping just above the eutectic and decanting is normal practice, so this matters. On ramps is_saturated turns False. Smaller sub-steps cure it.
2) The complete-solidification test for compound solid solutions depends on the energy zero. ROBUSTNESS, low.
- Location: mu_liq_target = lstsq(sub_n_mat.T, mu_sol_full). With more liquid components than endmembers the system is underdetermined, and the minimum-norm solution is not the least stable droplet.
- b2.py, (Sr,Ca)TiO3 from its own SrO+CaO+TiO2 melt, exact answer fully solid at 1500-2450 K.
  AO reference energies 0: 'fu 1.00000 dg 0.0 sat True'.
  The same physics with SrO, CaO and both site energies shifted by -20 eV: 'fu 0.98500 dg -5.25e-01 sat True' at 2450 K, then 'fu 1.00000 dg -3.8e-01 sat False'.
- The yield error is 1.5 % and the driving force is wrong by about 0.5-1 eV. DFT total energies as references are normal input.
3) FM-8 also affects vapor_growth.solve_vapor_solid_partitioning, which uses the same minimiser: 12 and 20 eV at 800 K raise RuntimeError; 3 and 8 eV are right (b15.py).
4) Two refusals have no test: removing the target_phase check from the map and the scan, or ignoring the KKT residual limit in the partition solver, passes the test file and the cross-check (mut.py m14, m11).
5) Minor: a misspelled liquid component in the `sublattice` of the flux function gives a bare KeyError 'Al2O3', where the partition function raises a clear ValueError (b13.py).
Checked and found correct, with the reference used:
- Partition solver: 248 random binary to quaternary systems, 300-2500 K, |omega| up to 6 kT, near-critical points, x from 1e-12, reference energies 0/-25/-300 eV, against my own multi-start mirror descent: 0 errors, 0 higher free energies, ln y equal to 3e-12. Near-degenerate pockets: ternary 0 of 116, quaternary 0 of 156 wrong; the old code gave 1 of 76.
- Scheil: 120 random ideal runs against B/B0=(A/A0)^k, k .05-20, up to complete consumption: worst error 3.4e-8 of the solute. 10 runs with omega against own integration: 6e-5.
- Line-compound path window: 40 random eutectics, t_min 3-150 K below, 8 to 256 steps: worst 1.9e-4 K, all F_s.
- Flux function: (Fe,Cr,Al)2O3 with M=2, open O reservoir, regular solid, Redlich-Kister liquid and offsets: atom balance 2e-12, my own chemical potentials balanced to 2e-10 eV per site.
- Dopant depletion down to 1e-36 mol does not stop growth (b14.py).
Scripts: verify-melt/

### Found by the second check of vapor (one agent, not cross-checked unless a V12 check covers it)

1. FV-12 (crash, introduced by the fix, regression): evaluate_cvd_deposition_point raises for hydrogen-limited feeds with the usual short species list, and one such point aborts the whole map.
Cause: _solve_multiphase_cvd_equilibrium limits steps only by positivity of each element. If the gas list has no carrier for the surplus halogen (no Cl2, TiCl3 or WF5), a trial step leaves a gas that no species set can hold. The ValueError from solve_gas_phase_equilibrium inside _eval_obj is not caught, so the line search never gets a chance to shorten the step.
Evidence (q1.py, one-reaction analytic extent as reference; old code gives the right phase in every case):
- TiCl4/H2/HCl/N2, H2/TiCl4 = 0.75, 1200 K, 0.1 bar: analytic TiN 3.507e-3 mol, code 'ValueError: Element feed requires negative species moles [...]'.
- WF6/H2/HF/Ar, 673 K, H2/WF6 = 1.0 and 2.5: analytic W 3.333e-4 and 8.333e-4, code ValueError. Ratios 3.5 and 10 are right.
- SiCl4/H2O/HCl/O2, H2O/SiCl4 = 0.5 and 1.5, 1300 K: analytic SiO2 2.500e-3 and 7.500e-3, code ValueError.
- Map over NH3/TiCl4 = 0.5, 1, 2, 5, 10 with species TiCl4, NH3, N2, H2, HCl: new code 'ValueError Gas-phase equilibrium failed to satisfy element conservation (residual=1.635e-04)'; old code returns the map with target fraction 1.0.
Adding WF5 and F to the W case makes it work (3.333e-4, equal to my solver).
Impact: moderate. A scan of the reductant ratio that includes a lean point loses all points. Workarounds: add subhalides or the free halogen, or use equilibrate_gas_depletion=False. Fix: treat this exception as an infinite objective in the line search.
2. Extension of FV-5: AlCl3 1%/Ar with Al(l) is a new false positive. The old code returned None (right); the new code returns 300.02 K, although my dG is about +2 eV.
3. Extension of FV-3: the composition reported inside a miscibility gap can be the minority phase. Feed with 30% In is reported as y_In 0.922.
4. Extension of FV-4: with DFT total energies as references (thousands of eV per atom), one GaP point took 89.8 CPU s. The energy-shift problem of GAS-4 is solved in the gas solver but returns in practice through the multiphase loop.
5. Possible citation error, not confirmed: cross_check.py cites Fuller 1966 for H2-N2 '0.779 at 298.2 K'. A search extract of a scan of that paper lists the H2-N2 row at 297.2 K. I could not open the table. By T^1.75 the effect would be 0.6%, inside the 2% tolerance.
Checked and found correct in the new code:
- Three-solid equilibria: TiN + Si3N4 + C at 1000 K and TiC + SiC + C at 1300 K, amounts equal to mine to the printed digits.
- Two SiC polytypes 2 meV apart: the right one is chosen, no false co-deposition.
- Random SiC feeds (about 50 points). In GaN HVPE most of my feeds were undersaturated and correctly gave no deposit, so that is only a weak test.
- Limited reduction by H2 above the lean limit, against the analytic extent.
- Hertz-Knudsen, Grove (rate, um/h, nm/min, depletion length, axial rate, surface pressure), BCF (lambda_s, r_c, rate, step velocity, vicinal and spiral) and Matthews-Blakeslee (97.2503 A uncapped, 235.3214 A capped) against hand values.
- The gas solver is faster than before: 250 random feeds in 0.35 CPU s against 12.3 s.

### Found by the second check of synthesis-xrd (one agent, not cross-checked unless a V12 check covers it)

1. Lattice-strain refinement invents phases that are not in the sample (wrong_result, regression, on by default). unmix_multiphase_xrd_weights lets an absent phase move by up to 1.5% until its peaks sit on the shoulders of a real phase. If the measured lines are only slightly broader than the simulated ones, the absent phase receives weight. fs6.py, pure samples with counting noise, new code (old code in brackets), Cu Ka:
- 1.1 times broader: MgO reports NiO 2.6-2.7 wt% (0.1), SrTiO3 reports LaFeO3 3.6-4.6 (0.9), MgO reports CoO 2.6-2.8 (0.0); r_wp 0.049-0.054.
- 1.2 times: 4.8-5.2 (0.2), 6.6-7.9 (2.0), 5.0-5.2 (0.1); r_wp 0.08-0.09.
- 1.5 times: 11.0-11.6 (0.5), 14.4-15.9 (5.2), 10.6-11.3 (0.2).
- 2.0 times: 17.9-19.1 (1.2), 22.6-23.9 (10.7), 17.1-18.3 (0.6).
Pure Si with GaAs listed stays at 0. Real lines rarely match the default Caglioti values within 10%, so a phase-purity check with default settings can report several wt% of a phase that is not there, with an r_wp that looks good. This is the most important item the auditor missed.
2. Graphite and Ta are 'incompatible' in any nominally inert gas (wrong_result or robustness, new). cont3.py, FeTe in graphite at 1100 K: p_o2_bar=0 gives safe; 1e-12 gives -1492 meV/atom 'incompatible' forming CO2; 1e-6 gives -2802. The old code returns safe in all three. Ta at 1e-12 bar gives -4747 meV/atom. The same function treats p_O2 up to 1e-5 bar as inert when it picks the service temperature (2800 K for graphite), so the two rules contradict each other. The equilibrium statement is correct, but trace O2 in argon is supply-limited and graphite crucibles in argon are standard. Only p_o2_bar exactly 0 gives a usable answer, and this is not documented.
3. The coverage flag of the container audit accepts one irrelevant phase (see the SAT-01 correction). It tests for any cross phase, not for one covering each sample cation.
4. The reported attack mixes two normalisations (minor). For the container's own instability in the atmosphere, energy_above_hull is taken per total atom; the interface term is per non-oxygen atom. CoO -> 1/3 Co3O4 at 1 bar: the warning says -25.0 meV/atom, the interface term gives -49.0; by hand -25 per atom and -50 per Co. The final value is the smaller of the two, so only the warning text and borderline oxide containers are affected.
5. Root cause of FS-2: ln|(x^2-1)/x^2| should be ln|x^2-1| (see FS-2). Fixing the kernel is a one-line change, but the oscillator strengths and Moseley edge energies would still need checking against a table.
Checked and found correct in the new code: kinematics of the strained-cell rendering (scales recovered to 1e-4, 50.0-50.2 wt% for well separated phases); refinement leaves exact cells with noise unchanged (50.0/50.0 and 95.0/5.0); a common zero shift of 0.05 deg changes wt% by at most 0.6; low-symmetry speed is acceptable (three phases with 225-271 reflections, 1.9 s); sigma is NaN with zero degrees of freedom for all four crystal systems, and quoted sigmas are about 13-14% below the scatter with ten peaks; the other values in EXTENDED_AQUEOUS_IONS agree with NBS or CRC numbers from memory within about 1 kJ/mol, except NO3- (2.5) and Sn(OH)6^2- (uncertain, up to about 10).
Limits: technology.matthey.com and ar5iv.arxiv.org could not be reached from this session, so the PtO2 and TiO2+ primary sources were not opened. My scripts are in . The mutated source copy was deleted; neither checkout was edited.

### Found correct in v0.12.0: phase_stability and the FLEX Tc search (WP1, WP4, WP9)

Hull LP: 1099 points against brute-force basis enumeration (3.4e-11 meV); 1500 random LPs against my exact rational LP (0 status mismatches); pools up to 1500 phases and 15 elements against scipy HiGHS (at most 6.7e-13 meV on the full 12-element hull); mass balance; no speed regression (4 elements/1000 phases: 14.4 s, old 19.5 s).
Equation of state with nonzero reference pressure: own Eulerian-strain code (volume 4.6e-14 relative, enthalpy 2.5e-14 eV), dH/dP=V by finite differences, H(Pref) consistent.
QE parser: 230 real pw.x outputs, 25 label sets in four formats, bohr/angstrom/alat units, 1200+ atoms.
Pressure scan: own Pc for graphite/diamond, quartz/coesite/stishovite and Fe hcp with open O; 91 random scans with 225 flips.
Solubility: exact-LP hull slope for metastable and stable hosts, also at 20 GPa.
Landau: exact quartic models, both directions; with 0.02 meV noise Pc = 7.309 +/- 0.103 (true 7.3).
FLEX: NumPy and C++ Tc searches agree on a two-orbital model (kT to 3e-14 relative without HF, 1.3e-5 with HF at flex_tol 1e-7). Bracket and status logic was checked with injected unconverged and Stoner windows against an uninjected reference. Own slow continuation (linear mixing) was used at U=8.
CHANGELOG API names of 0.11 and 0.12 all resolve.

### Found correct in v0.12.0: melt_growth (WP2, WP5)

All references are my own scripts in .
- Partition solver. 1200 random binaries, T 300-2500 K, x_B 1e-12 to 0.5, |omega| to 0.6 eV, energy offsets to -1000 eV, against all roots of the scalar equation: max relative error 4.8e-10, no failure. 200 random ternaries against grid plus descent: none worse, KKT span at most 5e-15 kT. Near-degenerate pockets: ternary 0 wrong of 404, quaternary 1 of 332.
- Speed of the partition solver: 12 to 28 times faster than the old code at omega=0.05 eV (binary 0.56 against 15.6 ms).
- Scheil. Analytic Rayleigh law at solid fractions 0.5, 0.9, 0.99, 0.999: agreement to 1e-8. 30 random regular dopants against own RK4: 1.2e-6. Across a gap at 2.5 kT: 0.254178 against 0.25415.
- Ideal solid-solution lens. 40 random systems against van Laar: 6.8e-8 K in temperature, 1.9e-10 relative in composition.
- Primary phase with cooling and heating roots, linear dG: 2239 random sets against an own scan, no mismatch and no false refusal.
- Line-compound path window against the exact ideal eutectic: at most 1.8e-4 K, unless the eutectic holds under 0.1 % of the solute (FM-6). Independent of t_min_K.
- Solid-solution path window against own RK4: within 0.3 K at 64 steps and 0.03 K at 256, unless the steps run out (FM-5).
- Flux function, solid solution. A, B and F conserved to 4e-11 mol. Ramps from above the liquidus with 5 or more points match an exact same-step flash to 5 digits in most cases. Melting-minimum and eutectic systems above the eutectic match brute force. Open reservoir, reservoir offset, energy shift and site multiplicity 2 give the results they must.
- Flux function, line compound with one site per endmember: host and dopant conserved to 1e-14; dopant content converges to own Rayleigh integration (first order in the step for k<1).
- Isothermal evaporation yield of a line compound: 1.505384 against exact 1.505383573. Evaporation to dryness and over-evaporation raise ValueError.
- Unknown reservoir, melt and target names are refused in every public function I tried.
- Markov cross-check now detects wrong sign, patch size and block energies.

### Found correct in v0.12.0: vapor_growth (WP6, SY-4)

References are my own unless stated.
- Gas equilibrium: a 60-digit Decimal barrier solver on the Gibbs dual (checked against the analytic I2 = 2I result to 14 digits). H-O, N-H-Ar, H-Cl, Ga-Cl-N-H and Si-C-H-Cl gases at 300-2500 K: element potentials within 3.3e-10 eV and elements within 2e-12, except the exactly stoichiometric low-temperature feeds and sub-1e-17 traces listed under GAS-3.
- Rank-deficient matrix (NaCl/KCl vapour, Na + K = Cl): pressures within 3e-10 down to K 1e-9 of 1 mol, 3e-7 at 1e-12, 1.5e-4 at 1e-15.
- Literature: NH3 at 400 C and 100 bar x = 0.251 (Larson and Dodge about 0.25); I2 = 2I Kp(1000 K) = 3.1e-3; H2O at 2500 K log10 K = 2.18 (JANAF about 2.2, constant-Cp data). These values are from memory.
- Multiphase: phase set and amounts for GaAs, SiC, GaN HVPE, TiN/TiC, W (amount only), Al2O3/AlN from chlorides, Ga-As-O, with elements conserved to 1e-12 or better. Results are invariant for VASP-size energy shifts.
- Sealed and fixed-pressure transport: P, Stefan flux and inert-gas inventory against the closed form; ZnSe+I2 zones against my minimiser with excess solid (1e-9), iodine conserved to 8e-11; under-filled ampoules are refused with the right threshold.
- Rayleigh: exact solution, any start.
- Hertz-Knudsen (one- and two-sided), Grove flux, um/h, nm/min, depletion length and surface pressure, BCF lambda_s, r_c, rate, step velocity and 2D barrier, Matthews-Blakeslee both geometries, elastic energy per monolayer: SI hand values, 2e-10 or better.
- Fuller: 8 gas pairs within 7% of published values.
- Condensation temperatures of AlF3, B2O3, P(red) and Ga(l): my dG changes sign within 1 K.

### Found correct in v0.12.0: powder XRD, leaching, containers, solid-state synthesis, annealing (WP3, WP7, WP8)

References are my own scripts unless noted; none is the code's own output.
PXRD
- Cromer-Mann: 69 of 85 rows match gemmi it92 for s=0-2 (H uses the other valid ITC row).
- Anomalous factors: within 0.01 of gemmi Cromer-Liberman for Cu up to Z=37 and Mo up to about Z=56.
- Weight fractions with Cu Ka1 against my brute-force pattern: 48.1-51.1 for 50/50 mixtures of 15 compounds with Si.
- Friedel averaging for GaAs and ZnS: intensity ratio 0.9986-0.9999 with Cu and Mo.
- Ka2 lines for Cu, Co and Mo.
- Hendricks-Teller against enumeration of all 3^8 stacks with complex, q-dependent form factors: 6.9e-15; random (Laue) limit exact.
- Quartz lattice refinement exact on clean peaks; quoted sigmas within 20% of the scatter of 2000 noisy fits.
- An absent phase gets 0.0-0.1 wt%.
Pourbaix
- Hull energies: 273 random points against scipy linprog, largest difference 3.9e-8 meV/atom.
- Solid-to-solid flux rejection for Sn, Bi and Al.
- Remaining extended ion energies agree with NBS/CRC values from memory within about 0.5 kJ/mol, except TiO2+.
Containers and solid state
- Unknown versus safe status; Li2PtO3 oxidation against hand values.
- Lame stresses against the closed form at four conditions.
- Driving forces per conserved atom, and trap flags, against hand values.
- Regrind index checks.
Annealing
- Solver with several temperature and atmosphere switches against superposed exact series, and slab with surface exchange: within 1.0e-3.
- Eight getter buffers plus H2/H2O and CO/CO2 at 1000 and 1300 K against published equations from memory.
- Duplicate-name error and NaN for an undefined fraction.
TTT
- The new independent critical-rate check fails when the kinetics are altered.

### Found correct in v0.12.0: tests, cross-checks and documents (WP10)

Fixed behaviour, tested with my own inputs:
- Convex hull: 403 and 903 phases in two orders against my own monotone-chain hull, max error 1.7e-12 meV.
- Dilute solubility for supercells z = 2, 8, 27, with the host on the hull and 40 meV above it: exact.
- Polymorph transitions 12.0163 and 21.3624 GPa, and a transition exactly on a grid node: exact.
- Landau P_c, None result and first-order flag. NaN inputs are rejected.
- QE parser on synthetic scf, relax and interrupted vc-relax texts with labelled species.
- Eutectic path window against the exact eutectic 972.819 K: max error 3.5e-5 K.
- Solid-solution path window against my own integration: within 0.3 K.
- Scheil with interaction against my own integration, up to f_s = 0.97.
- Evaporation that would exceed the remaining flux component raises ValueError.
- Gas equilibrium for feeds from 1e-9 to 1e-14 mol matches 1 mol within 2.2e-16; the old code raises RuntimeError.
- MgO, NaCl and Si Cu Ka patterns agree with tabulated patterns (from memory).
Literature values:
- f0 of Te, Mo, W, Se, P and Yb, and Fe f', f'' at Cu Ka, against gemmi and periodictable.
- Ni/NiO log10 pO2 at 1000 K: -15.62 in the code. Another published fit gives -15.618; the O'Neill-Pownceby equation as I remember it gives -15.57. Cu/Cu2O, Co/CoO and Fe/FeO are within 0.25 of remembered equations.
- Fuller H2-N2: the code gives 0.780 cm2/s at 298.2 K and 1.01325 bar. My hand evaluation of the Fuller equation gives 0.788 at 1 bar, i.e. 0.778 at 1 atm.
- All 12 references in section 18 of references.md match Crossref.
Records that can fail, shown by mutation: CNT/JMAK, BCF BVP, Matthews-Blakeslee, Grove, Rayleigh, Rand/mass action, Birch-Murnaghan hull, Markov stacking, Fick TR-BDF2, Ni/NiO getter, the unknown-container and missing-ion guards, strong attraction and Seltz.
New tests that fail on the old source: 5 in test_vapor_growth, 1 in test_melt_growth and 1 in test_phase_stability. The old phase_stability and vapor_growth tests and the 1602847 melt_growth tests pass on the new code. One old container assertion changed on purpose ('safe' is now 'unknown').
Documents: all 92 names in CHANGELOG 0.12.0 exist. verification_map.json was made from the clean commit 4374c79 and matches the README counts. The repository rules tool reports 0 violations.

## I. Spin FTLM/TPQ, finite-temperature dynamics, classical Monte Carlo, CAMPS and CCE

FQ: spin part of `ftlm.py` and `tpq.py`, `cpp/ftlm_tpq_eigen.hpp`. FD: `thermo_dynamics.py` and the fermion and real-time parts of `tpq.py`. CM: `classical_mc.py` and the linear spin-wave input built from it. CA: `camps.py`, `lattice_graph.py`, the CAMPS parts of `jkgamma.py` and `lab.py`, `cpp/camps_eigen.hpp`, `cpp/jkgamma_eigen.hpp`, `cpp/lattice_graph_camps_eigen.hpp`. CC: `cce.py`, `cpp/cce_eigen.hpp`, `substitutional_lattice.py` and the CCE part of `defect_candidates.py`. The same root can appear under several IDs: FQ-4, CA-4 and CM-6 (vacancies); FQ-7 and CM-5 (g tensors), related to MD-5 in section G. Not audited: the fermionic and hybrid CAMPS (`fermion_camps_eigen.hpp`), the Kondo and multilayer routes. Line numbers refer to `e4946f7`.

### FQ-1: TPQ U(1)-sector route drops g and mu_B from the Zeeman term: field 7 T is used as 7 meV

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:328-347 (_try_extract_u1_sz_bonds, triangular/kagome/Shastry-Sutherland branch)
- Claim: As stated. For triangular_2d, kagome_2d and shastry_sutherland_2d the U(1) route uses B itself as the Zeeman energy. One addition: with g_ab != g_c the proposed fix (to_frustrated_2d_model) makes the route fall back to full space, because the package's g tensor then has transverse components (see missed item M1).
- Original description: For triangular_2d, kagome_2d and shastry_sutherland_2d the U(1) route builds its own FrustratedSpin2DModel without g_tensor and mu_b, so the Zeeman energy is B itself. The full-space route of the same function uses B.g.mu_B. U, C, S, M and chi are then wrong at every T, with error bars of 0 (exact sectors) or small. The route is taken with use_u1_sectors=True, which the MCP text recommends, and with 'auto' above 16 sites. sp.to_frustrated_2d_model() already passes g and mu_b. Using it on a private copy gives the exact values.
- Evidence: v1.py, own ED (own spin matrices and bonds), triangular 3x3, J=0.9, Jz=1.2, Bz=6 T, g=2.1, mu_b=0.0578838, T=1,5,20 K:
ED U [-0.62584 -0.5664 -0.2836], Mz [0.1167 0.1294 0.09723]
FTLM exact_full: identical to ED; full-space TPQ agrees within noise.
U1 route: U [-2.1 -2.07716 -1.77017], C [0.0014 1.25206 2.03411], Mz [1.05 1.0106 0.74423], err 0.
Own ED with the field set to 6 meV gives exactly these U1 numbers.
Code: tpq.py:328-347 builds FrustratedSpin2DModel without g_tensor and mu_b.
The same call with use_cpp=False takes the full-space route (method 'both') and is right, so the two backends solve different models.
- Impact: High for a field in tesla with g and mu_b, with use_u1_sectors=True (the call shown in the MCP text) or 'auto' above 16 sites. The default is False. Published data use zero field and are unaffected.

### FQ-2: U(1)-sector route returns chi_iso = chi_zz/3 and chi_xx = chi_yy = 0 with zero error

- Status: **confirmed**, wrong_result
- Location: cpp/ftlm_tpq_eigen.hpp, end of run_tpq_u1_sz_sectors_impl (:2366-2602); src/equipoise/tpq.py:586-633
- Claim: As stated. The docstring says only that this route gives the 'chi_zz longitudinal susceptibility'. The result object still carries chi_iso = chi_zz/3 and zero transverse elements with zero or finite error bars and no flag.
- Original description: The sector route computes only chi_zz. It leaves the other tensor elements at 0.0 with error 0.0 and then sets chi_iso = chi_zz/3. For a Heisenberg magnet at zero field chi_iso is therefore exactly three times too small. In a field the transverse (van Vleck) part is missing entirely. The docstring mentions 'chi_zz longitudinal susceptibility', but the result carries a full 3x3 tensor and a chi_iso with an error bar. Nothing marks them as not computed. NaN or None would be safe.
- Evidence: v1.py, Heisenberg triangular 3x3, H=0, T=1,5,20 K:
own ED chi_xx=chi_zz=iso [0.04168 0.01177 0.00897]
U1 route: chi_xx [0 0 0], chi_zz [0.04168 0.01177 0.00897], iso [0.01389 0.00392 0.00299], err [0 0 0].
Code, end of run_tpq_u1_sz_sectors_impl: `out.chi_iso_emu_per_mol = est.col(4) / 3.0`, all other tensor elements Zero with error 0.
chi_zz itself is right: v_u1pull.py, 10-ring XXZ+Dz in a field, exact sectors agree with own sector ED to 2e-15.
- Impact: High for anyone who reads chi_iso, the powder susceptibility: exactly 3 times too small for a Heisenberg magnet at zero field. Published data take only C from this route.

### FQ-3: U(1)-sector route ignores the default couplings and sizes: a default triangular or kagome model gives U = 0 and S = R ln 2

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:328-347 against src/equipoise/lab.py:858-905 (resolved_frustrated_2d_couplings / resolved_frustrated_2d_dims)
- Claim: As stated. The size of the Shastry-Sutherland error depends on cluster and T. On my 2x1 cluster U is 16 % too low at 1 K and 27 % too high at 20 K, and low-T S is off by a factor of 86.
- Original description: All other solvers resolve an unset J to 1.0 and unset kagome or Shastry-Sutherland cells to 2x2. The U(1) extractor uses the raw fields, where J defaults to 0.0 and the cells to 3x3. A model without an explicit J is then solved as free spins, silently. A kagome or Shastry-Sutherland spec from a dict without l1, l2 becomes a 27- or 36-site cluster and raises. The same function with use_u1_sectors=False returns the right physics.
- Evidence: v1.py, triangular 3x3 without J, T=1,5,20 K: full U [-0.58333 -0.53986 -0.25747]; U1 U [0 0 0], S [5.76315]*3, chi_zz = free-spin Curie.
kagome and Shastry-Sutherland from_dict defaults: P = 12 and 16 with the full solver; U1 raises 'supports 1 <= N <= 26'.
v2.py, Shastry-Sutherland 2x1 without J: full U [-0.37399 -0.29252 -0.12306], S [0.83654 ...]; U1 U [-0.43331 -0.3387 -0.09007], S [0.00972 ...].
The same cluster with explicit J=1.0: U1 equals the full result.
- Impact: Moderate. Only specs that rely on the documented default J=1 or on default cell sizes are hit. U=0 for triangular and kagome is easy to notice; the Shastry-Sutherland error is not.

### FQ-4: Vacancies stay in the Hilbert space as free spins in FTLM and full-space TPQ

- Status: **confirmed**, wrong_result
- Location: src/equipoise/ftlm.py:86, 117-129 and :354-376; src/equipoise/plateaus.py hamiltonian_pauli_table; src/equipoise/lattice_graph.py to_pauli_hamiltonian
- Claim: As stated for triangular_2d and custom graphs, which I ran. Kagome and Shastry-Sutherland use the same table builder (read, not run). The appendix has related vacancy defects in the Raman/RIXS code (RM-10, RX-10) and in the chain Hamiltonian, but not this free-spin contribution in FTLM/TPQ.
- Original description: For triangular, kagome, Shastry-Sutherland and custom graphs, vacancy_sites removes the bonds but keeps the qubit. FTLM and full-space TPQ then count the vacancy as a free S=1/2: a spurious Curie term in chi, R ln 2 extra entropy per vacancy, extra Zeeman energy, and normalisation by all sites instead of the active ones. The U(1) route and the spin-1 chain remove the site correctly, so two routes of run_tpq_thermodynamics disagree on the same spec. The chain family ignores the vacancy altogether (known lab.py defect).
- Evidence: v2.py, own ED on the active sites only, T=0.5,2,10,100 K.
Triangular 3x3, vacancy at site 4: own S [0 0.21467 4.19663 5.73719], chi [0 0.00165 0.01168 0.00323], U(0.5) -0.59375.
FTLM: num_sites 9, S [0.64035 0.83117 4.37069 5.74008], chi [0.08337 0.02231 0.01455 0.00329], U -0.52778.
U1 route: N=8, U, C, S and chi_zz equal own ED.
Custom 8-ring, vacancy 3: own chi [0.10719 0.0281 0.02032 0.00356]; FTLM (C++ and Python) and TPQ 0.18757 at 0.5 K; S 1.44082 against 0.82335.
- Impact: High for diluted magnets: a spurious Curie tail, extra R ln 2 per vacancy, and normalisation by all sites. No published data use vacancies here.

### FQ-5: Spin-1 chain silently ignores By, g_ab, g_c and mu_b

- Status: **confirmed**, wrong_result
- Location: src/equipoise/lab.py:1153-1165 (to_spin1_model); src/equipoise/ftlm.py:201, 288-289
- Claim: As stated. More exactly, the Zeeman term uses the raw field as an energy (g=1, mu_b=1) with By dropped, and the moment operator always uses g=2.
- Original description: to_spin1_model unpacks the field as `bx, _, bz`, so the y component is discarded, and it passes neither g nor mu_b. _resolve_spin_g_tensor returns 2 times the identity for every spin-1 spec, even with explicit g_ab and g_c. A spin-1 spec with a tilted field or an anisotropic g therefore gives results for a different model, in both backends and in FTLM and TPQ, without a message. A field in tesla is used as meV.
- Evidence: v2.py, spin-1 ring L=4, J=1, D=0.4, B=(0.2,0.6,0.3), g_ab=g_c=2.2, T=1,5,20 K.
Against own ED with the true model: dU 0.157, dC 0.224, dM 1.0, dchi 0.696 (max relative).
Against own ED with By removed, Zeeman g=1 and g=2 for the moment: dU 2.7e-15, dC 2.3e-15, dM 6.9e-15, dchi 5.2e-15; the Python backend is the same to 5e-15.
With default g, dropping By alone gives dU 2.6e-2, dC 0.14, dchi 0.28.
Zero field: chi code/true = 0.82644628 = (2/2.2)^2.
Code: lab.py:1154 `bx, _, bz = self.resolved_b_cubic()`.
- Impact: Moderate to high for S=1 chain materials: a field in tesla is taken as meV, chi is off by (2/g)^2, and any y component of the field vanishes without a message.

### FQ-6: FrustratedSpin2DModel objects given to run_tpq_thermodynamics lose g, mu_B, pinning field and all from_bonds bonds

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py:514-529
- Claim: As stated. This is the same class as MD-4 in mps_dynamics, in separate code.
- Original description: The function signature accepts FrustratedSpin2DModel. The conversion copies l1, l2, J, Dm, B_field and vacancies only. A model from FrustratedSpin2DModel.from_bonds has its bonds dropped and is solved as free spins. g_tensor, mu_b and pinning_field (and by inspection local_hz) are lost as well, in both the full-space and the U(1) route. This is the same class of defect as the known MD-4 in mps_dynamics, but in separate code that also needs fixing.
- Evidence: v2.py, T=1,5,20 K.
from_bonds 8-ring: own ED U [-0.45593 -0.3686 -0.11931]; run_tpq_thermodynamics(object) U [0 0 0], S [5.76315]*3 with use_u1_sectors False and True.
Triangular 3x3 object, B=6 T, g=2.1, mu_b=0.0578838, pinning_field=0.5: own U [-0.6785 -0.61185 -0.30816], Mz [0.11732 0.16198 0.12961].
Code full space U [-2.25 -2.23728 -1.92002], Mz [1 0.98436 0.7533]; U1 route U [-2.25 -2.23848 -1.91462].
The conversion at tpq.py:514-529 copies no bonds, g_tensor, mu_b or pinning_field. local_hz is lost too (code reading).
- Impact: High when the object interface is used with a real field or a custom graph. The published finite-T data pass objects with zero field and explicit J. My own sector ED reproduces the published C/R of the 12-site triangular and kagome clusters to all four digits.

### FQ-7: FTLM and TPQ use g = 2 for M and chi when a crystal graph carries its own g tensor

- Status: **confirmed**, wrong_result
- Location: src/equipoise/ftlm.py:274-299 (_resolve_spin_g_tensor); src/equipoise/lattice_graph.py:843 (metadata g_tensor_override)
- Claim: As stated. The root cause is the known MD-5 (metadata key g_tensor_override not read by _resolve_spin_g_tensor). The new part is that the main outputs of FTLM and TPQ are affected.
- Original description: The root cause is the known MD-5, whose recorded impact covers only the optional magnetic-moment structure factor. It is wider: CrystalSpinGraph.to_spec stores g in metadata['g_tensor_override'], which the Zeeman term reads and _resolve_spin_g_tensor does not. The main outputs of run_ftlm_thermodynamics and run_tpq_thermodynamics, M and the chi tensor, are then computed with g = 2 while the Hamiltonian uses the true g. Passing g_tensor= explicitly gives the exact result. No warning is issued.
- Evidence: v3.py, 6-ring CrystalSpinGraph, J=0.8, g=diag(1,1,3), B=(1.5,0,5) T, mu_b=0.0578838, T=1,5,20 K, against own ED:
`ftlm U 4.0e-15 M 0.333 chi 0.556 zz ratio [0.4444 0.4444 0.4444] xx ratio [4. 4. 4.]`, no warnings.
`ftlm g_tensor=G: M 8.1e-15 chi 3.7e-14`.
TPQ without g_tensor: zz ratio [0.445 0.455 0.461], xx ratio [4.00 3.97 3.89].
U is exact, so the Hamiltonian uses the true g while M and chi use g=2.
- Impact: High for graphs with an anisotropic g: the chi anisotropy can be inverted. Passing g_tensor= avoids it.

### FQ-8: Susceptibility and magnetisation that were not computed are returned as 0.0 +- 0.0

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:1123-1131; cpp/ftlm_tpq_eigen.hpp ~2160-2172; compute_susceptibility=False branches of ftlm.py and tpq.py
- Claim: As stated.
- Original description: With ensemble='mtpq' no magnetisation, chi or custom observable is evaluated, but the result holds zeros with zero error for M, the chi tensor and chi_iso. The C++ backend also returns custom observables as 0.0 +- 0.0; the Python backend returns an empty dict. compute_susceptibility=False gives chi = 0.0 +- 0.0 in FTLM and TPQ. The docstring does not say so. A zero with zero error reads as a firm physical result (a spin gap).
- Evidence: v3.py, 6-ring Heisenberg, hz=0.7, T=1,5,20 K, ensemble='mtpq':
C++: M [0 0 0] +- 0, chi_iso [0 0 0] +- 0, custom observable zz [0 0 0] +- 0.
Python: M and chi the same zeros; custom_observables_mean {}.
Exact: M [0.18137 0.20097 0.14544], chi_iso [0.03185 0.01939 0.0134].
FTLM with compute_susceptibility=False: chi_iso [0 0 0] +- [0 0 0].
- Impact: Moderate. It needs ensemble='mtpq' alone or compute_susceptibility=False. compare_finite_t_solvers writes None for mtpq and avoids it.

### FQ-9: cTPQ/mTPQ consistency flag cannot fail for J at or below about 0.01 meV and never looks at the specific heat

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/tpq.py:272-292 (_build_ensemble_audit)
- Claim: The flag compares only U, with an absolute floor of 5e-3 meV per site, so it carries no information for J of about 0.01 meV or less. dC is computed and stored but never judged. The 'factor of 20 in C passes at J = 1 meV' example depends on T grid and step count. In my J=1 runs without deflation the flag did fail; with default deflation a 24 % error in C passed.
- Evidence: v_mt.py, 8-ring, kT/J=0.05,0.1,0.3,1,3.
J=0.005, n_deflate=0, 4 steps: `consistent True`, no warning; mTPQ U/J [-0.0164 ... -0.0156] against exact [-0.4564 ... -0.0668]; C [643 161 17.9 1.6 0.18] against [0.01 0.456 2.639 1.571 0.194].
J=1, 20 steps and 12 steps: `consistent False`, so the energy test works at this scale.
v3.py, J=1, default n_deflate=4, 12 steps: `consistent True` although C at 3 K is 1.775 against 2.329.
Automatic step count: agreement with cTPQ to 6e-14 J even at J=0.001 meV, where the 6000-step cap is reached.
- Impact: Low. The automatic step count was accurate in every case I ran, so the flag matters only for a hand-set mtpq_max_steps.

### FQ-10: Tests miss wrong M, wrong field in the U(1) route, wrong entropy, C and error bars in Python TPQ, and a doubled FTLM weight

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_tpq_and_cpp_ftlm.py; tests/test_ftlm_and_resonance.py; cpp/test_cpp.py:2281-2375
- Claim: Real gaps: the 2D U(1) test compares the route with itself (wrong field and missing Jz survive in both environments), and a wrong scale of M in Python TPQ and an always-True audit also survive. Not correct: doubled FTLM weight, jackknife error x0.1 and wrong S or C in Python TPQ are caught by the repository's pure-Python CI job, and a reversed sign of M is caught by the pipeline test. They pass only in a local run with the extension built.
- Evidence: Own mutants on a private copy (mut.py, mutpy.py).
With the C++ extension: doubled Python FTLM weight + M sign, Python TPQ S/C/M + audit, and U1 field*(-3) + Jz dropped all `OK`.
But `M_neg cpp | FAILED` in test_five_stage_downfolding_to_observe_pipeline (`-0.261 not greater than -0.068`), which reads FTLM M.
Without the extension, as in the CI job 'Linux Pure Python' (ci.yml:30-46):
`py_weight_x2 | FAILED test_ftlm_auto_mode...`, `jk01 | FAILED test_kubo_ftlm...`, `tpqS | FAILED`, `tpqC | FAILED`, `tpqM+audit | OK`, `u1field+u1Jz | OK`.
- Impact: Moderate. The gaps that remain explain why FQ-1 to FQ-7 were not seen: no test uses g and mu_b, default J, vacancies or model objects on these routes, and none checks chi_iso of the U(1) route.

### FQ-11: Documented 'chi_zz biased low in a field' limitation is sampling noise, not a bias

- Status: **confirmed**, documentation
- Location: CHANGELOG.md:250; tests/test_sse_qmc.py:594-598
- Claim: As stated. The estimators show no low bias, and the 0.360 and 0.321 of the changelog are 1.8 and about 2.9 standard deviations of a 20-sample run. The 0.321 labelled 'U(1)-sector cTPQ' was a full-space run, because the graph family has no U(1) route (FQ-12).
- Original description: The changelog and an SSE test docstring say that FTLM and TPQ return chi_zz biased low along a conserved field, from single runs (0.360 and 0.321 against 0.433 /meV). I repeated the 12-site case over seeds. Both estimators are unbiased and the scatter matches the reported error bars, about 0.04 with 20 samples. The FTLM value is an ordinary 1.7 sigma fluctuation; 0.321 lies 2.7 sigma low for 20 samples (its sample count is not stated). In-field chi was left out of the 18-site SSE comparison for this reason.
- Evidence: v11.py, v11b.py, 12-site honeycomb, J=0.421 meV, 5.4 T with g=3.68, T=1.5 and 3 K. Own sector ED chi [0.43276 0.30451] /meV.
FTLM, 20 samples, 40 seeds: mean [0.42842 0.30299], sd [0.0391 0.0156], reported [0.0395 0.0157], bias/SEM [-0.70 -0.61].
cTPQ, 20 samples, 40 seeds: mean [0.42070 0.29977], bias/SEM [-2.0 -2.1]. This looked suspicious, so I ran 60 fresh seeds: mean [0.43251 0.30458], bias/SEM [-0.05 0.04], pull rms 0.98 and 1.04.
True U(1)-sector cTPQ, 10-ring in a field, 100 seeds: chi_zz bias/SEM [2.0 1.3 0.8 0.4 1.0], at most 0.23 of an error bar and positive.
- Impact: Low to moderate: a correct quantity is described as biased, and in-field chi was left out of the 18-site SSE comparison for this reason. The real caveat is about 9 % noise at 1.5 K with 20 samples.

### FQ-12: use_u1_sectors=True is silently ignored for most models, and it silently ignores the ensemble argument

- Status: **confirmed**, documentation
- Location: src/equipoise/tpq.py:505-512, 580-633, 312-400; src/equipoise/mcp_server.py:97; tests/test_sse_qmc.py:502-507; CHANGELOG.md:228
- Claim: As stated. In addition the option is silently dropped with use_cpp=False, with custom observables, and for any truthy value other than the literal True.
- Original description: The docstring says True decomposes U(1)-conserving spin-1/2 models. Only the chain and three built-in 2D families are supported. A CrystalSpinGraph spec or custom lattice runs in the full 2^N space without a warning; only method_used shows it. The stored 18-site SSE reference, labelled 'U(1)-sector cTPQ', was therefore a full-space run. For supported models ensemble='both' or 'mtpq' is ignored and the audit is an empty dict, although the MCP text advertises ensemble='both', use_u1_sectors=True together with the mTPQ audit.
- Evidence: v3.py: 8-ring, use_u1_sectors=True: `both u1_sector_exact {} None`, `mtpq u1_sector_exact {} None` (empty audit, no mTPQ data). CrystalSpinGraph 8-ring with use_u1_sectors=True: method_used 'both', a full-space run.
25-site XXZ graph with use_u1_sectors=True: ValueError 'Full-space spin-1/2 solver requires P <= 24 qubits (got P = 25)'.
v_misc.py: use_cpp=False with use_u1_sectors=True runs full space without a message.
v_gaxis.py: use_u1_sectors=1, np.True_, 'true' and 'on' are all silently ignored; only the literal True or 'auto' works.
- Impact: Low for correctness. The provenance label of the 18-site SSE reference is wrong, the 25-26 site claim holds only for the chain and three built-in families, and the advertised mTPQ audit does not run on this route.

### FQ-13: Input checks have holes: custom_fermion_lattice is accepted by FTLM, CrystalSpinGraph crashes TPQ, NaN temperature corrupts other temperatures

- Status: **confirmed**, robustness
- Location: src/equipoise/ftlm.py:684-699; src/equipoise/tpq.py:7-8, 514-536
- Claim: As stated. The NaN defect is in the C++ TPQ only; FTLM isolates the bad temperature. The CrystalSpinGraph failure is loud and occurs in FTLM too, but only the TPQ module docstring lists that type as supported.
- Original description: (1) FTLM refuses fermion families except custom_fermion_lattice, whose Jordan-Wigner qubits it treats as spins, so M and chi are meaningless. TPQ refuses the same spec. (2) The TPQ module docstring lists CrystalSpinGraph as supported, but passing one raises a TypeError; graph.to_spec() is needed. (3) The guard `temps <= 0` lets NaN through. In C++ TPQ one NaN then spoils results at valid temperatures or raises 'vector::reserve'. Item 3 is contrived.
- Evidence: v3.py, two-site Hubbard dimer (t=100, U=800 meV) as custom_fermion_lattice into run_ftlm_thermodynamics, T=10 and 300 K: chi diagonal [8.4e-4 8.4e-4 -1.2e-18] and [7.58e-4 7.58e-4 1.13e-4], method exact_full, no message. SU(2) symmetry requires equal elements. run_tpq_thermodynamics refuses the same spec.
CrystalSpinGraph into TPQ and into FTLM: TypeError "'CrystalSpinGraph' object is not iterable".
T=[nan,5]: TPQ U [nan nan], C [nan 0.]; true C(5 K) is 3.363. T=[5,nan]: ValueError 'vector::reserve'. FTLM keeps the valid temperature correct.
- Impact: Low to moderate. The fermion case returns a plausible wrong chi silently but needs an unusual call. The NaN case is contrived.

### FD-1: 1/T1 with several tensor hyperfine bonds uses the wrong sign in the form-factor phase

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py, _compute_si_moriya_nmr_t1 (phase = np.exp(-1j * (qs @ d_vec))); used by exact Lehmann, Barthel, TPQ, multiplet_lattice and symmetry
- Claim: Correct. I also ran moriya_t1_form_factor_rate with my own tensor S(q): it has the same error. The formula A(q)=sum A exp(-iq.d) is written in the docstrings, but the direction of d is never defined; it is right only if d = nucleus - spin, and abinitio.py passes the opposite.
- Original description: S(q) is built with exp(-iq(r_j - r_0)). A nuclear field B(r) = sum_d A_d m(r+d) then needs A(q) = sum_d A_d exp(+iqd). The code uses exp(-iqd), so each neighbour sits at -d. abinitio.py passes d = spin minus nucleus. The error cancels for scalar A, or when S_ab(q) = S_ab(-q). It appears when DM breaks inversion and the bonds carry different tensors. moriya_t1_form_factor_rate uses the same phase; I did not run it with a tensor S(q).
- Evidence: v1.py, own 6-ring ED, J=1.5, T=5 K, two random non-symmetric tensors on sites 0 and d, reference = Lehmann sum of the local field operator:
`Dz=0.8 h=0 generic d=+1: pkg 14967.08 moriya_fn(my S) 14967.08 own local field 9486.34`
`d=-1: pkg 9486.34 own 14967.08`
`Dz=0.8 h=0.6 d=+1: pkg 36169.28 own 19996.15`
Scalar bonds, Dz=0, and Dz=0 with field agree to all digits (12094.89, 1134.53, 19535.91). Derivation: B(R)=sum_d A_d m(R+d) with m_q=sum_j e^{-iq r_j} m_j gives A(q)=sum_d A_d e^{+iqd}. abinitio.py:5011 passes displacement_angstrom(nucleus, spin) = spin - nucleus, so the caller uses the opposite convention.
- Impact: Needs S_ab(q) != S_ab(-q) (DM without inversion) and different tensors on several bonds. The size depends on the tensors: 15-20% in the auditor's case, up to 80% with generic ones. The ab initio route can meet both conditions, because its exchange matrices include DM. No published number found.

### FD-2: chi'' and the Kubo sum rule are silently wrong when the omega grid is not symmetric or -q is not in the list

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:1145-1160 and 1243-1262 (neg_w_idx = argmin|omega + w|, neg_q_idx falls back to +q); same neg_w_idx pattern in multiplet_lattice.py:531,1957 and sectors.py:2831,3438 (not run)
- Claim: Correct, and the irrep solver in symmetry.py shares it (run). The missing -q error can be larger than stated: up to 75% of the peak for the transverse component. The chi_imag_tensor has the same error.
- Original description: chi''(q,w) = [S(q,w) - S(-q,-w)]/2 takes S(-q,-w) from the nearest grid point. If the grid has no -w, an unrelated point (often w=0) is subtracted. chi'' then gets a wrong size and even a negative sign. The core of the Kubo integral also loses its negative half. S at -w could be computed directly from C(q,t). If -q is not in the q list, +q is used silently, which is wrong with DM plus field. There is no warning, and the KMS audit does not see it.
- Evidence: v2.py, 6-ring J=1.5, q=pi, T=10 K, w=[.5 1 2 3 5], own Lehmann sum with the same discrete window:
`sym pkg [0.8901 2.7551 0.881 0.705 0.0407] own [0.8901 2.7551 0.881 0.705 0.0442] Kubo 0.01274 (exact 0.01238)`
`0..8 pkg [1.0838 3.6382 0.6064 0.4013 -0.3025] Kubo 0.00619 KMS 8.75e-03`
`-1..8 pkg [0.8901 2.7551 -0.2767 -0.4818 -1.1857]`
`0.5..8 pkg [0. 2.5544 -0.4773 -0.6825 -1.3863] Kubo 0.00077`
S(q,w) is right on every grid. DM 0.8 + field 0.6, q list [0, 1.05] without -q: chi'' error 0.68 on a scale of 0.91 (xx), 0.0008 when -q is listed. m8.py, SymmetryReducedSolver on 0..8: `[1.0838, 3.6382, 0.6064, 0.4013, -0.3025] Kubo 0.00619`.
- Impact: chi'' is wrong for any grid without a matching -w, including negative values, and the static sum rule loses half its weight on a w >= 0 grid. S(q,w) and 1/T1 are not affected. The repository examples store S only, so no published number changes.

### FD-3: MultilayerHubbardModel.layer_fields is dropped by the fermion TPQ and FTLM

- Status: **confirmed**, wrong_result
- Location: src/equipoise/tpq.py, _extract_fermion_sector_inputs (multilayer branch uses only model.hz); shared by run_fermion_tpq_thermodynamics and run_fermion_ftlm_thermodynamics
- Claim: Correct as stated. The class sets has_layer_fields and other solvers in the module test it; _extract_fermion_sector_inputs does not.
- Original description: The Hamiltonian documented for MultilayerHubbardModel contains -sum_l h_l sum_r S^z_{r,l}. The input extraction copies hopping, U, V, J_perp, potentials and the uniform hz, but not layer_fields. Both thermal routes then return the zero-field result without a message, also in the exact_sector branch. The model's own sector ED includes the term.
- Evidence: v3.py, own Fock-space ED with a different mode ordering, 2x1x2 bilayer, t=1, t_perp=0.8, U=5, (2,2), T=2, 8, 40 K:
`None exact_sector [-0.39174 -0.28719 0.41419] own [-0.39174 -0.28719 0.41419]`
`(0.8,-0.8) exact_sector [-0.39174 -0.28719 0.41419], tpq [-0.39169 -0.28728 0.41573], ftlm [-0.39174 -0.28719 0.41419]`
`(0.8,-0.8) own [-0.52236 -0.41399 0.36799], own E0/N -0.52802, package exact_sector_ed -0.52802`
C is also the zero-field one: 1.4136 against own 1.07099 J/(mol K) at 2 K.
- Impact: Only for a non-zero layer_fields argument. Then the h=0 result is returned without a message. Default models are not affected.

### FD-4: exact_lehmann ignores source_sites but reports them, so method='auto' changes the quantity at the size threshold

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py, exact_lehmann_dynamical_spin_correlations and method='auto' in run_finite_t_spin_dynamics; note in FiniteTDynamicsResult and docstring at about line 1693
- Claim: Correct. Precision: the Lehmann solver does use source_sites for wightman_spacetime and wightman_local_t. It ignores them for everything built from C(q,t): S, chi'', Kubo chi and 1/T1.
- Original description: The docs say S(q,w), Kubo chi and 1/T1 are averages over source_sites, pinned to the centre sites by default on open clusters. TPQ and Barthel do this. The Lehmann solver always uses the full double sum over all sites, yet returns the requested source_sites. An open chain therefore gives bulk-averaged values below exact_dim_threshold and centre-site values above it.
- Evidence: v4.py, open Heisenberg chain J=2, T=10 K, default window, scalar on-site A=1 T/mu_B, own ED:
`N=7 src=auto -> exact_lehmann reported (3,) 1/T1 3954 chi 0.01133 | own for these sources 4152 chi 0.00506 | own all-site mean 3954 chi 0.01102`
`N=7 src=(0,) -> exact_lehmann 3954 | own 4976 chi 0.02045`; TPQ (0,): 4858
`N=8 src=auto -> exact_lehmann reported (3, 4) 2467 | own 1345 | all-site mean 2467`
`N=8 same call, exact_dim_threshold=128 -> barthel_tfd (3, 4) 1395 chi 0.00834`
- Impact: The step at the method switch can be larger than stated: a factor 1.8 in 1/T1 for the 8-site chain with a narrower window. Rings and source_sites='all' are not affected.

### FD-5: Default q mesh for jkgamma_j3 does not give the on-site 1/T1 (new instance of SSD-10)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:_extract_lattice_geometry (jkgamma_j3 default_q_vectors, one Brillouin zone) with _compute_si_moriya_nmr_t1 (1/N_q sum_q)
- Claim: Correct. The pure Heisenberg case is off by only 1% at T=10 K although its equal-time sum is wrong by a factor 2, so the size is model dependent. The same incomplete default mesh exists for custom_spin_lattice (see missed item 2).
- Original description: 1/T1 is documented as the q average of S. On the honeycomb lattice S(q) carries the real A-B displacement, so an average over a single zone leaves A-B cross terms. The on-site value needs a 3x3 zone set. SSD-10 describes this for the SSE module, where the user supplies q. Here the code itself picks the incomplete mesh, and nothing checks the equal-time sum rule mean_q S = local value.
- Evidence: v5.py, 2x2 honeycomb torus, own ED local value:
`K=-3 J=1 G=0.5 T=5: default 15566 3x3 22404 own local 22404 ratio 0.695`
`K=-5 T=5: default 10700 own 7967 ratio 1.343`, `K=5 T=5: default 5235 own 7967 ratio 0.657`
`K=-5 T=50: ratio 1.182`, `T=300: 1.037`
`K=0 J=2 T=10: 2478 vs 2504 ratio 0.990, mean_q C(t=0) 1.4520 (local 3.0)`
The phase exp(i b1.(rB-rA)) is -0.5-0.866i, so one zone does not remove A-B terms.
- Impact: Any default on-site 1/T1 for jkgamma_j3 is off by up to about 35% at low T and a few percent at 300 K. K and -K, which must agree, differ by a factor 2 at 5 K.

### FD-6: nv_relaxation_rate_index treats dimensionless q as 1/Angstrom

- Status: **confirmed**, wrong_result
- Location: src/equipoise/thermo_dynamics.py:1583-1590 and 2116-2123 (same call in symmetry.py:4351); fed by downfolding.py:2459 from odmr.standoff_distance_angstrom
- Claim: Correct. The absolute ratio to the auditor's reference has no meaning, because the index is a mesh average; the T and d dependence are the solid proof. Correct units alone would not cure it: with q/3.5 A the 6-ring index at d=100 A is still 5e-28. The index needs a long-wavelength extrapolation of S(q).
- Original description: nv_stray_field_t1_rate needs q in 1/Angstrom and the standoff in Angstrom. The dynamics layer passes q in rad per site (chains) or in units of the inverse bond length, with no lattice constant argument. The filter exp(-2qd) then uses q of order 1 per Angstrom, and only the smallest nonzero cluster q survives. The index is far too small by many orders of magnitude, and its temperature dependence is that of one finite-size q point, not of the long-wavelength noise.
- Evidence: v6.py reproduces the package index exactly with mean_q |q|^2 exp(-2|q|d)*2*S/3 using q in rad/site and d in Angstrom:
`ring6 d 10 pkg [2.41e-20 1.66e-10 4.64e-10]` for T=5, 20, 50 K, `S(q=0,w=0) [1.18 11.2 17.7]`
`ring6 50K/5K ratio pkg d=10: 1.9e10, d=100: 1.4e92; S(0) ratio 14.9`
`jkg 50K/5K ratio pkg 0.76, S(0) ratio 2.42`
`d ratio 10->100: pkg 1.4e-82, physical d^-4 law 1e-4`
The only test (test_thermo_dynamics_and_t1.py:208) checks that the key exists.
- Impact: The value is unusable even as a relative index and is written to the ODMR pipeline output whenever a standoff is given.

### FD-7: Real-time TPQ gives no error bar or sample count, and clipping turns noise into a positive low-T 1/T1

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:2097-2415 (run_tpq_dynamical_correlations); clipping in thermo_dynamics.py (np.maximum(0, S), _project_hermitian_3x3_psd)
- Claim: Correct, including the opposite 1/R bias of the unclipped data. Clipping is not only a noise effect: on open clusters the per-q projection biases exact correlators too (missed item 1).
- Original description: The result has no statistical error and does not store n_samples, although per-sample data exist. S is clipped at zero and projected to a positive matrix for each q before averaging, so noise adds with one sign and 1/T1 of a gapped cluster stops falling at low T. The connected part has an opposite 1/R bias from subtracting a product of noisy means. The docstring mentions only the KMS sampling error.
- Evidence: v7.py, 6-ring J=2, own ED:
`ns=16 seeds=100 eta=0.25 tmax=12, T=1.5,3,5: own same window [-51.6 95.9 1164.5], own Gaussian [0.76 147.0 1208.2]`
`pkg mean [15.3 347.6 1642.1] sd [7.9 128.7 407.3], z [84.8 19.6 11.7]; unclipped mean [-51.7 75.2 1022.1] z -3.6 -3.6 -3.4`
`ns=64 seeds=60: pkg [7.3 207.2 1304.8] z [127 17.6 6.3]; unclipped z about -1.1`
Defaults, 16 samples, T=5, 20, 100: `pkg mean 1405 sd 235, 12149 sd 912, 20890 sd 817; own 1240, 12215, 20915`.
No result field holds the sample count or a sampling error.
- Impact: With default settings on 6 sites the hidden scatter of 1/T1 is 17% at 5 K, 7.5% at 20 K, 4% at 100 K. Activated behaviour at low T is lost.

### FD-8: Fermion TPQ and FTLM crash on every custom_fermion_lattice SpinModelSpec

- Status: **confirmed**, crash
- Location: src/equipoise/tpq.py:1314 (model.to_fermion_graph_model()); the method is SpinModelSpec.to_fermion_graph (lab.py:807)
- Claim: Correct as stated.
- Original description: _extract_fermion_sector_inputs has a branch for specs with is_custom_fermion_lattice, but it calls a method that does not exist anywhere in the package. Every spec made by FermionGraphModel.to_spec() therefore raises AttributeError in both the TPQ and the FTLM route. Passing the FermionGraphModel object, or spec.to_fermion_graph(), works.
- Evidence: v3.py, 4-site ring, U=4, (2,2), T=5 K:
`graph [-0.46743] spec.to_fermion_graph [-0.46743] own -0.46742982`
`run_fermion_tpq_thermodynamics AttributeError 'SpinModelSpec' object has no attribute 'to_fermion_graph_model'`
Same error in run_fermion_ftlm_thermodynamics, and for a spec rebuilt with SpinModelSpec.from_dict(spec.to_dict()).
- Impact: The declarative path (spec or JSON) for finite-temperature custom fermion graphs never works. It fails loudly; passing spec.to_fermion_graph() is the workaround.

### FD-9: Out-of-range probe or source indices and NaN temperature reach the C++ kernels: segfault or silent wrong value

- Status: **confirmed**, crash
- Location: src/equipoise/tpq.py run_fermion_tpq_thermodynamics and run_tpq_dynamical_correlations; cpp/ftlm_tpq_eigen.hpp run_tpq_fermion_sector_impl, run_tpq_realtime_dynamics_impl
- Claim: Correct. The dynamics route fails silently only for negative source indices; an index that is too large is caught by the later Python code. The newer fermion FTLM raises IndexError for the same bad probe.
- Original description: spin_probe_bonds, pair_probe_quads and source_sites are not range checked. The Python backend raises IndexError or KeyError for the fermion probes. The C++ backend, which is the default, reads out of bounds. NaN passes the check temps <= 0 and also ends in a segfault of the interpreter.
- Evidence: v9.py, each case in its own process, run twice (return codes):
`tpq cpp spin (0,9): -11, -11`; `tpq cpp spin (0,-1): -11, -11`
`tpq cpp pair (0,1,8,9): 0 silent 0.0478166` (twice)
`exact cpp spin (0,-1): -11, then 0 silent -0.04171673`
`tpq cpp nan T: -11, -11`
`dynamics source_sites=[-1]: 0 silent max S 2.827; site 0 of the same uniform ring 16.49`
Python backend: IndexError, KeyError or TypeError. `dynamics source_sites=[9]` raises IndexError; NaN T in the dynamics raises LinAlgError.
- Impact: An index mistake in user probes ends the interpreter or gives a plausible number, and the exact branch can do either for identical input. NaN temperature is contrived.

### FD-10: Default time window and step are fixed in 1/meV: low-T 1/T1 is set by the cut, small J is unresolved, large J is aliased

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py:2097 (t_max=6, dt=0.08), thermo_dynamics.py defaults (t_max=8, dt=0.08), eta = 2.6/max(t_max, 0.5)
- Claim: The numbers are right. The J/T1 row shows only that 1/T1 of a small cluster scales as 1/eta, which the docs disclose as (N, eta) sensitivity. The undisclosed parts are the window cut at 3.4% of its height, the clipping of its negative ringing, and the aliasing above pi/dt = 39 meV.
- Evidence: v8.py, own ED, 6-ring J=2, T=1.5 K:
`tmax=6 pkg 538.12 own Gaussian 255.6; tmax=8 pkg 0.563 own 7.566 (own truncated window unclipped -277); tmax=24, eta=.25 pkg 0.75915 own 0.75912`
kT=2J, J/T1 with default eta: `J=0.05 4998, J=0.2 1.69e4, J=1 3.15e4, J=3 5.19e4, J=20 3.02e5`; with eta=0.4J all give 2.975e4, package and own.
J=130, T=300 K: `pkg peak 20.45 at 10.47 meV, own in window max 0.0126, KMS 1.0023`; the true peak is at 89 meV.
- Impact: Low-T default 1/T1 is off by factors, and cuprate-scale J shows a false low-energy peak. The KMS residual of 1.0 does expose the aliasing, but not the low-T error (residual about 0.01). Explicit t_max, dt and eta give exact agreement.

### FD-11: Kubo sum rule is documented as Gaussian-deconvolved, but nothing is deconvolved, so chi is too large at low T

- Status: **confirmed**, robustness
- Location: src/equipoise/thermo_dynamics.py:36 (module docstring item 2), 91-94 (_GL16 nodes, never used), 1165-1195
- Claim: Correct. Severity is higher than documentation only: a nearly free paramagnet at 1 K gets chi 58 times too large, because the error depends on beta*eta, not on J. The result note mentions a finite-window bias but no size, range or flag, while the module docstring promises a deconvolved value.
- Original description: The docstring promises a Gaussian-deconvolved static susceptibility audit. The code integrates the broadened spectrum with the kernel (1 - exp(-beta w))/w. The broadened tail at negative w is weighted by up to exp(12)/12, so chi is overestimated once beta*eta is of order 1. The Gauss-Legendre nodes prepared for the deconvolution are unused. The FiniteTDynamicsResult note does mention a window bias, without its size or range.
- Evidence: v8.py, ratio package/own exact Kubo chi, 6-ring J=1.5, T=1.5, 3, 5, 10, 20, 50 K:
`tmax 8.0 ratio [4.71523 1.34512 1.10655 1.02834 1.01222 1.01021] KMS 0.0136`
`tmax 6.0 ratio [23.55566 1.76313 1.20024 1.04685 1.01551 1.0093]`
Open 4-site chain J=0.05, T=1, 2, 4, 8, 16 K: `ratio [57.61758 2.1279 1.17341 1.04165 1.0144] KMS 0.0143`; with t_max=100: `[1.012 1.006 1.008 1.011 1.015]`.
grep: _GL16_U01 and _GL16_W01 are defined at lines 92-94 and never used.
- Impact: With default settings chi_kubo_sum_rule is wrong by more than 10% below 5 K for every model and by factors below 2 K. A longer t_max fixes it.

### FD-12: No test or cross-check fixes the absolute value of 1/T1; both compared solvers share one conversion function

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cross_check.py:1530-1538 (dynamics suite), tests/test_thermo_dynamics_and_t1.py, tests/test_tpq_and_cpp_ftlm.py:273, tests/test_tensor_dynamics_multilevel_and_limits.py
- Claim: Correct, now also run for the cross_check suite and for test_symmetry, test_abinitio, test_sectors_and_cef_multiplets and test_verification_audit_fixes. The present prefactor is right: it equals (gamma^2/2) sum_perp int dt <B(t)B>, i.e. sqrt(2 pi) gamma^2 A^2 S(S+1)/(3 omega_e) at high T.
- Original description: The 1/T1 checks compare Lehmann with Barthel, purification or TPQ. All of them call _compute_si_moriya_nmr_t1, so prefactor, gamma, units, projector and form factor cancel in the ratio. The dynamics suite still declares the 1/T1 record as independent_implementation with 'separate code path'. The correlator is independent; the SI calibration is not. This is why FD-1 was not seen.
- Evidence: v12.py patches _compute_si_moriya_nmr_t1 in memory in all modules, runs the cross_check dynamics suite and the 13 tests mentioning t1 in 7 test files (22 calls of the function):
`none tests 13 calls to fn 22 fail [] err []`
`pref dynamics suite passed True ... pref tests 13 calls to fn 22 fail [] err []` (prefactor x2)
`phase dynamics suite passed True ... phase tests 13 calls to fn 22 fail [] err []` (phase sign)
The barthel_tfd_moriya_t1_vs_lehmann record stays at 9.9e-05 under both mutations and is declared independent_implementation, 'separate code path'.
- Impact: No number is wrong because of this. A factor 2 or a wrong form-factor sign passes everything; FD-1 is an example that did.

### FD-13: ensemble='mtpq' returns cTPQ data labelled mtpq; the Python backend has no mTPQ at all

- Status: **confirmed**, robustness
- Location: src/equipoise/tpq.py run_fermion_tpq_thermodynamics and _run_fermion_sector_tpq_python
- Claim: Correct. With C++ the main fields are the cTPQ values for ensemble='mtpq', 'both' and 'ctpq' alike. The mTPQ series uses the same random vectors, so its agreement with cTPQ is not an independent check.
- Original description: All main fields and error bars are always from cTPQ. With ensemble='mtpq' the result still says method_used='mtpq'. In C++ the mTPQ values sit in separate fields without error bars. In Python these fields stay None while method_used says 'mtpq' or 'both'. If mtpq_max_steps is too small, the mTPQ energy is wrong without a flag. n_samples below 2 is raised to 2 without a message, but the result reports 2.
- Evidence: v3.py, 6-ring U=4, (3,3), T=2, 8, 40 K, own ED [-0.6094 -0.45226 0.35949]:
`True mtpq -> mtpq [-0.60929 -0.45482 0.36225] mtpq [-0.60929 -0.45482 0.36225]`
`False mtpq -> mtpq [-0.60833 -0.46319 0.37229] mtpq None`
`False both -> both ... mtpq None`
`5 steps mtpq [-0.61145 -0.61145 0.37966]`, no flag
`n_samples=1 -> 2`
f1.py, 200 seeds on a complex 5-orbital graph: the bias z values of the mTPQ U, C and S series equal those of cTPQ.
- Impact: Low. A comparison of the two ensembles without the C++ extension compares nothing.

### FD-14: Docs describe a symmetric Wightman TPQ and P_conn = 0 identically; the code does neither

- Status: **confirmed**, documentation
- Location: src/equipoise/tpq.py:36-47 and 2124, FermionTPQResult docstring, thermo_dynamics.py module docstring items 1-2, src/equipoise/mcp_server.py:97
- Claim: Correct. The sampled P_conn is unbiased (|z| <= 2.1 over 100 seeds) and its error bar has the right size (sd/err 0.97 to 1.3), so this is only a wrong promise of an identity.
- Original description: The TPQ docstring states exp(-beta H/4) states and G^W = Tr[e^{-beta H/2} O(t) e^{-beta H/2} O]/Z. The code uses |beta> = e^{-beta H/2}|0> and the one-sided correlator Tr[e^{-beta H} O(t) O]/Z; the wightman_* fields hold this. mcp_server.py still says 'KMS-exact real-time cTPQ', a claim the CHANGELOG withdrew. 'P_conn == 0 identically at U=V=J=0' holds in the exact branch only, not in the sampled one.
- Evidence: v14.py, 4-ring with DM and tilted field, T=6 K, own C_ab(t) for sources 0 and 1:
`lehmann one-sided max err 1.42e-15, symmetric 8.0e-01 (scale 1.0)`
`tpq (2000 samples) one-sided 6.1e-03, symmetric 8.0e-01`; `barthel one-sided 7.1e-06, symmetric 8.0e-01`
mcp_server.py:97: `KMS-exact real-time cTPQ dynamics & Moriya NMR 1/T_1(T)`
U=0, 3x2 ladder (3,2), T=2, 10, 30, 100 K: exact |Pconn| 0; one TPQ run `[0. 0.00057 0.00226 0.00191]`; raw `[0.05786 0.0355 0.00983 0.00106]`.
- Impact: S, chi'' and 1/T1 are derived consistently from the one-sided correlator. Only users of the wightman_* fields are misled.

### CM-1: DM sign on triangular_2d / kagome_2d / shastry_sutherland_2d depends on site numbering, not on bond direction

- Status: **confirmed**, wrong_result
- Location: src/equipoise/plateaus.py:489, 540, 639, 749, 844 (dm_vec=self.Dm on (min index, max index) pairs); used by classical_mc.py from_spec ~:362-365, LSWT and U(1) ED
- Claim: On triangular and kagome tori the bond is stored as (min, max) of the site indices, so D.(S_i x S_j) changes sign on wrap bonds and some directions. The defect is in the bond list of plateaus.py and is shared by ED, LSWT and classical MC, so comparing these solvers cannot reveal it. The SpinBond2D docstring says 'oriented u -> v' with u<v, but the documented model is a uniform D.
- Evidence: cm1.py. With D=0.2 the compiled Hamiltonian is not translation invariant: max|H - T_a1 H T_a1^-1| = 0.200 for triangular 6x6 and kagome 4x4 (0.000 at D=0). Luttinger-Tisza E/N, triangular: package -0.38065 (L=6), -0.37985 (L=12); a uniform right-handed D pattern gives -0.50490 analytically. My own dense ED, 3x3, S=1/2, E0/N: -0.593018 with the package bond list, -0.693947 with uniformly oriented bonds. The 1D chain is correct (the closing bond gets J^T).
- Impact: Any Dm run on these 2D families solves a non-uniform DM pattern. LT energy is off by 25 % at D/J=0.2. I found no example or published page that uses Dm there.

### CM-2: Honeycomb B-site positions do not match the bonds: S(q) and LSWT intensities wrong at two of three M points

- Status: **confirmed**, wrong_result
- Location: src/equipoise/classical_mc.py:409-420 (tau = (0, 1/sqrt(3))); inherited by LinearSpinWaveModel.from_spec
- Claim: The B sublattice is displaced to a wrong position on kitaev_honeycomb, kitaev_heisenberg and jkgamma_j3. S(q) loses the C3 symmetry and LSWT intensities are wrong away from special q. Energies, C and chi are not affected. I did not reproduce the auditor's exact 4.40 against 0.0246 pair; my numbers show the same effect.
- Evidence: cm2.py. Package NN bond lengths on the three honeycomb families are 0.577, 1.155 and 1.528 (36 each) instead of all equal. 6x6 torus, J=-1, J3=+1, 3 K, S(q) at the three M points: package 0.899, 0.353, 0.358 (C++) and 0.840, 0.368, 0.353 (Python); my own Metropolis with correct positions 0.913(5), 0.897(10), 0.894(14). At 1.5 K: 2.87/0.89/0.95 against 2.48(17)/2.68(28)/3.06(22). Gamma, b1/3 and the energies agree. cm2b.py, LSWT ferromagnet: analytic weights are 3:1 at all three M points; the package reverses them at two.
- Impact: Zigzag or stripy order looks as if it selects one M point: S(M) is low by a factor of about 2.5 to 3 at two of three M points. No published page uses it.

### CM-3: Published classical C_v curves were computed on an open cylinder, not on a torus

- Status: **confirmed**, wrong_result
- Location: examples/generate_finite_t_symmetry_data.py:309-315; docs/finite_t_symmetry_results.json (tab3); text in examples/build_finite_t_symmetry_html.py:605-610
- Claim: The published classical curves are for a cylinder (the default), while the page presents a periodic cluster. Triangular C is 11 % low at 5.5 K and above, 27 % low at 2.5 K, and 5 % high at 1.25 K. For kagome the high-T deficit is about 4 to 6 %, not 10 to 12 %. The kagome 11/12 value is not reached in the plotted range: C stays at 0.98 to 0.99 for 0.057 to 0.356 K and drops to 0.946(12) only at 0.02 K.
- Evidence: cm3.py, triangular C/kB at 50/5.5/2.5/1.25 K. Published: 0.0059, 0.2366, 0.6583, 1.3119. My cylinder (96 bonds): 0.0060, 0.2406(22), 0.6573(36), 1.327(25). My torus (108 bonds): 0.0067, 0.2655(22), 0.9013(103), 1.245(13). The package reproduces both when the boundary is set. Kagome has 204 instead of 216 bonds; at high T 0.0045 against 0.0047. Kagome at 0.08 K, 8 seeds (cm3b.py): cylinder 0.972(10), torus 0.989(9), published 0.9614.
- Impact: Affects published numbers: up to 27 % on the triangular C(T) curve. The qualitative message is unchanged.

### CM-4: t-J and custom fermion specs are accepted as classical spin chains instead of being refused

- Status: **confirmed**, wrong_result
- Location: src/equipoise/classical_mc.py:256-264 (refusal list lacks tj_lattice and custom_fermion_lattice), fall-through branch ~:483-503
- Claim: The t-J families and custom_fermion_lattice are missing from the refusal list and fall through to an open Heisenberg chain (or to free spins). This holds for classical MC and for LSWT.
- Evidence: cm4.py. t-J 4x2 is accepted: 8 sites, 7 bonds, E = [-0.0085, 0.0023]. t-J bilayer 2x2x2: 8 sites, 7 bonds. tj_1d is accepted. custom_fermion_lattice (n_sites=4) is accepted with 8 sites, 0 bonds, E = 0. The only message is the generic S(S+1) warning. LinearSpinWaveModel.from_spec accepts all four too. The other 9 fermion, boson and toric-code families are refused correctly.
- Impact: A user who runs the classical or LSWT solver on a doped t-J model gets the thermodynamics of an unrelated open chain, without a refusal. The documentation promises a deterministic refusal.

### CM-5: Site-dependent g tensors of a material model are silently replaced by g = 2

- Status: **confirmed**, wrong_result
- Location: src/equipoise/abinitio.py:4602-4607 (to_spin_spec), :4632-4635 (to_lswt sets cl.g_tensors, which nothing reads); classical_mc.py:318-334; lswt.py:274
- Claim: Site g tensors are attached to the lattice object but never used by the MC or LSWT. Chi, magnetisation and a run-time tesla field silently use g=2. Only a field passed when the spec is built uses them.
- Evidence: cm5.py, four local <111> frames, g_perp=4.32, g_z=1.80, 40 K. chi_iso: package 0.00314, computed from the site g tensors 0.01058 (ratio 3.37); no Python warning and no guardrail entry about g. With field_tesla given at run time, h/mu_B = [0,0,2] on every site; expected components are +-0.84, +-0.84, 3.48. A field given in to_spin_spec is handled correctly. to_lswt().g_tensors[0] = 2*identity although the stored g[0] is anisotropic. grep: cl.g_tensors is read by nobody.
- Impact: Chi is wrong by a factor of about 3.4 for a Yb-pyrochlore-like g tensor, and by (g/2)^2 in general. This is the normal route for rare-earth crystal-field input.

### CM-6: Vacancies and J_prime are silently ignored in several families

- Status: **confirmed**, wrong_result
- Location: src/equipoise/classical_mc.py:383-452 (honeycomb and hyperhoneycomb branches never read vacancy_sites); plateaus.py:479-486 (J_prime used only in the Bernu clusters)
- Claim: True, but wider than stated: the spec accepts vacancy_sites and J_prime on these families, and both classical MC and quantum ED ignore them without a message. It is a spec-wide defect, not specific to classical_mc.py.
- Evidence: cm4.py, sites/bonds with vacancy_sites=(1,). Honoured: triangular (9,27)->(8,21), kagome (27,54)->(26,50). Ignored: kitaev_honeycomb, kitaev_heisenberg and jkgamma_j3 (18,27)->(18,27), hyperhoneycomb (72,108)->(72,108). J_prime=0.3 is honoured on bernu_12 (36->54 bonds) and bernu_21 (63->126) but ignored on 6x6 triangular (108->108) and kagome (216->216). Quantum ED ignores them too: kitaev_heisenberg 2x2 E0 = -6.4418026215 with and without the vacancy; triangular 3x3 stays at -5.25 with J_prime.
- Impact: A user who studies a vacancy in a Kitaev honeycomb, or second-neighbour coupling on an L x L triangular or kagome mesh, gets the result of the clean or NN-only model. ED against MC agreement gives false confidence.

### CM-7: Plateau explorer states and draws 'no classical T = 0 plateau' for Jz/J = 1.2, where the classical model has a wide one

- Status: **confirmed**, documentation
- Location: docs/frustrated_plateaus_nmr_explorer.html:388-389 and :844 (Math.min(1.0, uv / 5.1))
- Claim: For Jz/J=1.2 the classical T=0 curve has a real 1/3 plateau of width 0.965 J, but the page draws a straight line and calls it analytic. The largest error is about 0.15 in m/m_sat near the upper plateau edge, slightly more than the auditor's 0.12. The page is not made with classical_mc.py.
- Evidence: cm7.py, analytic Hessian and global coplanar minimiser for S=1/2, Jz/J=1.2. The collinear uud state is the stable minimum for h/J = 1.5 to 2.465; at Jz=J the window has zero width. m/m_sat = 0.3333 at h = 1.6, 2.0 and 2.4, where the drawn straight line gives 0.3137, 0.3922 and 0.4706. Outside the window it also differs: 0.4030 against 0.5098 at h=2.6, 0.2323 against 0.1961 at h=1.
- Impact: A published figure states that the classical XXZ system has no plateau. A reader would wrongly attribute the whole plateau at this anisotropy to quantum fluctuations.

### CM-8: chi of a slowly moving magnetisation is biased low with no warning: only the energy autocorrelation is monitored

- Status: **partly confirmed**, robustness
- Location: src/equipoise/classical_mc.py:780 ff (run_classical_spin_mc: tau_int and warnings from the energy series only)
- Claim: The autocorrelation guardrail sees the energy only, so a slowly moving magnetisation is not flagged. The bias is limited to ferromagnets below Tc (about 13 % at L=8, 30 % at L=10 in the auditor's run) and some low-T frustrated clusters, where the chi error is about 2 times too small.
- Evidence: cm8.py, cm8b.py, clus.py. Simple-cubic ferromagnet L=8, defaults, 8 seeds, chi divided by beta<M^2>/3N: mean 0.871 (minimum 0.727) at 0.3 Tc, 0.948 (0.807) at 0.6 Tc, 0.983 at 0.9 Tc, 0.997 at 1.2 Tc, no autocorrelation warning. Against exact references there is no general problem: Fisher chains (60 to 150 seeds) chi ratio 0.987 to 1.006, pull std 1.0 to 1.24; S=1 anisotropic chains by transfer matrix 0.978 to 1.005, pull std 0.87 to 1.44. Random frustrated clusters mostly 0.8 to 1.3, with two cases at 2.06 and 2.03.
- Impact: Low. The strongest case, zero-field chi of a ferromagnet below Tc, is contrived. Paramagnetic chi and its errors are correct.

### CM-9: hyperhoneycomb_3d has no real positions: S(q) crashes for 3-component q and is meaningless for 1-component q

- Status: **confirmed**, robustness
- Location: src/equipoise/classical_mc.py:434-452 (no site_positions passed; fallback is the site index)
- Claim: hyperhoneycomb_3d has no real positions, so any q-resolved result is meaningless. The crash is a generic missing shape check that fails loudly, so its severity is robustness. The silent part is worse than stated: LSWT accepts 3-component q for this family and returns intensities that depend on qx only.
- Evidence: cm9.py. q = [[0,0,0]] and [[0,0]] raise a matmul ValueError in both backends. q = [[1.0]] returns 0.2479 and 0.2421 without a warning. KitaevHyperhoneycomb3D has no positions attribute. The same matmul error appears for a 3-component q on triangular_2d and on the chain. miss4.py: LSWT accepts the family and gives weights at q=(0,0.7,0) and (0,0,0.7) that are identical to those at q=0.
- Impact: S(q) and spin-wave intensities are unusable for this family. Energies, C and chi are not affected. No published page uses it.

### CM-10: Classical MC tests never check C, m, field units, S(q) or error bars: 17 of 21 mutations with the extension survive

- Status: **partly confirmed**, misleading_verification
- Location: tests/test_classical_mc.py:1-20, 31-82; src/equipoise/cross_check.py:1735-1745
- Claim: C/kB, m, tesla conversion, S(q) normalisation, energy error size and the Gamma sign are not protected by these tests. The DM sign is protected by a test file that the auditor did not run. I ran only 7 of the auditor's 31 mutations, so I do not confirm the count 17 of 21.
- Evidence: mutrun.py on a private copy: 7 mutations plus a negative control, against five test files and the classical test in cpp/test_cpp.py. The set is wider than the auditor's but not the full suite. Survive: field_tesla x2, C++ C/kB doubled, C++ m negated, energy error x10, honeycomb Gamma sign, S(q) times N. Caught: DM sign, by test_thermal_hall_and_bec_qcp.py (ED one-magnon against Colpa). Negative control J x1.3: caught by two tests. No assertion in these classical tests reads the specific heat, although the docstring says it is compared with Fisher.
- Impact: No wrong number follows today, because these quantities passed independent checks. A factor of 2 in C or in the tesla field could enter unnoticed, and the docstring gives false assurance.

### CM-11: triangular_uud_order is large in the 120-degree state and is reported on clusters that cannot hold the order

- Status: **confirmed**, documentation
- Location: src/equipoise/classical_mc.py:~1245-1265 (uud structure factor)
- Claim: triangular_uud_order is a three-sublattice amplitude, not a uud detector: it is 0.59 in the zero-field 120-degree state. It is also reported without a note on incommensurate clusters. Collinearity, reported next to it, does separate the two states.
- Evidence: cm9.py, triangular 6x6, 0.05 K. h=0: uud order 0.579 with collinearity -0.011. h=1.5: 0.7715, collinearity 1.023, m 0.333. h=3.5: 0.139. The value for a 120-degree state with random plane is 0.75*pi/4 = 0.589 analytically. On clusters that do not fit three sublattices (h=1.5, 0.3 K): 3x4 0.252, 4x3 0.245, 2x3 0.214, 6x4 0.174, returned without a warning, against 0.693 on 6x6.
- Impact: Low. A user who reads only this value would claim uud order at zero field. The published page plots a nonzero value (0.577) at h=0.

### CM-12: Luttinger-Tisza: promised Q_LT is not returned, and the bound is not a lower bound when a field is present

- Status: **partly confirmed**, documentation
- Location: src/equipoise/classical_mc.py:44 (module docstring), :605 ff (luttinger_tisza_lower_bound)
- Claim: Q_LT is promised but not returned: confirmed. The field case is a documented limit that lacks a run-time note, not a wrong bound.
- Evidence: The returned keys contain no wavevector, although the module docstring promises Q_LT extraction. With h=6 on the triangular lattice the function returns -0.375, while the saturated state has -2.25. The function docstring says the bound is a rigorous zero-field bound, and run_classical_spin_mc gives audit None when a field is set. Without a field the bound was respected in my runs and scales as S^2. miss3.py: for unequal sublattices (trimers) the bound is loose, -0.7071 against the true -0.6667, and the result flags this correctly (uniform weight False).
- Impact: Low. Only a direct call with a field in the spec can mislead.

### CM-13: Minor statements that do not match the code

- Status: **confirmed**, documentation
- Location: examples/build_finite_t_symmetry_html.py:321 (docs/finite_t_symmetry_crossover_explorer.html:307); src/equipoise/classical_mc.py result fields and refusal messages; src/equipoise/lab.py:3727
- Claim: All five statements hold. For (b), the projection is along the effective field g^T B. For (e), the rates follow the internal temperature ladder and not the caller's order, and this is not documented.
- Evidence: (a) The build script line 321 and page line 307 state m/m_sat = h/(9J); correct is h/(9JS) = h/(4.5J). The plotted line and data use 4.5 and agree with my own MC (miss4.py): at h=1.375, published 0.3069, own 0.3073(3). (b) Single spin, g=diag(1.5,1.5,6), B at 45 degrees: m_over_msat = 1.000 while S.B/(S|B|) = 0.8575. (c) run_experiment with 'classical_spin_mc' and with 'classical_mc' raises 'Unknown solver'. (d) Only E, C and chi_iso have error fields. (e) Swap rates are identical for ascending and descending input.
- Impact: Low. Item (a) is a wrong formula on a published page, by a factor of 2; the plotted data are right.

### CA-1: CAMPS and MPS stay in the dimer state of the Shastry-Sutherland model beyond the transition and are certified 'high' quality

- Status: **confirmed**, wrong_result
- Location: src/equipoise/lab.py:4968-4980 (eigenstate_quality) and lab CAMPS/MPS path 4714-4960; cpp/lattice_graph_camps_eigen.hpp run_camps
- Claim: Default CAMPS and MPS return the exact dimer eigenstate as the ground state in a window just above the transition (tested at J'/J = 0.68 and 0.70), with zero variance and 'high' quality. At 0.80 CAMPS escapes. docs/physics_validation.md:27 warns in general that a small variance does not prove a ground state; the certificate does not say so.
- Evidence: Own 16-site Shastry-Sutherland Lanczos (lab ED agrees). J'=0.60: -0.375000, solvers correct. J'=0.68: exact -0.383747; J'=0.70: exact -0.396891. At both, camps and mps with seeds 11-14 (8 of 8 runs) return -0.375000, var 0e+00, 'high', no warning, cross_checks {}. J'=0.80: exact -0.464111; camps leaves the dimer state (-0.4616 to -0.4633, 'moderate').
- Impact: High for this model near J'/J about 0.68-0.71: energy 2-6% wrong and wrong phase, with nothing to reveal it beyond ED sizes. No published number changes.

### CA-2: CAMPS excitation gap misses degenerate and near-degenerate states and can be negative

- Status: **confirmed**, wrong_result
- Location: cpp/jkgamma_eigen.hpp:1531 solve_excited_in_fixed_frame_; src/equipoise/jkgamma.py:1090; src/equipoise/lab.py:3248, 5082-5091
- Claim: The penalty-projected gap often lands on a higher state and is returned unflagged. Negative gaps were seen only with the direct run_jkgamma_camps default mode; for that model lab uses a dual frame that avoids it. In the published scan h=0.55 (+32%) and h=0.73 (+66% against own ED) are also clearly wrong, so four of 25 points, not two.
- Evidence: Lab defaults, K=4, 3x2 cylinder. h=0: own four lowest levels degenerate; CAMPS gap 0.68030, 0.68030, 0.60275, 0.60275 (seeds 1,2,3,42), var 0, 'high', no degeneracy flag. h=0.1: own 0.00061, CAMPS 0.00061 or 0.00124. h=0.2: own 0.00246, seed 42 gives 0.00493. h=0.8: correct. Heisenberg 3x2 cylinder, direct Python default mode: own E -6.459059, gap 0.4940; seed 42 gives E -5.63555, gap -0.8233. Published scan_18: h=0 0.6622 against 0; h=0.16 0.08546 against own 0.01303.
- Impact: Medium to high for users: a finite gap is reported for a degenerate ground state. The published figure plots the ED gap, so only the JSON camps_gap values are affected.

### CA-3: C++ free-Majorana ground energy on tori still ignores the fermion-parity projection

- Status: **confirmed**, wrong_result
- Location: cpp/camps_eigen.hpp:957; cpp/jkgamma_eigen.hpp:423 (bindings.cpp:1372, 1556)
- Claim: As reported. Repository callers use the C++ methods only on cylinders (examples/kitaev_magnetic_field_camps.py:243, 447; cpp/test_cpp.py). The CHANGELOG sentence is true for the Python code only.
- Evidence: C++ minus own dense ED, total energy: 2x2 (1,1,1) +4.56e-01; 2x2 (0.6,0.8,1) +1.76e-01; 2x3 +1.58e-01; 3x2 +2.90e-02; 2x3 (0.3,1,0.4) and 3x2 (1,0.3,0.4) -3.64e-02, below the exact ground energy. JKGammaJ3CampsCpp 2x2: -6.472136 against -6.928203. Python: at most 2e-14 on every torus. Cylinders and open clusters: at most 2e-14 in both languages.
- Impact: Low: only a direct extension user on a torus gets a wrong 'exact' reference. Published values and lab are not affected.

### CA-4: Vacancy sites remain free spins in CAMPS/MPS and contaminate magnetisation and magic

- Status: **confirmed**, wrong_result
- Location: src/equipoise/lattice_graph.py:500 run_camps, :606 scan_parameter_stm; lab custom_spin_lattice CAMPS/MPS path
- Claim: As reported. The idle qubit adds up to +/-1/P to m/m_sat, seed-dependent; local spins and total moment are contaminated, while energy and active-site spins are right. M2 did not vary in my runs (1.5143) because the idle spin ended along z. I did not reproduce the M2 scatter.
- Evidence: 8-site Heisenberg ring, vacancy at site 2, field 0.4. Exact m/m_sat over active sites 0.142857. C++ seeds 21-23: 0.25000, 0.00000, 0.25000, with vacancy <S> = (0,0,+/-0.5). The sum over active sites is 0.500000 and the energy is exact. Through lab: ed 0.1428571429 with vacancy moment 0.0; camps seeds 1 and 2 0.25 with vacancy Sz 0.5; mps 0.1688. No warning.
- Impact: Medium: wrong magnetisation (+75% or -100% in this small example) for diluted custom graphs with a correct energy. No published number affected.

### CA-5: Published S(q=0, omega) of the 18-site Kitaev cluster is not converged in the Krylov dimension

- Status: **confirmed**, wrong_result
- Location: cpp/jkgamma_eigen.hpp:608, 700; src/equipoise/jkgamma.py:979; examples/kitaev_magnetic_field_camps.py:220, 261; docs/kitaev_magnetic_field_camps_results.json dynamical_sqw_18
- Claim: The routine is correct but the published run is not converged at 100 steps with broadening 0.075: peak heights are 20-65% too high at h = 0.45, 0.73, 0.90. At h=0 Krylov is converged; the 0.075 difference there comes from the arbitrary vector of the degenerate manifold. At h=0.73 the unconverged ground state also contributes. h=1.14 and 1.50 were not recomputed.
- Evidence: The package at h=0.90 with n_krylov 100 reproduces the published curve (difference 0.0000, peak 0.6324). With 250 steps the peak is 0.5197 and the curve moves by 0.2031. Own Lanczos, published against converged: h=0.45 peak 0.6338 against 0.4337 (600 steps), max difference 0.2001; h=0.73 0.5407 against 0.3247, max 0.2171; h=0.90 max 0.194 (300 steps). Control: for 8 and 12 sites the C++ routine converges to dense diagonalisation (12 sites: 0.0920 at k=100, 0.0005 at 300).
- Impact: Medium: heights in figure panel (d), labelled 'Exact 2^18 Lanczos spectra', are artefacts. About 300 steps fixes it.

### CA-6: 'Exact' Lanczos ED stops at max_iter without a flag; published ED reference near the transition is not converged

- Status: **confirmed**, wrong_result
- Location: cpp/jkgamma_eigen.hpp:454-600, 1270-1345; src/equipoise/camps.py:779; src/equipoise/lab.py:4879, 4970
- Claim: ED stops at max_iter=220 with no residual or flag and lab calls it 'exact'; near the 18-site transition (h = 0.70-0.76) it is not converged. The non-zero energy_variance is the only hint. The quoted maximum CAMPS error 4.3e-4 (at h=0.76) is 4.5e-4 against converged ED.
- Evidence: Own converged Lanczos (residual 7e-9) at h=0.73: E/P -0.852868590, flux 0.37654, gap 0.00254, S 2.9908. Published 'ED': E/P +2.6e-05, flux 0.39147, gap 0.00250, S 3.0155. h=0.76: +1.82e-05, S 2.7167 against 2.6782. h=0.70: +6.8e-07, flux 0.55063 against 0.55292. Lab ED at h=0.73: E/P -0.8528569561, flux 0.361972, var 7.292e-05, quality 'exact', max_iter 220. C++ with max_iter 450: -0.8528685897, flux 0.376544. At h=0.08-0.45 and 0.90 published energies agree within 9e-09.
- Impact: Medium: the reference state is off by 4% in flux and about 1% in entropy at the transition, but only 2.6e-5 per spin in energy.

### CA-7: 36-spin zero-field point: arbitrary edge moment enters the susceptibility, and wrong-sector runs look perfect

- Status: **partly confirmed**, wrong_result
- Location: docs/kitaev_magnetic_field_camps_results.json scan_36; examples/kitaev_magnetic_field_camps.py _central_diff; cpp/camps_eigen.hpp KitaevMagneticCampsCpp
- Claim: The susceptibility point is wrong and flux 1.0 does not identify the ground state, as reported. 'Roughly even odds' for the default mode is overstated: 1 of 6 in my runs, 3 of 10 pooled with the auditor's. camps_id nearly always misses the ground sector. The figure labels the h=0 feature 'open-edge 0-mode'.
- Evidence: Published h=0: mag111 -0.0185185, chi_mag111 0.95938; without that offset 0.058232/0.08 = 0.7279 (32% too high). Own enumeration of all 65536 gauge sectors gives minimum -0.7568450998 and next -0.75620622, also with flux 1.0; the published energy is exact. KitaevMagneticCampsCpp, chi 20, 8 sweeps, seeds 11-16: default mode correct in 5 of 6, seed 14 gives -0.7562059571; camps_id wrong in 6 of 6. All report flux 1.000000.
- Impact: Low: one published susceptibility value. Single-seed users can be 6e-4 per spin too high without a sign.

### CA-8: The documented Klein-duality check over the phase volume compared zero pairs

- Status: **confirmed**, misleading_verification
- Location: docs/physics_validation.md:36; docs/kitaev_jkh_3d_phase_diagram_results.json klein_duality_checks_4x2; examples/kitaev_heisenberg_jkh_3d_phase_diagram.py:416-440
- Claim: The documented check over the (J, K, h) volume compared nothing. The data do support the duality, but only for 12 pairs at h=0 on the 4x2 torus. A separate cross_check record and unit tests test the duality at single points.
- Evidence: klein_duality_checks_4x2 in the stored JSON is []. Own pairing of the published voxels: 4x2 torus, h=0, 12 dual pairs with maximum difference 1.0e-06 per spin (rounding); at h=0.03 they differ by 0.0148; 3x3 cylinder at h=0, 12 pairs differ by up to 0.01388. The 84 CAMPS slices contain 12 h=0 points and no dual pair. The J values used by the check are off the grid or their K partners are.
- Impact: No number changes; the verification claim in docs/physics_validation.md:36 is unsupported as written.

### CA-9: eigenstate_quality uses an absolute threshold, so a poor state is 'high' quality when couplings are small

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/lab.py:4966-4980
- Claim: The verdict depends on the energy unit: a state 10% off in energy becomes 'high' when the couplings are scaled by 0.1. The label does print its criterion 'sigma_H^2 / P^2 < 1e-4', so the threshold is disclosed, but nothing warns that it is in squared input units.
- Evidence: Own run, triangular 4x3 torus, MPS chi 6, same model with all couplings multiplied by s. s=1: relative energy error 10.05%, var/P^2 8.70e-03, 'moderate'. s=0.1: 10.05%, 8.70e-05, 'high'. s=0.05 and s=0.01: also 'high'.
- Impact: Medium: with exchange constants in meV, 'high' has no accuracy meaning. It is the only convergence verdict that lab gives for CAMPS and MPS.

### CA-10: Published 'entanglement_reduction' mostly measures truncation, not Clifford disentangling

- Status: **partly confirmed**, documentation
- Location: examples/kitaev_jkgamma_magnetic_response.py:155, 218, 704; docs/kitaev_jkgamma_magnetic_response_results.json
- Claim: The metric 1 - S_MPS/S_ED mixes truncation with disentangling at small chi, and those values are stored in the JSON without a caveat. The figure is not overstated by a factor of 3; it prints the chi=32 value, 21%. At the pure Kitaev point the percentage depends on an arbitrary degenerate ED vector (S 2.6713 published, 3.1962 mine).
- Evidence: Stored values do show the truncation effect: plain MPS 'reduction' 0.514 at chi 8, 0.339-0.443 at intermediate chi, 0.018 at chi 32; camps_id 0.603 at chi 8, 0.214 at chi 32. But the figure script takes the last entry (chi_bm[-1], chi 32), and the published figure reads 'ED 1.70 -> 1.34 (-21%)'. That is the converged reduction the auditor calls real.
- Impact: Low: only readers of the small-chi JSON entries are misled.

### CA-11: Sampled magic M2 (more than 10 spins) has no error bar and a bias that grows with size

- Status: **partly confirmed**, robustness
- Location: cpp/camps_eigen.hpp:606 estimate_magic_m2_mps and its Python counterpart stabilizer_renyi_entropy_mps_markov; docs/physics_validation.md:18
- Claim: No error bar is returned, and the log of the mean is biased upward for large P: about 4% at P=64 and 7% at P=128 for this highly magical state. For P up to 36 the bias is about 0.6% or less, not 2%; there the run-to-run scatter (about 2%) dominates. The documentation describes the statistics of the estimator, not a returned error.
- Evidence: [111] product state, exact M2 = P ln 1.5, 2048 samples, several seeds. P=24: 9.7312 -> 9.7637 +/- 0.0299 (sd per run 0.189). P=36: 14.5967 -> 14.6897 +/- 0.0582. P=64: 25.9498 -> 26.9480 +/- 0.1407 (z 7.1). P=128: 51.90 -> 55.42 +/- 0.77. P=12: z -1.2. The result holds only magic_m2: no error and no sample count.
- Impact: Low for published sizes; 5-10% unflagged errors possible above 64 spins.

### CA-12: Cooperative scans give results that depend on thread count and timing

- Status: **confirmed**, robustness
- Location: cpp/lattice_graph_camps_eigen.hpp scan_models_stm (:1018); same design in scan_field_111_stm and the JKGamma field scan
- Claim: Cooperative scans depend on the thread count at unconverged chi (1.3e-3 in total energy here). With a fixed thread count my energies repeated, although the cooperation counter did not. Single runs are thread-invariant.
- Evidence: 12-site J1-J2 ring, chi 8, same seed. J2=0.8: 1 thread -5.07467679436 (coop_improvements 3); 4 threads -5.07340634533 (1 or 2 between repeated runs). The other scan points were identical. A single run_camps is identical with 1 and 4 threads: -5.073406593579459, var 0.053167334842973944.
- Impact: Low: differences are of the size of the truncation error, but the scans are not reproducible across machines and the documentation does not say so.

### CA-13: Flux values that do not exist are returned as 1.0

- Status: **confirmed**, robustness
- Location: src/equipoise/jkgamma.py:706, 709; src/equipoise/camps.py:891, 1554; cpp/jkgamma_eigen.hpp:161, 164, 1495, 1513; cpp/camps_eigen.hpp:866, 1960
- Claim: As reported: correlators over an empty set of plaquette pairs are returned as 1.0, the value of perfect flux order, and nn_flux_corr reaches lab users.
- Evidence: Lab, jkgamma_j3, 2x2 open cluster (one plaquette): mean_flux -0.1101035097 with nn_flux_corr 1.0 and nn_flux_corr_conn 0.0, for both 'ed' and 'camps'. The code returns literal 1.0 placeholders at src/equipoise/jkgamma.py:706, 709 and src/equipoise/camps.py:891, 1554, and in the C++ counterparts.
- Impact: Low: only clusters with fewer than two neighbouring plaquettes.

### CA-14: Unknown method names run CAMPS silently, and compute_spin_corr is ignored by the Python backend

- Status: **confirmed**, robustness
- Location: src/equipoise/lattice_graph.py:514-516, 627
- Claim: As reported. Any string other than 'mps' or 'dmrg' silently runs 20-coset CAMPS, and the Python backend ignores compute_spin_corr without a message.
- Evidence: CrystalSpinGraph.run_camps with method 'ed', 'camps_id' and 'mpss' all return backend cpp20_eigen_20coset_spin_graph_camps with 38 gates and energy -3.651093408937185. With compute_spin_corr=True the key spin_corr is absent from the Python backend and present in the C++ one.
- Impact: Low to medium: a user who asks for 'ed' as a reference compares CAMPS with itself.

### CA-15: Edge cases: P=1 crashes in Python, chi=1 energy is not that of the returned state, negative site index wraps

- Status: **confirmed**, wrong_result
- Location: src/equipoise/camps.py CliffordAugmentedMPS.run (:1366) and PauliSumTable (:183); cpp/camps_eigen.hpp KitaevMagneticCampsCpp::run_camps
- Claim: All parts hold, including the C++ Kitaev class, which the auditor had only read. Worse: the chi=1 Python variance uses the same pre-truncation energy and is clipped at 0. Two decoupled dimers, lab, use_cpp=False, chi_max=1, mps: 'E -1.00000 ed -1.50000 var 0.0 high'; C++ gives E -0.5, var 0.5.
- Evidence: P=1 Python: IndexError('index -1 is out of bounds for axis 0 with size 0'); C++ -1.0. chi=1 Python mps: reported -7.954071, <H> of its state -7.751683; camps -9.405862 against -9.382321 (exact -10.766631). For chi >= 2 they agree. KitaevMagneticCampsCpp chi=1, mode mps: minimum over 60 seeds -8.153309, below my product-state bound -8.133333. Index -1 puts X on the last qubit; index 3 raises.
- Impact: Low: P=1 is contrived and lab uses C++ by default. With the Python backend a mean-field baseline gets a wrong energy and a false 'high' certificate.

### CC-1: IngestedDefectPackage.to_cce_spec plus silent max_pairs cap returns T2 = 10 s +- 0 for V_B in hBN (converged value is tens of microseconds)

- Status: **confirmed**, wrong_result
- Location: src/equipoise/defect_candidates.py:1140-1175; src/equipoise/cce.py CCESpec.max_pairs=4000 and pair truncation in evaluate_cce_realization; cpp/cce_eigen.hpp pair truncation
- Claim: At 5 T the result is 10 s +- 0. At the method's default field (0.05 T) it is 35 us, because the 2 ms default window does not resolve the decay; the hBN preset on a 25 ns grid gives 0.25 us. In both cases there is no warning. The empty quadrupole table changes T2 from 32 to 21 us in my own code.
- Evidence: v1.py: `to_cce_spec 5T R 35 rp 7 cap 4000 CQ {} | T2 10000 ms +- 0 n 0.57 ... Lend 0.994 spins 19826 pairs 4000`. At its own default field: `to_cce_spec 0.05T ... T2 0.035258 ms +- 8e-06`; the first non-zero grid point is 42 us with the default 49 points. No key of the result contains 'warn' or 'trunc'. References: own dense CCE-2, own bath, own constants (v3own.py): `OWN hBN 5T R=12.5 rp=4.5 quad=True ... pairs 17491 T2 32.14 us`, `quad=False T2 20.88 us`. Package without cap, R=20: `T2 0.02991 ms +- 0.00006 pairs 78298`.
- Impact: High for V_B in hBN and other dense-spin hosts sent through to_cce_spec. T2 is wrong by a factor of about 3e5 at 5 T and about 100 at 0.05 T, with a near-zero error bar. Dilute hosts do not reach the cap.

### CC-2: T2 is returned as a normal number when the curve is not resolved or does not decay: default hBN call 0.90 us instead of 0.25 us, spin-free diamond 101.6 ms +- 0

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cce.py:889-961 (fit_cce_stretched_exponential), 964-1147 (compute_cce_hahn_echo_t2)
- Claim: As stated. The result does carry coherence_mean and fit_rmse, so a user who plots the curve can see the problem. No field reports 'not decayed', 'not resolved' or 'bound reached', and fit_rmse is close to 0 in every bad case, so it does not help.
- Original description: No status flag exists. (a) The default hBN preset (0.05 T, 49 points over 90 us) decays completely before the first non-zero grid point (1.875 us), so T2 and n are optimiser artefacts. (b) A bath without spins gives L=1 exactly, yet a finite T2 is printed. (c) Enriched diamond, the example in the generate_nuclear_spin_bath docstring, runs into the 1e4 ms bound, or is extrapolated from a curve that has lost 1.4%, in a 40 A bath holding only 5-48 spins. (d) One realization gives T2_se = 0.0.
- Evidence: v2.py: `fit(ones): T2_ms 101.57 ... stretch_exponent 3.729`; `diamond 13C=0 T2 101.57275 ms +- 0.00000 ... Lend 1.0000 spins 0.0`; `13C=1e-4 default T2 10000.00000 ms +- 0.00000 ... Lend 0.9885 spins 4.7`; `13C=1e-3 5T T2 15.52940 ms +- 6.71464 ... Lend 0.9862`; `1 realization T2 0.86016 ms +- 0.00000`. v3b.py: `hbn 0.05T default T2 0.00090 ms +- 0.00000 n=3.19`; `hbn 0.05T 0-1us T2 0.00025 ms n=3.23`.
- Impact: High for the plain call compute_cce_hahn_echo_t2('hbn_vb_minus'), which is 3.6 times too long with a zero error bar, and for isotopically enriched diamond with the default window and radius. Natural diamond, SiC and Si are unaffected.

### CC-3: hBN preset is not converged: 48-50 us at 5 T instead of 29.6 us; CCESpec defaults overestimate the NV T2 by about 30%

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cce.py:226-252 (hbn_vb_minus preset), 78-124 (CCESpec defaults), 1150 (compare_host_coherence_kanai2022)
- Claim: hBN at 5 T: 48-50 us as shipped, 30 us converged. The CCESpec() defaults give a T2 30-45% too long for natural diamond (1.19-1.30 against 0.89 ms, depending on the ensemble). The cap costs about 5% in Si.
- Evidence: v3.py, 5 T: `pkg preset T2 48.02 +- 0.34 pairs 2500`; `preset geometry, cap off 43.11 pairs 7292`; `R=12.5 31.70`; v3b.py: `R=16 30.4 us`; `R=20 0.02991 ms`. Own code: `R=9.5 ... T2 42.87 us`, `R=12.5 32.14 us`. compare_host default: `hbn_vb_minus T2_ms 0.0499 se 0.0008`. Diamond: `CCESpec() 5T T2 1.29766 +- 0.05177 spins 83 pairs 132 nr 64` against `R=50 rp=14 T2 0.88660 +- 0.03440`. Si: capped preset 2.098 +- 0.021 against `R=55 rp18 nocap 1.98810 +- 0.01602`; own pair formula 1.982.
- Impact: The published hBN number changes from 0.050 to 0.030 ms (-40%). It stays inside the docstring's '~0.02-0.05 ms' range and keeps last place. Users who build a CCESpec for their own CIF get an unconverged T2 without a hint.

### CC-4: 'Si (~2.1 ms) > 4H-SiC > diamond', attributed to Kanai et al., is an artefact of putting B along [001] only for Si; the source uses S=1/2 and its formula gives Si 1.15 ms

- Status: **confirmed**, misleading_verification
- Location: src/equipoise/cce.py:196-225 (comment 'matching Kanai et al. standardized S=1 benchmark (~2.1 ms)'), 1150-1165 docstring; tests/test_p1_p2_lattice_kmc_cce_and_screening.py:336-346
- Claim: Stronger than reported: the paper prints a value for Si, 1.24(23) ms, below 4H-SiC (1.35(9)). So the comment 'matching Kanai et al. standardized S=1 benchmark (~2.1 ms)' and the claimed order Si > SiC > diamond contradict the source. Only the preprint could be read; the PNAS text and its dataset were not reachable.
- Evidence: Fig. 1b of the preprint (arXiv:2102.02986, rendered at 400 dpi) prints T2 in ms at 5 T: `diamond (0.97(12))`, `Si (1.24(23))`, `4H-SiC (1.35(9))`. Own pseudospin pair formula, own baths, 48 realizations (v4.py): `Si B||001 S=1 1.982 +- 0.012`, `S=1/2 1.783`, `Si B||111 S=1 1.102 +- 0.021`, `S=1/2 0.988 +- 0.024`, `C B||111 S=1 0.898 +- 0.021`, `C B||001 S=1 1.100`, `SiC S=1 1.339 +- 0.011`, `S=1/2 1.181`. Package with B||[111]: `Si defect S=1 1.09077 +- 0.03343`.
- Impact: The number for Si with B||[001] and S=1 is a correct CCE-2 result (2.0-2.1 ms). The claimed literature agreement and the host ranking are wrong, and the test asserts the wrong order. With B||[111], Si drops to 1.1 ms and falls below SiC.

### CC-5: Unit-disk clamp of cluster factors breaks the CCE: CCE-N of an N-spin bath misses the exact echo by up to 0.77; 'pyCCE-compatible' is not true

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cce.py:390-401 (_stabilize_irreducible_factor); cpp/cce_eigen.hpp stabilize_irreducible_factor_inplace
- Claim: CCE-N for N spins misses the exact echo by up to 0.48 in my geometries. The code is exact to 1e-6 once the clamp is removed. In natural ensembles the CCE-3 correction has the wrong sign. In large low-field baths the unclamped product can exceed 1 (1.027 at 50 mT), so some node treatment is still needed there.
- Evidence: v5.py, own exact propagation, 5 random geometries each: `3x13C (0,-1) B 0.01 cpp-exact 2.96e-01 py-exact 2.96e-01 cpp-py 1.1e-12 noclamp-exact 1.6e-06`; `4x13C B 0.01 4.81e-01 ... noclamp 1.8e-06`; `29Si,13C,13C (.5,-.5) B 0.01 2.61e-01 ... 3.2e-07`; `2x13C (.5,-.5) B 0.05 4.96e-02 ... 1.1e-06`. Ensembles, v5b.py: `NV 5 T order 3 T2 clamp 0.8770 noclamp 0.9009 | cce3-cce2 max: clamp -0.0076 noclamp +0.0159`; `SiC 5 T order 3 1.4072 / 1.4367 | -0.0075 / +0.0218`. pyCCE 1.1.1 (run/clusters.py) uses integer powers without a clamp; its 'masked' option acts on sampled bath states in run/mc.py.
- Impact: T2 of natural ensembles changes by about 2% at CCE-2 and 2-3% at CCE-3. Errors are large for one defect with a few strongly coupled nuclei at low field, and for any study of convergence in CCE order.

### CC-6: custom_site_hyperfine_Hz is indexed by distance rank in each random bath, so a DFT tensor lands on a different lattice site in every realization

- Status: **confirmed**, wrong_result
- Location: src/equipoise/cce.py:429-448, 535-538 and compute_cce_hahn_echo_t2 (custom_site_hyperfine_Hz); cpp override_indices
- Claim: The key is the distance rank within each random bath, in every host with dilute isotopes (diamond, SiC, Si). In hBN every site carries a nuclear spin, so the index does point to a fixed site. There, however, the same tensor is used for 10B and 11B without scaling by gamma. The docstring does not say what the key means.
- Evidence: v6.py, NV preset, 20 baths: `distance of spin index 0 in 20 baths: [6.67, 2.52, 2.52, 2.96, 1.54, 5.28, 2.96, 4.63, ...] distinct sites 20`; `number at first shell (1.54 A): 2`; `realizations changed by override {0:T}: 20 of 20; max change 1.095 T2 base 0.922+-0.035 override 0.961+-0.067`. A key outside the bath is dropped silently: `override of a non-existent index silently ignored: max change 0.0`.
- Impact: Any ensemble calculation with ab-initio hyperfine tensors in a dilute host puts them on the wrong nuclei. The option is safe only for one fixed realization or a fully spinful, isotopically pure bath.

### CC-7: Inputs silently changed or dropped: misspelled keys and b_field_T in dict specs, n_realizations capped at 8 for hBN, order > 4 accepted

- Status: **confirmed**, robustness
- Location: src/equipoise/cce.py:985-995 (Mapping branch), 249 (min(int(n_realizations), 8)), order handling in evaluate_cce_realization
- Claim: As stated. In addition, a dict that names a preset and also gives structure_or_cif drops the whole preset (radius, excluded sites, field), but the result is still labelled with the preset name.
- Original description: A dict spec without preset_name is filtered to known CCESpec fields. Unknown keys vanish, including the documented preset argument b_field_T, so a 5 T request runs at 0.05 T. The same misspelling on the preset-name path raises TypeError. The hBN preset caps n_realizations at 8 without a message. order=7 runs CCE-4 and reports order 7.
- Evidence: v2.py: compute_cce_hahn_echo_t2({'structure_or_cif':'diamond','b_field_T':5.0,'n_realisations':3,'pair_cutof_A':12.0,...}) gives `B used 0.05 nreal 20 rp 8.0`. Same misspelling with preset_name: `TypeError CCESpec.__init__() got an unexpected keyword argument 'n_realisations'`. `hbn preset n_realizations asked 20 -> 8`. `order reported 7` with mean_triples 23 and mean_quads 0. New variant: {'preset_name':'diamond_nv_minus','structure_or_cif':'diamond','b_field_T':5.0} gives `B 0.05 R 22.0 excl ()`.
- Impact: Moderate. A request for 5 T is computed at 0.05 T without an error. The returned spec and realization count show what was actually used.

### CC-8: Low-field envelope is built from local maxima of an aliased time grid; T2 and the stretch exponent depend on n_time_points

- Status: **confirmed**, robustness
- Location: src/equipoise/cce.py:889-961 (is_modulated branch), 998 (49-point default grid)
- Claim: As stated. In the runs I repeated, the shift of T2 is 1-12% low, usually within one to two reported error bars. The error bar grows when the fit is bad (0.110 at 50 points), so T2 is partly self-flagged. The stretch exponent is the less reliable output.
- Original description: At 10-100 mT the 13C revival period of the echo (3.7 us in t at 50 mT) is far below the 42 us grid step, so the samples hit arbitrary revival phases. The fit then takes local maxima of this aliased curve as the envelope. A finer grid can be worse. The docstring promises 'the true irreversible decoherence envelope'. Sampling at revivals t=2k/(gamma B) gives stable values that agree with 5 T.
- Evidence: v8.py, NV preset, 20 realizations. `B=0.05 n=49 T2 0.922 +- 0.035 n=2.08`; `n=50 0.821 +- 0.110 n=1.22+-0.90 rmse 0.070`; `n=61 0.873 +- 0.060 n=1.62`; `n=97 0.908 +- 0.033`; `at revivals 0.931 +- 0.032 n=2.09 rmse 0.006`. `B=0.01 n=49 0.872 n=1.79`; `n=97 0.855 n=2.13 rmse 0.053`; `at revivals 0.913 n=2.06 rmse 0.005`. `B=5`: 0.932 on all four grids.
- Impact: Low to moderate at 10-100 mT. The default grid happens to be good. High-field results are not affected.

### CC-9: No test or cross-check covers ESEEM, quadrupole, CCE-3/4 or error bars: 8 of 9 informative mutations survive

- Status: **confirmed**, misleading_verification
- Location: tests/test_p1_p2_lattice_kmc_cce_and_screening.py:336-346; tests/test_cross_check_strength.py:383-440; cross_check.py:4098-4147, 5870-5899; cpp/test_cpp.py:2160-2200
- Claim: As stated, and stronger: even leaving out the CCE-2 division by the single-spin factors, the defining step of the expansion, passes every check. The reference uses two 13C on the axis with B||z, where the single-spin factors are 1. I did not repeat the quadrupole, isotope and exclusion mutants. A mutation in Python only would be caught by the C++/Python parity tests; one made in both backends would not.
- Original description: The only independent reference is two 13C on the z axis with B||z, where all transverse hyperfine terms vanish and CCE-1 is identically 1. Neither ESEEM, nor division by L_1, nor the clamp is exercised. CCE-3 and CCE-4 are compared only between Python and C++, which share the algorithm. The host test accepts wide ranges and an ordering. The T2 error bar is tested only for > 0.
- Evidence: Own mutants on a private copy, pure Python backend, f19 test and cce2 strength test (mutrun.sh): no transverse hyperfine `1 passed ... 1 passed`; CCE-2 pair not divided by the L1 factors `1 passed ... 1 passed`; CCE-3 triple factor squared `1 passed ... 1 passed`. Suite `cce` (suite2.py) stays True for these and for `jackknife se x0.1` and `nuclear Zeeman sign`, with cce2 error unchanged at 2.06e-12. Positive control `g_electron x1.2 -> False 0.8147`.
- Impact: The suite cannot see CC-1 to CC-5. One off-axis bath of 2-3 spins compared with exact propagation would catch the transverse hyperfine, L1-division, CCE-3 and clamp errors.

### CC-10: Field vectors off the defect axis and fields near the level anticrossing are accepted, but the model fixes ms along the axis

- Status: **confirmed**, documentation
- Location: src/equipoise/cce.py:143-150 (_resolve_b_vec), 540-545 (secular hyperfine); no zero-field splitting in CCESpec
- Claim: The docstring does state that the Hamiltonian is conditioned on the secular m_s along the defect axis, so this is a documented approximation. Missing are its range of validity and a warning when b_field_T is a vector off the axis or lies near 0.1024 T. I confirmed the loss of revivals at CCE-1 level but did not repeat the T2 ratios of 1.4-1.6.
- Evidence: Own full dynamics (S=1, D=2.87 GHz, natural 13C baths, 3 realizations, v10.py), CCE-1 at bare 13C revivals, where the package model gives exactly 1: `B=0.0100 theta=0 full [1. 1. ... 1.]`; `theta=3 [1. 0.546 0.455 0.595 0.404 ...]`; `theta=10 [1. 0.525 0.158 0.011 ...]`; `B=0.0500 theta=3 [1. 0.807 0.955 0.652 ...]`; `B=0.1024 theta=0 [1. 0.792 0.757 0.833 ...]`; `B=0.0924 theta=0 [1. 0.999 0.997 ...]`.
- Impact: Matters only for fields a few degrees off axis at tens of mT, or at the level anticrossing. Aligned fields away from about 0.1 T are accurate, including 92 mT.

### CC-11: to_cce_spec leaves the host nucleus on a substituted site: C_B-V_N in hBN keeps a boron nucleus 0.72 A from the spin centre

- Status: **confirmed**, robustness
- Location: src/equipoise/defect_candidates.py:1163-1167 (exclude_positions_A from removed_host_sites only)
- Claim: As stated. The diamond_nv_minus preset does exclude the nitrogen site, so the two routes to the same NV centre use different baths. The substituent's own nuclear spin is also not added, and nothing says so.
- Original description: Only removed host sites are excluded from the bath. For complexes with a substituent (N_C-V_C, C_B-V_N) the substituted site stays in the host cell and is populated with host isotopes. The spin centre is the pair midpoint, so this ghost nucleus lies 0.72-0.77 A away and has the largest hyperfine coupling in the bath. In hBN it is present in every realization, in natural diamond in 1.07% of them.
- Evidence: v6.py: `hbn__C_B-V_N_in_plane_2d removed [('N', ...)] added [('C', array([1.25, 3.61, 8.33]))] nearest bath [('11B', 0.723), ('14N', 1.912), ...]`; `diamond__N_C-V_C_cubic_111 removed [('C', ...)] added [('N', ...)] nearest bath [('13C', 0.772), ...]` (13C-enriched). Effect on T2, v11.py (R=9 A, 2 realizations): `as shipped 1 T T2 11.296 us`, `substituted site excluded 11.411 us`.
- Impact: Small on T2 (1% in my run at 1 T; the auditor saw 2-8%). Misleading for single-nucleus ESEEM or hyperfine analysis of the same bath. In natural diamond it occurs in about 1% of the baths.

### CC-12: 4H-SiC preset is documented as the axial hh divacancy, but its coordinates are the kk divacancy

- Status: **confirmed**, documentation
- Location: src/equipoise/cce.py:138, 173-183 (exclude positions (0,0,0) and (0,0,0.1875c)); SIC_4H_CIF in substitutional_lattice.py
- Claim: The preset builds the axial kk divacancy, not hh as its docstring says.
- Evidence: Independent test by layer stacking (v12.py): a site is hexagonal if the like-atom layers above and below have the same lateral position. `Si 0 z=0.0 CUBIC-like (k)`, `C 4 z=0.1875 CUBIC-like (k)`, `Si 2 z=0.25 HEXAGONAL (h)`, `C 6 z=0.4375 HEXAGONAL (h)`. The preset removes Si 0 and C 4.
- Impact: None for T2 of a random natural bath. Relevant only if hh-specific hyperfine tensors or level data are combined with these coordinates.

### Found by the verifier of FQ (one agent, not cross-checked unless stated)

M1 and M4 are reproduced by `FL-10` and `FL-11`.

M1 (wrong_result, high for anisotropic g). g_ab and g_c are applied about the spin [111] axis for every family, also for triangular_2d, kagome_2d, shastry_sutherland_2d and custom_spin_lattice, whose exchange anisotropy axis is spin z.
- Location: lab.py:1280-1283 (resolved_g_tensor calls uniaxial_g_tensor_cubic); used by ftlm.py _resolve_spin_g_tensor and to_frustrated_2d_model.
- The [111] convention is right only for the Kitaev families in cubic axes. No warning is given for the others.
- v_gaxis.py, triangular 3x3 XXZ, J=1, Jz=0.5, g_ab=3, g_c=1. g used: [[2.333,-0.667,-0.667],...].
- Zero field, T=1,5,20,100 K: own ED with g=diag(3,3,1) chi_zz [0.01042 0.00426 0.00297 0.00086], package [0.06455 0.02615 0.01822 0.00538], about 6 times too large. chi_xx 0.0563 against 0.07897 at 1 K. The package also returns chi_xz = -0.026, which the 3-fold axis along z forbids.
- With B=7 T along z the effective field gets x and y components [-0.270 -0.270 0.945], U(1) is reported as broken, and Mz is 0.345 against 0.055 at 1 K.
- B_cryst=(0,0,7), meant as the c axis, becomes (4.04,4.04,4.04) in spin axes, also for triangular_2d.
- The same call affects every solver that uses to_frustrated_2d_model. Passing g_tensor= repairs only M and chi, not the Zeeman term.
M2 (documentation / resource). The claim 'strictly O(D) vector memory with zero D x M Krylov basis storage' and 'P <= 24' (tpq.py:7 and 18, README:90, MCP text) is false with the default n_deflate=4.
- The deflation step stores two 84-column blocks and copies of both.
- v_mem.py peak memory: P=16: 407 MB = 407 state vectors; P=17: 406; P=18: 1622 MB = 406. With n_deflate=0: 13 to 15 vectors.
- Extrapolated from the constant 406 vectors: about 6.8 GB at P=20, 27 GB at P=22 and 109 GB at P=24. I did not run those sizes.
- The step also takes most of the time (P=18, 2 samples: 37 s against 5 s).
M3 (robustness; same root as the known FTLM-3, but in the spin code). Deflation often keeps no state at all, and FTLMResult has no field that says so.
- The method is a block Lanczos with 14 steps and 2 rounds, and the residual limit is absolute, 1e-5 meV.
- States kept for 4 requested (v_defl.py): Heisenberg ring J=1 meV, N=12: 1; N=14: 1; N=16: 0. Kagome-12: 0 for 4 and for 8 requested. For J=0.01 meV, N=12 and 14: 4. So the outcome depends on the energy unit.
- v_toric.py: FTLM on kagome-12 gives identical output for n_deflate=0, 8 and 16.
- The docstring promise of 'deterministic and variance-free' low-T results (ftlm.py:476-478) therefore fails on the frustrated clusters it is meant for. Chi at 1 K has a 12 % error bar with 24 samples.
- The results stay unbiased and TPQResult does report n_deflated.
M4 (wrong_result, low to moderate). For toric_code_2d a field given as hz, hx or B_cubic is silently ignored, although the class docstring and list_supported_models write the field as hx and hz.
- v_toric.py, from_dict with hz=0.3: U [-1 -0.99944 -0.61946], Mz 0. With hz_toric=0.3: U [-1.04637 -1.0289 -0.65189], Mz [0.334 0.208 0.141].
Corrections to the audit report itself:
- Its FQ-10 omitted a kill recorded in its own log. mut_wide.log, 'wide G2', shows test_five_stage_downfolding_to_observe_pipeline failing.
- It did not consider the CI job without the C++ extension, where four of its surviving mutants are caught.
Checked and found correct, against my own ED unless noted:
- exact_full against own Hamiltonians, U, C, S, M and the full 3x3 chi to 2e-13 or better. Cases: 7-site random graph with 3x3 exchange, site fields, g tensor and mu_B; XYZ ring with a DM vector and tilted field; J-K-Gamma 2x2 torus, cylinder and open cluster with g and mu_B; anisotropic Kitaev with field; triangular 3x3 with Jz, Dz, g and mu_B; spin-1 ring with biquadratic, D, hx and hz. C++ was run on all, Python on the first two and the spin-1 case.
- U(1) exact sectors with Jz, Dz and hz: 2e-13.
- FTLM over 40 seeds, cTPQ over 100 seeds, U(1)-sector cTPQ over 100 seeds: bias within 2.3 SEM, pull rms 0.86 to 1.27.
- Independence from thread count (0 difference) and from order, duplicates and other temperatures in the list (at most 3e-15).
- T <= 0 and an empty temperature list are refused.
- Scaling of FTLM energies from J=100 to 1e-4 meV at fixed T/J: correct within the reported errors.
- Published C/R of the 12-site triangular and kagome clusters in docs/finite_t_symmetry_results.json: all digits reproduced (own bond list for kagome, package bond list for bernu_12).
Not checked: hyperhoneycomb, the kappa term, J3, the kagome-18 published curve, and sizes above 18 spins.

### Found by the verifier of FD (one agent, not cross-checked unless stated)

Items 1, 3, 4, 5 and 6 are reproduced by `DY-9` to `DY-13`.

Items are ordered by impact.
1. WRONG_RESULT: 1/T1 on open or inhomogeneous clusters is biased upward by the per-q positivity projection, even with exact correlators.
- Where: thermo_dynamics._compute_si_moriya_nmr_t1 (_project_hermitian_3x3_psd and np.maximum before the q average).
- Cause: with pinned source sites (the default 'auto' for open clusters with N > 6), S(q,w) is not a positive quantity. The negative parts cancel in the q average, but the code clips them q by q.
- m5.py, 7-site open chain, J=2, source (3,), T=2, 5, 10 K, barthel_tfd, t_max=24, eta=0.25: `pkg [5072.2 5103.3 5390.8] same data without per-q projection [2944.3 3776.2 5286.8] own ED [2944.5 3777.1 5286.2] KMS 7.6e-4`.
- Default window: `pkg [3921 3946 4216] own [2308 2943 4152]`.
- TPQ with 300 samples: `pkg 5067, unprojected 2943`.
- m7.py, N=10, sources (4,5), T=3 and 6 K, Barthel chosen automatically: pkg 1456 and 1582 against 1227 and 1371 unprojected (+19%, +15%).
- m11.py, TPQ, N=9, T=4, 8, 20 K: ratio 1.226, 1.115, 1.003.
- Control: a 6-ring on its commensurate mesh gives ratio 1.000.
- Impact: this is the default route for open chains and grows on cooling (+70% at T=J/12). No audit field shows it. Averaging over q before projecting removes it. It adds to FD-4.
2. WRONG_RESULT: the default q mesh of custom_spin_lattice does not give the on-site 1/T1 either.
- Where: _extract_lattice_geometry uses 4 points per axis on [-pi, pi), whatever the lattice or cluster size. Sites 4 apart, or at non-integer positions, alias.
- m3.py, source_sites='all', T=5 K: `8-site open chain as graph: pkg 3205 own on-site mean 2533 ratio 1.265 mean_q C(t=0) 3.245 (3.0) n_q 4`.
- `kagome 1x2: pkg 7926 own 9439 ratio 0.840 mean_q C(t=0) 1.794 (3.0)`.
- Triangular 3x3 torus: ratio 0.954 (own correlators combined with the package mesh). Maple leaf 1x1: 1.001.
- Same type as FD-5, but in the general graph route.
3. WRONG_RESULT: compute_nmr_t1 treats spin components that were not computed as zero.
- Where: FiniteTDynamicsResult.compute_nmr_t1, w3 = np.zeros(...), when the run used a subset of components.
- m1.py, 6-ring, T=10 K, field along z, own value 2714: `('z',) lehmann 1/T1 [0.]`, `('z',) barthel [0.]`, `('x',) [1357.23]`, `('x','z') [1357.23]`.
- TPQ and the irrep solver return the full value for the same call (2659 and 2714).
- No warning; mean_form_factor_perp still reads 2.0.
4. WRONG_RESULT: observable='spin' with an NMR request drops g^2 from 1/T1.
- The hyperfine coupling is in T/mu_B, but bare S correlators are used, and the result is still labelled s^-1.
- m1.py, g=2: `magnetic_moment 1/T1 [2714.46] chi emu/mol 0.01273`, `spin 1/T1 [678.62] chi emu/mol 0.00318`. Both are a factor 4 too small, with no message.
5. ROBUSTNESS: chi_kubo_sum_rule_emu_per_mol is returned as 0.0 when it was not computed.
- This happens when q=0 is not in the q list, or when there are fewer than 5 frequencies.
- m1.py: `q=[pi] only: chi_kubo [[0. 0. 0.]] tensor [0. 0. 0.]`, `3 omegas: chi_kubo [[0. 0. 0.]]`, own value 0.01238.
- The irrep solver does the same (m8.py). NaN or None would be right.
6. WRONG_RESULT just outside the scope (fermion.py), found by comparing the routes: FermionicLatticeModel.exact_sector_ed ignores V_prime for the spinful hubbard_1d.
- The TPQ and FTLM routes include it. A T=0 energy and a thermal curve of the same model object therefore describe different Hamiltonians.
- f8.py, 6-ring, U=4, V=0.8, (3,2): `Vp 0.5 pkg ED E0 -1.55043 TPQ 0.47252 own 0.47252`; `Vp 1.5 pkg ED -1.55043 TPQ 4.38575 own 4.38575`. Open chains behave the same.
- The thermal route is the correct one. I did not find this in appendix sections A-E (text search for V_prime).
7. DOCUMENTATION / robustness: the default q mesh for jkgamma_j3 cylinders is not commensurate with the circumference.
- The number of points is max(l2, 4). m6.py: for l1=l2=3 (open, periodic; the default spec size) only 4 of 16 default q points are allowed momenta; for 2x2, 8 of 16.
- On 2x2 I found no change of S(q) with the choice of periodic image. The effect for l2=3 was not run.
CHECKED AND FOUND CORRECT (own references)
- Fermion TPQ and exact branch, both backends: 5-orbital graph with random complex, spin-dependent hoppings, site-dependent U and potentials, V, J, pair hopping and hz, sector (3,2). Against my own Fock-space ED: U, C, S, double occupancy, density, S.S, raw and connected pairing, and the s-wave sum agree to 6e-14 or better.
- 200 seeds at 16 samples on that graph: all bias |z| <= 2.0; sd/error between 0.95 and 1.12.
- Hubbard rings with 5 and 6 sites, even and odd electron numbers, 60 seeds, 1 to 60 K: |z| <= 2.2, sd/error 0.86 to 1.24. n_deflated is reported truthfully (0 to 5 for 4 requested), so FTLM-3 is not inherited in the reporting.
- hubbard_1d with t', V, V', hz and impurity, as object and as spec: U and C agree. On a 4-site ring t' and V' bonds count twice (convention already in TJ-15).
- One-sided correlator of Lehmann, Barthel and TPQ with DM and tilted field; spin-1 chain with D, tilted field and a vacancy: sign of time, connected part and operator order are right.
- On-site 1/T1 with non-symmetric g, non-symmetric A and tilted field: `pkg 6135.62669 own 6135.62669`.
- TPQ dynamics: bitwise identical results for 1, 2 and 4 threads, and independent of the temperature list. The Chebyshev spectral bounds have a safe margin by construction (read, not stress-tested).
NOT TESTED: multiplet_lattice.py and sectors.py for FD-2 (the code pattern was read only); the U(1)-sector and N >= 13 TPQ dynamics; run-time effect of item 7 for l2=3.

### Found by the verifier of CM (one agent, not cross-checked unless stated)

Items 1 to 4 are reproduced by `CL-8`, `CL-10`, `CL-9` and `CL-11`.

MISSED DEFECTS (all from my own runs)
1. wrong_result, high impact, root cause outside classical_mc.py (lab.py:1952-1960). SpinModelSpec.from_dict keeps only 'torus', 'cylinder' and 'open' for `boundary`. 'periodic', 'ring' and 'pbc' are dropped without a message and the chain becomes OPEN, while the constructor accepts them. final.py, Heisenberg chain N=4: object has 4 bonds, E0 -2.0000 (exact ring value -2); from_dict has 3 bonds, E0 -1.6160. N=8: -3.6511 against -3.3749. It affects ED and classical MC.
2. wrong_result. LSWT on a periodic chain gets the closing-bond displacement right only when spec.boundary is exactly 'periodic'. With 'ring', 'torus' or bc_x='periodic' the energy is the periodic one, but the Bloch phase is lost and the bands are flat. lswtring2.py, FM chain N=4, lowest mode over q: package 0.1 everywhere; Bloch result alternates 0.1 and 0.393.
3. wrong_result. run_classical_spin_mc(lattice_object, ...) silently ignores field_tesla, spin_length and g_tensor_override; luttinger_tisza_lower_bound(lattice_object, spin_length=...) does the same. miss1.py: 8 T gives m 0.494 from the spec but 0.0037 from the object; spin_length=2.5 gives E -1.7292 against -0.0117; g=8 gives chi 0.6038 against 0.0377; LT -0.075 against -1.875. A field scan of a CrystalSpinGraph lattice gives m = 0.004 at 0, 2, 5 and 10 T; via the spec 0.004, 0.308, 0.627, 0.826.
4. wrong_result. from_spec silently drops more couplings (cm4.py): Jx=2, Jy=0.5 on triangular becomes diag(1,1,1); Dm, Gamma and J3 on kitaev_heisenberg; Dm and Jz on spin1_haldane_chain; single-ion D on heisenberg_xyz_chain with spin_length=1.
5. wrong_result, narrow. LSWT weights of a periodic chain with a vacancy use the compacted site index as position. final.py, N=6, vacancy at 2, commensurate q=2pi/6: package 0.280, 0.496, 0.177, 0.004, 0.043; own 0.040, 0.568, 0.359, 0.032, 0.001. Frequencies are right.
6. documentation, published page. The triangular C peak is called '1.36 near 1.25 K', but the plotted maximum is 1.3119. The peak is a finite-size feature (cm3c.py): cylinder L=6 1.316(13) at 1.25 K, L=12 1.627(18) at 1.40 K; torus L=6 1.514(12) at 1.70 K, L=12 1.862(20) at 1.50 K (grid steps 0.05 to 0.3 K). My own code confirms the two torus peak values: 1.518(13) and 1.866(34).
7. robustness. S(q) at a q that does not belong to the cluster is returned without a warning: K point on a 4x4 torus gives 0.3513.
8. robustness. EQUIPOISE_PURE_PYTHON=1 is ignored by run_classical_spin_mc: the default run equals the C++ run bit for bit, and the result does not say which backend ran.
9. Minor. If swap_interval is longer than the run, swap rates are reported as 0.0 with the low-rate warning although no swap was tried (contrived). Small n_therm and n_sweeps are silently raised to 10 and 20. compare_quantum_and_classical_plateaus keeps its temperatures fixed when J_meV changes: at J=0.1 and h=1.5J the uud order falls from 0.726 to 0.234.
10. Minor, spin_ice.py. The self-image dipole energy is omitted (M_ii = 0, documented), so energy per spin of the same periodic state depends on the supercell: -1.2472, -1.3614, -1.3728 K for L=1, 2, 3 against -1.3777 K with the term. It is a constant, so C, S and M are not affected.
CHECKED AND FOUND CORRECT (reference used)
- E, C and chi tensor of random 4-6 spin clusters with general 3x3 exchange, DM, single-ion terms, fields and non-symmetric g, both backends: my own Metropolis code. Most |z| < 2; largest 3.95 (chi_xz, one low-T Python case).
- Single spin with D = +-8 and +-3 meV and tilted field: 2D quadrature. Most |z| < 2, largest 3.5 among 72 values.
- J-K-Gamma-J3 honeycomb 3x3 in a field: own bond table from geometry, z(E) -0.61 to 1.20, z(C) -0.32 to 0.88.
- Fisher chain, formula and MC: exact expression; E also right for T = 1e-4 to 1e6 K and J down to 1e-9 meV.
- S(q) sum rule = S^2 on triangular and kagome. Bitwise equality for 1 and 4 threads and for both sync modes. Single temperature against a ladder. Restoration of the caller's temperature order for E and C.
- Published triangular m(h) at 0.18 K and 2 K: own MC, 6 fields, m agrees within about 0.002 and uud order within 2 standard errors except one point at 1.9.
- Thermalisation of a 24x24 square antiferromagnet with defaults: agrees with runs of 4000+4000 sweeps.
- Spin ice: Ewald matrix against a direct sum with tin-foil correction, difference at most 0.0011 K on a 2.4 K scale; exact 16-spin thermodynamics against my 2^16 enumeration, about 10 digits. MC (80 seeds) agrees with exact values, pull std 0.9 to 1.4 above 0.8 K. At 0.5 to 0.8 K, where the 16-spin cell freezes, C errors can be up to 2.6 times too small, and in one field case the energy error was exactly 0 in 3.7 % of runs. MC entropy is high by 0.01 to 0.03 kB below 4 K.
NOT TESTED: Tc of the simple cubic lattice; the remaining 24 of the auditor's 31 mutations; the full test suite under mutation.
STATE: the wt12 checkout shows no changes in git status and the C++ extension was not built.

### Found by the verifier of CA (one agent, not cross-checked unless stated)

Item 5 is reproduced by `CP-11`. For item 1, a second independent Lanczos code gives E/P -0.8553622, flux 0.2202 and m 0.3271 at h = 0.73 (24 spins). For item 2 and CA-5, a second code gives maxima 0.433, 0.324 and 0.525 below w = 4.2 at h = 0.45, 0.73 and 0.90, and peaks at 5.28 and 5.35 on 0-12 for the first two.

Not in the auditor's report. All from own runs in the clean checkout, except where marked as code reading.
1. Published 24-site CAMPS scan is not converged from the first transition upward, and nothing says so (wrong_result). Own 2^24 Lanczos for the 4x3 cylinder against docs/kitaev_magnetic_field_camps_results.json scan_24:
- h=0.73: own E/P -0.8553621 (residual 4e-06), flux 0.2202, m 0.3271; published -0.8547614 (+6.0e-04), flux 0.4090, m 0.3043. The flux is 86% too high, so the published 24-site flux drop between h=0.73 and 0.76 comes too late.
- h=0.90: -0.9182694 against -0.9176645 (+6.0e-04); flux 0.1034 against 0.0970.
- h=0.96: -0.9439212 against -0.9434383 (+4.8e-04); flux and m agree (-0.0033/-0.0037, 0.4475/0.4489).
The energy error is 0.05-0.07%, about 0.013 in total energy, larger than the own gaps of 0.0027-0.0067.
Published variance per spin is 1e-3 to 4e-3 for h=0.55-1.08 at 24, 30 and 36 sites, similar to or larger than at these three points. The 30- and 36-site curves there are therefore probably no better converged, but I have no exact reference for them. The h=0 energies are exact. docs/benchmarks.md quotes only the h=0 error for P=36.
2. Two published peak positions in S(q=0, omega) are the edge of the frequency window (misleading). peak_omega is 4.2 for h=0.45 and h=0.73, and the grid ends at 4.2. On 0-12 my converged spectra have their maximum at 5.30 (0.4815) and 5.39 (0.4610). The figure prints them as omega_pk = 4.20.
3. The h=0 quantities depend on an arbitrary vector of the degenerate ground manifold (wrong_result for any use as physical values). 18 sites, own against published: sum rule 1.53053 / 1.54087, half-cut entropy 3.1962 / 2.6713, S(q=0, omega) differs by up to 0.0746 at every Krylov dimension. The auditor noted this only for the entropy and said the sum rules agree except at h=0.73.
4. C++ and Python use different field units under similar names (documentation). KitaevMagneticCampsCpp.scan_field_111_stm(h_values) applies (h,h,h), so |h| = sqrt(3) h; Python field_111(h) uses |h| = h. On a 2x2 cylinder with h_values=[0.4] the C++ scan returns E/P -0.850669798; own ED gives -0.7816084700 at |h|=0.4 and -0.8506697984 at |h|=0.6928. cpp/README.md does not say this. The repository's own callers divide by sqrt(3), so published data are right.
5. lab.scan_parameter drops the convergence verdict (robustness). For a custom spin lattice with solver 'camps', the certificate from the cooperative batch path has no eigenstate_quality and no convergence_criteria (both ABSENT; energy -3.18935, var 0.0435, ED -3.21372). run_experiment on the same model labels it. By code reading, the same branch (lab.py about 5725-5775) serves the frustrated, spin-1, bosonic and fermionic batch scans.
6. Phase boundaries in the Kitaev figure are constants, not results (documentation). hc1_shade, hc2_shade = 0.72, 1.05 are hard-coded at examples/kitaev_magnetic_field_camps.py:613. The label 'h_c2 (chi_m peak)' stands at 1.05, but the plotted 36-site susceptibility peaks at h=1.14 (0.708). The 18-site ED susceptibility has no peak there: it falls steadily from 0.561 at h=0.90 to 0.536 at 1.14.
7. Chi=1 variance clipping with a false 'high' label: see CA-15.
Checked and found correct:
- all 20 entangling and 12 fermionic cosets, with conjugation signs for all two-qubit Paulis, against dense matrices (max deviation 4e-16; no two of the 20 equivalent);
- C++ generic CAMPS on random 1-3-body Hamiltonians, energy to 1e-12 and local spins to 1e-12, also across the 64-bit word boundary (70 qubits);
- C++ dynamical structure factor against dense diagonalisation for 8 and 12 sites;
- published 18-site ED energies for h=0.08-0.45 and 0.90 within 9e-09.
Not tested: published S(q=0, omega) at h=1.14 and 1.50; 24-site points other than the three above.

### Found by the verifier of CC (one agent, not cross-checked unless stated)

M1 and M3 are reproduced by `CO-9` and `CO-10`. M2 is reproduced by `CO-11`; the measured values are in Tyryshkin et al., J. Phys.: Condens. Matter 18, S783 (2006), section 3.1: 0.62 ms along [100] and 0.27 ms along [111]. The values in M4 were read again from the figure of the preprint.

Four defects the auditor did not report, each reproduced with own scripts.
M1 (wrong_result, high): abundance_overrides does not do isotopic enrichment as a user would write it. Location: substitutional_lattice.py:837-862, used by CCESpec.abundance_overrides.
- The other isotopes keep their natural abundance, and the sum is then renormalised silently.
- Overrides on spin-free isotopes, non-zero element-level overrides and misspelled keys are ignored without a message.
- m1.py: `hBN {'11B':1.0} -> 11B 0.8451, 10B 0.1549`; `{'10B':1,'15N':1} -> 10B 0.5267, 11B 0.4733, 15N 0.4658, 14N 0.5342`; `diamond {'12C':0.99999} -> 13C 0.0102` (natural); `{'C':1e-5}` and `{'C13':1e-5}` also stay natural; `silicon {'28Si':0.9999} -> 29Si 0.049`.
- Effect on T2 at 5 T (m2.py): `hBN {'10B':1,'15N':1} naive 50.29 us`, against `true h10B15N 97.18 us`; `{'11B':1} naive 30.90`, against `true h11BN 27.31`; `diamond {'12C':0.99999} 896.05 +- 35.68 us`, identical to natural diamond.
- The override works only if every isotope with spin is listed ({'10B':1,'11B':0,'15N':1,'14N':0}). The docstring does not say so.
M2 (wrong_result): the silicon_donor preset has no Fermi-contact hyperfine coupling, so its T2 is about 3-4 times too long for a real donor. Location: cce.py:196-225. The module docstring offers 'spin-1/2 donors/defects in Si', the preset docstring says 'substitutional S = 1/2 spin', and the comment cites Abe et al. (Si:P).
- A shallow donor couples to 29Si mainly by contact over tens of angstrom.
- Package at 0.35 T: `[001] T2 1.826 +- 0.025 ms`, `[111] 0.980 +- 0.047 ms`.
- Measured X-band values for natural Si:P: 620 us for [001] and 270 us for [111], quoted in arXiv:2107.06390 from Tyryshkin 2006.
- Own pair-CCE with the Kohn-Luttinger donor wave function of de Sousa and Das Sarma, R=75 A (m3.py): `B||001 contact+dipole 0.599 ms | dipole only 1.816 ms`; `B||111 0.225 ms | 1.057 ms`.
- The contact term explains the whole difference. The point-dipole model suits deep defects, not donors. custom_site_hyperfine_Hz cannot repair it because of CC-6.
M3 (wrong_result after a stop request): stopping a running CCE job returns uninitialised memory as a normal result. Location: cpp/cce_eigen.hpp checks tls_stop_requested() and returns early, but never throws EQUIPOISE_JOB_STOPPED (0 occurrences, against 18 in the other headers); in cpp/bindings.cpp, to_c1 returns an unfilled array for skipped baths.
- m5.py, request_stop() on the bound run after 0.6 s: `returned normally in 1.6s: T2 0.01 us +- 0 n=2.00; pairs 912; spins per bath 50.75; L of the last bath [0. 0.979 0.911 0.811 -9.93e+07]`. Undisturbed run: `T2 43.24 us +- 0.341`.
- With 2 threads and a stop after 2 s: `T2 40.67 us +- 13 n=0.92`, which looks plausible.
- No JobStoppedError is raised, although the file header promises cooperative cancellation.
M4 (documentation, strengthens CC-4): Fig. 1b of the Kanai preprint prints Si 1.24(23), 4H-SiC 1.35(9) and diamond 0.97(12) ms at 5 T. These values contradict the '~2.1 ms' and the order Si > SiC written in the code and asserted in the test.
Checked and found correct:
- Hyperfine and nuclear dipole prefactors, signs, the 2 pi factors and t = 2 tau, against own dense propagation from CODATA constants: agreement 1e-6 or better once the clamp is removed, for S=1/2 and S=1 subspaces, pairs of unlike spins, and 11B/14N with quadrupole coupling.
- C++ and Python agree to 2e-10 or better for orders 2-4 on 2-4 spins.
- Gyromagnetic ratios of 13C, 29Si, 14N, 11B and 10B agree within 1e-3 with values computed from nuclear moments entered from memory of the Stone tables (not looked up). No element or spin-carrying isotope from my own reference list, also written from memory, is missing from the isotope table.
- 4H-SiC and diamond presets at 5 T agree with the own analytic pair formula and own baths: 1.342 +- 0.019 against 1.339 +- 0.011 ms, and 0.921 +- 0.037 against 0.898 +- 0.021 ms.
- The T2 error bar has the right size at 5 T: 24 independent ensembles of 10 baths give a scatter of 0.042 ms against a mean reported error of 0.050 ms (pull rms 0.91).
- The triple cap (600) does not change T2 in a fully 13C-enriched 8 A test bath (28.35 against 28.28 us), but the clamp of CC-5 was active there, so this is no convergence proof.
Not checked: p1_bath.py, thread-count dependence beyond one two-thread run, and the final PNAS text (host not reachable).
