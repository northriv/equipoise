# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Laboratory & synchrotron Powder X-Ray Diffraction (PXRD) simulator from `CrystalStructure`,
full-table International Tables Vol. C Cromer-Mann atomic form factors (`Z = 1..83, Th, U`) and
built-in approximate anomalous dispersion (`f' + i f''`, accurate to ~0.3–1 e for most elements
and coarser near absorption edges / heavy actinides), supercell-invariant quantitative multi-phase
weight-fraction (`wt%`) unmixing with isotropic lattice-strain refinement, linear-metric lattice-
parameter refinement, and singularity-free `O(log N)` Hendricks-Teller 1D Markov layer-stacking
fault diffraction (`LayerStackingMarkovModel`) in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np

from .abinitio import CrystalStructure, _strip_element_symbol
from .melt_growth import LayerStackingMarkovModel, evaluate_stacking_intergrowth_markov
from .units import NA_PER_MOL
from .vapor_growth import _STANDARD_ATOMIC_MASS_AMU

# Standard X-ray tube wavelengths [Angstrom]
WAVELENGTH_CU_KA1_A: float = 1.540598
WAVELENGTH_CU_KA2_A: float = 1.544426
WAVELENGTH_MO_KA1_A: float = 0.709319
WAVELENGTH_MO_KA2_A: float = 0.713609
WAVELENGTH_CO_KA1_A: float = 1.789010
WAVELENGTH_CO_KA2_A: float = 1.792835

# Atomic numbers for all neutral atoms covered by _CROMER_MANN_TABLE (Z = 1..83 + Th, U)
_ATOMIC_NUMBER: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
    "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
    "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70,
    "Lu": 71, "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
    "Tl": 81, "Pb": 82, "Bi": 83, "Th": 90, "U": 92,
}

# International Tables for Crystallography Vol. C (Table 6.1.1.4; Cromer & Mann, Acta Cryst. A 24, 321, 1968):
#   element -> (a1, b1, a2, b2, a3, b3, a4, b4, c)
_CROMER_MANN_TABLE: Dict[str, Tuple[float, ...]] = {
    "H": (0.489918, 20.6593, 0.262003, 7.74039, 0.196767, 49.5519, 0.049879, 2.20159, 0.001305),
    "He": (0.8734, 9.1037, 0.6309, 3.3568, 0.3112, 22.9276, 0.1780, 0.9821, 0.0064),
    "Li": (1.1282, 3.9546, 0.7508, 1.0524, 0.6175, 85.3905, 0.4653, 168.261, 0.0377),
    "Be": (1.5919, 43.6427, 1.1278, 1.8623, 0.5391, 103.483, 0.7029, 0.5420, 0.0385),
    "B": (2.0545, 23.2185, 1.3326, 1.0210, 1.0979, 60.3498, 0.7068, 0.1403, -0.1932),
    "C": (2.3100, 20.8439, 1.0200, 10.2075, 1.5886, 0.5687, 0.8650, 51.6512, 0.2156),
    "N": (12.2126, 0.0057, 3.1322, 9.8933, 2.0125, 28.9975, 1.1663, 0.5826, -11.529),
    "O": (3.0485, 13.2771, 2.2868, 5.7011, 1.5463, 0.3239, 0.8670, 32.9089, 0.2508),
    "F": (3.5392, 10.2825, 2.6412, 4.2944, 1.5170, 0.2615, 1.0243, 26.1476, 0.2776),
    "Ne": (3.9553, 8.4042, 3.1125, 3.4262, 1.4546, 0.2306, 1.1251, 21.7184, 0.3515),
    "Na": (4.7626, 3.2850, 3.1736, 8.8422, 1.2674, 0.3136, 1.1128, 129.424, 0.6760),
    "Mg": (5.4204, 2.8275, 2.1735, 79.2611, 1.2269, 0.3808, 2.3073, 7.1937, 0.8584),
    "Al": (6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151),
    "Si": (6.2915, 2.4386, 3.0353, 32.3337, 1.9891, 0.6785, 1.5410, 81.6937, 1.1407),
    "P": (6.4345, 1.9067, 4.1791, 27.1570, 1.7800, 0.5260, 1.4908, 68.1645, 1.1149),
    "S": (6.9053, 1.4679, 5.2034, 22.2151, 1.4379, 0.2536, 1.5863, 56.1720, 0.8669),
    "Cl": (11.4604, 0.0104, 7.1964, 1.1662, 6.2556, 18.5194, 1.6455, 47.7784, -9.5574),
    "Ar": (7.4845, 0.9072, 6.7723, 14.8407, 0.6539, 43.8983, 1.6442, 33.3929, 1.4445),
    "K": (8.2186, 12.7949, 7.4398, 0.7748, 1.0519, 213.187, 0.8659, 41.6841, 1.4228),
    "Ca": (8.6266, 10.4421, 7.3873, 0.6599, 1.5899, 85.7484, 1.0211, 178.437, 1.3751),
    "Sc": (9.1890, 9.0213, 7.3679, 0.5729, 1.6409, 136.108, 1.4680, 51.3531, 1.3329),
    "Ti": (9.7595, 7.8508, 7.3558, 0.5000, 1.6991, 35.6338, 1.9021, 116.105, 1.2807),
    "V": (10.2971, 6.8657, 7.3511, 0.4385, 2.0703, 26.8938, 2.0571, 102.478, 1.2199),
    "Cr": (10.6406, 6.1038, 7.3537, 0.3920, 3.3240, 20.2626, 1.4922, 98.7399, 1.1832),
    "Mn": (11.2819, 5.3409, 7.3573, 0.3432, 3.0193, 17.8674, 2.2441, 83.7543, 1.0896),
    "Fe": (11.7695, 4.7611, 7.3573, 0.3072, 3.5222, 15.3535, 2.3045, 76.8805, 1.0369),
    "Co": (12.2841, 4.2791, 7.3409, 0.2784, 4.0034, 13.5359, 2.3488, 71.1692, 1.0118),
    "Ni": (12.8376, 3.8785, 7.2920, 0.2565, 4.4438, 12.1763, 2.3800, 66.3421, 1.0341),
    "Cu": (13.3380, 3.5828, 7.1676, 0.2470, 5.6158, 11.3966, 1.6735, 64.8126, 1.1910),
    "Zn": (14.0743, 3.2655, 7.0318, 0.2333, 5.1652, 10.3163, 2.4100, 58.7097, 1.3041),
    "Ga": (15.2354, 3.0669, 6.7006, 0.2412, 4.3591, 10.7805, 2.9623, 61.4135, 1.7189),
    "Ge": (16.0816, 2.8509, 6.3747, 0.2516, 3.7068, 11.4468, 3.6830, 54.7625, 2.1313),
    "As": (16.6723, 2.6345, 6.0701, 0.2647, 3.4313, 12.9479, 4.2779, 47.7972, 2.5310),
    "Se": (17.0006, 2.4098, 5.8196, 0.2726, 3.9731, 15.2372, 4.3543, 43.8163, 2.8409),
    "Br": (17.1789, 2.1723, 5.2358, 16.5796, 5.6377, 0.2609, 3.9851, 41.4328, 2.9557),
    "Kr": (17.3555, 1.9384, 6.7286, 16.5623, 5.5493, 0.2261, 3.5375, 39.3972, 2.8250),
    "Rb": (17.1784, 1.7888, 9.6435, 17.3151, 5.1399, 0.2748, 1.5292, 164.934, 3.4873),
    "Sr": (17.5663, 1.5564, 9.8184, 14.0988, 5.4220, 0.1664, 2.6694, 132.376, 2.5064),
    "Y": (17.7760, 1.4029, 10.2946, 12.8006, 5.7263, 0.1256, 3.2659, 104.354, 1.9121),
    "Zr": (17.8765, 1.2762, 10.9480, 11.9160, 5.4173, 0.1176, 3.6572, 87.6627, 2.0693),
    "Nb": (17.6142, 1.1886, 12.0144, 11.7660, 4.0418, 0.2048, 3.5335, 69.7957, 3.7559),
    "Mo": (3.7025, 0.2772, 17.2356, 1.0958, 12.8876, 11.0040, 3.7429, 61.6584, 4.3875),
    "Tc": (19.1301, 0.8643, 11.0948, 8.1449, 4.6494, 21.5507, 2.7126, 86.8453, 5.4043),
    "Ru": (19.2674, 0.8085, 12.9182, 8.4347, 4.8634, 24.7997, 1.5676, 94.2928, 5.3787),
    "Rh": (19.2957, 0.7515, 14.3501, 8.2176, 4.7343, 25.8745, 1.2892, 98.6062, 5.3280),
    "Pd": (19.3319, 0.6987, 15.5017, 7.9893, 5.2954, 25.2052, 0.6058, 76.8986, 5.2659),
    "Ag": (19.2808, 0.6446, 16.6885, 7.4726, 4.8045, 24.6605, 1.0463, 99.8156, 5.1790),
    "Cd": (19.2214, 0.5946, 17.6444, 6.9089, 4.4610, 24.7008, 1.6029, 87.4825, 5.0694),
    "In": (19.1624, 0.5476, 18.5596, 6.3776, 4.2948, 25.8499, 2.0396, 92.8029, 4.9391),
    "Sn": (19.1889, 5.8303, 19.1005, 0.5031, 4.4585, 26.8909, 2.4663, 83.9571, 4.7821),
    "Sb": (19.6418, 5.3034, 19.0455, 0.4607, 5.0371, 27.9074, 2.6827, 75.2825, 4.5909),
    "Te": (19.9644, 4.81742, 19.0138, 0.420885, 6.14487, 28.5284, 2.5239, 70.8403, 4.3520),
    "I": (20.1472, 4.3470, 18.9949, 0.3814, 7.5138, 27.7660, 2.2735, 66.8776, 4.0712),
    "Xe": (20.2933, 3.9282, 19.0298, 0.3440, 8.9767, 26.4659, 1.9900, 64.2658, 3.7118),
    "Cs": (20.3892, 3.5690, 19.1062, 0.3107, 10.6620, 24.3879, 1.4953, 213.904, 3.3352),
    "Ba": (20.3361, 3.2160, 19.2970, 0.2756, 10.8880, 20.2073, 2.6959, 167.202, 2.7731),
    "La": (20.5780, 2.9482, 19.5990, 0.2445, 11.3727, 18.7726, 3.2872, 133.124, 2.1468),
    "Ce": (21.1671, 2.8122, 19.7695, 0.2268, 11.8513, 17.6083, 3.3305, 127.113, 1.8626),
    "Pr": (22.0440, 2.7739, 19.6697, 0.2221, 12.3856, 16.7669, 2.8243, 143.644, 2.0583),
    "Nd": (22.6851, 2.6627, 19.6847, 0.2116, 12.7740, 15.8850, 2.8513, 137.903, 1.9849),
    "Pm": (23.3405, 2.5627, 19.6770, 0.2017, 13.1228, 15.1003, 2.8805, 132.762, 1.9588),
    "Sm": (24.0042, 2.47274, 19.4258, 0.196451, 13.4396, 14.3996, 2.89604, 128.007, 2.20963),
    "Eu": (24.6274, 2.3879, 19.0886, 0.1942, 13.7603, 13.7546, 2.9227, 123.174, 2.5745),
    "Gd": (25.0709, 2.25341, 19.0798, 0.181951, 13.8518, 12.9331, 3.54545, 101.398, 2.4196),
    "Tb": (25.8976, 2.24256, 18.2185, 0.196143, 14.3167, 12.6648, 2.95354, 115.362, 3.58324),
    "Dy": (26.507, 2.1802, 17.6383, 0.202172, 14.5596, 12.1899, 2.96577, 111.874, 4.29728),
    "Ho": (26.9049, 2.07051, 17.294, 0.19794, 14.5583, 11.4407, 3.63837, 92.6566, 4.56796),
    "Er": (27.6563, 2.07356, 16.4285, 0.223545, 14.9779, 11.3604, 2.98233, 105.703, 5.92046),
    "Tm": (28.1819, 2.02859, 15.8851, 0.238849, 15.1542, 10.9975, 2.98706, 102.961, 6.75621),
    "Yb": (28.6641, 1.98890, 15.4345, 0.257119, 15.3087, 10.6647, 2.98963, 100.417, 7.56672),
    "Lu": (28.9476, 1.90182, 15.2208, 9.98519, 15.1, 0.261033, 3.71601, 84.3298, 7.97628),
    "Hf": (29.144, 1.83262, 15.1726, 9.5999, 14.7586, 0.275116, 4.30013, 72.029, 8.58154),
    "Ta": (29.2024, 1.77333, 15.2293, 9.37046, 14.5135, 0.295977, 4.76492, 63.3644, 9.24354),
    "W": (29.0818, 1.72029, 15.4300, 9.2259, 14.4327, 0.321703, 5.11982, 57.0560, 9.8875),
    "Re": (28.7621, 1.67191, 15.7189, 9.09227, 14.5564, 0.3505, 5.44174, 52.0861, 10.472),
    "Os": (28.1894, 1.62903, 16.155, 8.97948, 14.9305, 0.382661, 5.67589, 48.1647, 11.0005),
    "Ir": (27.3049, 1.59279, 16.7296, 8.86553, 15.6115, 0.417916, 5.83377, 45.0011, 11.4722),
    "Pt": (27.0059, 1.5129, 17.7639, 8.8117, 15.7131, 0.4246, 5.7837, 38.6103, 11.6883),
    "Au": (16.8819, 0.4611, 18.5913, 8.6216, 25.5582, 1.4826, 5.8600, 36.3956, 12.0658),
    "Hg": (20.6809, 0.5450, 19.0417, 8.4484, 21.6575, 1.5729, 5.9676, 38.3246, 12.6089),
    "Tl": (27.5446, 0.65515, 19.1584, 8.70751, 15.538, 1.96347, 5.52593, 45.8149, 13.1746),
    "Pb": (31.0617, 0.6902, 13.0637, 2.3576, 18.4420, 8.6180, 5.9696, 47.2579, 13.4118),
    "Bi": (33.3689, 0.7040, 12.9510, 2.9238, 16.5877, 8.7937, 6.4692, 48.0093, 13.5782),
    "Th": (35.5645, 0.563359, 23.4219, 3.46204, 12.7473, 17.8309, 4.80703, 99.1722, 13.4314),
    "U": (36.0228, 0.5293, 23.4128, 3.3253, 14.9491, 16.0927, 4.1880, 100.613, 13.4007),
}

# Built-in approximate anomalous dispersion table (f', f'') at Cu Ka (1.5406 A),
# Co Ka (1.7890 A), and Mo Ka (0.7093 A). Note: these are approximate reference values
# (typical deviations of 0.3+ electrons for f' in 16+ elements at Cu Ka and 24+ at Co Ka,
# and larger deviations near absorption edges or heavy elements such as U at Mo Ka);
# for high-precision resonant/anomalous refinement, supply exact Cromer-Liberman / Brennan-Cowan tables.
#   element -> (fp_Cu, fpp_Cu, fp_Co, fpp_Co, fp_Mo, fpp_Mo)
_ANOMALOUS_DISPERSION_TABLE: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "H": (0.000, 0.000, 0.000, 0.000, 0.000, 0.000),
    "He": (0.000, 0.000, 0.000, 0.000, 0.000, 0.000),
    "Li": (0.001, 0.000, 0.001, 0.000, 0.000, 0.000),
    "Be": (0.002, 0.001, 0.003, 0.001, 0.000, 0.000),
    "B": (0.006, 0.003, 0.008, 0.004, 0.001, 0.001),
    "C": (0.018, 0.009, 0.024, 0.012, 0.003, 0.002),
    "N": (0.031, 0.018, 0.041, 0.024, 0.006, 0.003),
    "O": (0.049, 0.032, 0.064, 0.043, 0.011, 0.006),
    "F": (0.073, 0.053, 0.095, 0.072, 0.017, 0.010),
    "Ne": (0.104, 0.085, 0.135, 0.114, 0.025, 0.017),
    "Na": (0.135, 0.124, 0.175, 0.166, 0.036, 0.025),
    "Mg": (0.165, 0.179, 0.213, 0.239, 0.049, 0.036),
    "Al": (0.213, 0.246, 0.273, 0.328, 0.065, 0.051),
    "Si": (0.254, 0.330, 0.323, 0.440, 0.082, 0.070),
    "P": (0.296, 0.434, 0.371, 0.577, 0.102, 0.094),
    "S": (0.333, 0.557, 0.410, 0.738, 0.125, 0.123),
    "Cl": (0.364, 0.702, 0.436, 0.928, 0.148, 0.159),
    "Ar": (0.386, 0.870, 0.444, 1.148, 0.174, 0.200),
    "K": (0.391, 1.069, 0.422, 1.406, 0.201, 0.250),
    "Ca": (0.364, 1.294, 0.354, 1.696, 0.229, 0.306),
    "Sc": (0.299, 1.547, 0.223, 2.020, 0.256, 0.372),
    "Ti": (0.197, 1.807, 0.017, 2.349, 0.281, 0.446),
    "V": (0.044, 2.111, -0.299, 2.732, 0.304, 0.531),
    "Cr": (-0.164, 2.444, -0.785, 3.149, 0.321, 0.624),
    "Mn": (-0.530, 2.805, -1.703, 3.598, 0.337, 0.728),
    "Fe": (-1.134, 3.197, -3.374, 0.487, 0.346, 0.844),
    "Co": (-2.365, 3.614, -2.144, 0.562, 0.349, 0.972),
    "Ni": (-3.003, 0.509, -1.622, 0.646, 0.339, 1.112),
    "Cu": (-1.965, 0.589, -1.326, 0.742, 0.320, 1.265),
    "Zn": (-1.549, 0.678, -1.119, 0.850, 0.284, 1.431),
    "Ga": (-1.285, 0.777, -0.961, 0.970, 0.231, 1.608),
    "Ge": (-1.089, 0.886, -0.835, 1.102, 0.155, 1.800),
    "As": (-0.930, 1.005, -0.727, 1.247, 0.050, 2.006),
    "Se": (-0.795, 1.135, -0.633, 1.404, -0.093, 2.224),
    "Br": (-0.676, 1.277, -0.548, 1.576, -0.290, 2.460),
    "Kr": (-0.569, 1.430, -0.471, 1.760, -0.576, 2.708),
    "Rb": (-0.472, 1.595, -0.401, 1.960, -0.999, 2.971),
    "Sr": (-0.382, 1.773, -0.336, 2.174, -1.675, 3.249),
    "Y": (-0.299, 1.964, -0.277, 2.404, -2.961, 3.541),
    "Zr": (-0.223, 2.168, -0.224, 2.649, -2.973, 0.560),
    "Nb": (-0.152, 2.387, -0.177, 2.911, -2.073, 0.622),
    "Mo": (-0.088, 2.620, -0.136, 3.190, -1.683, 0.688),
    "Tc": (-0.030, 2.868, -0.104, 3.487, -1.425, 0.759),
    "Ru": (0.022, 3.132, -0.080, 3.802, -1.230, 0.836),
    "Rh": (0.068, 3.412, -0.066, 4.136, -1.074, 0.918),
    "Pd": (0.107, 3.709, -0.064, 4.489, -0.945, 1.007),
    "Ag": (0.137, 4.023, -0.077, 4.863, -0.835, 1.101),
    "Cd": (0.157, 4.355, -0.108, 5.257, -0.739, 1.202),
    "In": (0.165, 4.706, -0.161, 5.672, -0.654, 1.310),
    "Sn": (0.159, 5.075, -0.243, 6.109, -0.578, 1.425),
    "Sb": (0.136, 5.464, -0.362, 6.567, -0.510, 1.547),
    "Te": (0.092, 5.873, -0.529, 7.047, -0.448, 1.677),
    "I": (0.022, 6.303, -0.761, 7.549, -0.391, 1.815),
    "Xe": (-0.082, 6.753, -1.084, 8.074, -0.339, 1.961),
    "Cs": (-0.231, 7.224, -1.539, 8.619, -0.292, 2.116),
    "Ba": (-0.439, 7.717, -2.203, 9.185, -0.249, 2.280),
    "La": (-0.725, 8.232, -3.226, 9.770, -0.210, 2.452),
    "Ce": (-1.124, 8.769, -5.060, 10.371, -0.175, 2.634),
    "Pr": (-1.682, 9.327, -7.835, 14.300, -0.145, 2.826),
    "Nd": (-2.487, 9.905, -8.300, 12.000, -0.120, 3.028),
    "Pm": (-3.694, 10.502, -10.800, 9.000, -0.100, 3.241),
    "Sm": (-6.670, 13.380, -9.500, 9.500, -0.088, 3.465),
    "Eu": (-11.330, 11.240, -13.500, 3.800, -0.084, 3.700),
    "Gd": (-8.810, 11.987, -8.100, 4.000, -0.091, 3.947),
    "Tb": (-11.490, 8.950, -7.000, 4.300, -0.111, 4.206),
    "Dy": (-9.990, 9.610, -6.300, 4.550, -0.147, 4.477),
    "Ho": (-14.920, 3.700, -5.800, 4.820, -0.203, 4.761),
    "Er": (-8.480, 3.920, -5.450, 5.100, -0.285, 5.058),
    "Tm": (-7.370, 4.140, -5.150, 5.400, -0.399, 5.368),
    "Yb": (-6.730, 4.380, -4.900, 5.710, -0.556, 5.691),
    "Lu": (-6.280, 4.620, -4.700, 6.040, -0.768, 6.028),
    "Hf": (-5.920, 4.880, -4.550, 6.390, -0.820, 6.380),
    "Ta": (-5.620, 5.140, -4.420, 6.750, -0.900, 6.740),
    "W": (-5.190, 5.570, -4.320, 7.130, -1.000, 7.120),
    "Re": (-5.110, 5.710, -4.240, 7.530, -1.110, 7.510),
    "Os": (-4.890, 6.020, -4.180, 7.950, -1.220, 7.910),
    "Ir": (-4.680, 6.340, -4.130, 8.390, -1.340, 8.070),
    "Pt": (-4.487, 6.922, -4.100, 8.850, -1.600, 8.410),
    "Au": (-4.270, 7.290, -4.080, 9.330, -1.910, 8.760),
    "Hg": (-4.150, 7.680, -4.080, 9.830, -2.280, 9.130),
    "Tl": (-4.050, 8.080, -4.090, 10.360, -2.760, 9.520),
    "Pb": (-3.948, 8.501, -4.120, 10.910, -3.394, 10.111),
    "Bi": (-3.990, 8.930, -4.180, 11.490, -4.110, 10.220),
    "Th": (-4.550, 12.230, -5.050, 15.800, -4.462, 9.644),
    "U": (-4.160, 13.400, -5.500, 17.300, -4.539, 10.594),
}


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _check_positive_finite(val: float, name: str) -> float:
    f = _check_finite(val, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be strictly positive finite, got {val!r}.")
    return f


def atomic_scattering_factor_f0(
    element: str,
    sin_theta_over_lambda: float | np.ndarray,
) -> float | np.ndarray:
    """
    Evaluate neutral-atom X-ray form factor `f_0(s)` (`s = sin(theta) / lambda` [A^-1]) using
    International Tables for Crystallography Vol. C (Table 6.1.1.4) Cromer-Mann coefficients
    across `Z = 1..83` (`H` through `Bi`) plus `Th` and `U`.
    """
    el = _strip_element_symbol(element)
    s_arr = np.asarray(sin_theta_over_lambda, dtype=np.float64)
    s2 = s_arr * s_arr
    if el not in _CROMER_MANN_TABLE:
        raise ValueError(f"Unsupported element symbol {element!r} for Cromer-Mann X-ray form factor.")
    a1, b1, a2, b2, a3, b3, a4, b4, c = _CROMER_MANN_TABLE[el]
    val = (
        c
        + a1 * np.exp(-b1 * s2)
        + a2 * np.exp(-b2 * s2)
        + a3 * np.exp(-b3 * s2)
        + a4 * np.exp(-b4 * s2)
    )
    return float(val) if np.ndim(sin_theta_over_lambda) == 0 else val


def anomalous_scattering_factor_fp_fpp(
    element: str,
    wavelength_angstrom: float = WAVELENGTH_CU_KA1_A,
) -> Tuple[float, float]:
    """
    Return the built-in approximate complex anomalous X-ray dispersion correction `(f', f'')`
    [electrons] for `element` at `wavelength_angstrom` at Cu Ka (1.5406 A), Co Ka (1.7890 A),
    and Mo Ka (0.7093 A). Note that this embedded table is approximate (f' can differ from
    exact Cromer-Liberman / International Tables Vol. C Table 4.2.6.8 values by >= 0.3 electrons
    for ~16-24 elements and more near absorption edges / heavy actinides). Raises `ValueError`
    for untabulated wavelengths rather than returning an uncalibrated approximation.
    """
    el = _strip_element_symbol(element)
    lam = _check_positive_finite(wavelength_angstrom, "wavelength_angstrom")
    if el not in _ANOMALOUS_DISPERSION_TABLE:
        raise ValueError(f"Unsupported element symbol {element!r} for anomalous X-ray dispersion.")
    fp_cu, fpp_cu, fp_co, fpp_co, fp_mo, fpp_mo = _ANOMALOUS_DISPERSION_TABLE[el]
    if abs(lam - WAVELENGTH_CU_KA1_A) <= 0.015:
        return float(fp_cu), float(fpp_cu)
    if abs(lam - WAVELENGTH_CO_KA1_A) <= 0.015:
        return float(fp_co), float(fpp_co)
    if abs(lam - WAVELENGTH_MO_KA1_A) <= 0.015:
        return float(fp_mo), float(fpp_mo)
    raise ValueError(
        f"Anomalous dispersion (f', f'') is only tabulated for Cu Ka ({WAVELENGTH_CU_KA1_A} A), "
        f"Co Ka ({WAVELENGTH_CO_KA1_A} A), and Mo Ka ({WAVELENGTH_MO_KA1_A} A); "
        f"got wavelength_angstrom={lam:.4f} A. Pass include_anomalous_dispersion=False in "
        f"simulate_powder_xrd for untabulated synchrotron wavelengths."
    )


@dataclass(frozen=True)
class XRDReflection:
    """One grouped powder Bragg reflection."""

    hkl: Tuple[int, int, int]
    multiplicity: int
    d_spacing_angstrom: float
    two_theta_deg: float
    structure_factor_sq_sum: float
    absolute_intensity_per_vol2: float
    relative_intensity_100: float
    ka2_two_theta_deg: Optional[float] = None
    in_window_lines: str = "ka1"


@dataclass(frozen=True)
class PowderXRDPattern:
    """Complete simulated powder X-ray diffraction pattern with supercell-invariant absolute scale."""

    formula: str
    wavelength_angstrom: float
    cell_volume_angstrom3: float
    theoretical_density_g_per_cm3: float
    reflections: Tuple[XRDReflection, ...]
    two_theta_grid_deg: np.ndarray
    absolute_profile_intensity: np.ndarray
    normalized_profile_intensity: np.ndarray
    include_ka2_doublet: bool = False
    ka2_wavelength_angstrom: float = WAVELENGTH_CU_KA2_A
    ka2_ratio: float = 0.5
    u_caglioti: float = 0.01
    v_caglioti: float = -0.005
    w_caglioti: float = 0.015
    pseudo_voigt_eta: float = 0.5
    crystallite_size_nm: Optional[float] = None
    _profile_reflections: Tuple[XRDReflection, ...] = ()


def _render_pattern_profile_on_grid(
    tt_grid: np.ndarray,
    reflections: Sequence[XRDReflection],
    cell_volume_angstrom3: float,
    wavelength_angstrom: float,
    *,
    lattice_scale_eta: float = 1.0,
    width_scale: float = 1.0,
    include_ka2_doublet: bool = False,
    ka2_wavelength_angstrom: float = WAVELENGTH_CU_KA2_A,
    ka2_ratio: float = 0.5,
    u_caglioti: float = 0.01,
    v_caglioti: float = -0.005,
    w_caglioti: float = 0.015,
    pseudo_voigt_eta: float = 0.5,
    crystallite_size_nm: Optional[float] = None,
) -> np.ndarray:
    """Render supercell-invariant absolute profile on an arbitrary `tt_grid` (uniform, gapped, or non-ascending)."""
    tt_arr = np.asarray(tt_grid, dtype=np.float64).reshape(-1)
    n_grid = int(tt_arr.size)
    if n_grid == 0:
        return np.zeros(0, dtype=np.float64)
    tt_min = float(np.min(tt_arr))
    tt_max = float(np.max(tt_arr))
    is_ascending = n_grid <= 1 or bool(np.all(np.diff(tt_arr) >= 0.0))
    profile = np.zeros(n_grid, dtype=np.float64)
    v_scaled = cell_volume_angstrom3 * (lattice_scale_eta ** 3)
    v2 = v_scaled * v_scaled
    w_sc = max(1.0e-3, float(width_scale))

    def _add_peak(tt0_deg: float, area: float, lam_use: float) -> None:
        if area <= 0.0:
            return
        th = math.radians(0.5 * tt0_deg)
        tan_th = math.tan(th)
        fwhm2 = max(1.0e-6, u_caglioti * tan_th * tan_th + v_caglioti * tan_th + w_caglioti)
        fwhm = math.sqrt(fwhm2) * w_sc
        if crystallite_size_nm is not None:
            l_a = float(crystallite_size_nm) * 10.0
            beta_sch = math.degrees(0.9 * lam_use / (l_a * max(1.0e-6, math.cos(th))))
            fwhm = math.sqrt(fwhm * fwhm + beta_sch * beta_sch)
        win = 15.0 * fwhm
        if tt0_deg + win < tt_min or tt0_deg - win > tt_max:
            return
        sig = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        gam = 0.5 * fwhm
        if is_ascending:
            i0 = int(np.searchsorted(tt_arr, tt0_deg - win, side="left"))
            i1 = int(np.searchsorted(tt_arr, tt0_deg + win, side="right"))
            if i1 <= i0:
                return
            dx = tt_arr[i0:i1] - tt0_deg
            gauss = (1.0 / (sig * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * (dx / sig) ** 2)
            lorentz = (gam / math.pi) / (dx * dx + gam * gam)
            profile[i0:i1] += area * (pseudo_voigt_eta * lorentz + (1.0 - pseudo_voigt_eta) * gauss)
        else:
            idx = np.flatnonzero(np.abs(tt_arr - tt0_deg) <= win)
            if idx.size == 0:
                return
            dx = tt_arr[idx] - tt0_deg
            gauss = (1.0 / (sig * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * (dx / sig) ** 2)
            lorentz = (gam / math.pi) / (dx * dx + gam * gam)
            profile[idx] += area * (pseudo_voigt_eta * lorentz + (1.0 - pseudo_voigt_eta) * gauss)

    w_ka1 = 1.0 / (1.0 + ka2_ratio) if include_ka2_doublet else 1.0
    w_ka2 = ka2_ratio / (1.0 + ka2_ratio)
    for refl in reflections:
        d_g = refl.d_spacing_angstrom * lattice_scale_eta
        f2_sum = refl.structure_factor_sq_sum
        sin_th = wavelength_angstrom / (2.0 * d_g)
        if 0.0 < sin_th < 1.0:
            th = math.asin(sin_th)
            tt_deg = math.degrees(2.0 * th)
            lp = (1.0 + math.cos(2.0 * th) ** 2) / (sin_th * sin_th * math.cos(th))
            _add_peak(tt_deg, (f2_sum / v2) * lp * w_ka1, wavelength_angstrom)
        if include_ka2_doublet:
            sin_th2 = ka2_wavelength_angstrom / (2.0 * d_g)
            if 0.0 < sin_th2 < 1.0:
                th2 = math.asin(sin_th2)
                tt2_deg = math.degrees(2.0 * th2)
                lp2 = (1.0 + math.cos(2.0 * th2) ** 2) / (sin_th2 * sin_th2 * math.cos(th2))
                _add_peak(tt2_deg, (f2_sum / v2) * lp2 * w_ka2, ka2_wavelength_angstrom)
    return profile


def _resolve_ka2_wavelength(wavelength_angstrom: float, ka2_wavelength_angstrom: Optional[float]) -> float:
    if ka2_wavelength_angstrom is not None:
        return _check_positive_finite(ka2_wavelength_angstrom, "ka2_wavelength_angstrom")
    for ka1, ka2 in (
        (WAVELENGTH_CU_KA1_A, WAVELENGTH_CU_KA2_A),
        (WAVELENGTH_MO_KA1_A, WAVELENGTH_MO_KA2_A),
        (WAVELENGTH_CO_KA1_A, WAVELENGTH_CO_KA2_A),
    ):
        if abs(wavelength_angstrom - ka1) <= 0.005:
            return ka2
    raise ValueError(
        f"include_ka2_doublet=True requires explicit ka2_wavelength_angstrom for custom "
        f"wavelength_angstrom={wavelength_angstrom} A (built-in Ka2 pairs exist for Cu, Mo, and Co)."
    )


def simulate_powder_xrd(
    structure: CrystalStructure,
    *,
    two_theta_min_deg: float = 5.0,
    two_theta_max_deg: float = 90.0,
    step_deg: float = 0.02,
    wavelength_angstrom: float = WAVELENGTH_CU_KA1_A,
    include_ka2_doublet: bool = False,
    ka2_wavelength_angstrom: Optional[float] = None,
    ka2_ratio: float = 0.5,
    include_anomalous_dispersion: bool = True,
    u_caglioti: float = 0.01,
    v_caglioti: float = -0.005,
    w_caglioti: float = 0.015,
    pseudo_voigt_eta: float = 0.5,
    b_iso_angstrom2: float = 0.5,
    crystallite_size_nm: Optional[float] = None,
) -> PowderXRDPattern:
    """
    Simulate an exact supercell-invariant Bragg-Brentano powder X-ray diffraction pattern from
    `CrystalStructure`, with full Cromer-Mann form factors, Cromer-Liberman anomalous dispersion
    `f'(lambda) + i f''(lambda)`, Debye-Waller `B_iso`, unpolarized Lorentz-polarization `LP(theta)`,
    Caglioti + Scherrer Pseudo-Voigt peak profiles, and optional Ka1/Ka2 doublet.
    """
    tt_min = _check_positive_finite(two_theta_min_deg, "two_theta_min_deg")
    tt_max = _check_positive_finite(two_theta_max_deg, "two_theta_max_deg")
    if tt_max <= tt_min or tt_max >= 179.9:
        raise ValueError(f"Invalid two_theta range [{tt_min}, {tt_max}] deg.")
    step = _check_positive_finite(step_deg, "step_deg")
    lam = _check_positive_finite(wavelength_angstrom, "wavelength_angstrom")
    ka2_lam = _resolve_ka2_wavelength(lam, ka2_wavelength_angstrom) if include_ka2_doublet else (
        _check_positive_finite(ka2_wavelength_angstrom, "ka2_wavelength_angstrom")
        if ka2_wavelength_angstrom is not None
        else WAVELENGTH_CU_KA2_A
    )
    eta = _check_finite(pseudo_voigt_eta, "pseudo_voigt_eta")
    if not (0.0 <= eta <= 1.0):
        raise ValueError("pseudo_voigt_eta must lie in [0, 1].")
    b_iso = _check_finite(b_iso_angstrom2, "b_iso_angstrom2")
    if b_iso < 0.0:
        raise ValueError("b_iso_angstrom2 must be non-negative.")
    if crystallite_size_nm is not None:
        _check_positive_finite(crystallite_size_nm, "crystallite_size_nm")

    c_mat = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    v_cell = abs(float(np.linalg.det(c_mat)))
    if v_cell <= 1.0e-9:
        raise ValueError("CrystalStructure has zero or singular cell volume.")

    # Reciprocal lattice row matrix B = 2 pi (C^{-1})^T => G_hkl = h @ B
    # Pad reflection enumeration by 15 * FWHM (at least +-3 deg) so broad crystallite tails stay window-invariant (V19-5).
    b_mat = 2.0 * math.pi * np.linalg.inv(c_mat).T

    def _fwhm_deg(tt_val: float) -> float:
        t_v = math.tan(math.radians(0.5 * tt_val))
        f2 = max(1.0e-6, u_caglioti * t_v * t_v + v_caglioti * t_v + w_caglioti)
        s_v = (
            0.0
            if crystallite_size_nm is None
            else math.degrees(0.9 * lam / (10.0 * float(crystallite_size_nm) * math.cos(math.radians(0.5 * tt_val))))
        )
        return math.sqrt(f2 + s_v * s_v)

    tt_min_pad = float(
        next(
            (x for x in np.arange(max(0.5, tt_min - 3.0), 0.5, -0.5) if float(x) + 15.0 * _fwhm_deg(float(x)) < tt_min),
            0.5,
        )
    )
    # Size broadening grows as 1/cos(theta): lines near back-scattering reach the window although nearer ones do not.
    tt_max_pad = max(
        [min(179.5, tt_max + 3.0)]
        + [float(x) for x in np.arange(tt_max + 3.0, 179.75, 0.25) if float(x) - 15.0 * _fwhm_deg(float(x)) <= tt_max]
    )
    lam_min = min(lam, ka2_lam) if include_ka2_doublet else lam
    lam_max = max(lam, ka2_lam) if include_ka2_doublet else lam
    g_max = (4.0 * math.pi / lam_min) * math.sin(math.radians(0.5 * tt_max_pad))
    g_min = (4.0 * math.pi / lam_max) * math.sin(math.radians(0.5 * tt_min_pad))

    b_inv = np.linalg.inv(b_mat)
    h_bounds = [int(math.ceil(g_max * float(np.linalg.norm(b_inv[:, k])))) + 1 for k in range(3)]
    h_grid = np.arange(-h_bounds[0], h_bounds[0] + 1, dtype=np.int64)
    k_grid = np.arange(-h_bounds[1], h_bounds[1] + 1, dtype=np.int64)
    l_grid = np.arange(-h_bounds[2], h_bounds[2] + 1, dtype=np.int64)
    hh, kk, ll = np.meshgrid(h_grid, k_grid, l_grid, indexing="ij")
    hkl_all = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()])
    g_vecs = hkl_all.astype(np.float64) @ b_mat
    g_norms = np.linalg.norm(g_vecs, axis=1)
    mask = (g_norms >= max(1.0e-8, g_min * 0.999)) & (g_norms <= g_max * 1.001)
    hkl_sel = hkl_all[mask]
    g_sel = g_norms[mask]

    frac_coords = np.array([s.frac_coords for s in structure.sites], dtype=np.float64)
    elements = [_strip_element_symbol(s.element) for s in structure.sites]
    unique_els = sorted(set(elements))
    missing_mass = [el for el in unique_els if el not in _STANDARD_ATOMIC_MASS_AMU]
    if missing_mass:
        raise ValueError(
            f"Unsupported element(s) {missing_mass!r} for PXRD theoretical density: missing standard atomic mass."
        )
    mass_cell_amu = sum(_STANDARD_ATOMIC_MASS_AMU[el] for el in elements)
    density_g_cm3 = float(mass_cell_amu / (NA_PER_MOL * v_cell * 1.0e-24))

    s_sel = g_sel / (4.0 * math.pi)
    d_sel = (2.0 * math.pi) / g_sel
    dw_sel = np.exp(-b_iso * (s_sel * s_sel))

    f_by_el: Dict[str, np.ndarray] = {}
    warned_untabulated_anomalous = False
    for el in unique_els:
        f0 = np.asarray(atomic_scattering_factor_f0(el, s_sel), dtype=np.float64)
        if include_anomalous_dispersion:
            try:
                fp, fpp = anomalous_scattering_factor_fp_fpp(el, lam)
                f_by_el[el] = (f0 + fp) + 1.0j * fpp
            except ValueError:
                if not warned_untabulated_anomalous:
                    warnings.warn(
                        f"Anomalous dispersion (f', f'') is not tabulated for wavelength_angstrom={lam:.4f} A; "
                        f"falling back to f0 only. Pass include_anomalous_dispersion=False to silence.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    warned_untabulated_anomalous = True
                f_by_el[el] = f0.astype(np.complex128)
        else:
            f_by_el[el] = f0.astype(np.complex128)

    f_hkl = np.zeros(hkl_sel.shape[0], dtype=np.complex128)
    for j, el in enumerate(elements):
        phase = 2.0 * math.pi * (hkl_sel @ frac_coords[j])
        f_hkl += (f_by_el[el] * dw_sel) * np.exp(1.0j * phase)
    f2_sel = np.real(f_hkl * np.conj(f_hkl))

    order = np.argsort(-d_sel)
    groups: List[Tuple[Tuple[int, int, int], int, float, float]] = []
    for idx in order:
        f2 = float(f2_sel[idx])
        if f2 <= 1.0e-10:
            continue
        d_i = float(d_sel[idx])
        hkl_i = (int(hkl_sel[idx, 0]), int(hkl_sel[idx, 1]), int(hkl_sel[idx, 2]))
        if groups and abs(groups[-1][2] - d_i) <= 1.0e-5 * max(1.0, d_i):
            rep_hkl, mult, d_rep, f2_sum = groups[-1]
            if (hkl_i[0] >= 0 and hkl_i[1] >= 0 and hkl_i[2] >= 0) and not (
                rep_hkl[0] >= 0 and rep_hkl[1] >= 0 and rep_hkl[2] >= 0
            ):
                rep_hkl = hkl_i
            groups[-1] = (rep_hkl, mult + 1, d_rep, f2_sum + f2)
        else:
            groups.append((hkl_i, 1, d_i, f2))

    n_grid = int(round((tt_max - tt_min) / step)) + 1
    tt_grid = np.linspace(tt_min, tt_max, n_grid, dtype=np.float64)

    refl_raw: List[Tuple[Tuple[int, int, int], int, float, float, float, float, Optional[float], str]] = []
    prof_refl_raw: List[Tuple[Tuple[int, int, int], int, float, float, float, float, Optional[float], str]] = []
    v2 = v_cell * v_cell
    for hkl_g, mult_g, d_g, f2_sum in groups:
        sin_th = lam / (2.0 * d_g)
        in_win_ka1 = False
        in_win_ka2 = False
        in_pad = False
        tt_deg = math.nan
        tt2_deg_opt: Optional[float] = None
        i_abs = 0.0
        if 0.0 < sin_th < 1.0:
            th = math.asin(sin_th)
            tt_deg = math.degrees(2.0 * th)
            lp = (1.0 + math.cos(2.0 * th) ** 2) / (sin_th * sin_th * math.cos(th))
            i_abs = (f2_sum / v2) * lp
            if tt_min <= tt_deg <= tt_max:
                in_win_ka1 = True
            if tt_min_pad <= tt_deg <= tt_max_pad:
                in_pad = True
        if include_ka2_doublet:
            sin_th2 = ka2_lam / (2.0 * d_g)
            if 0.0 < sin_th2 < 1.0:
                th2 = math.asin(sin_th2)
                tt2_deg = math.degrees(2.0 * th2)
                tt2_deg_opt = tt2_deg
                if tt_min <= tt2_deg <= tt_max:
                    in_win_ka2 = True
                if tt_min_pad <= tt2_deg <= tt_max_pad:
                    in_pad = True
                if not math.isfinite(tt_deg):
                    tt_deg = tt2_deg
                    lp2 = (1.0 + math.cos(2.0 * th2) ** 2) / (sin_th2 * sin_th2 * math.cos(th2))
                    i_abs = (f2_sum / v2) * lp2
        in_win = in_win_ka1 or in_win_ka2
        win_tag = "ka1+ka2" if (in_win_ka1 and in_win_ka2) else ("ka2_only" if (in_win_ka2 and not in_win_ka1) else "ka1")
        if in_pad and math.isfinite(tt_deg):
            prof_refl_raw.append((hkl_g, mult_g, d_g, tt_deg, f2_sum, i_abs, tt2_deg_opt, win_tag))
        if in_win and math.isfinite(tt_deg):
            refl_raw.append((hkl_g, mult_g, d_g, tt_deg, f2_sum, i_abs, tt2_deg_opt, win_tag))

    max_i = max((r[5] for r in refl_raw), default=1.0)
    reflections = tuple(
        XRDReflection(
            hkl=r[0],
            multiplicity=r[1],
            d_spacing_angstrom=r[2],
            two_theta_deg=r[3],
            structure_factor_sq_sum=r[4],
            absolute_intensity_per_vol2=r[5],
            relative_intensity_100=100.0 * r[5] / max(1.0e-300, max_i),
            ka2_two_theta_deg=r[6],
            in_window_lines=r[7],
        )
        for r in refl_raw
    )
    max_i_prof = max((r[5] for r in prof_refl_raw), default=1.0)
    profile_reflections = tuple(
        XRDReflection(
            hkl=r[0],
            multiplicity=r[1],
            d_spacing_angstrom=r[2],
            two_theta_deg=r[3],
            structure_factor_sq_sum=r[4],
            absolute_intensity_per_vol2=r[5],
            relative_intensity_100=100.0 * r[5] / max(1.0e-300, max_i_prof),
            ka2_two_theta_deg=r[6],
            in_window_lines=r[7],
        )
        for r in prof_refl_raw
    )

    profile_abs = _render_pattern_profile_on_grid(
        tt_grid,
        profile_reflections,
        v_cell,
        lam,
        lattice_scale_eta=1.0,
        include_ka2_doublet=include_ka2_doublet,
        ka2_wavelength_angstrom=ka2_lam,
        ka2_ratio=ka2_ratio,
        u_caglioti=u_caglioti,
        v_caglioti=v_caglioti,
        w_caglioti=w_caglioti,
        pseudo_voigt_eta=eta,
        crystallite_size_nm=crystallite_size_nm,
    )
    prof_max = float(np.max(profile_abs)) if profile_abs.size else 1.0
    profile_norm = (100.0 * profile_abs / prof_max) if prof_max > 0.0 else profile_abs.copy()

    return PowderXRDPattern(
        formula=str(structure.formula),
        wavelength_angstrom=lam,
        cell_volume_angstrom3=v_cell,
        theoretical_density_g_per_cm3=density_g_cm3,
        reflections=reflections,
        two_theta_grid_deg=tt_grid,
        absolute_profile_intensity=profile_abs,
        normalized_profile_intensity=profile_norm,
        include_ka2_doublet=include_ka2_doublet,
        ka2_wavelength_angstrom=ka2_lam,
        ka2_ratio=ka2_ratio,
        u_caglioti=u_caglioti,
        v_caglioti=v_caglioti,
        w_caglioti=w_caglioti,
        pseudo_voigt_eta=eta,
        crystallite_size_nm=crystallite_size_nm,
        _profile_reflections=profile_reflections,
    )


def _solve_nnls(a_mat: np.ndarray, b_vec: np.ndarray, *, max_iter: int = 200) -> np.ndarray:
    """Lawson-Hanson active-set non-negative least squares `min_{x >= 0} ||A x - b||_2` in pure NumPy."""
    _m, n = a_mat.shape
    x = np.zeros(n, dtype=np.float64)
    passive = np.zeros(n, dtype=bool)
    ata = a_mat.T @ a_mat
    atb = a_mat.T @ b_vec

    for _ in range(max_iter):
        w = atb - ata @ x
        w[passive] = -math.inf
        idx = int(np.argmax(w))
        if w[idx] <= 1.0e-12 * max(1.0, float(np.max(np.abs(atb)))):
            break
        passive[idx] = True
        while True:
            p_idx = np.where(passive)[0]
            s_p, _, _, _ = np.linalg.lstsq(a_mat[:, p_idx], b_vec, rcond=1.0e-12)
            s = np.zeros(n, dtype=np.float64)
            s[p_idx] = s_p
            if np.all(s[p_idx] > 0.0):
                x = s
                break
            neg = p_idx[s_p <= 0.0]
            alpha = float(np.min(x[neg] / np.maximum(1.0e-300, x[neg] - s[neg])))
            x = x + alpha * (s - x)
            passive[x <= 1.0e-14] = False
            x[~passive] = 0.0
    return np.maximum(0.0, x)


@dataclass(frozen=True)
class PhaseUnmixingResult:
    """Quantitative multi-phase PXRD weight-fraction (`wt%`) and volume-fraction unmixing result."""

    phase_names: Tuple[str, ...]
    volume_fractions: Dict[str, float]
    weight_fractions: Dict[str, float]
    scale_factors: Dict[str, float]
    r_wp: float
    fitted_intensity: np.ndarray
    refined_lattice_scales: Dict[str, float] = field(default_factory=dict)
    refined_width_scale: float = 1.0
    is_identifiable: bool = True
    condition_number: float = 1.0
    volume_fraction_errors: Dict[str, float] = field(default_factory=dict)
    weight_fraction_errors: Dict[str, float] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()


def unmix_multiphase_xrd_weights(
    two_theta_deg: Sequence[float] | np.ndarray,
    observed_intensity: Sequence[float] | np.ndarray,
    reference_patterns: Sequence[PowderXRDPattern],
    *,
    phase_names: Optional[Sequence[str]] = None,
    fit_linear_background: bool = True,
    refine_lattice_strain: bool = True,
    max_lattice_strain: float = 0.015,
    refine_peak_width: bool = True,
    intensity_sigma: Optional[Sequence[float] | np.ndarray] = None,
) -> PhaseUnmixingResult:
    """
    Quantitatively unmix an observed multi-phase PXRD profile into phase volume fractions and
    weight fractions (`wt%`) using supercell-invariant absolute unit-volume reference profiles
    and theoretical densities (`w_a = s_a * rho_a / sum_b s_b * rho_b`).

    Notes:
    - Weight fractions are normalized to 100% across the listed `reference_patterns` (amorphous
      content or unlisted crystalline phases are not accounted for).
    - When `refine_peak_width=True` (default), optimizes a global instrumental/microstructural
      FWHM scale factor so broader or sharper sample peaks do not spuriously leak intensity into
      nearby secondary phases.
    - When `refine_lattice_strain=True` (default), optimizes per-phase isotropic unit-cell scale
      factors `eta_p in [1 - max_lattice_strain, 1 + max_lattice_strain]` in a permutation-
      invariant canonical phase order.
    - `intensity_sigma` specifies the standard deviation of each observed intensity point (e.g.
      `sqrt(expected_counts)` for counting data). When provided, unmixing performs weighted least
      squares and `r_wp` is the weighted profile R-factor; otherwise, the fit is unweighted and
      pointwise noise is estimated from the residuals.
    """
    if not reference_patterns:
        raise ValueError("reference_patterns must be non-empty.")
    tt = np.asarray(two_theta_deg, dtype=np.float64).reshape(-1)
    y_obs = np.asarray(observed_intensity, dtype=np.float64).reshape(-1)
    if tt.size != y_obs.size or tt.size < 4:
        raise ValueError("two_theta_deg and observed_intensity must match with length >= 4.")
    sig_obs: Optional[np.ndarray] = None
    if intensity_sigma is not None:
        sig_obs = np.asarray(intensity_sigma, dtype=np.float64).reshape(-1)
        if sig_obs.size != tt.size or not np.all(np.isfinite(sig_obs)) or np.any(sig_obs <= 0.0):
            raise ValueError("intensity_sigma must be a finite strictly positive array matching two_theta_deg length.")
    # Weighted least squares when pointwise sigma is given: scale rows by sig_0 / sig_obs so scaled residuals
    # have uniform standard deviation sig_0 and squared residual differences equal chi^2 differences.
    row_w: Optional[np.ndarray] = None
    if sig_obs is not None:
        sig_0 = float(np.exp(np.mean(np.log(sig_obs))))
        row_w = sig_0 / sig_obs
        y_obs = y_obs * row_w
        sig_obs = np.full(tt.size, sig_0)

    n_ph = len(reference_patterns)
    orig_names = tuple(phase_names) if phase_names is not None else tuple(
        p.formula if p.formula else f"phase_{i}" for i, p in enumerate(reference_patterns)
    )
    if len(orig_names) != n_ph or len(set(orig_names)) != n_ph:
        raise ValueError("phase_names must have unique names matching reference_patterns length.")

    # Canonical internal ordering guarantees exact permutation invariance
    canon_order = sorted(
        range(n_ph),
        key=lambda i: (
            round(float(reference_patterns[i].cell_volume_angstrom3), 6),
            round(float(reference_patterns[i].theoretical_density_g_per_cm3), 6),
            str(reference_patterns[i].formula),
            orig_names[i],
        ),
    )
    pats = [reference_patterns[i] for i in canon_order]
    names = tuple(orig_names[i] for i in canon_order)

    if fit_linear_background:
        t_norm = (tt - float(np.mean(tt))) / max(1.0, float(np.max(tt) - np.min(tt)))
        bg_mat = np.column_stack([np.ones_like(tt), t_norm])
        if row_w is not None:
            bg_mat = bg_mat * row_w[:, None]
        q_bg, _ = np.linalg.qr(bg_mat)
        y_proj = y_obs - q_bg @ (q_bg.T @ y_obs)
    else:
        bg_mat = None
        q_bg = None
        y_proj = y_obs

    def _col_for(pat: PowderXRDPattern, eta_p: float, w_scale: float = 1.0) -> np.ndarray:
        col = _profile_for(pat, eta_p, w_scale)
        return col if row_w is None else col * row_w

    def _profile_for(pat: PowderXRDPattern, eta_p: float, w_scale: float) -> np.ndarray:
        use_refls = pat._profile_reflections if pat._profile_reflections else pat.reflections
        if use_refls:
            return _render_pattern_profile_on_grid(
                tt,
                use_refls,
                pat.cell_volume_angstrom3,
                pat.wavelength_angstrom,
                lattice_scale_eta=eta_p,
                width_scale=w_scale,
                include_ka2_doublet=pat.include_ka2_doublet,
                ka2_wavelength_angstrom=pat.ka2_wavelength_angstrom,
                ka2_ratio=pat.ka2_ratio,
                u_caglioti=pat.u_caglioti,
                v_caglioti=pat.v_caglioti,
                w_caglioti=pat.w_caglioti,
                pseudo_voigt_eta=pat.pseudo_voigt_eta,
                crystallite_size_nm=pat.crystallite_size_nm,
            )
        # Fallback Bragg warp if a custom pattern has no reflections list
        if abs(eta_p - 1.0) <= 1.0e-12:
            return np.interp(tt, pat.two_theta_grid_deg, pat.absolute_profile_intensity, left=0.0, right=0.0)
        tt_ref = np.degrees(2.0 * np.arcsin(np.clip(eta_p * np.sin(np.radians(0.5 * tt)), 0.0, 0.999999)))
        return np.interp(tt_ref, pat.two_theta_grid_deg, pat.absolute_profile_intensity, left=0.0, right=0.0) / (
            eta_p ** 6
        )

    def _fit_from_cols(
        cols_list: Sequence[np.ndarray], tie: Optional[Tuple[int, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Non-negative scales; `tie=(i, f)` holds the volume fraction of phase `i` at `f < 1`."""
        if tie is not None:
            i_t, r_t = tie[0], tie[1] / (1.0 - tie[1])
            rest = [j for j in range(n_ph) if j != i_t]
            sc_r, yf_r, r_r = _fit_from_cols([cols_list[j] + r_t * cols_list[i_t] for j in rest])
            sc_t = np.zeros(n_ph, dtype=np.float64)
            sc_t[rest] = sc_r
            sc_t[i_t] = r_t * float(np.sum(sc_r))
            return sc_t, yf_r, r_r
        a_ph = np.column_stack(cols_list)
        if fit_linear_background:
            assert q_bg is not None and bg_mat is not None
            a_proj = a_ph - q_bg @ (q_bg.T @ a_ph)
            sc = _solve_nnls(a_proj, y_proj)
            bg_c, _, _, _ = np.linalg.lstsq(bg_mat, y_obs - a_ph @ sc, rcond=1.0e-12)
            yf = a_ph @ sc + bg_mat @ bg_c
        else:
            sc = _solve_nnls(a_ph, y_obs)
            yf = a_ph @ sc
        res_norm = float(np.linalg.norm(y_obs - yf))
        return sc, yf, res_norm

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    y_norm = max(1.0, float(np.linalg.norm(y_obs)))

    def _optimize_width(etas_cur: Sequence[float], w_init: float) -> Tuple[float, List[np.ndarray], np.ndarray, np.ndarray, float]:
        w_grid = np.array([0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 1.6, 1.9, 2.3, 2.8, 3.5], dtype=np.float64)
        best_w = w_init
        best_cols = [_col_for(pats[i], etas_cur[i], best_w) for i in range(n_ph)]
        best_sc, best_yf, best_r = _fit_from_cols(best_cols)
        for w_try in w_grid:
            c_try = [_col_for(pats[i], etas_cur[i], float(w_try)) for i in range(n_ph)]
            sc_try, yf_try, r_try = _fit_from_cols(c_try)
            if r_try < best_r - 1.0e-14:
                best_w, best_cols, best_sc, best_yf, best_r = float(w_try), c_try, sc_try, yf_try, r_try
        lo_w = max(0.35, best_w * 0.75)
        hi_w = min(4.5, best_w * 1.35)
        x1 = hi_w - inv_phi * (hi_w - lo_w)
        x2 = lo_w + inv_phi * (hi_w - lo_w)
        c1 = [_col_for(pats[i], etas_cur[i], x1) for i in range(n_ph)]
        sc1, yf1, f1 = _fit_from_cols(c1)
        c2 = [_col_for(pats[i], etas_cur[i], x2) for i in range(n_ph)]
        sc2, yf2, f2 = _fit_from_cols(c2)
        for _ in range(16):
            if f1 < f2:
                hi_w, x2, f2, c2, sc2, yf2 = x2, x1, f1, c1, sc1, yf1
                x1 = hi_w - inv_phi * (hi_w - lo_w)
                c1 = [_col_for(pats[i], etas_cur[i], x1) for i in range(n_ph)]
                sc1, yf1, f1 = _fit_from_cols(c1)
            else:
                lo_w, x1, f1, c1, sc1, yf1 = x1, x2, f2, c2, sc2, yf2
                x2 = lo_w + inv_phi * (hi_w - lo_w)
                c2 = [_col_for(pats[i], etas_cur[i], x2) for i in range(n_ph)]
                sc2, yf2, f2 = _fit_from_cols(c2)
        if f1 < best_r:
            best_w, best_cols, best_sc, best_yf, best_r = x1, c1, sc1, yf1, f1
        if f2 < best_r:
            best_w, best_cols, best_sc, best_yf, best_r = x2, c2, sc2, yf2, f2
        return best_w, best_cols, best_sc, best_yf, best_r

    etas = [1.0 for _ in range(n_ph)]
    width_scale = 1.0
    cols = [_col_for(pats[i], 1.0, width_scale) for i in range(n_ph)]
    scales, y_fit, best_res = _fit_from_cols(cols)

    eps_max = float(max_lattice_strain)
    opt_strain = bool(refine_lattice_strain and eps_max > 0.0)
    opt_width = bool(refine_peak_width and any(p.reflections for p in pats))

    def _joint_refine(
        etas_start: Sequence[float],
        w_start: float,
        tie: Optional[Tuple[int, float]] = None,
    ) -> Tuple[List[float], float, List[np.ndarray], np.ndarray, np.ndarray, float]:
        """Simultaneous Levenberg-Marquardt (variable projection over inner NNLS) on (etas, log_width)."""
        e_cur = [float(np.clip(e, 1.0 - eps_max, 1.0 + eps_max)) for e in etas_start]
        lw_cur = math.log(float(np.clip(w_start, 0.35, 4.5)))
        w_cur = math.exp(lw_cur)
        c_cur = [_col_for(pats[i], e_cur[i], w_cur) for i in range(n_ph)]
        sc_cur, yf_cur, r_norm_cur = _fit_from_cols(c_cur, tie)
        r_vec_cur = y_obs - yf_cur

        n_params = (n_ph if opt_strain else 0) + (1 if opt_width else 0)
        if n_params == 0 or r_norm_cur <= 1.0e-10 * y_norm:
            return e_cur, w_cur, c_cur, sc_cur, yf_cur, r_norm_cur

        lam = 1.0e-2
        h_eta = min(1.0e-4, 0.05 * eps_max) if opt_strain else 1.0e-4
        h_lw = 2.0e-3

        for _it in range(28):
            if r_norm_cur <= 1.0e-10 * y_norm:
                break
            j_cols: List[np.ndarray] = []
            if opt_strain:
                for p_idx in range(n_ph):
                    step = h_eta if e_cur[p_idx] + h_eta <= 1.0 + eps_max else -h_eta
                    e_pert = e_cur[p_idx] + step
                    c_pert = list(c_cur)
                    c_pert[p_idx] = _col_for(pats[p_idx], e_pert, w_cur)
                    _, yf_p, _ = _fit_from_cols(c_pert, tie)
                    j_cols.append(((y_obs - yf_p) - r_vec_cur) / step)
            if opt_width:
                lw_hi = math.log(4.5)
                step_w = h_lw if lw_cur + h_lw <= lw_hi else -h_lw
                w_pert = math.exp(lw_cur + step_w)
                c_pert = [_col_for(pats[i], e_cur[i], w_pert) for i in range(n_ph)]
                _, yf_p, _ = _fit_from_cols(c_pert, tie)
                j_cols.append(((y_obs - yf_p) - r_vec_cur) / step_w)

            jac = np.column_stack(j_cols)
            jtj = jac.T @ jac
            jtr = jac.T @ r_vec_cur
            diag_scale = np.maximum(np.diag(jtj), 1.0e-12)

            accepted = False
            for _damp in range(7):
                lhs = jtj + lam * np.diag(diag_scale)
                try:
                    delta = -np.linalg.solve(lhs, jtr)
                except np.linalg.LinAlgError:
                    delta = -np.linalg.lstsq(lhs, jtr, rcond=1.0e-12)[0]
                if not np.all(np.isfinite(delta)):
                    lam *= 5.0
                    continue

                e_new = list(e_cur)
                idx = 0
                if opt_strain:
                    for p_idx in range(n_ph):
                        de = float(np.clip(delta[idx], -0.25 * eps_max, 0.25 * eps_max))
                        e_new[p_idx] = float(np.clip(e_cur[p_idx] + de, 1.0 - eps_max, 1.0 + eps_max))
                        idx += 1
                lw_new = lw_cur
                if opt_width:
                    dlw = float(np.clip(delta[idx], -0.35, 0.35))
                    lw_new = float(np.clip(lw_cur + dlw, math.log(0.35), math.log(4.5)))
                w_new = math.exp(lw_new)

                c_new = [_col_for(pats[i], e_new[i], w_new) for i in range(n_ph)]
                sc_new, yf_new, r_norm_new = _fit_from_cols(c_new, tie)
                if r_norm_new < r_norm_cur - 1.0e-14 * y_norm:
                    max_de = max((abs(e_new[i] - e_cur[i]) for i in range(n_ph)), default=0.0)
                    max_dlw = abs(lw_new - lw_cur)
                    e_cur, lw_cur, w_cur = e_new, lw_new, w_new
                    c_cur, sc_cur, yf_cur, r_norm_cur = c_new, sc_new, yf_new, r_norm_new
                    r_vec_cur = y_obs - yf_cur
                    lam = max(1.0e-6, lam * 0.35)
                    accepted = True
                    if max_de < 1.0e-6 and max_dlw < 1.0e-4:
                        return e_cur, w_cur, c_cur, sc_cur, yf_cur, r_norm_cur
                    break
                lam *= 5.0

            if not accepted:
                break

        return e_cur, w_cur, c_cur, sc_cur, yf_cur, r_norm_cur

    coarse_grid = np.linspace(1.0 - eps_max, 1.0 + eps_max, max(11, int(round(2.0 * eps_max / 0.0005)) + 1))

    def _pair_grid(i: int, j: int, w_g: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Normal equations of phases `i`, `j` for every pair of lattice scales on `coarse_grid`, other phases subtracted."""
        a_i, a_j = (np.column_stack([_col_for(pats[p], float(e), w_g) for e in coarse_grid]) for p in (i, j))
        y_ij = y_obs - sum((scales[p] * cols[p] for p in range(n_ph) if p not in (i, j)), np.zeros_like(y_obs))
        if q_bg is not None:
            a_i, a_j, y_ij = (m - q_bg @ (q_bg.T @ m) for m in (a_i, a_j, y_ij))
        g_ii = np.maximum(np.sum(a_i * a_i, axis=0), 1.0e-300)[:, None]
        g_jj = np.maximum(np.sum(a_j * a_j, axis=0), 1.0e-300)[None, :]
        return g_ii, g_jj, a_i.T @ a_j, (a_i.T @ y_ij)[:, None], (a_j.T @ y_ij)[None, :]

    def _grid_widths() -> List[float]:
        """One line that was broadened to cover two leaves a too large width: map the reference width as well."""
        return [width_scale] if not opt_width or abs(width_scale - 1.0) < 0.02 else [width_scale, 1.0]

    other_minima: List[Tuple[np.ndarray, float, np.ndarray]] = []  # (scales, residual, fit) of every other refined start
    if (opt_strain or opt_width) and best_res > 1.0e-10 * y_norm:
        starts: List[Tuple[List[float], float]] = [([1.0 for _ in range(n_ph)], 1.0)]

        if opt_strain:
            # Symmetric common-strain scan (captures uniform thermal expansion / Vegard shift)
            if n_ph > 1:
                best_e_all = 1.0
                best_r_all = best_res
                for e_try in coarse_grid:
                    c_try = [_col_for(pats[i], float(e_try), 1.0) for i in range(n_ph)]
                    _, _, r_try = _fit_from_cols(c_try)
                    if r_try < best_r_all - 1.0e-14:
                        best_r_all = r_try
                        best_e_all = float(e_try)
                if abs(best_e_all - 1.0) > 1.0e-4:
                    starts.append(([best_e_all for _ in range(n_ph)], 1.0))

            # Symmetric independent per-phase matched-filter initialization
            y_ref = y_proj if fit_linear_background else y_obs
            e_matched: List[float] = []
            for p_idx in range(n_ph):
                best_e_p = 1.0
                best_corr = -math.inf
                for e_try in coarse_grid:
                    c_p = _col_for(pats[p_idx], float(e_try), 1.0)
                    if fit_linear_background:
                        assert q_bg is not None
                        c_p = c_p - q_bg @ (q_bg.T @ c_p)
                    cn = float(np.linalg.norm(c_p))
                    if cn > 1.0e-30:
                        corr = float(np.dot(c_p, y_ref)) / cn
                        if corr > best_corr:
                            best_corr = corr
                            best_e_p = float(e_try)
                e_matched.append(best_e_p)
            if any(abs(e_matched[i] - 1.0) > 1.0e-4 for i in range(n_ph)):
                starts.append((e_matched, 1.0))

        if opt_width:
            w_u, _, _, _, _ = _optimize_width([1.0 for _ in range(n_ph)], 1.0)
            if abs(w_u - 1.0) > 1.0e-3:
                starts.append(([1.0 for _ in range(n_ph)], w_u))

        for e_s, w_s in starts:
            e_cand, w_cand, c_cand, sc_cand, yf_cand, r_cand = _joint_refine(e_s, w_s)
            other_minima.append((np.asarray(sc_cand, dtype=np.float64), r_cand, yf_cand))
            if r_cand < best_res - 1.0e-14 * y_norm:
                etas, width_scale, cols, scales, y_fit, best_res = (
                    e_cand,
                    w_cand,
                    c_cand,
                    sc_cand,
                    yf_cand,
                    r_cand,
                )
            if best_res <= 1.0e-7 * y_norm:
                break

        # Phases whose lattices differ by less than the allowed strain can change places, and one of them can be
        # lost in a local minimum: map the residual of every such pair on the coarse lattice grid, refine from the
        # lowest local minima, keep the best fit and remember the others for the identifiability test.
        if opt_strain and best_res > 1.0e-7 * y_norm:
            for i in range(n_ph):
                for j in range(i + 1, n_ph):
                    ratio = (pats[j].cell_volume_angstrom3 / pats[i].cell_volume_angstrom3) ** (1.0 / 3.0)
                    if abs(ratio - 1.0) > eps_max:
                        continue
                    e_ref = list(etas)
                    e_pairs = [(width_scale, etas[j] * ratio, etas[i] / ratio)]
                    for w_g in _grid_widths():
                        g_ii, g_jj, g_ij, b_i, b_j = _pair_grid(i, j, w_g)
                        det = np.maximum(g_ii * g_jj - g_ij * g_ij, 1.0e-12 * g_ii * g_jj)
                        x_i, x_j = (g_jj * b_i - g_ij * b_j) / det, (g_ii * b_j - g_ij * b_i) / det
                        single = np.maximum(np.maximum(b_i, 0.0) ** 2 / g_ii, np.maximum(b_j, 0.0) ** 2 / g_jj)
                        gain = np.where((x_i > 0.0) & (x_j > 0.0), x_i * b_i + x_j * b_j, single)
                        pad = np.pad(gain, 1, constant_values=-math.inf)
                        peak = np.all(
                            [
                                gain >= pad[1 + di : 1 + di + gain.shape[0], 1 + dj : 1 + dj + gain.shape[1]]
                                for di in (-1, 0, 1)
                                for dj in (-1, 0, 1)
                            ],
                            axis=0,
                        )
                        tops = sorted(zip(*np.nonzero(peak)), key=lambda t: -gain[t])[:4]
                        e_pairs += [(w_g, float(coarse_grid[t[0]]), float(coarse_grid[t[1]])) for t in tops]
                    for w_g, e_i, e_j in e_pairs:
                        e_new = list(e_ref)
                        e_new[i], e_new[j] = e_i, e_j
                        e_cand, w_cand, c_cand, sc_cand, yf_cand, r_cand = _joint_refine(e_new, w_g)
                        if r_cand < best_res * (1.0 - 1.0e-9):
                            other_minima.append((np.asarray(scales, dtype=np.float64), best_res, y_fit))
                            etas, width_scale, cols, scales, y_fit, best_res = e_cand, w_cand, c_cand, sc_cand, yf_cand, r_cand
                        else:
                            other_minima.append((np.asarray(sc_cand, dtype=np.float64), r_cand, yf_cand))

    s_sum_raw = float(np.sum(scales))
    if s_sum_raw <= 1.0e-300:
        warnings.warn(
            "Observed PXRD profile has zero fitted crystalline signal; returning zero phase fractions.",
            RuntimeWarning,
            stacklevel=2,
        )
        vol_canon = {names[i]: 0.0 for i in range(n_ph)}
        wt_canon = {names[i]: 0.0 for i in range(n_ph)}
    else:
        vol_canon = {names[i]: float(scales[i] / s_sum_raw) for i in range(n_ph)}
        rhos = np.array(
            [pats[i].theoretical_density_g_per_cm3 / (etas[i] ** 3) for i in range(n_ph)],
            dtype=np.float64,
        )
        w_raw = scales * rhos
        w_sum = max(1.0e-300, float(np.sum(w_raw)))
        wt_canon = {names[i]: float(w_raw[i] / w_sum) for i in range(n_ph)}

    sc_canon = {names[i]: float(scales[i]) for i in range(n_ph)}
    eta_canon = {names[i]: float(etas[i]) for i in range(n_ph)}
    r_wp = float(np.linalg.norm(y_obs - y_fit) / max(1.0e-300, float(np.linalg.norm(y_obs))))

    # SVD identifiability / collinearity diagnostic on column-normalized final design matrix
    unmix_warnings: List[str] = []
    a_diag = np.column_stack(cols)
    if fit_linear_background:
        assert q_bg is not None
        a_diag = a_diag - q_bg @ (q_bg.T @ a_diag)
    col_norms = np.linalg.norm(a_diag, axis=0)
    vol_err_canon: Dict[str, float] = {nm: 0.0 for nm in names}
    wt_err_canon: Dict[str, float] = {nm: 0.0 for nm in names}
    if np.any(col_norms <= 1.0e-15):
        cond_num = math.inf
        is_ident = False
        vol_err_canon = {nm: math.nan for nm in names}
        wt_err_canon = {nm: math.nan for nm in names}
        zero_nms = [names[i] for i in range(n_ph) if col_norms[i] <= 1.0e-15]
        unmix_warnings.append(
            f"Reference pattern(s) {zero_nms} have zero signal on the observed 2-theta grid; "
            "phase fractions are not uniquely identifiable."
        )
    elif n_ph >= 2:
        a_norm = a_diag / col_norms[None, :]
        svals = np.linalg.svd(a_norm, compute_uv=False)
        s_max = float(svals[0]) if svals.size else 1.0
        s_min = float(svals[-1]) if svals.size else 0.0
        cond_num = float(s_max / s_min) if s_min > 1.0e-300 else math.inf
        is_ident = bool(math.isfinite(cond_num) and cond_num <= 1.0e4)
        # Estimate phase-fraction standard errors from residual noise & column-equilibrated Jacobian (V19-6).
        s_vec = np.asarray(scales, dtype=np.float64)
        dcols = [a_diag[:, i] for i in range(n_ph)]
        if opt_strain:
            dcols += [
                s_vec[i]
                * (_col_for(pats[i], etas[i] + 1.0e-5, width_scale) - _col_for(pats[i], etas[i] - 1.0e-5, width_scale))
                / 2.0e-5
                for i in range(n_ph)
            ]
        if opt_width:
            dcols.append(
                sum(
                    s_vec[i]
                    * (
                        _col_for(pats[i], etas[i], width_scale * 1.001)
                        - _col_for(pats[i], etas[i], width_scale * 0.999)
                    )
                    / 0.002
                    for i in range(n_ph)
                )
            )
        jm = np.column_stack(dcols)
        if q_bg is not None:
            jm = jm - q_bg @ (q_bg.T @ jm)
        raw_dof = tt.size - jm.shape[1] - (2 if q_bg is not None else 0)
        n_dof = max(1, raw_dof)
        sig_n = float(np.linalg.norm(y_obs - y_fit)) / math.sqrt(n_dof)
        if sig_obs is not None and raw_dof > 0:
            # Residuals larger than intensity_sigma indicate an unlisted phase, wrong profile, or underestimated sigma.
            chi2_red = (sig_n / float(sig_obs[0])) ** 2
            if chi2_red > 1.0 + 5.0 * math.sqrt(2.0 / raw_dof):
                sig_obs = sig_obs * math.sqrt(chi2_red)
                unmix_warnings.append(
                    f"The residuals exceed intensity_sigma (reduced chi^2 = {chi2_red:.3g}): the listed phases do not describe "
                    "the data, or intensity_sigma is too small. The fraction errors were scaled by sqrt(chi^2)."
                )
        jn = np.maximum(np.linalg.norm(jm, axis=0), 1.0e-300)
        if raw_dof < 0 or (raw_dof == 0 and sig_obs is None):
            is_ident = False
            vol_err_canon = {nm: math.nan for nm in names}
            wt_err_canon = {nm: math.nan for nm in names}
            unmix_warnings.append(
                f"Underdetermined PXRD unmixing ({tt.size} data points vs {jm.shape[1] + (2 if q_bg is not None else 0)} "
                "fitted parameters); phase-fraction uncertainties are undetermined."
            )
        else:
            # Sandwich estimator (HC3) or known pointwise sigma: counting noise is larger on peaks than between them.
            bread = np.linalg.pinv((jm / jn).T @ (jm / jn), rcond=1.0e-14)
            if sig_obs is not None:
                r_jn = (jm / jn) * sig_obs[:, None]
            else:
                lever = np.clip(np.sum(((jm / jn) @ bread) * (jm / jn), axis=1), 0.0, 0.99)
                r_jn = (jm / jn) * ((y_obs - y_fit) / (1.0 - lever))[:, None]
            cov_s = (
                (bread @ (r_jn.T @ r_jn) @ bread)[:n_ph, :n_ph]
                / np.outer(jn[:n_ph], jn[:n_ph])
            )
            tot_s = max(float(np.sum(s_vec)), 1.0e-300)
            rhos = np.array([float(pats[i].theoretical_density_g_per_cm3) for i in range(n_ph)], dtype=np.float64)
            tot_w = max(float(np.sum(s_vec * rhos)), 1.0e-300)
            sd_f = [
                math.sqrt(max(0.0, float(gr @ cov_s @ gr)))
                for gr in [((np.arange(n_ph) == i) - s_vec[i] / tot_s) / tot_s for i in range(n_ph)]
            ]
            sd_w = [
                math.sqrt(max(0.0, float(gr @ cov_s @ gr)))
                for gr in [
                    (rhos * ((np.arange(n_ph) == i) - (s_vec[i] * rhos[i]) / tot_w)) / tot_w
                    for i in range(n_ph)
                ]
            ]
            vol_err_canon = {names[i]: float(sd_f[i]) for i in range(n_ph)}
            wt_err_canon = {names[i]: float(sd_w[i]) for i in range(n_ph)}
            # The listed phases must explain the data better than the background alone (5 sigma).
            var_sig_test = float(np.mean(sig_obs ** 2)) if sig_obs is not None else (sig_n ** 2)
            if s_sum_raw <= 1.0e-300 or float(y_proj @ y_proj) - best_res ** 2 <= 25.0 * var_sig_test:
                is_ident = False
                vol_err_canon = {nm: math.nan for nm in names}
                wt_err_canon = {nm: math.nan for nm in names}
                unmix_warnings.append("No significant crystalline signal of the listed phases; phase fractions are undetermined.")
            if is_ident and max(sd_f) > 0.1:
                is_ident = False
                unmix_warnings.append(
                    f"Noise-limited phase unmixing uncertainty (max volume-fraction SE={max(sd_f):.3f} > 0.1); "
                    "individual phase fractions are not uniquely identifiable."
                )
            # The fraction is also undetermined when another refined minimum describes the data equally well
            # (V19-7), or when the refined lattices and width compensate a change of a fraction by 0.1.
            f_best = s_vec / tot_s
            var_n = (1.0e-7 * y_norm) ** 2 / n_dof
            # Pointwise noise variance: known sigma^2, constant residual variance, or signal-proportional counting-noise
            # variance c0 + c1 * (y_fit - min(y_fit)) adopted when >3 sigma more likely.
            if sig_obs is not None:
                var_pt = sig_obs ** 2
            else:
                r2 = (y_obs - y_fit) ** 2 / (1.0 - lever)
                v_cols = np.column_stack([np.ones_like(y_fit), y_fit - float(np.min(y_fit))])
                var_pt = np.full(tt.size, max(float(np.mean(r2)), 1.0e-300))
                v_sig = var_pt
                for _ in range(5):
                    v_w = float(np.min(v_sig)) / v_sig
                    v_sig = v_cols @ _solve_nnls(v_cols * v_w[:, None], v_w * r2)
                    v_sig = np.maximum(v_sig, 1.0e-6 * float(np.max(v_sig)) + 1.0e-300)
                if float(np.sum(np.log(v_sig / var_pt) + r2 / v_sig - r2 / var_pt)) < -9.0:
                    var_pt = v_sig

            def _delta_chi2(r_o: float, y_o: np.ndarray) -> float:
                """Chi-squared rise weighted by the local noise variance where the two candidate fits differ."""
                d2 = (y_o - y_fit) ** 2
                var_d = float(d2 @ var_pt) / max(float(np.sum(d2)), 1.0e-300)
                return max(0.0, r_o ** 2 - best_res ** 2) / max(var_d, var_n, 1.0e-300)

            if is_ident and n_ph > 1:
                for sc_o, r_o, y_o in other_minima:
                    f_o = sc_o / max(1.0e-300, float(np.sum(sc_o)))
                    if _delta_chi2(r_o, y_o) <= 16.0 and float(np.max(np.abs(f_o - f_best))) > 0.1:
                        is_ident = False
                        unmix_warnings.append(
                            f"Another lattice-strain solution (phase swap) with volume fractions "
                            f"{ {names[i]: round(float(f_o[i]), 3) for i in range(n_ph)} } fits equally well "
                            f"(residual {r_o:.3e} vs {best_res:.3e}); phase fractions are not uniquely identifiable."
                        )
                        break
            # A standard error of 0.1 excludes a fraction at distance d by (d / 0.1)^2 in chi^2. Demand the same (at most
            # 4 sigma) from the full, nonlinear problem: refine lattices and width with the fraction held at other values.
            if is_ident and n_ph > 1 and (opt_strain or opt_width) and best_res > 1.0e-7 * y_norm:
                trials: List[Tuple[float, int, float, List[float], float]] = []
                for i in range(n_ph):
                    trials += [(math.inf, i, float(f_t), list(etas), width_scale) for f_t in (f_best[i] - 0.1, f_best[i] + 0.1) if 0.0 <= f_t < 1.0]
                    for j in range(i + 1, n_ph):
                        ratio = (pats[j].cell_volume_angstrom3 / pats[i].cell_volume_angstrom3) ** (1.0 / 3.0)
                        if not opt_strain or abs(ratio - 1.0) > eps_max:
                            continue
                        far: List[Tuple[float, int, float, List[float], float]] = []
                        grids = [(w_g, _pair_grid(i, j, w_g)) for w_g in _grid_widths()]
                        for (w_g, (g_ii, g_jj, g_ij, b_i, b_j)), f_pair in product(grids, np.arange(0.025, 1.0, 0.05)):
                            f_t = float(f_pair * (f_best[i] + f_best[j]))
                            if abs(f_t - f_best[i]) < 0.1:
                                continue
                            r_t = f_pair / (1.0 - f_pair)
                            gain = np.maximum(r_t * b_i + b_j, 0.0) ** 2 / (r_t ** 2 * g_ii + 2.0 * r_t * g_ij + g_jj)
                            k_i, k_j = np.unravel_index(int(np.argmax(gain)), gain.shape)
                            e_t = list(etas)
                            e_t[i], e_t[j] = float(coarse_grid[k_i]), float(coarse_grid[k_j])
                            far.append((float(gain[k_i, k_j]), i, f_t, e_t, w_g))
                        # Select the best starts from each quarter of the pair fraction range so distant fractions are probed.
                        f_ij = max(float(f_best[i] + f_best[j]), 1.0e-300)
                        for q in range(4):
                            band = [t for t in far if q <= 4.0 * t[2] / f_ij < q + 1]
                            trials += sorted(band, key=lambda t: -t[0])[: 2 * len(grids)]
                grow = 1.0  # error of the nonlinear problem over the linearized one
                for _gain, i, f_t, e_t, w_g in trials:
                    y_t, r_t = _joint_refine(e_t, w_g, tie=(i, f_t))[4:]
                    chi2_t, d_t = _delta_chi2(r_t, y_t), abs(f_t - f_best[i])
                    if chi2_t < 16.0 or d_t <= 0.1 + 1.0e-9:
                        grow = max(grow, min(1.0, d_t / math.sqrt(max(chi2_t, d_t ** 2))) / max(sd_f[i], 1.0e-300))
                    if chi2_t < min((d_t / 0.1) ** 2, 16.0) * (1.0 - 1.0e-9):
                        is_ident = False
                        unmix_warnings.append(
                            f"A volume fraction of {names[i]!r} of {f_t:.3f} fits nearly as well as {f_best[i]:.3f} after "
                            "refining lattices and width; phase fractions are not uniquely identifiable."
                        )
                        break
                vol_err_canon = {nm: (math.nan if math.isnan(v) else min(1.0, grow * v)) for nm, v in vol_err_canon.items()}
                wt_err_canon = {nm: (math.nan if math.isnan(v) else min(1.0, grow * v)) for nm, v in wt_err_canon.items()}
        if not is_ident and not unmix_warnings:
            unmix_warnings.append(
                f"Ill-conditioned or collinear reference PXRD patterns (condition_number={cond_num:.3e}); "
                "individual phase fractions are not uniquely identifiable."
            )
    else:
        cond_num = 1.0
        is_ident = True

    return PhaseUnmixingResult(
        phase_names=orig_names,
        volume_fractions={nm: vol_canon[nm] for nm in orig_names},
        weight_fractions={nm: wt_canon[nm] for nm in orig_names},
        scale_factors={nm: sc_canon[nm] for nm in orig_names},
        r_wp=r_wp,
        fitted_intensity=y_fit if row_w is None else y_fit / row_w,
        refined_lattice_scales={nm: eta_canon[nm] for nm in orig_names},
        refined_width_scale=float(width_scale),
        is_identifiable=is_ident,
        condition_number=cond_num,
        volume_fraction_errors={nm: vol_err_canon[nm] for nm in orig_names},
        weight_fraction_errors={nm: wt_err_canon[nm] for nm in orig_names},
        warnings=tuple(unmix_warnings),
    )


@dataclass(frozen=True)
class LatticeRefinementResult:
    """Linear reciprocal-metric least-squares unit-cell refinement from indexed PXRD peaks."""

    crystal_system: str
    a_angstrom: float
    b_angstrom: float
    c_angstrom: float
    sigma_a_angstrom: float
    sigma_b_angstrom: float
    sigma_c_angstrom: float
    volume_angstrom3: float
    max_two_theta_residual_deg: float


def refine_lattice_parameters_from_peaks(
    indexed_peaks: Sequence[Tuple[int, int, int, float]],
    *,
    crystal_system: str,
    wavelength_angstrom: float = WAVELENGTH_CU_KA1_A,
) -> LatticeRefinementResult:
    """
    Refine unit-cell parameters `(a, b, c)` from indexed Bragg peaks `(h, k, l, two_theta_deg)`
    via exact linear least squares on `Q_hkl = 1 / d_hkl^2 = (2 sin(theta) / lambda)^2`.
    """
    lam = _check_positive_finite(wavelength_angstrom, "wavelength_angstrom")
    cs = str(crystal_system).strip().lower()
    if cs not in ("cubic", "tetragonal", "hexagonal", "orthorhombic"):
        raise ValueError(f"Unsupported crystal_system {crystal_system!r}.")
    if not indexed_peaks:
        raise ValueError("indexed_peaks must be non-empty.")

    q_obs = np.array(
        [(2.0 * math.sin(math.radians(0.5 * _check_positive_finite(tt, "two_theta_deg"))) / lam) ** 2 for _, _, _, tt in indexed_peaks],
        dtype=np.float64,
    )
    rows = []
    for h, k, l, _ in indexed_peaks:
        hf, kf, lf = float(h), float(k), float(l)
        if cs == "cubic":
            rows.append([hf * hf + kf * kf + lf * lf])
        elif cs == "tetragonal":
            rows.append([hf * hf + kf * kf, lf * lf])
        elif cs == "hexagonal":
            rows.append([(4.0 / 3.0) * (hf * hf + hf * kf + kf * kf), lf * lf])
        else:
            rows.append([hf * hf, kf * kf, lf * lf])

    x_mat = np.asarray(rows, dtype=np.float64)
    n_p = x_mat.shape[1]
    if x_mat.shape[0] < n_p:
        raise ValueError(f"Need at least {n_p} peaks to refine {cs} cell, got {x_mat.shape[0]}.")

    p_hat, _, rank, _ = np.linalg.lstsq(x_mat, q_obs, rcond=1.0e-12)
    if rank < n_p or np.any(p_hat <= 0.0):
        raise ValueError("Indexed peaks are rank-deficient or yield non-positive reciprocal metric.")

    q_fit = x_mat @ p_hat
    resid = q_obs - q_fit
    dof_raw = x_mat.shape[0] - n_p
    if dof_raw > 0:
        s2 = float(np.dot(resid, resid)) / float(dof_raw)
        cov = s2 * np.linalg.inv(x_mat.T @ x_mat)
        sig_p = np.sqrt(np.maximum(0.0, np.diag(cov)))
    else:
        sig_p = np.full(n_p, float("nan"), dtype=np.float64)

    def _param_and_sig(idx: int) -> Tuple[float, float]:
        val = 1.0 / math.sqrt(float(p_hat[idx]))
        sig = 0.5 * (float(p_hat[idx]) ** (-1.5)) * float(sig_p[idx])
        return float(val), float(sig)

    if cs == "cubic":
        a, sa = _param_and_sig(0)
        b, sb, c, sc = a, sa, a, sa
        vol = a ** 3
    elif cs == "tetragonal":
        a, sa = _param_and_sig(0)
        c, sc = _param_and_sig(1)
        b, sb = a, sa
        vol = a * a * c
    elif cs == "hexagonal":
        a, sa = _param_and_sig(0)
        c, sc = _param_and_sig(1)
        b, sb = a, sa
        vol = 0.5 * math.sqrt(3.0) * a * a * c
    else:
        a, sa = _param_and_sig(0)
        b, sb = _param_and_sig(1)
        c, sc = _param_and_sig(2)
        vol = a * b * c

    tt_res_max = 0.0
    for i, (_, _, _, tt_o) in enumerate(indexed_peaks):
        s_f = min(1.0, 0.5 * lam * math.sqrt(float(q_fit[i])))
        tt_f = math.degrees(2.0 * math.asin(s_f))
        tt_res_max = max(tt_res_max, abs(tt_o - tt_f))

    return LatticeRefinementResult(
        crystal_system=cs,
        a_angstrom=a,
        b_angstrom=b,
        c_angstrom=c,
        sigma_a_angstrom=sa,
        sigma_b_angstrom=sb,
        sigma_c_angstrom=sc,
        volume_angstrom3=float(vol),
        max_two_theta_residual_deg=float(tt_res_max),
    )


@dataclass(frozen=True)
class HendricksTellerDiffractionResult:
    """Exact 1D Markov stacking-fault (00l) diffraction intensity via binary doubling."""

    qz_inv_angstrom: np.ndarray
    intensity_per_layer: np.ndarray
    n_layers: int
    alternating_order_fidelity: float
    mean_coherent_domain_angstrom: float


def _binary_doubling_q_sums(q_mat: np.ndarray, n_layers: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact `(A_N, B_N) = (sum_{k=0}^{N-1} Q^k, sum_{k=0}^{N-1} k * Q^k)` in `O(log N)`
    matrix multiplications with zero `(I - Q)^{-1}` singularity even right on Bragg peaks.
    """
    m = q_mat.shape[0]
    eye = np.eye(m, dtype=np.complex128)
    a_cur = np.zeros((m, m), dtype=np.complex128)
    b_cur = np.zeros((m, m), dtype=np.complex128)
    p_cur = eye.copy()
    m_cur = 0

    for bit in bin(n_layers)[2:]:
        if m_cur > 0:
            a_new = a_cur + a_cur @ p_cur
            b_new = b_cur + (b_cur + m_cur * a_cur) @ p_cur
            p_new = p_cur @ p_cur
            a_cur, b_cur, p_cur = a_new, b_new, p_new
            m_cur *= 2
        if bit == "1":
            a_cur = a_cur + p_cur
            b_cur = b_cur + m_cur * p_cur
            p_cur = p_cur @ q_mat
            m_cur += 1
    return a_cur, b_cur


def simulate_hendricks_teller_stacking_diffraction(
    markov_model: LayerStackingMarkovModel,
    temperature_K: float,
    qz_inv_angstrom: Sequence[float] | np.ndarray,
    *,
    block_form_factors: Optional[
        Mapping[str, Union[float, complex, Callable[[np.ndarray], np.ndarray]]]
    ] = None,
    n_layers: int = 256,
    coherent_patch_cells: float = 1.0,
) -> HendricksTellerDiffractionResult:
    """
    Compute the exact 1D Hendricks-Teller (00l) X-ray diffraction intensity per layer `I(q_z) / N`
    for a finite stack of `n_layers` generated by `LayerStackingMarkovModel` at `temperature_K`:

        I(q_z) / N = f^H Pi f + 2 Re[ f^H Pi * (sum_{k=1}^{N-1} (1 - k/N) Q(q_z)^k) * f ],

    where `Q_{ab}(q_z) = P_{ab} exp(i q_z d_a)` is evaluated in `O(log N)` via binary doubling
    with zero matrix-inversion singularity at Bragg reflections.
    """
    n_l = int(n_layers)
    if n_l < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
    qz = np.asarray(qz_inv_angstrom, dtype=np.float64).reshape(-1)
    if qz.size == 0 or not np.all(np.isfinite(qz)):
        raise ValueError("qz_inv_angstrom must be a non-empty finite 1D array.")

    mk_rep = evaluate_stacking_intergrowth_markov(
        markov_model, temperature_K, coherent_patch_cells=coherent_patch_cells
    )
    blocks = markov_model.block_names
    m = len(blocks)
    p_mat = np.asarray(mk_rep.transition_probabilities, dtype=np.float64).reshape(m, m)
    pi_vec = np.array([float(mk_rep.stationary_block_fractions[b]) for b in blocks], dtype=np.float64)
    d_vec = np.array([float(markov_model.block_thickness_angstrom[b]) for b in blocks], dtype=np.float64)

    f_grid = np.ones((qz.size, m), dtype=np.complex128)
    if block_form_factors is not None:
        unknown_blocks = sorted(set(block_form_factors.keys()) - set(blocks))
        if unknown_blocks:
            raise ValueError(
                f"Unknown block_form_factors key(s) {unknown_blocks}; valid blocks are {blocks}."
            )
        missing_blocks = [b for b in blocks if b not in block_form_factors]
        if missing_blocks:
            raise ValueError(
                f"block_form_factors is missing form factor(s) for block(s) {missing_blocks}; "
                f"expected keys {blocks}."
            )
        for idx, b in enumerate(blocks):
            val = block_form_factors[b]
            if callable(val):
                f_grid[:, idx] = np.asarray(val(qz), dtype=np.complex128).reshape(qz.size)
            else:
                f_grid[:, idx] = complex(val)

    pi_diag = np.diag(pi_vec.astype(np.complex128))
    eye = np.eye(m, dtype=np.complex128)
    intens = np.empty(qz.size, dtype=np.float64)

    for iq in range(qz.size):
        q_val = float(qz[iq])
        phases = np.exp(1.0j * q_val * d_vec)
        q_mat = p_mat * phases[:, None]
        a_n, b_n = _binary_doubling_q_sums(q_mat, n_l)
        s_mat = (a_n - eye) - (b_n / float(n_l))
        f_v = f_grid[iq]
        i0 = float(np.real(np.vdot(f_v, pi_diag @ f_v)))
        ic = 2.0 * float(np.real(np.vdot(f_v, (pi_diag @ s_mat) @ f_v)))
        intens[iq] = max(0.0, i0 + ic)

    return HendricksTellerDiffractionResult(
        qz_inv_angstrom=qz,
        intensity_per_layer=intens,
        n_layers=n_l,
        alternating_order_fidelity=float(mk_rep.alternating_order_fidelity),
        mean_coherent_domain_angstrom=float(mk_rep.mean_coherent_domain_angstrom),
    )


__all__ = [
    "HendricksTellerDiffractionResult",
    "LatticeRefinementResult",
    "PhaseUnmixingResult",
    "PowderXRDPattern",
    "WAVELENGTH_CO_KA1_A",
    "WAVELENGTH_CO_KA2_A",
    "WAVELENGTH_CU_KA1_A",
    "WAVELENGTH_CU_KA2_A",
    "WAVELENGTH_MO_KA1_A",
    "WAVELENGTH_MO_KA2_A",
    "XRDReflection",
    "anomalous_scattering_factor_fp_fpp",
    "atomic_scattering_factor_f0",
    "refine_lattice_parameters_from_peaks",
    "simulate_hendricks_teller_stacking_diffraction",
    "simulate_powder_xrd",
    "unmix_multiphase_xrd_weights",
]
