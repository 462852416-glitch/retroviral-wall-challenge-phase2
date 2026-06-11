| submission                      | description                                                                     |   pr_auc |   weighted_spearman |      cls |
|:--------------------------------|:--------------------------------------------------------------------------------|---------:|--------------------:|---------:|
| current_best                    | Existing best Doman ordinal + positive tie-only tweak.                          |        1 |            0.995659 | 0.997825 |
| esm2_labelprop_lowpos_eps0p0005 | Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps=0.0005.  |        1 |            0.995659 | 0.997825 |
| esm2_labelprop_lowpos_eps0p001  | Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps=0.001.   |        1 |            0.995659 | 0.997825 |
| esm2_labelprop_lowpos_eps0p005  | Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps=0.005.   |        1 |            0.995659 | 0.997825 |
| esm2_labelprop_lowpos_eps0p01   | Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps=0.01.    |        1 |            0.995659 | 0.997825 |
| esm2_labelprop_lowpos_eps0p02   | Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps=0.02.    |        1 |            0.995659 | 0.997825 |
| esm2_labelprop_all_eps5e-05     | Blend current best with ESM2 RT-core bigset label-propagation score eps=5e-05.  |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p0001    | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.0001. |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p0002    | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.0002. |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p0005    | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.0005. |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p001     | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.001.  |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p002     | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.002.  |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p005     | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.005.  |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p01      | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.01.   |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_all_eps0p02      | Blend current best with ESM2 RT-core bigset label-propagation score eps=0.02.   |        1 |            0.995611 | 0.997801 |
| esm2_labelprop_lowpos_eps0p05   | Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps=0.05.    |        1 |            0.995286 | 0.997637 |
