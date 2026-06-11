| submission               | description                                                                                      |   pr_auc |   weighted_spearman |      cls |
|:-------------------------|:-------------------------------------------------------------------------------------------------|---------:|--------------------:|---------:|
| current_best_rebuilt     | Existing best: pure Doman ordinal plus 1.5% positive tie-only tweak.                             |        1 |            0.995659 | 0.997825 |
| lowpos3d_eps0p001        | Current best plus 0.001 * 3D composite tiebreak within low-positive Doman actives.               |        1 |            0.995659 | 0.997825 |
| active_mmlvpe_eps0p002   | Current best plus 0.002 * FoldSeek MMLVPE tiebreak among Doman-positive RTs.                     |        1 |            0.995659 | 0.997825 |
| active_mmlvpe_eps0p001   | Current best plus 0.001 * FoldSeek MMLVPE tiebreak among Doman-positive RTs.                     |        1 |            0.995659 | 0.997825 |
| active_mmlvpe_eps0p0005  | Current best plus 0.0005 * FoldSeek MMLVPE tiebreak among Doman-positive RTs.                    |        1 |            0.995659 | 0.997825 |
| active_mmlvpe_eps0p0001  | Current best plus 0.0001 * FoldSeek MMLVPE tiebreak among Doman-positive RTs.                    |        1 |            0.995659 | 0.997825 |
| active_mmlvpe_eps5e-05   | Current best plus 5e-05 * FoldSeek MMLVPE tiebreak among Doman-positive RTs.                     |        1 |            0.995659 | 0.997825 |
| active_mmlvpe_eps1e-05   | Current best plus 1e-05 * FoldSeek MMLVPE tiebreak among Doman-positive RTs.                     |        1 |            0.995659 | 0.997825 |
| lowpos3d_eps0p0005       | Current best plus 0.0005 * 3D composite tiebreak within low-positive Doman actives.              |        1 |            0.995659 | 0.997825 |
| lowpos3d_eps0p0001       | Current best plus 0.0001 * 3D composite tiebreak within low-positive Doman actives.              |        1 |            0.995659 | 0.997825 |
| lowpos3d_eps5e-05        | Current best plus 5e-05 * 3D composite tiebreak within low-positive Doman actives.               |        1 |            0.995659 | 0.997825 |
| lowpos3d_eps1e-05        | Current best plus 1e-05 * 3D composite tiebreak within low-positive Doman actives.               |        1 |            0.995659 | 0.997825 |
| pos15_struct_combo_order | Only Ec48/Vc95/POL11ERV ordered by 3D composite ascending: ['Ec48-RT', 'Vc95-RT', 'POL11ERV-RT'] |        1 |            0.995659 | 0.997825 |
| inactive3d_eps1e-05      | Current best plus 1e-05 * 3D composite tiebreak among Doman-negative RTs only.                   |        1 |            0.995258 | 0.997623 |
| inactive3d_eps0p001      | Current best plus 0.001 * 3D composite tiebreak among Doman-negative RTs only.                   |        1 |            0.995258 | 0.997623 |
| inactive3d_eps0p0005     | Current best plus 0.0005 * 3D composite tiebreak among Doman-negative RTs only.                  |        1 |            0.995258 | 0.997623 |
| inactive3d_eps0p0001     | Current best plus 0.0001 * 3D composite tiebreak among Doman-negative RTs only.                  |        1 |            0.995258 | 0.997623 |
| inactive3d_eps5e-05      | Current best plus 5e-05 * 3D composite tiebreak among Doman-negative RTs only.                   |        1 |            0.995258 | 0.997623 |
