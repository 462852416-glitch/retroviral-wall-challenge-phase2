| submission                | description                                                                         |   pr_auc |   weighted_spearman |      cls |
|:--------------------------|:------------------------------------------------------------------------------------|---------:|--------------------:|---------:|
| current_best              | Existing best Doman ordinal + low-positive tie-only tweak.                          |        1 |            0.995659 | 0.997825 |
| lowpos_seqbig_eps0p001    | Current best plus eps=0.001 sequence/bigset tiebreak within low-positive Doman RTs. |        1 |            0.995659 | 0.997825 |
| inactive_seqbig_eps0p005  | Current best plus eps=0.005 sequence/bigset tiebreak among Doman-negative RTs.      |        1 |            0.995416 | 0.997703 |
| inactive_seqbig_eps0p001  | Current best plus eps=0.001 sequence/bigset tiebreak among Doman-negative RTs.      |        1 |            0.995416 | 0.997703 |
| inactive_seqbig_eps0p0001 | Current best plus eps=0.0001 sequence/bigset tiebreak among Doman-negative RTs.     |        1 |            0.995416 | 0.997703 |
| all_seqbig_eps0p0001      | Current best blended with sequence-neighborhood+bigset similarity at eps=0.0001.    |        1 |            0.995416 | 0.997703 |
| inactive_seqbig_eps0p01   | Current best plus eps=0.01 sequence/bigset tiebreak among Doman-negative RTs.       |        1 |            0.995416 | 0.997703 |
| all_seqbig_eps0p001       | Current best blended with sequence-neighborhood+bigset similarity at eps=0.001.     |        1 |            0.995416 | 0.997703 |
| lowpos_seqbig_eps0p01     | Current best plus eps=0.01 sequence/bigset tiebreak within low-positive Doman RTs.  |        1 |            0.99537  | 0.997679 |
| lowpos_seqbig_eps0p02     | Current best plus eps=0.02 sequence/bigset tiebreak within low-positive Doman RTs.  |        1 |            0.99537  | 0.997679 |
| lowpos_seqbig_eps0p005    | Current best plus eps=0.005 sequence/bigset tiebreak within low-positive Doman RTs. |        1 |            0.99537  | 0.997679 |
| all_seqbig_eps0p02        | Current best blended with sequence-neighborhood+bigset similarity at eps=0.02.      |        1 |            0.995126 | 0.997557 |
| all_seqbig_eps0p01        | Current best blended with sequence-neighborhood+bigset similarity at eps=0.01.      |        1 |            0.995126 | 0.997557 |
| all_seqbig_eps0p005       | Current best blended with sequence-neighborhood+bigset similarity at eps=0.005.     |        1 |            0.995126 | 0.997557 |
| lowpos_seqbig_eps0p05     | Current best plus eps=0.05 sequence/bigset tiebreak within low-positive Doman RTs.  |        1 |            0.994244 | 0.997114 |
| lowpos_seqbig_eps0p08     | Current best plus eps=0.08 sequence/bigset tiebreak within low-positive Doman RTs.  |        1 |            0.992104 | 0.996036 |
| all_seqbig_eps0p05        | Current best blended with sequence-neighborhood+bigset similarity at eps=0.05.      |        1 |            0.991209 | 0.995585 |
