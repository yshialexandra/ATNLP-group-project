# Example minimal pairs

Log probabilities (natural log) of the tokens where the two sentences differ, and the total sentence score. Higher (closer to 0) means the model finds it more likely. ✓ = the model prefers the grammatical sentence. The totals include every token: the shared words after the difference can also score differently, because their context is different.

## anaphor_gender_agreement (anaphor agreement)

- good: *Donald discussed himself.*
- bad: *Donald discussed herself.*

| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |
|---|---|---|---|---|
| 1 epoch | `himself` -6.41 | `herself` -5.25 | -32.63 / -31.82 | ✗ |
| 10 epochs | `himself` -5.44 | `herself` -5.92 | -33.30 / -33.92 | ✓ |

## determiner_noun_agreement_2 (determiner noun agreement)

- good: *Most students scare those doctors.*
- bad: *Most students scare that doctors.*

| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |
|---|---|---|---|---|
| 1 epoch | `those` -6.97 | `that` -5.28 | -49.14 / -48.44 | ✗ |
| 10 epochs | `those` -6.31 | `that` -4.45 | -50.96 / -52.83 | ✓ |

## regular_plural_subject_verb_agreement_1 (subject verb agreement)

- good: *The libraries know Becky.*
- bad: *The libraries knows Becky.*

| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |
|---|---|---|---|---|
| 1 epoch | `know` -9.01 | `knows` -8.30 | -41.44 / -38.83 | ✗ |
| 10 epochs | `know` -6.91 | `knows` -8.19 | -39.38 / -39.70 | ✓ |

## ellipsis_n_bar_1 (ellipsis)

- good: *Emily noticed many purple pictures and Joel noticed few.*
- bad: *Emily noticed many pictures and Joel noticed few purple.*

| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |
|---|---|---|---|---|
| 1 epoch | `purple` -9.88 `pictures` -7.83 `and` -2.64 `Jo` -8.30 `el` -7.01 `noticed` -11.41 `few` -11.61 | `pictures` -6.68 `and` -2.70 `Jo` -7.45 `el` -6.52 `noticed` -11.73 `few` -11.50 `purple` -10.60 | -93.10 / -89.81 | ✗ |
| 10 epochs | `purple` -9.48 `pictures` -4.07 `and` -3.45 `Jo` -12.25 `el` -6.93 `noticed` -8.34 `few` -10.42 | `pictures` -6.78 `and` -3.97 `Jo` -12.89 `el` -7.19 `noticed` -9.03 `few` -10.54 `purple` -8.03 | -86.71 / -90.83 | ✓ |

## wh_island (island effects)

- good: *Who hadn't Jane discovered she fired?*
- bad: *Who hadn't Jane discovered who fired?*

| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |
|---|---|---|---|---|
| 1 epoch | `she` -4.12 | `who` -8.16 | -57.65 / -61.36 | ✓ |
| 10 epochs | `she` -5.66 | `who` -6.33 | -62.22 / -59.98 | ✗ |

## existential_there_quantifiers_1 (quantifiers)

- good: *There were few dresses soaking.*
- bad: *There were most dresses soaking.*

| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |
|---|---|---|---|---|
| 1 epoch | `few` -6.73 | `most` -6.01 | -45.52 / -44.68 | ✗ |
| 10 epochs | `few` -5.02 | `most` -8.26 | -40.09 / -45.48 | ✓ |

