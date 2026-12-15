\# Bugs fixed in ml\_utils.py



| # | Function | What goes wrong | Cause in the code | Fix | How I found it |

|---|---|---|---|---|---|

| 1 | encode\_labels | "Yes" and " no " raise KeyError | no strip or lower | added v.strip().lower() | I wrote a test using "Yes" and " no " which failed with a KeyError due to the capital letter and extra spaces; inspecting the code showed it was missing .strip().lower() |

| 2 | split\_and\_scale | scaler saw the test rows (training mean was 0.03, not 0) | fit(X) ran before the split | split first, then fit(X\_train) | I wrote a test to verify that the training mean is 0, but got 0.03 instead because the scaler had already seen the test rows; checking the code revealed that fit(X) ran before the train-test split |

| 3 | apply\_threshold | 0.5 gave 0 instead of 1 | used > instead of >= | changed to >= | The starter test apply\_threshold(\[0.5]) failed by returning \[0] instead of \[1], which happened because the code used > instead of >= |

| 4 | confusion\_counts | FP and FN were swapped | wrong branch for each count | swapped fn and fp | I wrote a test using the example from the PDF expecting (3, 1, 2, 2), but the false positive and false negative counts were reversed because those two branches in the code were swapped. |

| 5 | precision\_recall | ZeroDivisionError when nothing is predicted positive | no check for a zero denominator | added if checks returning 0.0 | I wrote a test with \[1, 1, 0] and \[0, 0, 0] that raised a ZeroDivisionError, since tp + fp equals 0 when nothing is predicted as positive |

| 6 | f1 | f1(1.0, 0.5) gave 0.75 instead of 0.667 | used the simple average | used 2\*P\*R/(P+R) | 1. I wrote a test where f1(1.0, 0.5) returned 0.75 instead of the expected 0.667 because the code divided the sum by 2, calculating the arithmetic average rather than the harmonic mean.

&#x20;|

