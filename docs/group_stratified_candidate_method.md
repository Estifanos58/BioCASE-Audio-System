# Unapproved group-stratified development candidates

This is a sensitivity study. It does not change the approved v2 overlay, policies, or training configuration. Only development rows are read. No model scores, predictions, or locked-test labels enter allocation.

## Allocation specified before generation

Use the existing indivisible `overlay_group_id` as the unit. For each group, form six binary indicators from policy-eligible XC development rows, one positive and one clean negative per target. A group can carry multiple indicators. Count a group once for each indicator it carries. Include groups without eligible XC rows with all six indicators zero.

For K = 5 and K = 4, aggregate identical indicator vectors into signatures. An integer variable counts groups of each signature assigned to each fold. Require each signature's counts to sum to its observed count. For every target and class require at least the approved 4 positive and 20 clean-negative groups in each validation fold and its training complement. Minimize the sum of absolute deviations `|K * fold_count - total_count|` over the six indicators and total group count, weighted by `max(1, round(1000 / total_count))` for each nonempty indicator. Fix the optimal objective, then lexicographically minimize the signature/fold counts in sorted signature and fold order. This resolves solver ties without model results. Within each signature, sort group IDs by SHA-256 of `202604|group_id` and assign the resulting counts in ascending fold order.

Audit the resulting groups, eligible recording and duration support, training complements, and all unchanged floors. Duration and source composition are reported after allocation and can invalidate the candidate. No seed search, manual moves, or score-based selection is permitted. An infeasible solver result or any failed audit leaves the candidate unapproved. The method uses target labels for stratification, so it must be disclosed as stratified development CV and independently reviewed for bias and leakage. It does not make the separate 50-group teacher qualification floor pass.

Prefer five folds if all applicable checks pass. Consider four folds only if five fails and four passes independently. Neither candidate authorizes training. A new overlay and protocol require explicit owner approval. The approved locked-test partition remains untouched.
