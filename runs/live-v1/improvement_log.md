# Improvement Log

Metrics below are generated deterministically from logged round artifacts.

| Round | Date | Sports | Ent | CurrAff | In-Band | Pre-Play Brier | Spend (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (round-1) | 2026-12-22 | 7/8 | 4/8 | 7/8 | 0/3 | 0.2500 | $0.0205 |
| 2 (round-2) | 2026-12-23 | 7/8 | 6/8 | 7/8 | 1/3 | 0.1060 | $0.1137 |
| 3 (round-3) | 2026-12-24 | 8/8 | 5/8 | 7/8 | 1/3 | 0.1234 | $0.1359 |
| 4 (round-4) | 2026-12-25 | 6/8 | 4/8 | 5/8 | 2/3 | 0.1328 | $0.1038 |
| 5 (round-5) | 2026-12-26 | 7/8 | 8/8 | 7/8 | 0/3 | 0.0764 | $0.1147 |

## Round 1: round-1 (2026-12-22)
- **Git SHA**: `7b1dbb5f7faf67cb765e9ef2b6bd74740fbe340c` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=7/8 (pred 4.00, P[5-6]=0.00), `entertainment_fan`=4/8 (pred 4.00, P[5-6]=0.00), `current_affairs_fan`=7/8 (pred 4.00, P[5-6]=0.00)
- **Pre-Play Brier Score**: `0.2500`
- **Feature Mix**: `{"topics": {"current_affairs": 3, "sports": 3, "entertainment": 2}, "tiers": {"T1": 3, "T2": 3, "T3": 2}}`
- **Top Weight Shifts**: answer_in_reading_set: +0.000 -> +1.494, length_scaled: +0.000 -> -1.075, own_topic: +0.000 -> +0.939, answer_in_any_headline: +0.000 -> +0.670
- **ACE Playbook Diff**: `[{"op": "add", "id": "rule_sports_tier3_reliance", "status": "rejected_invalid_evidence"}, {"op": "add", "id": "rule_ent_niche_geo_block", "status": "rejected_invalid_evidence"}]`
- **Summary**: 0/3 personas landed in [5, 6] (sports=7, ent=4, curr=7); pre-play Brier=0.2500; cumulative observations=24.

## Round 2: round-2 (2026-12-23)
- **Git SHA**: `7b1dbb5f7faf67cb765e9ef2b6bd74740fbe340c` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=7/8 (pred 6.12, P[5-6]=0.61), `entertainment_fan`=6/8 (pred 6.06, P[5-6]=0.67), `current_affairs_fan`=7/8 (pred 6.56, P[5-6]=0.46)
- **Pre-Play Brier Score**: `0.1060`
- **Feature Mix**: `{"topics": {"current_affairs": 4, "sports": 2, "entertainment": 2}, "tiers": {"T2": 4, "T1": 3, "T3": 1}}`
- **Top Weight Shifts**: tier2: -0.152 -> +0.588, length_scaled: -1.075 -> -0.458, answer_in_reading_set: +1.494 -> +1.902, commonness: +0.081 -> -0.298
- **ACE Playbook Diff**: `[{"op": "add", "id": "entertainment_niche_pop_clue_balancing", "status": "rejected_invalid_evidence"}]`
- **Summary**: 1/3 personas landed in [5, 6] (sports=7, ent=6, curr=7); pre-play Brier=0.1060; cumulative observations=48.

## Round 3: round-3 (2026-12-24)
- **Git SHA**: `7b1dbb5f7faf67cb765e9ef2b6bd74740fbe340c` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=8/8 (pred 6.00, P[5-6]=0.65), `entertainment_fan`=5/8 (pred 5.65, P[5-6]=0.68), `current_affairs_fan`=7/8 (pred 6.02, P[5-6]=0.65)
- **Pre-Play Brier Score**: `0.1234`
- **Feature Mix**: `{"topics": {"sports": 2, "current_affairs": 3, "entertainment": 3}, "tiers": {"T1": 6, "T2": 1, "T3": 1}}`
- **Top Weight Shifts**: tier2: +0.588 -> +0.097, clue_headline_overlap: +0.167 -> -0.320, length_scaled: -0.458 -> -0.069, revealed_fraction: +0.060 -> -0.269
- **ACE Playbook Diff**: `[{"op": "add", "id": "rule_sports_tier3_vague_clue", "status": "rejected_invalid_evidence"}, {"op": "add", "id": "rule_cross_persona_accessibility", "status": "rejected_invalid_evidence"}]`
- **Summary**: 1/3 personas landed in [5, 6] (sports=8, ent=5, curr=7); pre-play Brier=0.1234; cumulative observations=72.

## Round 4: round-4 (2026-12-25)
- **Git SHA**: `7b1dbb5f7faf67cb765e9ef2b6bd74740fbe340c` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=6/8 (pred 6.09, P[5-6]=0.66), `entertainment_fan`=4/8 (pred 5.58, P[5-6]=0.67), `current_affairs_fan`=5/8 (pred 6.08, P[5-6]=0.68)
- **Pre-Play Brier Score**: `0.1328`
- **Feature Mix**: `{"topics": {"sports": 3, "current_affairs": 3, "entertainment": 2}, "tiers": {"T2": 3, "T3": 2, "T1": 3}}`
- **Top Weight Shifts**: tier3: -0.104 -> -0.699, clue_headline_overlap: -0.320 -> +0.139, tier2: +0.097 -> -0.344, revealed_fraction: -0.269 -> +0.111
- **ACE Playbook Diff**: `[{"op": "add", "id": "sports_fan_niche_cross_domain_clues", "status": "rejected_invalid_evidence"}, {"op": "add", "id": "entertainment_fan_sports_clue_difficulty", "status": "rejected_invalid_evidence"}, {"op": "add", "id": "current_affairs_fan_tier3_specificity", "status": "rejected_invalid_evidence"}]`
- **Summary**: 2/3 personas landed in [5, 6] (sports=6, ent=4, curr=5); pre-play Brier=0.1328; cumulative observations=96.

## Round 5: round-5 (2026-12-26)
- **Git SHA**: `7b1dbb5f7faf67cb765e9ef2b6bd74740fbe340c` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=7/8 (pred 5.65, P[5-6]=0.62), `entertainment_fan`=8/8 (pred 5.87, P[5-6]=0.58), `current_affairs_fan`=7/8 (pred 5.55, P[5-6]=0.63)
- **Pre-Play Brier Score**: `0.0764`
- **Feature Mix**: `{"topics": {"sports": 3, "current_affairs": 2, "entertainment": 3}, "tiers": {"T3": 3, "T1": 5}}`
- **Top Weight Shifts**: commonness: +0.108 -> +0.787, tier3: -0.699 -> -0.434, length_scaled: -0.061 -> -0.282, clue_headline_overlap: +0.139 -> +0.351
- **ACE Playbook Diff**: `[{"op": "add", "id": "sports_affairs_niche_actors", "status": "rejected_invalid_evidence"}]`
- **Summary**: 0/3 personas landed in [5, 6] (sports=7, ent=8, curr=7); pre-play Brier=0.0764; cumulative observations=120.
