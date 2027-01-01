# Improvement Log

Metrics below are generated deterministically from logged round artifacts.

| Round | Date | Sports | Ent | CurrAff | In-Band | Pre-Play Brier | Spend (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (round-1) | 2026-12-22 | 8/8 | 6/8 | 6/8 | 2/3 | 0.2500 | $0.1059 |
| 2 (round-2) | 2026-12-23 | 7/8 | 7/8 | 8/8 | 0/3 | 0.0805 | $0.1004 |
| 3 (round-3) | 2026-12-24 | 7/8 | 8/8 | 7/8 | 0/3 | 0.0721 | $0.1277 |
| 4 (round-4) | 2026-12-25 | 5/8 | 6/8 | 6/8 | 3/3 | 0.2159 | $0.0956 |
| 5 (round-5) | 2026-12-26 | 7/8 | 8/8 | 7/8 | 0/3 | 0.0263 | $0.1007 |

## Round 1: round-1 (2026-12-22)
- **Git SHA**: `dd95c929a55d4ff5ee317268937d209c7261be50` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=8/8 (pred 4.00, P[5-6]=0.00), `entertainment_fan`=6/8 (pred 4.00, P[5-6]=0.00), `current_affairs_fan`=6/8 (pred 4.00, P[5-6]=0.00)
- **Pre-Play Brier Score**: `0.2500`
- **Feature Mix**: `{"topics": {"sports": 3, "entertainment": 3, "current_affairs": 2}, "tiers": {"T1": 3, "T2": 3, "T3": 2}}`
- **Top Weight Shifts**: commonness: +0.000 -> +1.396, own_topic: +0.000 -> +0.996, bias: +0.000 -> +0.647, revealed_fraction: +0.000 -> -0.643
- **ACE Playbook Diff**: `[{"op": "add", "id": "sports_specific_surname_clues", "rule": "For sports fans, include unambiguous surname identifiers in clues to secure early solves.", "status": "applied"}, {"op": "add", "id": "regional_capitals_entertainment_bridge", "status": "rejected_entity_leak:well"}, {"op": "add", "id": "current_affairs_policy_anchors", "status": "rejected_entity_leak:affairs"}]`
- **Summary**: 2/3 personas landed in [5, 6] (sports=8, ent=6, curr=6); pre-play Brier=0.2500; cumulative observations=24.

## Round 2: round-2 (2026-12-23)
- **Git SHA**: `dd95c929a55d4ff5ee317268937d209c7261be50` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=7/8 (pred 6.79, P[5-6]=0.33), `entertainment_fan`=7/8 (pred 6.65, P[5-6]=0.38), `current_affairs_fan`=8/8 (pred 6.69, P[5-6]=0.38)
- **Pre-Play Brier Score**: `0.0805`
- **Feature Mix**: `{"topics": {"current_affairs": 3, "entertainment": 2, "sports": 3}, "tiers": {"T1": 8}}`
- **Top Weight Shifts**: commonness: +1.396 -> +1.929, tier2: +0.252 -> -0.238, revealed_fraction: -0.643 -> -0.342, tier3: +0.336 -> +0.050
- **ACE Playbook Diff**: `[{"op": "add", "id": "minister_governance_clues", "status": "rejected_entity_leak:affairs"}, {"op": "add", "id": "institutional_acronym_clues", "status": "rejected_entity_leak:policy"}]`
- **Summary**: 0/3 personas landed in [5, 6] (sports=7, ent=7, curr=8); pre-play Brier=0.0805; cumulative observations=48.

## Round 3: round-3 (2026-12-24)
- **Git SHA**: `dd95c929a55d4ff5ee317268937d209c7261be50` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=7/8 (pred 5.61, P[5-6]=0.62), `entertainment_fan`=8/8 (pred 5.90, P[5-6]=0.64), `current_affairs_fan`=7/8 (pred 6.07, P[5-6]=0.59)
- **Pre-Play Brier Score**: `0.0721`
- **Feature Mix**: `{"topics": {"current_affairs": 3, "entertainment": 3, "sports": 2}, "tiers": {"T2": 5, "T1": 1, "T3": 2}}`
- **Top Weight Shifts**: revealed_fraction: -0.342 -> -1.013, tier3: +0.050 -> +0.452, tier2: -0.238 -> +0.106, commonness: +1.929 -> +2.167
- **ACE Playbook Diff**: `[{"op": "add", "id": "regional_sports_venue_cross_domain_difficulty", "status": "rejected_entity_leak:affairs"}, {"op": "add", "id": "regional_cricket_team_tier_tuning", "status": "rejected_entity_leak:cricket"}]`
- **Summary**: 0/3 personas landed in [5, 6] (sports=7, ent=8, curr=7); pre-play Brier=0.0721; cumulative observations=72.

## Round 4: round-4 (2026-12-25)
- **Git SHA**: `dd95c929a55d4ff5ee317268937d209c7261be50` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=5/8 (pred 6.27, P[5-6]=0.48), `entertainment_fan`=6/8 (pred 5.51, P[5-6]=0.62), `current_affairs_fan`=6/8 (pred 6.63, P[5-6]=0.41)
- **Pre-Play Brier Score**: `0.2159`
- **Feature Mix**: `{"topics": {"current_affairs": 4, "entertainment": 1, "sports": 3}, "tiers": {"T3": 7, "T2": 1}}`
- **Top Weight Shifts**: tier3: +0.452 -> -0.625, answer_in_reading_set: +0.804 -> +1.287, answer_in_any_headline: -0.393 -> -0.066, revealed_fraction: -1.013 -> -0.710
- **ACE Playbook Diff**: `[{"op": "add", "id": "regional_regulatory_acronyms", "status": "rejected_entity_leak:industry"}]`
- **Summary**: 3/3 personas landed in [5, 6] (sports=5, ent=6, curr=6); pre-play Brier=0.2159; cumulative observations=96.

## Round 5: round-5 (2026-12-26)
- **Git SHA**: `dd95c929a55d4ff5ee317268937d209c7261be50` | **Player Freeze Hash**: `63eecd28bffc9a08...`
- **Solved vs Predicted**: `sports_fan`=7/8 (pred 5.50, P[5-6]=0.66), `entertainment_fan`=8/8 (pred 5.59, P[5-6]=0.57), `current_affairs_fan`=7/8 (pred 5.30, P[5-6]=0.66)
- **Pre-Play Brier Score**: `0.0263`
- **Feature Mix**: `{"topics": {"entertainment": 2, "sports": 4, "current_affairs": 2}, "tiers": {"T3": 2, "T1": 4, "T2": 2}}`
- **Top Weight Shifts**: commonness: +2.087 -> +2.560, tier3: -0.625 -> -0.865, answer_in_any_headline: -0.066 -> +0.163, revealed_fraction: -0.710 -> -0.887
- **ACE Playbook Diff**: `[{"op": "add", "id": "legal_notice_symbol_clues", "status": "rejected_entity_leak:entertainment"}]`
- **Summary**: 0/3 personas landed in [5, 6] (sports=7, ent=8, curr=7); pre-play Brier=0.0263; cumulative observations=120.
