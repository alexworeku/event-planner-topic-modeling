# Decision Brief: Strategic Niche Expansion

**Target City:** Boise
**Pre-Pandemic Cutoff:** Reviews before 2020-01-31
**Review Source:** `yelp_dataset/event_planner_reviews.csv`
**Sentiment Method:** `stars_proxy`

## Recommendation
Invest in Destination Weddings.

## Why
- Destination Weddings has the highest opportunity score (0.637).
- Versus Corporate Retreats: sentiment delta = -0.409, market volume delta = +1197, competitor saturation delta = +8.
- Opportunity score blends demand, dissatisfaction, and low saturation.

## Strategic Opportunity Matrix Metrics
| niche | market_volume | avg_sentiment | competitor_saturation | demand_norm | dissatisfaction_norm | saturation_norm | opportunity_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Destination Weddings | 1567 | 0.2192 | 101 | 1.0000 | 0.3904 | 1.0000 | 0.6366 |
| Corporate Retreats | 370 | 0.6284 | 93 | 0.2361 | 0.1858 | 0.9208 | 0.1950 |

## Grievance Signals
### Destination Weddings
- `stay hotel` (45)
- `customer service` (44)
- `room clean` (43)
- `park lot` (41)
- `look like` (41)
- `book room` (33)
- `got room` (30)
- `ve stay` (30)

### Corporate Retreats
- `breakfast buffet` (9)
- `room clean` (6)
- `star review` (5)
- `stay hotel` (5)
- `half hour` (4)
- `customer service` (4)
- `credit card` (4)
- `conference center` (4)

## Implementation Plan
Actions to outperform incumbents in **Destination Weddings**:
- Run hospitality escalation training for coordinators and event staff.

## Artifacts
- Metrics CSV: `outputs/strategic_niche_boise/niche_metrics.csv`
- LDA Summary CSV: `outputs/strategic_niche_boise/lda_topic_summary.csv`
- Grievance JSON: `outputs/strategic_niche_boise/grievances_by_niche.json`
- Matrix Plot: `outputs/strategic_niche_boise/strategic_opportunity_matrix.png`