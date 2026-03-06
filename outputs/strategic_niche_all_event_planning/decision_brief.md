# Decision Brief: Strategic Niche Expansion

**Target Scope:** ALL cities
**Pre-Pandemic Cutoff:** Reviews before 2020-01-31
**Review Source:** `yelp_dataset/event_planner_reviews.csv`
**Sentiment Method:** `bert`

## Recommendation

Invest in Destination Weddings.

## Why

- Recommendation is selected by the internal decision engine using market volume, sentiment, and competitor saturation.
- Versus Corporate Retreats: sentiment delta = -0.276, market volume delta = +78776, competitor saturation delta = +373.

## Strategic Opportunity Matrix Metrics

| niche                | market_volume | avg_sentiment | competitor_saturation |
| -------------------- | ------------- | ------------- | --------------------- |
| Destination Weddings | 106772        | 0.1774        | 5549                  |
| Corporate Retreats   | 27996         | 0.4537        | 5176                  |

## Grievance Signals

### Destination Weddings

- `stay hotel` (4861)
- `customer service` (4735)
- `hotel room` (3672)
- `room clean` (3438)
- `look like` (2943)
- `room service` (2500)
- `stay night` (2293)
- `park lot` (2201)

### Corporate Retreats

- `breakfast buffet` (778)
- `customer service` (653)
- `look like` (523)
- `stay hotel` (441)
- `room clean` (415)
- `room service` (385)
- `hotel room` (357)
- `conference room` (342)

## Implementation Plan

Actions to outperform incumbents in **Destination Weddings**:

- Run hospitality escalation training for coordinators and event staff.

## Artifacts

- Metrics CSV: `outputs/strategic_niche_all_event_planning/niche_metrics.csv`
- BERTopic Summary CSV: `outputs/strategic_niche_all_event_planning/bertopic_topic_summary.csv`
- Grievance JSON: `outputs/strategic_niche_all_event_planning/grievances_by_niche.json`
- Matrix Plot: `outputs/strategic_niche_all_event_planning/strategic_opportunity_matrix.png`
