### Retention Copilot

**Valid and consistent briefs:** 15/15

**Risk-band counts**

| Risk band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

**Recommended-action counts**

| Recommended action | Subscribers |
|---|---:|
| No retention offer applies; keep monitoring the account. | 1 |
| Offer a free add-on pack for 2 months. | 6 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |

**Policy rule verified from `retention_offers_policy.txt`**

| Subscriber condition | Retention action |
|---|---|
| High risk and at least 3 failed recharges in the last six months | Auto-renew setup call and 7-day grace extension (instead of a discount) |
| Otherwise High risk and tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| Otherwise High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer applies |

All generated briefs were checked against the subscriber ID and risk band sent to the model. The policy source was checked to be a real file and required to equal `retention_offers_policy.txt`.

### Limitations and Next Steps

- The subscriber and transaction data is synthetic, so results do not establish real-world retention performance.
- Recharge behaviour is summarised over one fixed six-month observation window ending 31 March 2026; seasonality and longer-term changes are not modelled.
- The offline `mock_llm.py` is deterministic and rule-driven; its outputs do not demonstrate the reliability, reasoning or variability of a production language model.
- The 15-subscriber priority list comes from the Part B test set, whose churn outcomes are already known, so it is illustrative rather than a forward-looking evaluation.
- The policy retrieval threshold has a narrow margin between the closest answerable and unanswerable questions; a different embedding runtime or model build could change borderline retrievals.
- The retention rules are simplified and do not include every operational eligibility check, such as whether an offer was accepted in the previous 180 days or whether a closure request exists. A production workflow should check these conditions before presenting an offer.

**Next steps:** Validate the model on a genuinely future cohort, add offer-history and closure-request eligibility checks, monitor retrieval quality on reviewed policy questions, and evaluate a secured production language-model endpoint with human approval before offers are sent.
