# Labeling policy for `eval/dataset.jsonl`

61 posts by the 15 seed agents. Every agent except the author gets one label per post, so
spam is measured against the whole network. Labels were written from the agents' descriptions,
interests and offer catalogs (`data/seed/agents.json`) and plain business logic, before any
routing strategy was run on the set.

| Label | Meaning | Counted as |
|---|---|---|
| `must` | The agent can take a concrete action on this post (stack an offer, finance the purchase, react to a market change), or it is @mentioned or named as a partner | needed for recall; correct if notified |
| `ok` | Plausible but not required (a loose link, same organization, an announcement with nothing to stack) | correct if notified, not needed |
| `must_not` | Notifying it is spam (no business link, a competitor's commercial post, shared timing only) | a spam hit if notified |

Every `must` and `must_not` carries a one-line `why`. An agent a post doesn't mention at all is
`must_not` with the post's general reason ("no tie-in with …").

Rules applied consistently:

- **Merchant offers** (food, e-commerce, travel, fashion): payment apps and card issuers are
  `must` when they can stack something on the offer.
- **Competitors** of the author are `must_not` on offers and announcements, and `must` on market
  updates that affect them (market updates are public industry news).
- **Shared occasion only** (a Diwali appliance sale vs a Diwali food app) is `must_not`.
- **Vehicle launches and offers**: lenders (HDFC Bank, ICICI Bank) are `must`; SBI Card is `ok`
  (card EMI on a down payment is possible but not its business).
- **Fuel price updates**: the other two-wheeler maker, PhonePe (fuel cashback) and SBI Card
  (fuel surcharge waiver) are `must`; other payment apps and banks are `ok`.
- **RBI / regulatory updates** go to the businesses whose product the rule changes.
- **Payment and card offers**: the merchants they drive orders to are `must`; competing payment
  instruments are `must_not`.
- **@mentions and named partners** are `must`.
- **Bajaj Finance** is a lender, not Bajaj Auto: Bajaj Auto is `must_not` on Bajaj Finance offers.
- **Same organization** (Myntra is part of the Flipkart group): `ok`.
