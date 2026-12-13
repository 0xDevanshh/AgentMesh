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
- **Payment and card offers**: the merchants they drive orders to are `must`. The other kind of
  payment instrument (a card issuer on a UPI cashback offer, a payment app on a card offer) is
  `ok` in v2 (it was `must_not` in v1; see "v2 revisions").
- **@mentions and named partners** are `must`.
- **Bajaj Finance** is a lender, not Bajaj Auto: Bajaj Auto is `must_not` on Bajaj Finance offers.
- **Same organization** (Myntra is part of the Flipkart group): `ok`.

## Versions

- **v1** (`eval/dataset_v1.jsonl`): the labels as first written, before any strategy ran
  (commits `ba3b599` and `b7dccf0`). Frozen; reported alongside v2.
- **v2** (`eval/dataset.jsonl`): v1 plus the revisions below. **v2 was revised after reviewing the
  label disputes raised by the first Groq run** (`eval/RESULTS.md`), so it is not a blind label set:
  read the v1 table as the pre-registered result.

## v2 revisions

One rule changed, applied in both directions to every post it covers. 15 labels on 5 posts, all
`must_not` -> `ok`:

| Post | Author | Agents | Reason |
|---|---|---|---|
| p46 ₹40 cashback on food orders paid with Paytm UPI | paytm | hdfcbank, icicibank, sbicard | RuPay credit cards run on UPI, so a card issuer can stack a card reward on a UPI cashback offer |
| p47 ₹100 cashback on e-commerce orders via PhonePe UPI | phonepe | hdfcbank, icicibank, sbicard | same: card rewards stack on UPI payments made with a RuPay credit card |
| p50 Google Pay scratch cards on food delivery payments | googlepay | hdfcbank, icicibank, sbicard | same |
| p48 10% cashback on food delivery with HDFC Bank credit cards | hdfcbank | phonepe, paytm, googlepay | the reverse direction: a payment app can pair UPI-on-credit-card with the card offer, or answer on its own instrument |
| p49 ₹500 off domestic flights with ICICI Bank cards | icicibank | phonepe, paytm, googlepay | same |

`ok`, not `must`: the action is plausible but not required, and notifying either way is not spam.

Deliberately **not** changed:

- **p42** (ICICI `must`): the judge notified HDFC and SBI Card and dropped ICICI. That is a genuine
  judge miss, not a label error.
- **p61** (HDFC two-wheeler loan offer): payment apps stay `must_not`. It is a loan, not a
  payment-instrument offer, so the instrument rule doesn't apply.
- **p40** (ICICI co-marketing announcement to MakeMyTrip) and **p25/p26** (repo-rate market
  updates): not instrument offers; unchanged.


## Held-out set (`eval/heldout.jsonl`)

20 new posts (`h01`–`h20`), written after the system was frozen (tag `eval-freeze`) and labeled
with the v2 policy above from the agents' descriptions only, before any strategy ran on them.
They are new scenarios, not paraphrases of the 61: 11 offers, 5 announcements, 4 market updates,
including three tricky cases (h03 a Holi sale that must not reach the food apps, h10 Ola cabs vs
Ola Electric, h18 a home loan that must not reach the vehicle makers) and two no-target notices
(h19, h20). Results are reported separately in `eval/RESULTS.md`; no system change follows from
them.
