# Plan for B1: two ways to count the BKM07 key error

Date: 2 January 2027. Written before any session with the seeds below was simulated. The Git commit dates it. Trial runs use other seeds (2027920001 and 2027920002).

## Why

All earlier experiments count a BKM07 key error when Bob's bit differs from the qubit that Alice measures after its return. Two noisy steps make this error, so it is 2e(1 - e) for a per-step error e. The BKM07 protocol (Boyer et al., arXiv:0812.4835, protocol 2) takes the bit that Alice sent as the key. That bit differs from Bob's with probability e. The protocol checks the error of the reflected rounds (CTRL) separately, and that one is again 2e(1 - e). The transfer results for BKM07 can therefore depend on the definition. This reading of the protocol still has to be checked against the original papers by the authors.

E1 and G1 stay as they are. B1 does not replace them.

## Error rates of BKM07

| Name | Compared bits | Expected error |
|---|---|---|
| returned | Bob's bit and Alice's returned bit, SIFT rounds in the key basis | 2e(1 - e) |
| sent | Bob's bit and Alice's sent bit, the same rounds | e |
| ctrl | Alice's sent and returned bit, reflected rounds in both bases | 2e(1 - e) |
| sent or ctrl | alarm if "sent" or "ctrl" is above its threshold | both |

On its own protocol, "sent or ctrl" gives each part half of the false alarms. A moved threshold is used for both parts. BB84 and E91 do not change.

## Data

Ten datasets with seeds 2027120101 to 2027120110 and the design of E1: 1,000 honest sessions for thresholds and 1,000 for the test, per protocol. The game uses new BKM07 sessions from seed 2027120200: 4,000 honest sessions and 200 per attack for each dataset.

## Primary comparison

- QBER threshold at the 1% target, moved from BB84 and from E91 to BKM07, with the definitions "returned" and "sent". These are four comparisons.
- Outcome: observed minus predicted false-alarm rate. The prediction uses the measured source threshold and the error formula with the error rate of that definition.
- Claim: the formula holds if the difference is equivalent to zero within 2 points. Two one-sided t tests over the ten datasets, Holm correction over the four, level 5%.

`configs/b1_predictions.csv` holds the rates from the formula alone. At the 1% target:

| Threshold from | returned | sent | ctrl | sent or ctrl |
|---|---|---|---|---|
| BB84 | 36.9% | 2.5% | 38.4% | 38.7% |
| E91 | 44.5% | 4.7% | 46.6% | 46.9% |

How the results will be read:

- If "sent" stays near 2.5% and 4.7%, the large false-alarm rate is a property of the two-leg error and not of the BKM07 key error. The paper must then say so wherever it quotes 34.7% or 44.0%.
- If "ctrl" is near 38% and 47%, a moved threshold still fails on a check that the protocol itself contains.

## Secondary results, descriptive

- False alarms with "returned" minus "sent", paired by dataset.
- All directions with BKM07 as the source, the 5% target, recall.
- Logistic regression and boosting on the shared inputs (the key error per window and its changes), with the source threshold and after a threshold reset.
- The game G1 on BKM07 with the QBER rule, for every definition. The payoff is a PROXY as in G1. It is computed for Bob's bit, as in G1, and for the bit that Alice sent. A third attack acts on the return leg only. Expectation: the sent-bit error cannot see that attack, so the sent bit alone is a weak monitor even with its own threshold, and "sent or ctrl" repairs this.

The scan monitor and the one-class detector are not repeated. They read all BKM07 error rates at once, so they have no single definition.

## Rules

All ten datasets are reported. Sessions without comparisons count as alarms.

## What was known before

E1, G1 and Study 1 had been analysed. In Study 1 a BB84 threshold at the 5% level flagged 100% of honest BKM07 sessions with the returned bit and 1.7% with the sent bit. The error laws of the three rates were checked on 250 honest sessions with seed 777001. A trial run with tiny sessions showed that the code works.
