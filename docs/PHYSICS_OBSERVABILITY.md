# Physical observability: what a detector can and cannot learn

## 1. Measurement information comes first

An honest channel is a link with no simulated Eve intervention. It can still
lose photons, produce dark counts and have optical errors. An attack label is
an intervention chosen by the data generator. The model receives measurements,
not that label, the attack mask, hidden photon numbers or true channel settings.

Let X be all disclosed observations. If the allowed honest and attacked
experiments have the same distribution, P0(X)=P1(X), any alarm rule has the same
alarm probability under both. No encoder can change that fact.
For equal class priors, the best possible classification accuracy for two
known distributions is (1+TV(P0,P1))/2, where
TV=0.5 sum_x |P0(x)-P1(x)|. This is an information statement, not a guarantee
that a fitted classifier reaches the bound.

With n independent disclosed bits and known error rate q, the number of errors
K has probability C(n,k)q^k(1-q)^(n-k). The likelihood ratio is
(q1/q0)^k ((1-q1)/(1-q0))^(n-k). If q1>q0, larger k supports the attack
hypothesis. `exact_binomial_observability` computes these finite distributions,
their total variation and an exact one-sided detection rule. Unknown/drifting
noise is a composite hypothesis; knowing q0 exactly is an oracle diagnostic,
not a realistic input supplied to the detector.

## 2. BB84: effects and ambiguity

Source: `qkd_pipeline.py:simulate_bb84_decoy`, `channel_model`,
`make_pns_strategy`, `window_features`.

Alice samples a signal/weak/vacuum intensity mu, then photon number
P(N=n)=exp(-mu)mu^n/n!. Fibre transmission is t=10^(-alpha L/10);
eta=t eta_detector. Given n photons, a threshold detector sees a signal with
probability 1-(1-eta)^n. Independent dark probability Y0 gives exact click
probability Q=1-(1-Y0)exp(-eta mu). The helper's historical Q approximation
Y0+1-exp(-eta mu) differs by the small overlap term. Preserve that distinction
when testing gain matching; do not silently equate the helper and event sampler.

For independent base misalignment e and an additional random-basis IR error
f/4, QBER on signal-generated sifted detections is
q=e+(1-2e)f/4. A weak f=.05 at e=.02 gives q=.032, only 1.2 percentage points
above .02. Around 40 disclosed comparisons in a window, the honest binomial
standard deviation of the estimated rate is sqrt(.02*.98/40)=.0221.
A 1.2-point change is small compared with that window's sampling uncertainty.
This calculation excludes dark-only detections and selection changes.

Blocking removes signal on attacked pulses. With independent interception
fraction f, the remaining signal gain falls approximately by (1-f). It can
resemble ordinary extra attenuation. Dark counts remain, so the error rate can
rise as their fraction of accepted clicks increases. Blocking is disruption;
it does not by itself establish that Eve learned a bit.

Loss manipulation blocks some pulses and boosts efficiency on others by
1/(1-f), capped at Bob's detector efficiency. At low eta*mu, the linearized
mean gain can remain similar. The exponential click law means cancellation is
not exact generally. Temporal structure, decoy gains and count uncertainty
matter; mean QBER alone may contain little distinguishing information.

PNS forwards multiphoton pulses after retaining one photon. A forwarded pulse
with n photons originally has click probability 1-(1-eta_detector)^(n-1).
The non-adaptive `pns` mode blocks single photons and adjusts forwarding using
a Poisson-weighted sum over n=2..14. Signal-gain matching does not automatically
match weak-decoy gain or vacuum yield. Finite decoy counts can still make these
differences difficult to estimate. The `pns_matched` negative control throttles
per-photon-number forwarding where feasible and leaves singles honest. It can
match measured statistics without representing complete key compromise.
Security then depends on a security proof/privacy amplification, not detecting
every instance of photon retention. Unit tests check one feasible, matched
operating point; that is not a proof of feasibility for every channel.

## 3. BKM07: different checks see different legs

Source: `simulate_bkm07_batch`, `window_features`.
Alice is quantum-capable; Bob either reflects (CTRL) or measures in Z and sends
a new Z-state (SIFT). There are separate original-Alice, retained-Bob and
returned-Alice bits. Their comparisons are different measurements:

- `qber_zs`: original Alice versus Bob, forward SIFT information.
- `qber_key` / duplicate `qber_zsr`: Bob versus returned Alice, return key check.
- `ret_monitor`: return check on X-prepared SIFT monitoring rounds.
- `qber_zc`, `qber_xc`: round-trip CTRL disturbance.

In an ideal forward-only intercept-resend attack, Bob can faithfully resend
his already-disturbed bit. Bob and returning Alice agree even though original
Alice and Bob disagree. The new physical test checks approximately 25% forward
mismatch with zero return mismatch under full forward interception. This is a
concrete information limitation of using only return key QBER.

For independent binary flips on two comparison legs, the combined flip rate is
q1(1-q2)+(1-q1)q2=q1+q2-2q1q2; it is not their simple sum. CTRL involves a
travelling quantum state, so a bit-flip approximation must be justified for
the chosen basis and channel. Random Z/X interception contracts the x/z Bloch
components by 1-f/2 per attacked leg in the ideal averaged model.

Legacy propagation applies eta=t*eta_B on both legs. Optional `two_way` optics
separates fibre propagation from detection. Ignoring dark/afterpulse events:
CTRL detection scales as t^2*r*eta_A; SIFT detection scales as
 t^2*eta_B*s*eta_A, with reflection r and resend efficiency s. Bob and Alice
have distinct dark-count/detector events in this version. Which mode generated
a dataset must come from its configuration and source hash. BKM07 remains a
single-carrier probabilistic model: no weak-coherent multiphoton PNS physics
or experimentally characterized two-way side channels are implemented.

## 4. E91: state changes and identical observations

Source: `werner_state`, `joint_probs`, `eve_ir_channel`, `eve_ancilla_bob`,
`eve_loss_manipulation`, `run_e91`.

The singlet is (|01>-|10>)/sqrt(2). Honest visibility uses
rho(V)=V|psi-><psi-|+(1-V)I4/4. The polarization observable at angle theta is
A(theta)=cos(2theta)Z+sin(2theta)X. The correlation is
E(a,b)=Tr[rho A(a) tensor A(b)]=-V cos(2(a-b)). Equal-setting outcomes are
anti-correlated; Bob flips his bit. Thus key q=(1-V)/2 and ideal CHSH magnitude
is 2sqrt(2)V for the configured settings.

Intercept-resend averages the same measurement/reprepare channel over Eve's
bases before sampling all setting pairs. For the four evenly spaced configured
linear-polarization bases, the measured x/z correlations contract by 1/2 on
fully intercepted pairs. An iid fraction f gives effective measured visibility
V(1-f/2). Within these measurements, this can resemble lower honest visibility.
It is incorrect to promise that setting correlations always distinguish IR
from all legitimate noise.

Ancilla dephasing uses Kraus operators sqrt(1-lambda/2)I and
sqrt(lambda/2)Z in its default axis. It preserves z correlation and scales
x/y correlations by (1-lambda). On an iid attacked fraction f,
E(a,b)=-V[cos(2a)cos(2b)+(1-f lambda)sin(2a)sin(2b)].
This directional pattern differs from isotropic visibility noise but can also
be produced by legitimate anisotropic noise omitted from a restricted model.
For the two equally sampled key settings 22.5 and 45 degrees, expected key
q=(1-V)/2 + 3Vf lambda/8. Unequal empirical setting counts change the weighting.

Extra depolarisation applies (1-delta)rho+delta I4/4 on attacked pairs, where
the code sets delta=min(.35,.5 f). For iid fraction f the average state is
EXACTLY rho(V(1-f delta)). At weak f, disturbance is quadratic in f until the
cap. A legitimate honest visibility V'=V(1-f delta) reproduces every
measurement probability in this model. Unit tests verify the matrix and all
configured joint probabilities. This is a verified indistinguishability case,
not a neural-network training defect. Bursty schedules may create temporal
patterns; honest drift/bursts can also reproduce some of them.

Independent per-arm optical efficiency eta and dark probability d give click
probability c=eta+(1-eta)d and coincidence probability c^2. Under the specified
independent random dark-only outcomes, observed correlation is attenuated by
approximately (eta/c)^2. Real correlated losses, double clicks, detector
mismatch and adversarial detection selection are not represented completely.
Coincidence-filtered CHSH in this simulator is not device-independent security:
there is no loophole-free detection treatment or complete finite-key security
proof, authentication, reconciliation and privacy amplification implementation.

## 5. Noise and time

Sinusoidal drift scales e by 1+a sin(2pi cycles*t/N+phase), clipped to [0,.5].
E91 instead scales its noise fraction 1-V. Bursty noise toggles high/low blocks
with transition probability .25 and multiplies the high state by a configured
factor (default 3). These are phenomenological stress profiles, not measured
fibre noise spectra or universal physical laws.

Time in old datasets is emitted-round index partitioned into 50 windows after
an exact-K run finishes; it is not necessarily seconds or a fixed live latency.
The new controlled diagnostic uses fixed emissions and known window onsets,
but resets simulator detector/drift state between windows. Its version and
limitation are explicit. Do not mix it with historical exact-K results.

## 6. Defensible interpretation

Features can discard useful information, but cannot add information absent
from measurements. A model's ability to separate two synthetic labels is not
proof of an attacker, and a low alert score is not proof of key security.
Use matched operating conditions, per-attack recall and a fixed independent
calibration rule. Report when an honest channel is observationally equivalent
to an attacked channel; do not train an artificial oracle to hide that limit.
