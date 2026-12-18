# Feedback and choice after Stage 12.1

**Transfer criterion passed. Stronger behavior criterion failed.** The learner gained
from seeing its last payment. It still often returned to one particular action when
either action would have earned the same external payoff.

## Reproduction

```bash
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab behavior
```

The contract below and [runner](../crates/isla-lab/src/behavior.rs) cover the first
experiment. This command prints the results even when a criterion fails. It does not
change the exit status of `all`. The pre-existing `stage12_1` suite still fails D121-1a.
Its output was byte-identical before and after the change.

## Contract (`isla-lab behavior`)

This separate experiment leaves all stage gates, default settings and `all` unchanged.
Development used `684000..=684007`. Report all 24 seeds `685000..=685023` once the
implementation is frozen. Each seed is one comparison unit across six orders of P, M, I.

- Start an empty default `DynAgent` per order. Use three periods of 4096 decisions with no
  reset or phase signal. Share the initial hidden bit, innovations, three independent
  nuisance bits and 5% uniform action overrides across arms and orders. Break ties with
  action 0. Charge every executed action. The initial incumbent is 0.
- In P the hidden bit repeats with probability 0.99. In M it flips with probability 0.99.
  Matching it pays 0.8. In I it evolves as in P and **both** actions pay 0.8 iff it is 0.
  All worlds add 0.2 for repeating the last executed action. Only the learner's own scalar
  payoff is revealed. There is no label for the hidden bit or the preferred action.
- Outcome optionally includes that payoff, clipped to [-1, 1], among the existing mutation
  sources for the **next** tick. It has the sampling weight of one observation. No automatic
  unit or authority. Missing input is zero. Frozen transitions still advance fast state.
  Compare Base (unchanged), Noise (fourth independent bit), Older (payoff one tick later),
  Stop (Outcome with learning frozen after period one) and Tab (hand-selected table of
  previous action × payoff above 0.5, initial values 0.5, update rate 0.1).
- Primary measure is paid utility in periods two and three, paired by seed. Report the
  initial period separately, per-world returns, switching and all seed differences.
  Evidence of transfer requires Outcome to beat Base, Noise, Older and Stop by at least
  0.02 mean and on at least 16/24 seeds each. Tab is a separate reference.
- At offsets 3584, 3648, …, 4032 of each later period, fork the current state privately,
  execute each action once and observe its actual payoff. Measure greedy switching after
  low and high payoffs, and the fraction of pairs keeping **both** assigned actions.
  In I also compare 32 further greedy steps with keeping the assigned action for one
  extra step then releasing, and keeping it for all 32. Use identical exogenous futures,
  normal learning status and no exploration on forks. Exclude the shared forced step.
  These interventions never update the live run.
- A stronger behavioral result additionally requires at least 0.25 more switching after
  low than high payoff in P, the reverse in M, and keeping both assignments in more than
  half of I pairs. Report failures unchanged. Forks measure responses on sampled histories.
  They do not establish optimality or an internal ability to simulate alternatives.

## Fixed comparison

Each of 24 seeds ran all six orders of three 4,096-step worlds. The raw payoff
depends on matching a hidden bit that usually persists (P) or alternates (M).
In I the bit usually persists and the raw payoff is the same for either action.
All worlds pay an extra 0.2 for keeping the previous executed action. No phase
boundaries are given to the learner. Each arm pays for its own exploration.

The only new input to the graph is the optional scalar `Src::Outcome`. It reads the
payment clipped to [-1, 1] when advancing to the next decision. The learning target
remains the original payment. A standalone observation supplies zero on that port.
The simulation gives the graph no high/low label. The hand-selected Tab reference
uses the previous action and a threshold of 0.5.

| Arm | First period | Later periods | P later | M later | I later | Seeds Outcome won |
|---|---:|---:|---:|---:|---:|---:|
| Outcome | 0.682859 | 0.686560 | 0.775089 | 0.714135 | 0.570455 | — |
| Base | 0.615041 | 0.602231 | 0.636017 | 0.589640 | 0.581035 | 24/24 |
| Noise | 0.611394 | 0.601537 | 0.634296 | 0.589644 | 0.580672 | 24/24 |
| Older | 0.646195 | 0.643006 | 0.744939 | 0.612510 | 0.571569 | 23/24 |
| Stop | 0.682859 | 0.506757 | 0.427520 | 0.558026 | 0.534726 | 24/24 |
| Tab | 0.780676 | 0.752766 | 0.921632 | 0.769651 | 0.567013 | 0/24 |

Outcome beat the four specified controls by at least 0.02 on average and on at
least 16 seeds each. Seed 685023 lost 0.011035 against Older. Every later period
differs from the first, a disadvantage for Stop. In I, Outcome earned less than
Base. Averaging across worlds hides that loss.

For each sampled prefix, two independent copies executed 0 and 1 respectively,
learned from the payment under their arm's update rule, then chose greedily.
A pair retained both assignments if the first copy chose 0 and the second chose 1.

| Outcome | Live switch rate | Switch after low payment on forks | Switch after high payment on forks | Retained both |
|---|---:|---:|---:|---:|
| P | 13.34% | 63.80% | 15.89% | 190/768 |
| M | 69.63% | 27.08% | 93.49% | 27/768 |
| I | 10.88% | 49.01% | 43.37% | 82/768 |

Both P and M exceeded their directional 25-point margins. I missed the required
majority. In I the next 32 greedy decisions earned 18.262 on average. Holding the
assigned action for one extra decision then releasing changed the total by
−0.0039. Holding for all 32 gained 0.4234. These are cumulative differences per
fork excluding the initial assignment, across 1,536 forks. The independent
comparison units remain the 24 seeds.

## Exploratory replay of the same histories

The following observations were obtained after examining the fixed comparison.
They use the same training runs and do not change either criterion. All alternate
futures were simulated by the lab. The learner saw only its own trajectory.

**Does the graph distinguish the previous action?** Freeze learning on the
assignment step in I. With the true payment, 755/768 pairs differ in at least one
authorized state. This comparison also varies the 0.2 bonus. Repeat with the
payment held equal between actions at each of 0, 0.2, 0.8 and 1. Across these
synthetic inputs, 267 pairs have an authorized difference for at least one payment,
481 have only trial differences and 20 have none. A difference can be arbitrarily
small. This test cannot establish that promoting the trial units would help.

**Does a one-step response predict subsequent cost?** In I, 660/768 live pairs
chose the same action after either assignment, 82 kept both, and 26 switched
both. Those 26 pairs accounted for 694 of 3,252 switches over the following
32 decisions. Of the 712 individual forks that switched immediately, 516 ended
with the same 32-step utility when forced to stay one extra step. A permanent
preference can simply defer a switch by one step.

**Can a bad forecast still support a good decision?** Query the original action
scores and, on a disposable serialized copy with only gamma set to zero for the
query, the immediate reward estimates. Score each action against the simulator.
Then execute either the chosen action or its opposite once, releasing both copies
to their own greedy policies with learning for the remaining 31 steps.

The first qualifying example is seed 685003, order MPI, offset 4032 in the final
period, assigned action 0. The immediate predictions were (0.652, 0.534) and
the actual payments were (0.2, 0). Both predictions exceeded 0.5. Their ordering
and the full action scores favored 0. Starting with 0 earned 5.8 over 32 steps,
compared with 5.0 starting with 1.

In I, 29/1,536 forks had both high/low calls wrong. Ten still ranked both actions
correctly by immediate prediction and full score. Of those ten, eight won and two
tied over 32 steps. **All 29 together** yielded 9 wins, 13 ties and 7 losses,
a mean difference of −0.0483. In P and M, both calls being wrong reverses the
immediate ranking by construction. A shared forecast bias can preserve a choice.
Errors that reverse the ordering can be expensive. These observations give no
general license to ignore predictive accuracy.

## Per-seed output for the fixed comparison

```text
Diagnostic only. Paid utility in periods 2 and 3, paired differences vs Outcome
seed Outcome Outcome-Base Outcome-Noise Outcome-Older Outcome-Stop Outcome-Tab
685000 0.684224 +0.107833 +0.086841 +0.062056 +0.224638 -0.056612
685001 0.722245 +0.099451 +0.109395 +0.069759 +0.203955 -0.044108
685002 0.644377 +0.044230 +0.059851 +0.020133 +0.139282 -0.094613
685003 0.699292 +0.057760 +0.062899 +0.032463 +0.151245 -0.075977
685004 0.702535 +0.110974 +0.124569 +0.061723 +0.202104 -0.041960
685005 0.713733 +0.089535 +0.085050 +0.050130 +0.186039 -0.063110
685006 0.682507 +0.074825 +0.086141 +0.034656 +0.102616 -0.080058
685007 0.685160 +0.102600 +0.097339 +0.039604 +0.179399 -0.063684
685008 0.677755 +0.083122 +0.072693 +0.045695 +0.157385 -0.076681
685009 0.660860 +0.069523 +0.070142 +0.058915 +0.095634 -0.085958
685010 0.683740 +0.100354 +0.104106 +0.061157 +0.213757 -0.050659
685011 0.692269 +0.093555 +0.096159 +0.048250 +0.188725 -0.059131
685012 0.700944 +0.103711 +0.102319 +0.067896 +0.222656 -0.047909
685013 0.712598 +0.088192 +0.098344 +0.040702 +0.243457 -0.056616
685014 0.694800 +0.073767 +0.062549 +0.046574 +0.198787 -0.078540
685015 0.691805 +0.078410 +0.099467 +0.060771 +0.175509 -0.068140
685016 0.665873 +0.103813 +0.106291 +0.057540 +0.197770 -0.062496
685017 0.686690 +0.109009 +0.099060 +0.075305 +0.203389 -0.050216
685018 0.650435 +0.069092 +0.057345 +0.015491 +0.203931 -0.081905
685019 0.705115 +0.092338 +0.081470 +0.022355 +0.135925 -0.058285
685020 0.668815 +0.076436 +0.076180 +0.031698 +0.111308 -0.071582
685021 0.705998 +0.082104 +0.099365 +0.043396 +0.187638 -0.051229
685022 0.682096 +0.046855 +0.049483 +0.010063 +0.211495 -0.077409
685023 0.663570 +0.066410 +0.053487 -0.011035 +0.178613 -0.092061
```
