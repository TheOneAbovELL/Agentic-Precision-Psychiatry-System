# Amendments 1.1.0 and 1.2.0: all six biotypes (written 2026-12-25)

Written before any task recording was obtained, and before any biotype was assigned on real data.

- **Why:** the project's scope is all six biotypes. Three need task recordings that protocol 1.0.0 treated as unavailable
  (cognitive control) or defined only for the MODMA dot-probe (sad, happy, fear).
- **File:** `configs/biotype_protocol_1.2.yaml`. The locked 1.0.0 file is unchanged and stays in force for the resting-only
  runs already under way. Resting circuits, biotype definitions and gates are identical in both. 1.1.0 changed how the task
  circuits are measured; 1.2.0 changes how a person is assigned (below).

## What changes

| Circuit | Task | EEG score | Contrast |
| --- | --- | --- | --- |
| C, cognitive control | Go/NoGo | theta (4-8 Hz) source power 200-500 ms over baseline, mean of dorsolateral prefrontal and dorsal anterior cingulate | NoGo minus Go |
| NS, sad | passive face viewing | source power 300-700 ms over baseline (as for MODMA) | sad minus neutral |
| P, happy | passive face viewing | as above | happy minus neutral |
| NT, conscious threat | passive face viewing | theta wPLI between dorsal anterior cingulate and insula, 0-500 ms | fear minus neutral, equal trial counts |

- A condition needs at least 20 clean trials, or the circuit is left unmeasured for that person.
- Go/NoGo uses correct trials when the recording marks responses (a response 0.1 to 1.5 s after a stimulus answers it),
  otherwise all trials (stated per run).
- The resting frontal-theta stand-in for cognitive control is removed, so it cannot be used by mistake.
- Masked faces (NTN) stay unmeasured: that circuit defines none of the six biotypes.
- Gate G1 (reliability) for task circuits uses split halves (odd and even trials).

## Assignment rule (1.2.0)

- **Problem found in simulation:** with every circuit measured, the 1.0.0 rule (most probable biotype, at least 0.5) gave a
  biotype to about 36% of healthy people and could never assign "no dysfunction".
- **New rule, `healthy_gate`:** a biotype is possible only if the mean deviation on its defining circuits, in its direction,
  is beyond the healthy 98th percentile (spread taken from the healthy controls; with fewer than 20 controls the circuits are
  taken as independent). The probability only chooses between the biotypes that pass. If every circuit was measured and none
  passes, the result is "no dysfunction detected". About 10% of healthy people are given a biotype.
- **Why this one:** four rules were compared at that same 10% (`rule_choice.md`, criteria fixed before the first run). It found
  the most patients averaged over the five dysfunction biotypes (0.25 against 0.23 for the next best), and it is the only one
  that can find NTCC-CA- and report "no dysfunction detected".
- **What it costs:** on the other four biotypes it finds slightly fewer than the best alternative (0.25 against 0.27), and
  an NTCC-CA- label is right only about 1 time in 4.

## Limits that remain

- All task scores are EEG **proxies**. Amygdala and ventral striatum are out of reach of scalp EEG.
- Cognitive control is scored as activation only; the paper's two connectivity measures are not reproduced.
- "No dysfunction detected" is mostly people of other biotypes who were missed. It is not evidence of the sixth biotype.
- The window and band for cognitive control are a choice made here from the usual NoGo response, not taken from the paper.
