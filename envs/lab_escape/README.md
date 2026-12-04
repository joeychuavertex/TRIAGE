# Lab Escape

A text adventure in which every locked door needs a calculation. It is a NeMo Gym resources server.

It was built from two failure analyses of Qwen3-8B (see `results/base/blade/` and `results/base/blade_tales/`):

- **GPQA Diamond**: the model gets a derivation right in some repeats and slips in others. It picks a linear rule
  where an exponential one is needed, inverts a ratio, or ignores a quantity it was given.
- **TALES**: the model does not act on what the game just said. A rejected command is repeated or rephrased.

## The game

You are locked in a lab. Each locked door has a dial that takes one number.

| part | what it is | which failure it exercises |
|---|---|---|
| machine | Its rule has to be found by testing it. One test shows one input and its output: "2 cells at the start, 6 cells after 1 h". That fits both x3 per hour and +4 per hour, so a second test is needed. Pumps are direct or inverse. | wrong functional form, ratio the wrong way |
| givens | On notes in different rooms: the starting amount, the working input. | carrying facts across turns |
| modifier | From 3 steps up. A note at the far end of the wing from the door: "the incubator runs at half speed". | ignored given |
| conversion | From 4 steps up. "The dial counts flasks, not cells. One flask holds 3 cells." | ratio the wrong way |
| distractors | Notes about other bays: another schedule, another bay's maintenance notice, noise. | using the wrong given |
| verbs | In `lab` mode each game has its own verbs (for example `survey`, `assay`, `latch`). `read`, `use`, `set` get `I don't know the verb "read".` and `help` lists the right ones. | acting on the game's reply |
| dial feedback | A wrong entry gets the gauge's reading, `LOW` or `HIGH`, and a warning lamp. No hint. | correcting from feedback |

A wrong entry far too high (more than 4 times the answer) wrecks the machine and ends the game. So does a third
wrong entry on one door.

### Every wrong value has a name

When a puzzle is built, the value each slip would give is computed. The puzzle is kept only if all of them differ
from each other and from the answer. Example, seed 3000007 of the example data: 3 cells, x2 per hour, 6 hours at
double speed, one flask = 3 cells.

| what the player did | dial value |
|---|---|
| correct: 3 x 2^12 / 3 | 4096 |
| `wrong_rule`: linear instead of exponential, fitted to one test (+2 per hour from the 1 h test, +3 from the 2 h test) | 9 or 13 |
| `ignored_modifier`: skipped the double-speed note | 64 |
| `inverted_modifier`: half speed instead of double | 8 |
| `ignored_conversion`: answered in cells | 12288 |
| `inverted_ratio`: multiplied by 3 instead of dividing | 36864 |
| `used_distractor`: took Bay 9's schedule (9 hours) | 262144 |

Anything else is labelled `other` (two slips at once, an arithmetic error, a guess).

### Difficulty knobs (`GameConfig` in `game.py`)

| knob | values | meaning |
|---|---|---|
| `doors` | 1-3 | locked doors in a row, each with its own wing and puzzle |
| `steps` | 2, 3, 4 | 2: rule + given. 3: + far modifier. 4: + conversion |
| `rule` | `growth`, `ratio`, `mixed` | linear or exponential incubator; direct or inverse pump |
| `spread` | 1-4 | moves between the door and the modifier note; also the size of the wing |
| `distractors` | 0-3 | notes about other bays, per door |
| `verbs` | `lab`, `plain` | game-specific verbs found with `help`, or `read` / `test` / `set` |
| `seed` | any integer | same config, same game |

## Play it yourself

```
python ui.py          # browser: http://127.0.0.1:8765, standard library only
python play.py        # terminal
```

`ui.py` serves one page (`ui.html`) with two views. **Point and click**: buttons for every note, machine test and
exit, a map of the rooms visited so far, a notebook that keeps every note and test reading, and the dial with its
three warning lamps. Each click sends the same command a model would type, shown in the log. **Text only**: the
log and a command box, which is what the model gets, including having to find this lab's verbs with `help`.
The new-game dialog sets the seed and every difficulty knob. When the game ends, a debrief shows each door's
answer, how it is worked out, and the slip behind each wrong entry; none of that is sent to the page before the end.

## Reward

Whole episodes (`lab_escape_gymnasium_agent`), as a share of the doors in the game:

| a door is opened on | reward for that door |
|---|---|
| the first entry | 1.0 |
| the second entry | 0.5 |
| the third entry | 0.25 |
| never, or a fatal entry | 0 |

One decision (`lab_escape_simple_agent`): the prompt is a game in progress and the model gives the next command.

| the command is | reward |
|---|---|
| a dial entry, correct | 1.0 / 0.5 / 0.25 by how many entries this door has had |
| a dial entry, wrong or fatal | 0 |
| anything else that reveals something new, or moves towards something unseen in this wing | 0.2 (`step_reward`) |
| anything else, including a command the game does not understand | 0 |

### Why there are two modes

GRPO needs each rollout to be one unbroken token sequence. Qwen3's chat template drops the reasoning
of earlier turns once the next observation arrives, so a multi-turn episode in thinking mode is not one. That is
read from the model's `tokenizer_config.json`; it was not tried on a GPU. One decision is one model call, so it trains as it is, and all samples of a GRPO group face the
same state. Whole episodes are for measuring.

## Files

| file | what |
|---|---|
| `game.py` | puzzles and their slip table, the map, the parser, dial feedback, scoring. Pure Python |
| `solver.py` | wins any game from the text alone: reads `help`, walks the map, reads every note, tests each machine twice, computes, dials. `python solver.py --seeds 0-499 --doors 2 --steps 4` |
| `generator.py` | writes input rows: `episodes` or `decisions` |
| `app.py` | the NeMo Gym server: `/reset`, `/step`, `/close` for episodes, `/verify` for decisions |
| `configs/lab_escape.yaml` | server and the two agents |
| `data/example.jsonl`, `data/example_decisions.jsonl` | 5 episode rows, 8 decision rows |
| `ui.py`, `ui.html` | the browser UI for a human player: `python ui.py` |
| `tests/` | 31 tests: `gym env test --resources-server lab_escape` |

## Metrics

Every episode's `info` holds one record per door with each dial entry, its outcome and its slip.
`analysis/lab_escape_report.py` turns rollouts into first-try accuracy, correction rate after feedback, fatal
entries and a count per slip, with an optional `--baseline` column for before and after training.

## Licensing

Code: Apache 2.0. Data: generated by `generator.py`, Apache 2.0. Dependency: nemo_gym (Apache 2.0).
