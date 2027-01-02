# POMM CPU-only package

This directory contains the portable CPU implementation. `POMM.py` calls the
native routines built from `libPOMM.c`; it does not require a GPU framework or
an alternate computation module.

## Build

```sh
make
```

This creates `libPOMM.so` beside `POMM.py`, where the Python module expects to
find it. Run `make clean` to remove generated native files.

If the Mac linker rejects the macOS 27 SDK with an unknown architecture
error, use an installed compatible SDK. On this Mac:

```sh
make -B 'CC=cc -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk'
```

## Python dependencies

```sh
python3 -m pip install -r requirements.txt
```

Graphviz's `dot` command is optional and is needed only by functions that
render transition diagrams.

## Stage 4 defaults

The CPU-only search uses S9 (0.9, 0.5, 0.2, then priority merging), with
the same 0.005 merge margin as the main search.

- R4 fully refits pairs for up to 500 Baum–Welch iterations. The refit
  pool detects physical cores. Set `refitWorkers` to override it without
  changing the eight-pair follow-up and priority batches.
- G3 keeps transitions sparse between commits. Returned and checkpointed
  matrices remain dense. Set `sparseStage4=False` for dense maintenance.
- G5a caps G1c sampling at 5,000 draws for the first exploratory pairwise
  pass only. With the default 10,000 samples, G1c checks at 250, 1,000
  and 2,500 draws before that cap. Later passes can continue beyond 5,000;
  the fresh final test uses all 10,000 draws.
- Group refits work out the usable connections once per merged model. Set
  `plannedGroups=False` for the older, slower routine; the results are the
  same. Run `make` after updating, because `POMM.py` needs the new library.
- With `fnSave`, checkpoints are written at each threshold and otherwise at
  most every ten minutes.

Use `stage4FirstPass=None` to remove the first-pass cap. G5b, G5c and G5d
are also available (2,500, 1,000 and 2,000 draws). To resume a checkpoint
from the old CPU package, use `stage4Schedule="baseline"` and
`stage4MaxSteps=None` with the original `bwMaxSteps` (normally 10,000).
Checkpoints with incompatible sampling or iteration settings are rejected.

Run the tests from this directory so Python imports the CPU-only package:

```sh
python3 -m unittest discover -b
```
