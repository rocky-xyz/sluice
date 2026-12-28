# configs

The council's settings, one file per version. A change is a new version, so
every change can be diffed and reverted; a version that has been run is never
edited in place (its digest, a hash of the file, is part of its run ids).

`council/vN.toml` configures the multi-model council (docs in the README): the
models that each weigh three scenarios, the Claude chair, the bands and the
prompts, and the pipeline version whose analysts run first. `council/CURRENT`
names the version `sluice` runs. The council runs only for decisions made now,
never in a backtest.

`pipeline/v3.toml` is that pipeline version: the analysts' models, prompts and
tool-call limits. It is kept byte for byte as it was at the tag `research-final`, so its digest
and cached answers stay valid; it still holds the settings of roles sluice
no longer runs (the debate, the research manager, follow-up questions), which
are read and ignored.

Both folders are shipped inside the package, so an installed sluice runs the
council its version was released with; in a checkout these files are read.
