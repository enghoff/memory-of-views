"""The memory of views (docs/memory-of-views.md): from one ordinary camera's video, a store of
the regions it saw, and for a thing shown to it, where it was last seen and whether it is gone. One program:
`python -m percept.views`. Each part sits behind a small interface (`proposer`, `descriptor`, `store`, `twoview`,
`rule`), `system` joins them, `inputs` names every piece of privileged help, and `score` is the hidden-or-gone
instrument, which imports nothing else of this package."""
