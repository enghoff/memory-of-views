"""Probes: the measuring instrument for every target.

A probe reads a quantity of the world out of a network's frozen internal state.
`targets` turns ground truth into what probes are trained to read, `linear`
trains them, and `metrics` scores them in the units the targets are stated in.
"""
