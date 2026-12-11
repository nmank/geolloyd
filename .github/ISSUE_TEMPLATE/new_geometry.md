---
name: New geometry
about: Propose a distance and mean to add as a built-in geometry
title: "New geometry: "
labels: geometry
---

**Points.** What is a point, and what shape does it have as an array (for example
`(n, d)` unit vectors or `(n, d, d)` SPD matrices)?

**Distance (loss).** The per-point loss that `distance(X_batch, centers)` returns.

**Mean.** The minimiser of the summed loss: closed form or iterative? With a reference,
if there is one.

**Consistency.** Exact, exact up to an iteration's tolerance, or approximate? Is the
square root of the loss a metric (for `bounds="sqrt-metric"`)?

**Dependencies.** numpy/scipy only, or does it need POT, PyTorch or another package?

**Use case.** What data would you cluster with it, and is there existing software that
does this?

**Would you like to implement it?** See `CONTRIBUTING.md`, "Adding a geometry".
