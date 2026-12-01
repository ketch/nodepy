
.. _changes:

Changes since version 1.2.0
====================
Changes that can affect results or existing code
------------------------------------------------
- ``imaginary_stability_interval`` gave wrong results, usually a spurious
  value close to 0, when the stability polynomial has floating-point
  coefficients: with ``mode='float'``, and with the default
  ``mode='exact'`` for methods whose coefficients are stored as floats.
  For example, RK44 gave 0.0003 instead of 2.83 with ``mode='float'``,
  Tsit5 gave 0 instead of 0.478, and GL3 gave 0 instead of infinity.  For
  methods with many stages (such as ``SSPRK3(64)``) the result was
  inaccurate in both modes.  The function now forms
  `|P(iy)|^2-|Q(iy)|^2` exactly as a polynomial in `y^2` and finds where it
  first changes sign by exact real-root isolation, without any tolerance.
  For floating-point coefficients, the coefficients that vanish because
  `R(z)` approximates `\exp(z)` to order `p` are set to zero; `p` is the
  new argument *order*, which defaults to the method's
  ``linear_order()``.
- In exact mode, ``imaginary_stability_interval`` is much faster; for
  ``SSPRK3(25)`` it takes a fraction of a second instead of many minutes.
- The *eps* argument of ``imaginary_stability_interval`` has been removed.
  ``stability_function.imaginary_stability_interval(p, q)`` requires
  *order* when *p* or *q* has floating-point coefficients.
=======
- Coefficients that are published as rational numbers but only
  approximate the coefficients of a method (so that they do not satisfy
  the order conditions exactly) are now stored as floating-point numbers;
  see ``loadRKM``.  This affects CMR6, whose weights ``b`` and ``bhat``
  were exact while ``A`` was already floating point, and the 2R/3R methods
  of Kennedy, Carpenter and Lewis in ``load_low_storage`` (RK34[2R]C,
  RK45[2R]C, RK45[3R]C, RK58[3R]C, RK59[2R]S).
- ``shu_osher_to_butcher`` returns float64 arrays when *alpha* or *beta*
  contains floating-point numbers, instead of arrays of SymPy Floats with
  dtype object.  The values are the correctly rounded results of an exact
  solve.  This affects methods defined by floating-point Shu-Osher arrays,
  such as SSP22star, SSP63 and RK45[2N].

New features
------------
- ``RungeKuttaMethod.linear_order`` returns the order of accuracy for
  linear constant-coefficient problems, i.e. the largest `p` with
  `R(z) = \exp(z) + O(z^{p+1})`.  It can exceed the classical order; for
  example, NSSP32 has order 2 and linear order 3.
- ``nodepy.snp.has_floats`` tells whether any entry of an array is a
  floating-point number, including SymPy Floats stored in arrays with
  dtype object (which ``is_exact`` reports as exact).

What's new in version 1.2
=========================

Requirements and packaging
--------------------------
- Requires Python 3.10 or later and NumPy 2.0 or later.  Tested with
  Python 3.10, 3.13 and 3.14.
- NodePy is now licensed under the BSD 3-Clause License.
- The wheel again includes the method coefficient files in
  ``nodepy/method_coefficients``, which the 1.1.1 packages on PyPI omitted.
- All package metadata is in ``pyproject.toml``; ``setup.py`` has been removed.
  Install with ``pip install .`` instead of ``python setup.py install``.
- The undeclared dependency on ``six`` has been removed.

Changes that can affect results or existing code
------------------------------------------------
- Order conditions are evaluated directly instead of through generated code.
  ``order()`` has no upper limit on the order it can determine (the generated
  code omitted some conditions of orders 11 to 14, so ``order()`` could report
  an order a method does not have), and ``extremely_high_order`` is ignored.
  ``principal_error_norm`` now works for methods of order 10 and higher.
  Exact computations are much faster.
- The default tolerance of ``order()``, and of ``error_metrics`` and the
  accuracy-efficiency functions that pass it on, is now 1e-13 instead of 1e-14.
- Problems are reported with ``warnings.warn`` instead of ``print``, and many
  conditions that used to print a message and continue now raise an exception:
  reaching ``max_steps``, unknown controller types, problem names, file names
  and low-storage types, ``errtol`` without an error estimator, and calling a
  time stepper on a method that has none.  Invalid arguments to the low-storage
  classes raise ``ValueError``, and the controller-stability plots raise
  ``NotImplementedError`` for implicit pairs.
- ``error_metrics`` no longer prints the order of the method.  For
  ``ExplicitRungeKuttaPair``, ``D`` is now the largest coefficient in
  magnitude, as for ``RungeKuttaMethod``, instead of the largest signed
  coefficient.  This changes ``D`` for Fehlberg45, Zonneveld43, Tsit5, CK5,
  HH5, HH5S and DP5.
- ``plot_stability_region`` for linear multistep and two-step Runge-Kutta
  methods draws in a new figure unless given ``fignum``, and returns the figure.
- ``TwoRRungeKuttaMethod.lstype`` is ``'2R'`` or ``'3R'`` instead of
  ``'2R+_pair'``.
- ``__num__`` converts all coefficient arrays of linear multistep and two-step
  Runge-Kutta methods, not only the first one.

Bundled methods
---------------
- SSP53 is replaced by an optimal SSP(5,3) method whose coefficients are
  known exactly, with the same SSP coefficient.  The published coefficients
  satisfied the order conditions only to about 1e-10, so ``order()``
  returned 0.  The Butcher coefficients differ from the published ones by
  up to 2e-3.
- SSP54 uses the optimal method, computed to 700 digits (SSP coefficient
  1.50818004918980).  The previous coefficients were about 4e-10 from the
  optimum.
- SS3: ``b`` and ``bhat`` are swapped, so that it is a 3(2) pair.
- The two-step Runge-Kutta method ``order5`` has been recomputed to double
  precision.
- Lambert65 has been removed; it has order 2 even in exact arithmetic.
- Corrected references for SSP54 and SSP63.

Other bug fixes
---------------
- ``ODESolver`` updates the solution after every accepted adaptive step,
  starts from ``ivp.t0`` by default, and lands exactly on output times.
- Butcher-form steps evaluate the right-hand side ``s`` times per step instead
  of ``1+s(s-1)/2`` times.
- ``imaginary_stability_interval`` no longer returns 0 for every A-stable
  method.
- ``TwoStepRungeKuttaMethod.stability_matrix`` had the wrong sign of ``b``.
- Many fixes for low-storage methods, dense output, pairs, exact
  coefficients, Python 3.13 and NumPy 2.

New features
------------
- ``rooted_trees.tree_ids`` and related functions list rooted trees of any
  number of nodes.
- ``nodepy.snp`` has helpers for exact and floating-point values:
  ``is_exact``, ``to_float``, ``to_float_poly1d``, ``maximum`` and ``max_abs``.

Testing and documentation
-------------------------
- Tests run with pytest (doctests, unit tests and the example notebooks), on
  GitHub Actions, with coverage reported to Codecov.
- New tests check every bundled method against its documented order.
- The documentation builds again on Read the Docs, and equations render.
- The citation instructions include the JOSS paper.

What's new in version 1.1
=========================
- Fix the Shu-Osher coefficients of SSP22 and SSP33.
- More accurate coefficients for SSP54.
- Generate code for the Runge-Kutta order conditions in MATLAB and JuMP.
- Many fixes to the documentation.

What's new in version 1.0
=========================
- Improvements to low-storage RK methods (thanks to @ranocha)
- Updates for compatibility with newer versions of Sympy
- Embedded pairs for SSP methods (thanks to @ranocha)
- Some additional tests
- Many improvements to the documentation and examples, suggested by reviewer @fruzsinaagocs
- NodePy no longer officially supports Python 2.x, although virtually everything still works in Python 2.7.

What's new in version 0.9
=========================
- Implicit extrapolation Runge-Kutta methods
- Updates for compatibility with Sympy
- Test for algebraic stability of RK methods
- Conversion from Shu-Osher to Butcher form now also works for implicit methods
- Add coefficients of two additional RK4(3) embedded pairs

What's new in version 0.8
=========================

- Compute E-polynomial for RK methods
- Plot step size controller stability for explicit RK pairs
- Now possible to integrate complex solutions
- Many new specific ODE methods added
- Fixed some bugs in generation of trees and order conditions of very high order
- Added some new example notebooks
- Compatibility with Matplotlib 3

What's new in version 0.7
=========================
*Released November 29, 2016*

- Support for Python 3 (thanks to Github user @alexfikl)
- Dense output for Runge-Kutta methods.
- Removal of a circular dependency.

What's new in Version 0.6.1
===========================
*Released May 14, 2015*

- Two algorithms for computing optimal downwind perturbations of Runge-Kutta methods.  One relies on CVXPY for solving linear programs.
- The Numipedia project has been moved to its own repository: https://github.com/ketch/numipedia
- Many new doctests; >80% test coverage.
- Many improvements to the two-step RK module, including stability region plots for arbitrary methods.
- Three-step RK methods removed from master (because most of the module was not working).
- Pretty-printing of linear multistep methods.
- New methods:
  - Several very-high-order RK methods
  - Some singly diagonally-implicit RK methods
  - Nystrom and Milne-Simpson families of multistep methods
- load_ivp() works similarly to load_RKM() (returns a dictionary).
- Improved computation of maximum linearly stable step sizes for semi-discretizations.
- Many bug fixes.

What's new in Version 0.6
=========================
Version 0.6 is a relatively small update, which includes the following:

- Computation of optimal perturbations (splittings) of Runge-Kutta methods
- Additive linear multistep methods
- More accurate calculation of imaginary stability intervals
- Rational coefficients for more of the built-in RK methods
- Faster computation of stability polynomials
- More general deferred correction methods
- Fixed major bug in deferred correction method construction
- Continuous integration via Travis-CI
- Added information on citing nodepy
- Corrections to the documentation
- Updates for compatitibility with sympy 0.7.6
- Fixed bug involving non-existence of alphahat attribute
- minor bug fixes

What's new in Version 0.5
=========================
*Released: Nov. 4, 2013*

Version 0.5 is a relatively small update, which includes the following:

* More Runge-Kutta methods available in rk.loadRKM(), including the 8(7) Prince-Dormand pair
* Lots of functionality and improvements for studying internal stability of RK methods
* Shu-Osher arrays used to construct an RK method are now stored and (by default) used for timestepping
* Ability to compute the effective order of a RK method
* More accurate computation of stability region intervals
* Use exact arithmetic (sympy) in many more functions
* Generation of Fortran code for order conditions
* Refactoring of how embedded Runge-Kutta pairs and low-storage methods are represented internally
* Plotting functions return a figure handle
* Better pretty-printing of RK methods with exact coefficients
* Updates for compatibility with sympy 0.7.3
* Improved reducibility for RK pairs
* More initial value problems
* Several bug fixes
* Automated testing with Travis

What's new in Version 0.4
=========================
*Released: Aug. 28, 2012*

Version 0.4 of NodePy inclues numerous bug fixes and new features.
The most significant new feature is the use of exact arithmetic for
construction and analysis of many methods, using SymPy.  Because exact
arithmetic can be slow, NodePy automatically switches to floating point
arithmetic for some operations, such as numerical integration of initial value
problems.  If you find operations that seem excessively slow let me know.
You can always revert to floating-point representation of a method by
using method.__num__().

Other new features and fixes include:

    * Improvements to linear multistep methods:
        * Stability region plotting
        * Zero-stability
        * `A(\alpha)`-stability angles
    * Automatic selection of plotting region for stability region plots
    * Code base now hosted on Github (github.com/ketch/nodepy)
    * Documentation corrections
    * Use MathJax (instead of jsMath) in docs
    * Much greater docstring coverage
    * Many more examples in docs (can be run as doctests)
        * For example, 95 doctests covering 25 items in runge_kutta_method.py
    * Extrapolation methods based on GBS (midpoint method) -- thanks to Umair bin Waheed
    * Construction of simple linear finite difference matrices
    * Analysis of the potential for parallelism in Runge-Kutta methods
        * Number of sequentially-dependent stages
        * Plotting of stage dependency graph
    * Automatic reduction of reducible Runge-Kutta methods
    * A heuristic method for possibly-optimal splittings of Runge-Kutta methods
      into upwind/downwind parts
    * Fix bugs in computation of stability intervals
    * Fix bugs in stability region plotting
    * New examples in nodepy/examples/
    * Spectral difference matrices for linear advection -- thanks to Matteo Parsani
