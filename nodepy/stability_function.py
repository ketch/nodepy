import numbers
import warnings
import numpy as np
import sympy
import nodepy.snp as snp

def E_polynomial(p, q=None):
    r"""
        Compute the E-polynomial discussed in Hairer & Wanner.

        For R(z) = P(z)/Q(z), the E-polynomial is

        E(y) = Q(iy) Q(-iy) - P(iy) P(-iy).

        The method is A-stable if the E-polynomial is non-negative
        for all real y.
    """
    if q is None:
        q = np.poly1d([1])

    from copy import deepcopy
    piy  = deepcopy(p)
    pmiy = deepcopy(p)
    qiy  = deepcopy(q)
    qmiy = deepcopy(q)

    for i in range(1,len(p.c)+1):
        piy.coeffs[-i] = (sympy.I)**(i-1)*piy.coeffs[-i]
        pmiy.coeffs[-i] = (-sympy.I)**(i-1)*pmiy.coeffs[-i]

    for i in range(1,len(q.c)+1):
        qmiy.coeffs[-i] = (-sympy.I)**(i-1)*qmiy.coeffs[-i]
        qiy.coeffs[-i] = (sympy.I)**(i-1)*qiy.coeffs[-i]

    Epoly = qiy*qmiy - piy*pmiy
    return Epoly

def _exact_number(c):
    """
    Return (v, exact), where v is the number c as a SymPy number.
    Floating-point numbers (Python, NumPy or SymPy) are converted exactly to
    rationals, and *exact* is False for them; it is True for integers and
    for exact SymPy numbers, which are returned unchanged.
    """
    if isinstance(c, sympy.Basic):
        if c.free_symbols:
            raise TypeError('Coefficient {} contains symbols.'.format(c))
        if isinstance(c, sympy.Float):
            return sympy.Rational(c), False
        if c.has(sympy.Float):
            return sympy.Rational(c.evalf(30)), False
        return c, True
    if isinstance(c, numbers.Integral):
        return sympy.Integer(int(c)), True
    if isinstance(c, numbers.Real):
        return sympy.Rational(float(c)), False
    raise TypeError('Coefficient {} is not a real number.'.format(c))


def _has_exact_coefficients(poly):
    """True if no coefficient of the polynomial is a floating-point number."""
    return all(_exact_number(c)[1] for c in poly.coeffs)


def _imaginary_axis_polynomial(p, q):
    r"""
        Return the polynomial `G` such that

        $$|P(iy)|^2 - |Q(iy)|^2 = G(y^2)$$

        for real `y`, where `P` and `Q` are the polynomials *p* and *q* (with
        real coefficients), as a SymPy ``Poly`` in `x=y^2`, together with a
        flag that is True if *p* and *q* have exact coefficients.  `G` is
        computed in exact arithmetic; floating-point coefficients are first
        converted exactly to rationals.
    """
    x = sympy.Symbol('x')
    exact = True

    def squared_modulus(poly):
        # P(iy) = A(y^2) + i y B(y^2), so |P(iy)|^2 = A(x)^2 + x B(x)^2.
        nonlocal exact
        c = []
        for coeff in poly.coeffs[::-1]:     # Ascending powers
            v, is_exact = _exact_number(coeff)
            exact = exact and is_exact
            c.append(v)
        A = [(-1)**(k//2)*c[k] for k in range(0, len(c), 2)]
        B = [(-1)**(k//2)*c[k] for k in range(1, len(c), 2)]
        A = sympy.Poly(A[::-1], x, extension=True)
        B = sympy.Poly(B[::-1] or [0], x, extension=True)
        return A**2 + sympy.Poly(x, x)*B**2

    G = squared_modulus(p) - squared_modulus(q)
    return G, exact


def _is_positive(c):
    """Sign of a nonzero exact real number, evaluated with guaranteed accuracy."""
    if c.is_Rational:
        return c > 0
    return bool(c.evalf(30, strict=True) > 0)


def imaginary_stability_interval(p,q=None,order=None):
    r"""
        Length of imaginary axis half-interval contained in the
        region of absolute stability of the rational function `R=p/q`;
        i.e. the largest `Y` such that `|R(iy)|\le 1` for all `y` in `[0,Y]`.
        Returns 0 if `|R(iy)|>1` for all small `y>0`, and ``numpy.inf`` if
        `|R(iy)|\le 1` for all real `y`.

        The polynomial `G(x)` with `G(y^2) = |P(iy)|^2-|Q(iy)|^2` is formed
        in exact arithmetic, and the interval ends at its smallest positive
        root of odd multiplicity (where it changes sign), which is found by
        exact square-free factorization and real-root isolation.  No
        tolerance is involved.

        Because `R(z)` approximates `\exp(z)`, `G` has a root of high
        multiplicity at `x=0`: if `R(z) = \exp(z) + O(z^{p+1})`, the
        coefficients of `x^m` with `2m \le p` vanish.  When *p* or *q* has
        floating-point coefficients, these coefficients are only close to
        zero, and taken literally they can change the answer completely.
        Such coefficients must therefore be accompanied by *order*, the
        order `p` of approximation; the coefficients that it forces to
        vanish are set to zero, and the rest are converted exactly to
        rationals.  For exact coefficients *order* is optional; if it is
        given, ValueError is raised unless those coefficients vanish.

        For coefficients that are irrational (for instance involving
        `\sqrt{3}`), the zero coefficients and the square-free factorization
        are still exact, but the roots of each square-free factor are
        isolated after rounding its coefficients to 50 digits.

        **Examples**::

            >>> from nodepy import rk
            >>> rk4 = rk.loadRKM('RK44')
            >>> rk4.imaginary_stability_interval() #doctest: +ELLIPSIS
            2.8284271247...
            >>> rk4.imaginary_stability_interval(mode='float') #doctest: +ELLIPSIS
            2.8284271247...
            >>> from nodepy import stability_function
            >>> p, q = stability_function.pade_exp(2, 2)
            >>> stability_function.imaginary_stability_interval(p, q)
            inf
    """
    if q is None:
        q = np.poly1d([1])

    G, exact = _imaginary_axis_polynomial(p, q)
    x = G.gen
    coeffs = G.all_coeffs()[::-1]       # Ascending powers of x
    if order is not None:
        n_vanish = min(order//2 + 1, len(coeffs))   # Coefficients of x^m, 2m <= order
        if exact:
            if any(c != 0 for c in coeffs[:n_vanish]):
                raise ValueError('p/q does not approximate exp(z) to order {}.'.format(order))
        else:
            coeffs[:n_vanish] = [sympy.Integer(0)]*n_vanish
    elif not exact:
        raise ValueError('p or q has floating-point coefficients; pass the order '
                         'to which p/q approximates exp(z) as the argument order.')

    # Divide by the largest power of x that divides G; this does not change
    # the sign of G for x > 0.
    nonzero = [m for m, c in enumerate(coeffs) if c != 0]
    if not nonzero:                     # |R(iy)| = 1 for all y
        return np.inf
    coeffs = coeffs[nonzero[0]:nonzero[-1]+1]
    if _is_positive(coeffs[0]):         # |R(iy)| > 1 for small y > 0
        return 0.
    G = sympy.Poly(coeffs[::-1], x, extension=True)

    # G(0) < 0.  The interval ends at the smallest positive root of a
    # square-free factor of odd multiplicity.
    x_end = None
    for factor, multiplicity in G.sqf_list()[1]:
        if multiplicity % 2 == 0:
            continue
        if not factor.get_domain().is_QQ and not factor.get_domain().is_ZZ:
            factor = sympy.Poly([sympy.Rational(c.evalf(50)) for c in factor.all_coeffs()],
                                x, domain=sympy.QQ)
        roots = [(a, b) for (a, b), _ in factor.intervals(inf=0) if b > 0]
        if not roots:
            continue
        a, b = min(roots)
        a, b = factor.refine_root(a, b, eps=b/sympy.Integer(10)**20)
        if x_end is None or a < x_end:
            x_end = a
    if x_end is None:
        return np.inf
    return float(sympy.sqrt(x_end).evalf(20))


def real_stability_interval(p,q=None,eps=1.e-12):
    r"""
        Length of negative real axis interval contained in the
        method's region of absolute stability.

        **Examples**::

            >>> from nodepy import rk
            >>> rk4 = rk.loadRKM('RK44')
            >>> I = rk4.real_stability_interval()
            >>> print("{:.10f}".format(I))
            2.7852935634
            >>> rkc = rk.RKC1(2)
            >>> rkc.real_stability_interval()
            8.0
    """
    if q is None: q = np.poly1d([1.])

    # Find points where p = +/- q
    pmq = p-q
    ppq = p+q
    pmq_roots = np.array([-x.real for x in pmq.r if abs(x.imag)<eps and x.real<0])
    ppq_roots = np.array([-x.real for x in ppq.r if abs(x.imag)<eps and x.real<0])
    roots = np.hstack((pmq_roots,ppq_roots))
    roots = np.unique(roots)

    z = -roots[0]/2.
    if np.abs(p(z)/q(z))>1.+eps:
        return 0.

    for i in range(len(roots)-1):
        z = -(roots[i]+roots[i+1])/2
        if np.abs(p(z)/q(z))>1.+eps:
            return float(roots[i])
    z = -roots[-1]*2
    if np.abs(p(z)/q(z))>1.+eps:
        return float(roots[-1])
    return np.inf


def plot_stability_region(p,q,N=200,color='r',filled=True,bounds=None,
                          plotroots=False,alpha=1.,scalefac=1.,fignum=None):
    r"""
        Plot the region of absolute stability of a rational function; i.e. the set

        `\{ z \in C : |\phi (z)|\le 1 \}`

        Unless specified explicitly, the plot bounds are determined automatically, attempting to
        include the entire region.  A check is performed beforehand for
        methods with unbounded stability regions.
        Note that this function is not responsible for actually drawing the
        figure to the screen (or saving it to file).

        **Inputs**:
            - p, q  -- Numerator and denominator of the stability function
            - N       -- Number of gridpoints to use in each direction
            - color   -- color to use for this plot
            - filled  -- if true, stability region is filled in (solid); otherwise it is outlined
            - plotroots -- if True, plot the roots and poles of the function
            - alpha -- transparency of contour plot
            - scalefac -- factor by which to scale region (often used to normalize for stage number)
            - fignum -- number of existing figure to use for plot

    """
    import matplotlib.pyplot as plt

    # Convert coefficients to floats for speed
    p = snp.to_float_poly1d(p)
    q = snp.to_float_poly1d(q)

    if bounds is None:
        from nodepy.utils import find_plot_bounds
        # Check if the stability region is bounded or not
        m,n = p.order,q.order
        if (m < n) or ((m == n) and (abs(p[m])<abs(q[n]))):
            warnings.warn('The stability region is unbounded.', stacklevel=2)
            if m > 0:
                bounds = (-10*m,m,-5*m,5*m)
            else:
                bounds = (-10,1,-5,5)
        else:
            stable = lambda z : np.abs(p(z)/q(z))<=1.0
            bounds = find_plot_bounds(stable,guess=(-10,1,-5,5))
            if np.min(np.abs(np.array(bounds)))<1.e-14:
                warnings.warn('No stable region found; is this method zero-stable?', stacklevel=2)

        if (m == n) and (abs(p[m])==abs(q[n])):
            warnings.warn('The stability region may be unbounded.', stacklevel=2)

    # Evaluate the stability function over a grid
    x=np.linspace(bounds[0],bounds[1],N)
    y=np.linspace(bounds[2],bounds[3],N)
    X=np.tile(x,(N,1))
    Y=np.tile(y[:,np.newaxis],(1,N))
    Z=X+Y*1j
    R=np.abs(p(Z*scalefac)/q(Z*scalefac))

    # Plot
    h = plt.figure(fignum)
    if filled:
        plt.contourf(X,Y,R,[0,1],colors=color,alpha=alpha)
    else:
        plt.contour(X,Y,R,[0,1],colors=color,alpha=alpha,linewidths=3)
    if plotroots: plt.plot(np.real(p.r),np.imag(p.r),'ok')
    if len(q)>1: plt.plot(np.real(q.r),np.imag(q.r),'xk')
    plt.plot([0,0],[bounds[2],bounds[3]],'--k',linewidth=2)
    plt.plot([bounds[0],bounds[1]],[0,0],'--k',linewidth=2)
    plt.axis('Image')
    return h


def plot_order_star(p,q,N=200,bounds=(-5,5,-5,5), plotroots=False,
                color=('w','b'),fignum=None):
    r""" Plot the order star of a rational function
        i.e. the set

        $$ \{ z \in C : |R(z)/exp(z)|\le 1 \} $$

        where $R(z)=p(z)/q(z)$ is the stability function of the method.

        **Input**: (all optional)
            - N       -- Number of gridpoints to use in each direction
            - bounds  -- limits of plotting region
            - color   -- color to use for this plot
    """
    # Convert coefficients to floats for speed
    p = snp.to_float_poly1d(p)
    q = snp.to_float_poly1d(q)


    import matplotlib.pyplot as plt
    x=np.linspace(bounds[0],bounds[1],N)
    y=np.linspace(bounds[2],bounds[3],N)
    X=np.tile(x,(N,1))
    Y=np.tile(y[:,np.newaxis],(1,N))
    Z=X+Y*1j
    R=np.abs(p(Z)/q(Z)/np.exp(Z))

    h = plt.figure(fignum)
    plt.contourf(X,Y,R,[0,1,1.e299],colors=color)
    if plotroots: plt.plot(np.real(p.r),np.imag(p.r),'ok')
    plt.plot([0,0],[bounds[2],bounds[3]],'--k')
    plt.plot([bounds[0],bounds[1]],[0,0],'--k')
    plt.axis('Image')
    return h


def pade_exp(k,j):
    """
    Return the Pade approximation to the exponential function
    with numerator of degree k and denominator of degree j.

    **Example**::

        >>> from nodepy import stability_function
        >>> p, q = stability_function.pade_exp(2,3)
        >>> p
        poly1d([1/20, 2/5, 1], dtype=object)
        >>> q
        poly1d([-1/60, 3/20, -3/5, 1], dtype=object)

    """
    from sympy import Rational
    one = Rational(1)
    Pcoeffs=[one]
    Qcoeffs=[one]
    for n in range(1,k+1):
        newcoeff=Pcoeffs[0]*(k-n+one)/(j+k-n+one)/n
        Pcoeffs=[newcoeff]+Pcoeffs
    P=snp.poly1d(Pcoeffs)
    for n in range(1,j+1):
        newcoeff=-one*Qcoeffs[0]*(j-n+one)/(j+k-n+one)/n
        Qcoeffs=[newcoeff]+Qcoeffs
    Q=snp.poly1d(Qcoeffs)
    return P,Q

def taylor(p):
    r"""
        Return the Taylor polynomial of the exponential, up to order p.

        **Example**::

            >>> from nodepy import stability_function
            >>> stability_function.taylor(3)
            poly1d([1/6, 1/2, 1, 1], dtype=object)


poly1d([-1/60, 3/20, -3/5, 1], dtype=object)
    """
    from sympy import factorial

    coeffs = np.array( [1/factorial(k) for k in range(p+1) ] )

    return snp.poly1d(coeffs[::-1])

if __name__ == "__main__":
    import doctest
    doctest.testmod()

