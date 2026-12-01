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

def _log2_abs(c):
    """log2(|c|) for a nonzero float or exact value, without underflow."""
    if isinstance(c, sympy.Basic):
        return float(sympy.log(abs(sympy.N(c)), 2))
    return float(np.log2(abs(c)))


def _imaginary_axis_coefficients(p, q):
    r"""
        Return arrays G and B, a scale factor `c`, and the scaled
        floating-point coefficients of *p* and *q* (in ascending order and
        of equal length), such that

        $$|P(icy)|^2 - |Q(icy)|^2 = \sum_m G_m y^{2m}$$

        for real `y`, where `P` and `Q` are the polynomials *p* and *q*
        with real coefficients.  (The odd powers of `y` cancel.)
        `B_m` is the sum of the magnitudes of the terms that make up
        `G_m`, so that `|G_m|/B_m` measures the cancellation in `G_m`.

        The scale factor `c` is a power of 2, chosen so that the leading
        coefficient of the scaled polynomials is close to 1.  Without it,
        the coefficients of methods with many stages under- or overflow.
        Scaling by a power of 2 introduces no rounding error.

        `G_m` is computed in exact arithmetic and then rounded to floating
        point.  Floating-point coefficients of *p* and *q* are converted
        exactly to fractions first: many of the `G_m` cancel heavily for
        methods with many stages, so computing them in floating point would
        make them inaccurate.
    """
    from fractions import Fraction

    pc = list(p.coeffs[::-1])   # Ascending powers
    qc = list(q.coeffs[::-1])

    # Choose c = 2^e with |lead|*c^deg close to 1 for p or q, whichever
    # gives the smaller c.
    exponents = [-_log2_abs(cs[-1])/(len(cs)-1)
                 for cs in (pc, qc) if len(cs) > 1 and not snp.is_zero(cs[-1])]
    e = int(round(min(exponents))) if exponents else 0
    for cs in (pc, qc):
        for k in range(len(cs)):
            if isinstance(cs[k], sympy.Basic):
                cs[k] = cs[k]*sympy.Integer(2)**(e*k)
            else:
                cs[k] = np.ldexp(cs[k], e*k)

    n = max(len(pc), len(qc))
    pc += [0]*(n-len(pc))
    qc += [0]*(n-len(qc))
    pf = snp.to_float(pc)
    qf = snp.to_float(qc)
    if any(isinstance(x, sympy.Basic) for x in pc+qc):
        exact = lambda x: x if isinstance(x, sympy.Basic) else sympy.Rational(float(x))
    else:
        exact = lambda x: Fraction(float(x))
    pc = [exact(x) for x in pc]
    qc = [exact(x) for x in qc]

    G = []
    B = np.zeros(n)
    for m in range(n):
        g = 0
        for j in range(max(0, 2*m-n+1), min(2*m, n-1)+1):
            k = 2*m-j
            # The coefficient of y^(2m) in P(iy)*P(-iy) is the sum of
            # i^j (-i)^k p_j p_k = (-1)^(m-j) p_j p_k over j+k = 2m.
            sign = 1 if (m-j) % 2 == 0 else -1
            g += sign*(pc[j]*pc[k] - qc[j]*qc[k])
            B[m] += abs(pf[j]*pf[k]) + abs(qf[j]*qf[k])
        G.append(g)
    return snp.to_float(G), B, 2.0**e, pf, qf


def imaginary_stability_interval(p,q=None,tol=1.e-12):
    r"""
        Length of imaginary axis half-interval contained in the
        region of absolute stability of the rational function `R=p/q`;
        i.e. the largest `Y` such that `|R(iy)|\le 1` for all `y` in `[0,Y]`.
        Returns 0 if `|R(iy)|>1` for all small `y>0`, and ``numpy.inf`` if
        `|R(iy)|\le 1` for all real `y`.

        The function finds where `|P(iy)|^2-|Q(iy)|^2`, a polynomial in
        `x=y^2`, changes sign from non-positive to positive.  Because
        `R(z)` approximates `\exp(z)`, this polynomial has a root of high
        multiplicity at `x=0`.  A coefficient of it that is smaller than
        *tol* times the sum of the magnitudes of the terms that form it is
        treated as zero, so that rounding errors in floating-point
        coefficients of *p* and *q* do not create spurious roots near 0.
        The polynomial is formed in exact arithmetic (floating-point
        coefficients are converted exactly to fractions).  Its roots are
        found in floating point and used to bracket the end of the
        interval, which is then located by bisection.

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
    from numpy.polynomial import polynomial as P

    if q is None:
        q = np.poly1d([1])

    # G holds the coefficients in powers of x = (y/c)^2; pf and qf those of
    # p and q in powers of z/c.
    G, B, c, pf, qf = _imaginary_axis_coefficients(p, q)
    # Remove negligible coefficients at both ends: the lowest ones belong
    # to the root at x=0, and the highest ones are 0 when |R(iy)| tends to
    # 1 as y tends to infinity.  Coefficients in between are kept, since
    # some of them cancel heavily but are needed.
    significant = np.nonzero(np.abs(G) > tol*B)[0]
    if len(significant) == 0:   # |R(iy)| = 1 for all y
        return np.inf
    m = significant[0]
    G = G[m:significant[-1]+1]  # Divide by x^m; this keeps the sign for x > 0
    if G[0] > 0:        # |R(iy)| > 1 for small y > 0
        return 0.

    def excess(x):
        """
        A value with the sign of |R(iy)|^2 - 1 (if Q(iy) is not 0), where
        x = (y/c)^2.  Expanding in powers of x loses accuracy for large x,
        while evaluating P(iy) and Q(iy) directly loses it for small x,
        because of the root at 0; use whichever has the smaller bound on
        its rounding error.
        """
        eta = np.sqrt(x)
        g = P.polyval(x, G)*x**m
        g_err = P.polyval(x, np.abs(G))*x**m
        pv = P.polyval(1j*eta, pf)
        qv = P.polyval(1j*eta, qf)
        d_err = abs(pv)*P.polyval(eta, np.abs(pf)) + abs(qv)*P.polyval(eta, np.abs(qf))
        return g if g_err <= d_err else abs(pv)**2 - abs(qv)**2

    # Test the sign between consecutive candidate roots of G, using the
    # real parts of all its roots with positive real part as candidates.
    # Extra candidates only add test points.
    roots = P.polyroots(G)
    cands = np.unique(roots.real[roots.real > 0])
    if len(cands) == 0:
        return np.inf
    tests = np.append((np.append(0., cands[:-1]) + cands)/2, 2*cands[-1])
    x_stable = 0.
    for x in tests:
        if excess(x) > 0:
            break
        x_stable = x
    else:
        return np.inf

    # excess(x_stable) <= 0 < excess(x): bisect for the sign change.
    x_unstable = x
    for _ in range(200):
        x_mid = (x_stable + x_unstable)/2
        if x_mid in (x_stable, x_unstable):
            break
        if excess(x_mid) > 0:
            x_unstable = x_mid
        else:
            x_stable = x_mid
    return float(c*np.sqrt(x_stable))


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

